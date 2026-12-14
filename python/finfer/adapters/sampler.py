"""Thin SamplerAdapter wrapping FlashInfer top-k/top-p and deterministic greedy sampling."""

from __future__ import annotations

import flashinfer
import torch

from finfer.specs import canonical_device


class SamplerAdapter:
    """Token sampling backend using FlashInfer Philox RNG and greedy argmax."""

    def __init__(
        self,
        max_batch: int = 64,
        device: str | torch.device = "cuda",
    ) -> None:
        self._max_batch = 0
        self._device = canonical_device(device)
        self._ensure_capacity(max_batch, self._device)

    def _ensure_capacity(self, batch_size: int, device: str | torch.device) -> None:
        dev = canonical_device(device)
        if self._max_batch >= batch_size and self._device == dev:
            return
        self._max_batch = max(self._max_batch, int(batch_size))
        self._device = dev
        self._seed_buf = torch.zeros(
            self._max_batch, dtype=torch.int64, device=self._device
        )
        self._offset_buf = torch.zeros(
            self._max_batch, dtype=torch.int64, device=self._device
        )
        self._argmax_buf = torch.zeros(
            self._max_batch, dtype=torch.int64, device=self._device
        )

    def _stage_i64(
        self, src: torch.Tensor | int | None, dst: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        buf = dst[:batch_size]
        if src is None:
            buf.zero_()
        elif isinstance(src, int):
            buf.fill_(src)
        elif src.numel() == 1 and batch_size > 1:
            buf.copy_(src.reshape(1).expand(batch_size), non_blocking=src.device.type == "cpu")
        else:
            buf.copy_(src[:batch_size], non_blocking=src.device.type == "cpu")
        return buf

    def sample(
        self,
        logits: torch.Tensor,
        seeds: torch.Tensor | int | None,
        seq_lens: torch.Tensor | int | None,
        temperature: float = 0.0,
        top_k: int = -1,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Samples 1D ``int32`` token IDs from ``logits`` deterministically given ``(seeds, seq_lens)``."""
        batch_size = int(logits.shape[0])
        if batch_size == 0:
            return torch.empty(0, dtype=torch.int32, device=logits.device)

        self._ensure_capacity(batch_size, logits.device)

        if temperature <= 0.0 or top_k == 1:
            torch.argmax(logits, dim=-1, out=self._argmax_buf[:batch_size])
            return self._argmax_buf[:batch_size].to(torch.int32)

        seed_gpu = self._stage_i64(seeds, self._seed_buf, batch_size)
        offset_gpu = self._stage_i64(seq_lens, self._offset_buf, batch_size)

        probs = flashinfer.sampling.softmax(logits, temperature=float(temperature))
        use_top_k = top_k is not None and top_k > 0
        use_top_p = top_p is not None and top_p < 1.0

        if use_top_k and use_top_p:
            return flashinfer.sampling.top_k_top_p_sampling_from_probs(
                probs,
                top_k=int(top_k),
                top_p=float(top_p),
                deterministic=True,
                seed=seed_gpu,
                offset=offset_gpu,
            )
        if use_top_p:
            return flashinfer.sampling.top_p_sampling_from_probs(
                probs,
                top_p=float(top_p),
                deterministic=True,
                seed=seed_gpu,
                offset=offset_gpu,
            )
        if use_top_k:
            return flashinfer.sampling.top_k_sampling_from_probs(
                probs,
                top_k=int(top_k),
                deterministic=True,
                seed=seed_gpu,
                offset=offset_gpu,
            )

        return flashinfer.sampling.sampling_from_probs(
            probs,
            deterministic=True,
            seed=seed_gpu,
            offset=offset_gpu,
        )
