"""AdaLLM paged attention using the KV writer's static CSR metadata."""

from __future__ import annotations

import torch

from finfer.adapters.base import PagedMetadataWorkspace
from finfer.kernels.adallm import (
    FP8KVAttentionWorkspace,
    fp8_paged_decode_attention,
    fp8_paged_prefill_attention,
)
from finfer.runtime.kv_pool import KVPool
from finfer.runtime.plan_ring import PlanView


class AdaLLMFP8AttentionAdapter:
    supported_page_sizes = (1, 2, 4, 8, 16, 32, 64)
    supports_cuda_graph = True
    kv_dtype = torch.float8_e4m3fn

    def estimate_workspace_bytes(self, max_batch: int, num_qo_heads: int, head_dim: int) -> int:
        # Split-KV partial output and logsumexp, FP32, for up to eight splits.
        return max_batch * num_qo_heads * 8 * (head_dim + 1) * 4

    def configure(
        self, *, max_batch: int, num_qo_heads: int, num_kv_heads: int,
        head_dim: int, dtype: torch.dtype, device: torch.device, **_kwargs,
    ) -> None:
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
            raise ValueError("AdaLLM NVFP4 attention requires an SM89 CUDA device")
        if dtype != torch.bfloat16 or head_dim != 128:
            raise ValueError("AdaLLM FP8 attention requires BF16 queries and head_dim=128")
        groups, remainder = divmod(num_qo_heads, num_kv_heads)
        if remainder or groups not in (1, 2, 4, 8):
            raise ValueError("AdaLLM FP8 attention supports GQA ratios 1, 2, 4 and 8")
        self._split = FP8KVAttentionWorkspace(
            max_batch, num_qo_heads, num_kv_heads, head_dim, device=device,
        )

    def bind_kv_metadata(self, meta: PagedMetadataWorkspace) -> None:
        self._meta = meta

    def prepare_graph_capture(self, _kv_pool: KVPool, bucket_batch: int) -> None:
        self._batch = bucket_batch
        self._max_q_len = 0

    def prepare_verify_device(self, batch: int, max_q_len: int = 8) -> None:
        """Selects verify attention geometry for device-filled shared metadata."""
        self._batch = int(batch)
        self._max_q_len = int(max_q_len)

    def prepare(
        self, plan: PlanView, _kv_pool: KVPool, *, pad_to_batch: int | None = None,
        shared_meta: tuple[PagedMetadataWorkspace, int, int] | None = None,
    ) -> None:
        # EngineBuilder binds the same workspace used by both eager and graphed KV writes.
        self._batch = pad_to_batch if pad_to_batch is not None else plan.num_requests
        max_q_len = int(plan.q_lens.max()) if int(plan.num_requests) > 0 else 0
        self._max_q_len = max_q_len if (plan.is_prefill or max_q_len > 1) else 0

    def forward(
        self, q: torch.Tensor, _k: torch.Tensor, _v: torch.Tensor,
        kv_pool: KVPool, layer_idx: int, out: torch.Tensor,
    ) -> torch.Tensor:
        b = self._batch
        meta = self._meta
        kv = kv_pool.layer_kv(layer_idx)
        indptr = meta.kv_indptr_gpu[: b + 1]
        last = meta.kv_last_page_len_gpu[:b]
        # ponytail: unit KV scales until checkpoints expose calibrated KV scales.
        if self._max_q_len:
            return fp8_paged_prefill_attention(
                q, kv, meta.qo_indptr_gpu[: b + 1], indptr, meta.kv_indices_gpu, last,
                max_q_len=self._max_q_len, out=out,
            )
        return fp8_paged_decode_attention(
            q, kv, indptr, meta.kv_indices_gpu, last, workspace=self._split, out=out,
        )
