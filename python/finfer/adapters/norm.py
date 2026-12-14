"""Thin NormAdapter wrapping FlashInfer RMSNorm and fused residual-add RMSNorm."""

from __future__ import annotations

import flashinfer
import torch


class NormAdapter:
    """Normalization backend wrapping ``flashinfer.norm`` primitives."""

    def rmsnorm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return flashinfer.norm.rmsnorm(x, weight, eps=eps, out=out)

    def fused_add_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flashinfer.norm.fused_add_rmsnorm(x, residual, weight, eps=eps)
        return x, residual
