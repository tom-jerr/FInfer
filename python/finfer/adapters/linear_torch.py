"""PyTorch/cuBLAS linear adapter compatible with ParallelStrategy wrapping."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchLinearAdapter(nn.Module):
    """Thin dense linear layer backed by ``torch.nn.functional.linear`` / ``matmul``."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if out is not None:
            torch.matmul(x, self.weight.t(), out=out)
            if self.bias is not None:
                out.add_(self.bias)
            return out
        return F.linear(x, self.weight, self.bias)
