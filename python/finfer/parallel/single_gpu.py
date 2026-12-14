"""Single-GPU no-op `ParallelStrategy` implementation."""

from __future__ import annotations

import torch
import torch.nn as nn

from finfer.parallel.mesh import DeviceMesh
from finfer.specs import SyncRule


class SingleGPU:
    """Default single-GPU strategy with zero weight sharding and zero collectives."""

    def __init__(self) -> None:
        self.mesh = DeviceMesh(
            world_size=1,
            rank=0,
            tp_size=1,
            dp_size=1,
            ep_size=1,
            groups=(),
        )

    def shard_weight(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor:
        del weight_name
        return tensor

    def wrap_linear(self, role: str, layer: nn.Module) -> nn.Module:
        del role
        return layer

    def export_sync_rule(self) -> SyncRule:
        return SyncRule(schedules=())
