"""TensorParallel `ParallelStrategy` (Megatron column/row sharding + AllReduce sync rule)."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

from finfer.parallel.base import (
    _COL_ROLES,
    _ROW_ROLES,
    ColParallelLinear,
    RowParallelLinear,
    resolve_process_group,
    shard_tp_weight,
)
from finfer.parallel.mesh import CommGroupSpec, DeviceMesh
from finfer.specs import (
    CollectiveKind,
    CollectivePhase,
    CollectiveSchedule,
    IdlePolicy,
    SyncRule,
)


class TensorParallel:
    """Intra-node Tensor Parallel strategy across `tp` ranks sharing one `Scheduler`."""

    def __init__(
        self,
        tp: int = 1,
        *,
        rank: int = 0,
        idle_policy: IdlePolicy = IdlePolicy.SKIP_WHEN_GROUP_IDLE,
        process_groups: Mapping[int, Any] | None = None,
    ) -> None:
        if tp < 1:
            raise ValueError(f"tp must be >= 1, got {tp}")
        self.tp = int(tp)
        self.rank = int(rank)
        self.idle_policy = idle_policy
        self._process_groups: dict[int, Any] = dict(process_groups) if process_groups else {}
        groups = (
            (
                CommGroupSpec(
                    group_id=0,
                    name=f"tp_{self.tp}",
                    role="tp",
                    ranks=tuple(range(self.tp)),
                    co_scheduled=True,
                ),
            )
            if self.tp > 1
            else ()
        )
        self.mesh = DeviceMesh(
            world_size=self.tp,
            rank=self.rank,
            tp_size=self.tp,
            dp_size=1,
            ep_size=1,
            groups=groups,
        )

    def shard_weight(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor:
        return shard_tp_weight(weight_name, tensor, self.tp, self.rank)

    def wrap_linear(self, role: str, layer: nn.Module) -> nn.Module:
        if self.tp <= 1:
            return layer
        if role in _ROW_ROLES:
            pg, ranks = resolve_process_group(self.mesh, 0, self._process_groups)
            return RowParallelLinear(
                layer,
                group_id=0,
                tp_size=self.tp,
                rank=self.rank,
                process_group=pg,
                group_ranks=ranks,
            )
        if role in _COL_ROLES:
            return ColParallelLinear(layer, group_id=0, tp_size=self.tp, rank=self.rank)
        return layer

    def export_sync_rule(self) -> SyncRule:
        if self.tp <= 1:
            return SyncRule(schedules=())
        phases = (
            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=0),
            CollectivePhase(group_id=0, op=CollectiveKind.ALL_REDUCE, order=1),
        )
        schedules = tuple(
            CollectiveSchedule(
                schedule_id=r,
                idle_policy=self.idle_policy,
                phases=phases,
            )
            for r in range(self.tp)
        )
        return SyncRule(schedules=schedules)
