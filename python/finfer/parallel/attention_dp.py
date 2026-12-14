"""AttentionDP + MoE EP `ParallelStrategy` implementation."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

from finfer.parallel.base import (
    _COL_ROLES,
    _EP_ROLES,
    _ROW_ROLES,
    _is_moe_expert_weight,
    ColParallelLinear,
    EPCollectiveLinear,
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


class AttentionDP:
    """Data-parallel attention with optional attention TP and MoE expert parallelism."""

    def __init__(
        self,
        dp: int = 1,
        attention_tp: int = 1,
        moe_ep: int = 1,
        *,
        rank: int = 0,
        idle_policy: IdlePolicy = IdlePolicy.PARTICIPATE_WITH_ZERO_COUNT,
        process_groups: Mapping[int, Any] | None = None,
    ) -> None:
        if dp < 1 or attention_tp < 1 or moe_ep < 1:
            raise ValueError(
                f"dp, attention_tp, moe_ep must be >= 1, got {(dp, attention_tp, moe_ep)}"
            )
        world_size = int(dp) * int(attention_tp)
        if world_size % int(moe_ep) != 0:
            raise ValueError(
                f"dp * attention_tp ({world_size}) must be divisible by moe_ep ({moe_ep})"
            )
        if not (0 <= rank < world_size):
            raise ValueError(f"rank {rank} out of range 0..{world_size}")

        self.dp = int(dp)
        self.attention_tp = int(attention_tp)
        self.moe_ep = int(moe_ep)
        self.rank = int(rank)
        self.idle_policy = idle_policy
        self._process_groups: dict[int, Any] = dict(process_groups) if process_groups else {}

        self.dp_rank = self.rank // self.attention_tp
        self.tp_rank = self.rank % self.attention_tp
        self.ep_rank = self.rank % self.moe_ep

        groups: list[CommGroupSpec] = []
        next_gid = 0
        self._tp_group_id: int | None = None
        if self.attention_tp > 1:
            for d in range(self.dp):
                ranks = tuple(range(d * self.attention_tp, (d + 1) * self.attention_tp))
                if d == self.dp_rank:
                    self._tp_group_id = next_gid
                groups.append(
                    CommGroupSpec(
                        group_id=next_gid,
                        name=f"attn_tp_dp{d}",
                        role="tp",
                        ranks=ranks,
                        co_scheduled=True,
                    )
                )
                next_gid += 1

        self._ep_group_id: int | None = None
        if self.moe_ep > 1:
            ep_idx = self.rank // self.moe_ep
            num_ep_groups = world_size // self.moe_ep
            for g in range(num_ep_groups):
                ranks = tuple(range(g * self.moe_ep, (g + 1) * self.moe_ep))
                if g == ep_idx:
                    self._ep_group_id = next_gid
                # Co-scheduled only if all ranks in the EP group belong to the same DP replica.
                dp_replicas_spanned = {r // self.attention_tp for r in ranks}
                groups.append(
                    CommGroupSpec(
                        group_id=next_gid,
                        name=f"moe_ep_{g}",
                        role="ep",
                        ranks=ranks,
                        co_scheduled=(len(dp_replicas_spanned) == 1),
                    )
                )
                next_gid += 1

        self.mesh = DeviceMesh(
            world_size=world_size,
            rank=self.rank,
            tp_size=self.attention_tp,
            dp_size=self.dp,
            ep_size=self.moe_ep,
            groups=tuple(groups),
        )

    def shard_weight(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor:
        if _is_moe_expert_weight(weight_name):
            if self.moe_ep <= 1:
                return tensor
            if tensor.shape[0] % self.moe_ep != 0:
                raise ValueError(
                    f"MoE expert weight '{weight_name}' dim0={tensor.shape[0]} not divisible by moe_ep={self.moe_ep}"
                )
            return tensor.chunk(self.moe_ep, dim=0)[self.ep_rank].contiguous()
        return shard_tp_weight(weight_name, tensor, self.attention_tp, self.tp_rank)

    def wrap_linear(self, role: str, layer: nn.Module) -> nn.Module:
        if role in _EP_ROLES and self.moe_ep > 1:
            assert self._ep_group_id is not None
            pg, ranks = resolve_process_group(
                self.mesh, self._ep_group_id, self._process_groups
            )
            return EPCollectiveLinear(
                layer,
                group_id=self._ep_group_id,
                ep_size=self.moe_ep,
                rank=self.ep_rank,
                process_group=pg,
                group_ranks=ranks,
            )
        if self.attention_tp > 1:
            assert self._tp_group_id is not None
            if role in _ROW_ROLES:
                pg, ranks = resolve_process_group(
                    self.mesh, self._tp_group_id, self._process_groups
                )
                return RowParallelLinear(
                    layer,
                    group_id=self._tp_group_id,
                    tp_size=self.attention_tp,
                    rank=self.tp_rank,
                    process_group=pg,
                    group_ranks=ranks,
                )
            if role in _COL_ROLES:
                return ColParallelLinear(
                    layer,
                    group_id=self._tp_group_id,
                    tp_size=self.attention_tp,
                    rank=self.tp_rank,
                )
        return layer

    def _group_id_for_rank(self, rank: int, role: str) -> int | None:
        for g in self.mesh.groups_with_role(role):
            if rank in g.ranks:
                return g.group_id
        return None

    def export_sync_rule(self) -> SyncRule:
        if self.attention_tp == 1 and self.moe_ep == 1:
            return SyncRule(schedules=())

        schedules: list[CollectiveSchedule] = []
        for rank in range(self.mesh.world_size):
            tp_gid = self._group_id_for_rank(rank, "tp")
            ep_gid = self._group_id_for_rank(rank, "ep")
            phases: list[CollectivePhase] = []
            order = 0
            if tp_gid is not None:
                phases.append(
                    CollectivePhase(
                        group_id=tp_gid, op=CollectiveKind.ALL_REDUCE, order=order
                    )
                )
                order += 1
            if ep_gid is not None:
                phases.append(
                    CollectivePhase(
                        group_id=ep_gid, op=CollectiveKind.ALL_TO_ALL, order=order
                    )
                )
                order += 1
                phases.append(
                    CollectivePhase(
                        group_id=ep_gid, op=CollectiveKind.ALL_TO_ALL, order=order
                    )
                )
                order += 1
            if tp_gid is not None:
                phases.append(
                    CollectivePhase(
                        group_id=tp_gid, op=CollectiveKind.ALL_REDUCE, order=order
                    )
                )
                order += 1
            schedules.append(
                CollectiveSchedule(
                    schedule_id=rank,
                    idle_policy=self.idle_policy,
                    phases=tuple(phases),
                )
            )
        return SyncRule(schedules=tuple(schedules))
