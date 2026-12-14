"""Pluggable `ParallelStrategy` protocol, linear wrappers, and static `SyncRule` validation."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
import torch.distributed as dist
import torch.nn as nn

from finfer.parallel.mesh import DeviceMesh
from finfer.specs import CollectiveKind, IdlePolicy, SyncRule

_COL_ROLES = frozenset(
    {"qkv_proj", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "gate_up_proj"}
)
_ROW_ROLES = frozenset({"o_proj", "down_proj"})
_EP_ROLES = frozenset({"moe_dispatch", "moe_combine", "experts", "moe"})


def _extract_role(weight_name: str) -> str:
    """Extracts the logical layer role from a parameter or weight name."""
    parts = weight_name.split(".")
    if parts and parts[-1] in {"weight", "bias"} and len(parts) >= 2:
        return parts[-2]
    return parts[-1] if parts else weight_name


def _is_moe_expert_weight(weight_name: str) -> bool:
    parts = weight_name.split(".")
    return ("experts" in parts or "moe" in parts) and "shared_expert" not in weight_name and "gate" not in parts[-2:]


def shard_tp_weight(
    weight_name: str, tensor: torch.Tensor, tp_size: int, tp_rank: int
) -> torch.Tensor:
    """Applies standard Megatron-style column/row sharding along `tp_size`."""
    if tp_size <= 1:
        return tensor
    role = _extract_role(weight_name)
    if role in _COL_ROLES:
        if tensor.shape[0] % tp_size != 0:
            raise ValueError(
                f"column-parallel weight '{weight_name}' dim0={tensor.shape[0]} not divisible by tp={tp_size}"
            )
        return tensor.chunk(tp_size, dim=0)[tp_rank].contiguous()
    if role in _ROW_ROLES:
        if tensor.ndim < 2:
            return tensor
        if tensor.shape[1] % tp_size != 0:
            raise ValueError(
                f"row-parallel weight '{weight_name}' dim1={tensor.shape[1]} not divisible by tp={tp_size}"
            )
        return tensor.chunk(tp_size, dim=1)[tp_rank].contiguous()
    return tensor


class ColParallelLinear(nn.Module):
    """Column-parallel linear wrapper (no collective after local projection)."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        group_id: int,
        tp_size: int,
        rank: int,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.group_id = int(group_id)
        self.tp_size = int(tp_size)
        self.rank = int(rank)
        self.parallel_role = "col"
        self.collective_op: CollectiveKind | None = None

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is not None:
            return self.layer(x, out=out)
        return self.layer(x)


class RowParallelLinear(nn.Module):
    """Row-parallel linear wrapper executing/declaring `AllReduce` across TP ranks."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        group_id: int,
        tp_size: int,
        rank: int,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.group_id = int(group_id)
        self.tp_size = int(tp_size)
        self.rank = int(rank)
        self.parallel_role = "row"
        self.collective_op = CollectiveKind.ALL_REDUCE

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        y = self.layer(x, out=out) if out is not None else self.layer(x)
        if self.tp_size > 1 and dist.is_available() and dist.is_initialized():
            dist.all_reduce(y)
        return y


class EPCollectiveLinear(nn.Module):
    """Expert-parallel wrapper declaring `AllToAll` collective boundary."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        group_id: int,
        ep_size: int,
        rank: int,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.group_id = int(group_id)
        self.ep_size = int(ep_size)
        self.rank = int(rank)
        self.parallel_role = "ep"
        self.collective_op = CollectiveKind.ALL_TO_ALL

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return self.layer(x, out=out) if out is not None else self.layer(x)


@runtime_checkable
class ParallelStrategy(Protocol):
    """Protocol implemented by all pluggable parallelism strategies."""

    mesh: DeviceMesh

    def shard_weight(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor: ...

    def wrap_linear(self, role: str, layer: nn.Module) -> nn.Module: ...

    def export_sync_rule(self) -> SyncRule: ...


def validate_sync_rule(sync_rule: SyncRule, mesh: DeviceMesh | None = None) -> None:
    """Statically validates `SyncRule` against cross-rank deadlock and unsafe `SkipWhenGroupIdle`."""
    schedules = list(sync_rule.schedules)
    if not schedules:
        return

    def _canonical(phases) -> list[tuple[int, int, str]]:
        keys = [
            (
                int(p.order),
                int(p.group_id),
                str(p.op.value if hasattr(p.op, "value") else p.op),
            )
            for p in phases
        ]
        # Reject conflicting collective ops assigned to the same execution order within a schedule.
        by_order: dict[int, tuple[int, str]] = {}
        for order, gid, op in keys:
            prev = by_order.get(order)
            if prev is not None and prev != (gid, op):
                raise ValueError(
                    f"ambiguous phase ordering at order={order}: {prev} vs {(gid, op)}"
                )
            by_order[order] = (gid, op)
        keys.sort()
        return keys

    baseline = _canonical(schedules[0].phases)
    for idx, sched in enumerate(schedules[1:], start=1):
        candidate = _canonical(sched.phases)
        if candidate != baseline:
            raise ValueError(
                f"cross-rank communicator deadlock / phase order mismatch on schedule[{idx}] "
                f"(schedule_id={sched.schedule_id}): {candidate} != {baseline}"
            )

    for sched in schedules:
        policy = (
            sched.idle_policy.value
            if isinstance(sched.idle_policy, IdlePolicy)
            else str(sched.idle_policy)
        )
        if policy == IdlePolicy.SKIP_WHEN_GROUP_IDLE.value and len(sched.phases) > 0:
            for phase in sched.phases:
                gid = int(phase.group_id)
                group = mesh.group_for_id(gid) if mesh is not None else None
                if group is None or not group.co_scheduled:
                    raise ValueError(
                        f"unsafe SkipWhenGroupIdle on schedule_id={sched.schedule_id} "
                        f"for group_id={gid}: independent ranks may skip while peers execute"
                    )
