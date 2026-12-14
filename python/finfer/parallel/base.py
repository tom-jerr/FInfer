"""Pluggable `ParallelStrategy` protocol, linear wrappers, and static `SyncRule` validation."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Protocol, runtime_checkable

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
    """Row-parallel linear wrapper executing/declaring `AllReduce` across TP subgroup ranks."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        group_id: int,
        tp_size: int,
        rank: int,
        process_group: Any | None = None,
        group_ranks: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.layer = layer
        self.group_id = int(group_id)
        self.tp_size = int(tp_size)
        self.rank = int(rank)
        self.process_group = process_group
        self.group_ranks = tuple(int(r) for r in group_ranks)
        self.parallel_role = "row"
        self.collective_op = CollectiveKind.ALL_REDUCE

    def forward(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        y = self.layer(x, out=out) if out is not None else self.layer(x)
        if self.tp_size > 1 and dist.is_available() and dist.is_initialized():
            if (
                self.process_group is None
                and self.group_ranks
                and len(self.group_ranks) < dist.get_world_size()
            ):
                raise RuntimeError(
                    f"RowParallelLinear(group_id={self.group_id}) requires a subgroup process_group"
                )
            dist.all_reduce(y, group=self.process_group)
        return y


class EPCollectiveLinear(nn.Module):
    """Expert-parallel wrapper executing `AllToAll` over the EP subgroup `process_group`."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        group_id: int,
        ep_size: int,
        rank: int,
        process_group: Any | None = None,
        group_ranks: tuple[int, ...] = (),
        mode: str = "dispatch_combine",
    ) -> None:
        super().__init__()
        if mode not in {"dispatch_combine", "dispatch", "combine"}:
            raise ValueError(f"unsupported EPCollectiveLinear mode {mode!r}")
        self.layer = layer
        self.group_id = int(group_id)
        self.ep_size = int(ep_size)
        self.rank = int(rank)
        self.process_group = process_group
        self.group_ranks = tuple(int(r) for r in group_ranks)
        self.mode = mode
        self.parallel_role = "ep"
        self.collective_op = CollectiveKind.ALL_TO_ALL

    def forward(
        self,
        x: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        input_split_sizes: list[int] | None = None,
        output_split_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        if not (self.ep_size > 1 and dist.is_available() and dist.is_initialized()):
            return self.layer(x, out=out) if out is not None else self.layer(x)

        if (
            self.process_group is None
            and self.group_ranks
            and len(self.group_ranks) < dist.get_world_size()
        ):
            raise RuntimeError(
                f"EPCollectiveLinear(group_id={self.group_id}) requires a subgroup process_group"
            )

        if self.mode == "dispatch":
            dispatched = torch.empty_like(x)
            dist.all_to_all_single(
                dispatched,
                x,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=self.process_group,
            )
            return dispatched

        if self.mode == "combine":
            combined = torch.empty_like(x)
            dist.all_to_all_single(
                combined,
                x,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=self.process_group,
            )
            if out is not None:
                out.copy_(combined)
                return out
            return combined

        dispatched = torch.empty_like(x)
        dist.all_to_all_single(
            dispatched,
            x,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=self.process_group,
        )
        local_out = self.layer(dispatched)
        combined = torch.empty_like(local_out)
        dist.all_to_all_single(
            combined,
            local_out,
            output_split_sizes=input_split_sizes,
            input_split_sizes=output_split_sizes,
            group=self.process_group,
        )
        if out is not None:
            out.copy_(combined)
            return out
        return combined


def ensure_process_groups(
    mesh: DeviceMesh,
    process_groups: dict[int, Any] | None = None,
) -> dict[int, Any]:
    """Deterministically initializes all mesh subgroups in `group_id` order across all ranks."""
    pg_map = process_groups if process_groups is not None else {}
    if not (dist.is_available() and dist.is_initialized()):
        return pg_map
    for group in sorted(mesh.groups, key=lambda g: g.group_id):
        if group.group_id in pg_map or len(group.ranks) <= 1:
            continue
        pg_map[group.group_id] = dist.new_group(list(group.ranks))
    return pg_map


def resolve_process_group(
    mesh: DeviceMesh,
    group_id: int,
    process_groups: dict[int, Any],
) -> tuple[Any | None, tuple[int, ...]]:
    """Resolves `group_id`'s `ProcessGroup` from deterministically initialized mesh groups."""
    ensure_process_groups(mesh, process_groups)
    group = mesh.group_for_id(group_id)
    ranks = group.ranks if group is not None else ()
    return process_groups.get(group_id), ranks


@runtime_checkable
class ParallelStrategy(Protocol):
    """Protocol implemented by all pluggable parallelism strategies."""

    mesh: DeviceMesh

    def shard_weight(self, weight_name: str, tensor: torch.Tensor) -> torch.Tensor: ...

    def wrap_linear(self, role: str, layer: nn.Module) -> nn.Module: ...

    def export_sync_rule(self) -> SyncRule: ...


def _op_str(op: Any) -> str:
    return str(op.value if hasattr(op, "value") else op)


def local_rank_sync_rule(sync_rule: SyncRule, mesh: DeviceMesh) -> SyncRule:
    """Projects a mesh-wide `SyncRule` to the local TP replica's co-scheduled schedules."""
    schedules = list(sync_rule.schedules)
    if not schedules or not mesh.groups or len(schedules) != mesh.world_size:
        return sync_rule
    tp_ranks: tuple[int, ...] = (mesh.rank,)
    for g in mesh.groups_with_role("tp"):
        if mesh.rank in g.ranks:
            tp_ranks = g.ranks
            break
    by_id = {int(s.schedule_id): s for s in schedules}
    if not all(r in by_id for r in tp_ranks):
        return sync_rule
    return SyncRule(schedules=tuple(by_id[r] for r in tp_ranks))


def validate_sync_rule(sync_rule: SyncRule, mesh: DeviceMesh | None = None) -> None:
    """Statically validates `SyncRule` against cross-rank deadlock and unsafe `SkipWhenGroupIdle`."""
    schedules = list(sync_rule.schedules)
    if not schedules:
        return

    def _canonical(phases) -> list[tuple[int, int, str]]:
        keys = [(int(p.order), int(p.group_id), _op_str(p.op)) for p in phases]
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

    canonical_by_idx = [_canonical(s.phases) for s in schedules]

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

    if mesh is not None and mesh.groups and len(schedules) == mesh.world_size:
        sched_by_rank = {int(s.schedule_id): s for s in schedules}
        if set(sched_by_rank.keys()) != set(range(mesh.world_size)):
            raise ValueError(
                f"per-rank SyncRule schedule_ids {sorted(sched_by_rank)} != 0..{mesh.world_size}"
            )

        # 1. Verify every phase targets a declared group that contains that rank.
        for r, sched in sched_by_rank.items():
            for p in sched.phases:
                gid = int(p.group_id)
                group = mesh.group_for_id(gid)
                if group is None:
                    raise ValueError(
                        f"schedule for rank {r} references unknown group_id={gid}"
                    )
                if r not in group.ranks:
                    raise ValueError(
                        f"schedule for rank {r} references group_id={gid} (ranks={group.ranks})"
                    )

        # 2. Verify all member ranks of every communicator group agree on (order, op).
        for group in mesh.groups:
            expected_group_phases: list[tuple[int, str]] | None = None
            for r in group.ranks:
                rank_group_phases = sorted(
                    (int(p.order), _op_str(p.op))
                    for p in sched_by_rank[r].phases
                    if int(p.group_id) == group.group_id
                )
                if expected_group_phases is None:
                    expected_group_phases = rank_group_phases
                elif rank_group_phases != expected_group_phases:
                    raise ValueError(
                        f"cross-rank communicator deadlock / phase order mismatch in group_id={group.group_id} "
                        f"on rank {r}: {rank_group_phases} != {expected_group_phases}"
                    )

        # 3. Collective-event DAG cycle check across overlapping groups.
        nodes: set[tuple[int, int, str]] = set()
        adj: dict[tuple[int, int, str], set[tuple[int, int, str]]] = defaultdict(set)
        indeg: dict[tuple[int, int, str], int] = defaultdict(int)
        for r, sched in sched_by_rank.items():
            ordered = sorted(
                sched.phases, key=lambda p: (int(p.order), int(p.group_id), _op_str(p.op))
            )
            occ_counts: dict[int, int] = defaultdict(int)
            rank_events: list[tuple[int, int, str]] = []
            for p in ordered:
                gid = int(p.group_id)
                occ = occ_counts[gid]
                occ_counts[gid] = occ + 1
                ev = (gid, occ, _op_str(p.op))
                nodes.add(ev)
                indeg.setdefault(ev, 0)
                rank_events.append(ev)
            for u, v in zip(rank_events, rank_events[1:]):
                if v not in adj[u]:
                    adj[u].add(v)
                    indeg[v] += 1

        queue = deque(n for n in nodes if indeg[n] == 0)
        visited = 0
        while queue:
            u = queue.popleft()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        if visited != len(nodes):
            raise ValueError(
                "cross-rank communicator deadlock: cyclic collective phase dependency detected"
            )
        return

    baseline = canonical_by_idx[0]
    for idx, candidate in enumerate(canonical_by_idx[1:], start=1):
        if candidate != baseline:
            raise ValueError(
                f"cross-rank communicator deadlock / phase order mismatch on schedule[{idx}] "
                f"(schedule_id={schedules[idx].schedule_id}): {candidate} != {baseline}"
            )
