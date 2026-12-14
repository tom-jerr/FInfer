"""Device mesh and communication group specifications for FInfer V2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CommGroupSpec:
    """Describes one collective communication group on a `DeviceMesh`."""

    group_id: int
    name: str
    role: str
    ranks: tuple[int, ...]
    co_scheduled: bool = True

    def __post_init__(self) -> None:
        if not self.ranks:
            raise ValueError(f"communication group '{self.name}' must have at least 1 rank")
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError(f"communication group '{self.name}' has duplicate ranks: {self.ranks}")


@dataclass(frozen=True)
class DeviceMesh:
    """Static rank topology and collective communication groups."""

    world_size: int = 1
    rank: int = 0
    tp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    groups: tuple[CommGroupSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if not (0 <= self.rank < self.world_size):
            raise ValueError(f"rank {self.rank} out of range 0..{self.world_size}")
        for name, val in (
            ("tp_size", self.tp_size),
            ("dp_size", self.dp_size),
            ("ep_size", self.ep_size),
        ):
            if val < 1:
                raise ValueError(f"{name} must be >= 1, got {val}")
        seen_ids: set[int] = set()
        for g in self.groups:
            if g.group_id in seen_ids:
                raise ValueError(f"duplicate CommGroupSpec group_id={g.group_id}")
            seen_ids.add(g.group_id)
            for r in g.ranks:
                if not (0 <= r < self.world_size):
                    raise ValueError(
                        f"group '{g.name}' rank {r} out of range 0..{self.world_size}"
                    )

    def group_for_id(self, group_id: int) -> CommGroupSpec | None:
        """Returns the `CommGroupSpec` matching `group_id` if present."""
        for g in self.groups:
            if g.group_id == group_id:
                return g
        return None

    def groups_with_role(self, role: str) -> tuple[CommGroupSpec, ...]:
        """Returns all groups matching `role`."""
        return tuple(g for g in self.groups if g.role == role)
