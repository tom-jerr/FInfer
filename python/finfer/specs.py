"""Model- and backend-agnostic ABI, state, sync, and configuration specs for FInfer V2."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum, IntFlag
import json
from typing import Any, Sequence

import torch

ABI_VERSION: int = 0x4649_0002
PLAN_RING_SLOTS: int = 4
PLAN_FIELD_ALIGN: int = 128
PLAN_HEADER_BYTES: int = 64


def canonical_device(device: str | torch.device) -> torch.device:
    """Normalizes ``cuda`` to ``cuda:<current_device>`` so device equality checks match."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


class StepMode(IntEnum):
    IDLE = 0
    PREFILL = 1
    DECODE = 2
    MIXED = 3


class PlanFlags(IntFlag):
    HAS_PREFILL = 1 << 0
    HAS_DECODE = 1 << 1
    IS_DUMMY = 1 << 2


def _align_up(value: int, align: int) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


@dataclass(frozen=True)
class FieldLayoutSpec:
    offset: int
    capacity: int
    elem_bytes: int = 4

    @property
    def byte_len(self) -> int:
        return self.capacity * self.elem_bytes

    @property
    def end_offset(self) -> int:
        return self.offset + self.byte_len

    def to_dict(self) -> dict[str, int]:
        return {
            "offset": int(self.offset),
            "capacity": int(self.capacity),
            "elem_bytes": int(self.elem_bytes),
        }


@dataclass(frozen=True)
class CoreOffsetsSpec:
    req_slots: FieldLayoutSpec
    req_generations: FieldLayoutSpec
    q_lens: FieldLayoutSpec
    seq_lens: FieldLayoutSpec
    token_ids: FieldLayoutSpec
    page_delta_req_slots: FieldLayoutSpec
    page_delta_logical_pages: FieldLayoutSpec
    page_delta_physical_pages: FieldLayoutSpec
    state_op_codes: FieldLayoutSpec
    state_op_slots: FieldLayoutSpec
    state_op_args: FieldLayoutSpec

    def named_fields(self) -> tuple[tuple[str, FieldLayoutSpec], ...]:
        return (
            ("req_slots", self.req_slots),
            ("req_generations", self.req_generations),
            ("q_lens", self.q_lens),
            ("seq_lens", self.seq_lens),
            ("token_ids", self.token_ids),
            ("page_delta_req_slots", self.page_delta_req_slots),
            ("page_delta_logical_pages", self.page_delta_logical_pages),
            ("page_delta_physical_pages", self.page_delta_physical_pages),
            ("state_op_codes", self.state_op_codes),
            ("state_op_slots", self.state_op_slots),
            ("state_op_args", self.state_op_args),
        )

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {name: spec.to_dict() for name, spec in self.named_fields()}


@dataclass(frozen=True)
class ExtensionFieldSpec:
    name: str
    producer: str
    consumer: str
    layout: FieldLayoutSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "producer": self.producer,
            "consumer": self.consumer,
            "layout": self.layout.to_dict(),
        }


@dataclass(frozen=True)
class PlanLayoutSpec:
    layout_id: int
    slot_bytes: int
    max_batch: int
    max_tokens: int
    max_page_updates: int
    max_state_ops: int
    core: CoreOffsetsSpec
    extensions: tuple[ExtensionFieldSpec, ...] = ()

    @classmethod
    def new_core(
        cls,
        layout_id: int,
        max_batch: int,
        max_tokens: int,
        max_page_updates: int,
        max_state_ops: int = 0,
        extensions: Sequence[tuple[str, str, str, int, int]] = (),
    ) -> PlanLayoutSpec:
        """Computes the exact 128B-aligned layout matching Rust `PlanLayout::new_core`."""
        cursor = PLAN_HEADER_BYTES

        def alloc_field(capacity: int, elem_bytes: int = 4) -> FieldLayoutSpec:
            nonlocal cursor
            offset = _align_up(cursor, PLAN_FIELD_ALIGN)
            byte_len = capacity * elem_bytes
            cursor = _align_up(offset + byte_len, PLAN_FIELD_ALIGN)
            return FieldLayoutSpec(
                offset=offset, capacity=capacity, elem_bytes=elem_bytes
            )

        core = CoreOffsetsSpec(
            req_slots=alloc_field(max_batch),
            req_generations=alloc_field(max_batch),
            q_lens=alloc_field(max_batch),
            seq_lens=alloc_field(max_batch),
            token_ids=alloc_field(max_tokens),
            page_delta_req_slots=alloc_field(max_page_updates),
            page_delta_logical_pages=alloc_field(max_page_updates),
            page_delta_physical_pages=alloc_field(max_page_updates),
            state_op_codes=alloc_field(max_state_ops),
            state_op_slots=alloc_field(max_state_ops),
            state_op_args=alloc_field(max_state_ops),
        )

        ext_specs: list[ExtensionFieldSpec] = []
        for name, producer, consumer, capacity, elem_bytes in extensions:
            ext_specs.append(
                ExtensionFieldSpec(
                    name=name,
                    producer=producer,
                    consumer=consumer,
                    layout=alloc_field(capacity, elem_bytes),
                )
            )

        slot_bytes = _align_up(cursor, PLAN_FIELD_ALIGN)
        spec = cls(
            layout_id=layout_id,
            slot_bytes=slot_bytes,
            max_batch=max_batch,
            max_tokens=max_tokens,
            max_page_updates=max_page_updates,
            max_state_ops=max_state_ops,
            core=core,
            extensions=tuple(ext_specs),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.slot_bytes < PLAN_HEADER_BYTES:
            raise ValueError(
                f"slot_bytes {self.slot_bytes} < {PLAN_HEADER_BYTES}-byte PlanHeader"
            )
        if self.slot_bytes % PLAN_FIELD_ALIGN != 0:
            raise ValueError(
                f"slot_bytes {self.slot_bytes} is not {PLAN_FIELD_ALIGN}-byte aligned"
            )

        expected_caps = {
            "req_slots": self.max_batch,
            "req_generations": self.max_batch,
            "q_lens": self.max_batch,
            "seq_lens": self.max_batch,
            "token_ids": self.max_tokens,
            "page_delta_req_slots": self.max_page_updates,
            "page_delta_logical_pages": self.max_page_updates,
            "page_delta_physical_pages": self.max_page_updates,
            "state_op_codes": self.max_state_ops,
            "state_op_slots": self.max_state_ops,
            "state_op_args": self.max_state_ops,
        }

        intervals: list[tuple[int, int, str]] = []
        for name, fl in self.core.named_fields():
            if fl.elem_bytes != 4:
                raise ValueError(f"core field '{name}' elem_bytes must be 4, got {fl.elem_bytes}")
            if fl.capacity != expected_caps[name]:
                raise ValueError(
                    f"core field '{name}' capacity {fl.capacity} != {expected_caps[name]}"
                )
            self._validate_field(name, fl, intervals)

        for ext in self.extensions:
            if not ext.name:
                raise ValueError("extension field name must not be empty")
            self._validate_field(ext.name, ext.layout, intervals)

        intervals.sort(key=lambda item: (item[0], item[1]))
        for (s0, e0, n0), (s1, e1, n1) in zip(intervals, intervals[1:]):
            if e0 > s1 or (s0 == s1 and e0 > s0 and e1 > s1):
                raise ValueError(f"overlapping layout fields '{n0}' and '{n1}'")

    def _validate_field(
        self,
        name: str,
        fl: FieldLayoutSpec,
        intervals: list[tuple[int, int, str]],
    ) -> None:
        if fl.elem_bytes <= 0:
            raise ValueError(f"field '{name}' elem_bytes must be > 0")
        if fl.capacity < 0:
            raise ValueError(f"field '{name}' capacity must be >= 0")
        if fl.offset < PLAN_HEADER_BYTES:
            raise ValueError(
                f"field '{name}' offset {fl.offset} overlaps {PLAN_HEADER_BYTES}-byte header"
            )
        if fl.offset % PLAN_FIELD_ALIGN != 0:
            raise ValueError(
                f"field '{name}' offset {fl.offset} is not {PLAN_FIELD_ALIGN}-byte aligned"
            )
        if fl.end_offset > self.slot_bytes:
            raise ValueError(
                f"field '{name}' end {fl.end_offset} exceeds slot_bytes {self.slot_bytes}"
            )
        intervals.append((fl.offset, fl.end_offset, name))

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_id": int(self.layout_id),
            "slot_bytes": int(self.slot_bytes),
            "max_batch": int(self.max_batch),
            "max_tokens": int(self.max_tokens),
            "max_page_updates": int(self.max_page_updates),
            "max_state_ops": int(self.max_state_ops),
            "core": self.core.to_dict(),
            "extensions": [ext.to_dict() for ext in self.extensions],
        }


class StateKind(str, Enum):
    APPEND_ONLY = "AppendOnly"
    SLIDING_WINDOW = "SlidingWindow"
    RECURRENT = "Recurrent"
    DERIVED = "Derived"
    IMMUTABLE = "Immutable"
    SPECULATIVE = "Speculative"


@dataclass(frozen=True)
class PagedStorageSpec:
    page_size: int
    num_pages: int
    bytes_per_page: int

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "Paged": {
                "page_size": int(self.page_size),
                "num_pages": int(self.num_pages),
                "bytes_per_page": int(self.bytes_per_page),
            }
        }


@dataclass(frozen=True)
class FixedSlotStorageSpec:
    num_slots: int
    bytes_per_slot: int
    ckpt_slots: int

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "FixedSlot": {
                "num_slots": int(self.num_slots),
                "bytes_per_slot": int(self.bytes_per_slot),
                "ckpt_slots": int(self.ckpt_slots),
            }
        }


StorageSpec = PagedStorageSpec | FixedSlotStorageSpec


class RollbackPolicy(str, Enum):
    TRUNCATE = "Truncate"
    CHECKPOINT_OR_RECOMPUTE = "CheckpointOrRecompute"


class PrefixReusePolicy(str, Enum):
    PAGE_ALIGNED = "PageAligned"
    CHECKPOINT_BOUNDARY = "CheckpointBoundary"
    NON_REUSABLE = "NonReusable"


def _enum_str(val: Enum | str) -> str:
    return str(val.value if isinstance(val, Enum) else val)


@dataclass(frozen=True)
class StateSpec:
    id: int
    name: str
    kind: StateKind | str
    storage: StorageSpec
    rollback: RollbackPolicy | str
    prefix: PrefixReusePolicy | str
    window_size: int | None = None
    ckpt_stride: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "name": self.name,
            "kind": _enum_str(self.kind),
            "storage": self.storage.to_dict(),
            "rollback": _enum_str(self.rollback),
            "prefix": _enum_str(self.prefix),
            "window_size": None if self.window_size is None else int(self.window_size),
            "ckpt_stride": None if self.ckpt_stride is None else int(self.ckpt_stride),
        }


class CollectiveKind(str, Enum):
    ALL_REDUCE = "AllReduce"
    ALL_TO_ALL = "AllToAll"
    ALL_GATHER = "AllGather"
    REDUCE_SCATTER = "ReduceScatter"
    BROADCAST = "Broadcast"


class IdlePolicy(str, Enum):
    SKIP_WHEN_GROUP_IDLE = "SkipWhenGroupIdle"
    PARTICIPATE_WITH_ZERO_COUNT = "ParticipateWithZeroCount"
    PARTICIPATE_WITH_DUMMY_BATCH = "ParticipateWithDummyBatch"
    PARTICIPATE_WITH_PADDING = "ParticipateWithPadding"


@dataclass(frozen=True)
class CollectivePhase:
    group_id: int
    op: CollectiveKind | str
    order: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": int(self.group_id),
            "op": _enum_str(self.op),
            "order": int(self.order),
        }


@dataclass(frozen=True)
class CollectiveSchedule:
    schedule_id: int
    idle_policy: IdlePolicy | str
    phases: Sequence[CollectivePhase] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_id": int(self.schedule_id),
            "idle_policy": _enum_str(self.idle_policy),
            "phases": [p.to_dict() for p in self.phases],
        }


@dataclass(frozen=True)
class SyncRule:
    schedules: Sequence[CollectiveSchedule] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"schedules": [s.to_dict() for s in self.schedules]}


@dataclass(frozen=True)
class RuntimeConfigSpec:
    layout: PlanLayoutSpec
    max_prefill_tokens: int
    max_in_flight: int = 1
    decode_headroom_pages: int = 0
    recompute_cost_per_token: int = 4
    cost_gate_enabled: bool = True
    states: Sequence[StateSpec] = ()
    sync_rule: SyncRule = field(default_factory=SyncRule)
    runtime_generation: int = 1
    decode_verify_width: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout": self.layout.to_dict(),
            "max_prefill_tokens": int(self.max_prefill_tokens),
            "max_in_flight": int(self.max_in_flight),
            "decode_headroom_pages": int(self.decode_headroom_pages),
            "recompute_cost_per_token": int(self.recompute_cost_per_token),
            "cost_gate_enabled": bool(self.cost_gate_enabled),
            "states": [s.to_dict() for s in self.states],
            "sync_rule": self.sync_rule.to_dict(),
            "runtime_generation": int(self.runtime_generation),
            "decode_verify_width": int(self.decode_verify_width),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool = True
    dtype: str = "bfloat16"
    bos_token_id: int = 151643
    eos_token_id: int = 151645
    attention_bias: bool = False


# Convenience aliases matching Rust crate naming
FieldLayout = FieldLayoutSpec
CoreOffsets = CoreOffsetsSpec
PlanLayout = PlanLayoutSpec
RuntimeConfig = RuntimeConfigSpec
