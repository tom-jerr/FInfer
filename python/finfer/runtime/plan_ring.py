"""Zero-copy pinned host `PlanRing` buffer and pre-sliced `PlanView` slices."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from types import MappingProxyType
from typing import Mapping
import torch

from finfer.specs import (
    ABI_VERSION,
    FieldLayoutSpec,
    PLAN_HEADER_BYTES,
    PLAN_RING_SLOTS,
    PlanFlags,
    PlanLayoutSpec,
    StepMode,
)

# Matches `#[repr(C, align(64))] PlanHeader` (64 bytes):
# 3x u64 (step_id, collective_epoch, runtime_generation) + 10x u32 (8 header fields + _reserved[2])
_HEADER_STRUCT = struct.Struct("<3Q10I")
assert _HEADER_STRUCT.size == PLAN_HEADER_BYTES

_EXT_DTYPE_BY_BYTES: dict[int, torch.dtype] = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}
_EMPTY_EXTENSIONS: Mapping[str, torch.Tensor] = MappingProxyType({})


def _slice_field_tensor(
    slot_bytes: torch.Tensor, fl: FieldLayoutSpec, dtype: torch.dtype
) -> torch.Tensor:
    if fl.byte_len == 0:
        return slot_bytes[fl.offset : fl.offset].view(dtype)
    return slot_bytes[fl.offset : fl.end_offset].view(dtype)


@dataclass(frozen=True, slots=True)
class _SlotSlices:
    req_slots: torch.Tensor
    req_generations: torch.Tensor
    q_lens: torch.Tensor
    seq_lens: torch.Tensor
    token_ids: torch.Tensor
    page_delta_req_slots: torch.Tensor
    page_delta_logical_pages: torch.Tensor
    page_delta_physical_pages: torch.Tensor
    state_op_codes: torch.Tensor
    state_op_slots: torch.Tensor
    state_op_args: torch.Tensor
    extensions: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class PlanView:
    """Zero-copy view into one active slot of the pinned host `PlanRing`."""

    ring_slot: int
    step_id: int
    collective_epoch: int
    runtime_generation: int
    step_mode: int
    layout_id: int
    num_requests: int
    num_tokens: int
    num_page_updates: int
    num_state_ops: int
    flags: int
    abi_version: int
    req_slots: torch.Tensor
    req_generations: torch.Tensor
    q_lens: torch.Tensor
    seq_lens: torch.Tensor
    token_ids: torch.Tensor
    page_delta_req_slots: torch.Tensor
    page_delta_logical_pages: torch.Tensor
    page_delta_physical_pages: torch.Tensor
    state_op_codes: torch.Tensor
    state_op_slots: torch.Tensor
    state_op_args: torch.Tensor
    extensions: Mapping[str, torch.Tensor]

    @property
    def is_prefill(self) -> bool:
        return self.step_mode == int(StepMode.PREFILL) or bool(
            self.flags & int(PlanFlags.HAS_PREFILL)
        )

    @property
    def is_decode(self) -> bool:
        return self.step_mode == int(StepMode.DECODE) or bool(
            self.flags & int(PlanFlags.HAS_DECODE)
        )

    @property
    def is_dummy(self) -> bool:
        return bool(self.flags & int(PlanFlags.IS_DUMMY))


class PlanRing:
    """Owns a pinned host `torch.uint8` ring buffer and pre-sliced per-slot field views."""

    def __init__(
        self,
        layout: PlanLayoutSpec,
        *,
        num_slots: int = PLAN_RING_SLOTS,
        buffer: torch.Tensor | None = None,
    ) -> None:
        layout.validate()
        if num_slots != PLAN_RING_SLOTS:
            raise ValueError(
                f"PlanRing requires num_slots == {PLAN_RING_SLOTS}, got {num_slots}"
            )

        required_bytes = num_slots * layout.slot_bytes
        if buffer is None:
            buf = torch.empty(required_bytes, dtype=torch.uint8, pin_memory=True)
        else:
            buf = buffer

        self._validate_buffer(buf, required_bytes)
        self.layout: PlanLayoutSpec = layout
        self.num_slots: int = num_slots
        self.slot_bytes: int = layout.slot_bytes
        self.ring_bytes: int = required_bytes
        self.buffer: torch.Tensor = buf
        self.ptr: int = int(buf.data_ptr())
        self._mv: memoryview = memoryview(buf.numpy())
        self._slot_slices: tuple[_SlotSlices, ...] = tuple(
            self._build_slot_slices(slot_idx) for slot_idx in range(num_slots)
        )

    @staticmethod
    def _validate_buffer(buf: torch.Tensor, required_bytes: int) -> None:
        if not isinstance(buf, torch.Tensor):
            raise ValueError("PlanRing buffer must be a torch.Tensor")
        if buf.device.type != "cpu":
            raise ValueError(
                f"PlanRing buffer must be on CPU host memory, got device={buf.device}"
            )
        if buf.dtype != torch.uint8:
            raise ValueError(
                f"PlanRing buffer must have dtype torch.uint8, got {buf.dtype}"
            )
        if buf.dim() != 1:
            raise ValueError(
                f"PlanRing buffer must be 1D, got shape={tuple(buf.shape)}"
            )
        if not buf.is_contiguous():
            raise ValueError("PlanRing buffer must be contiguous")
        if not buf.is_pinned():
            raise ValueError("PlanRing buffer must be pinned host memory (is_pinned() == True)")
        if buf.numel() < required_bytes:
            raise ValueError(
                f"PlanRing buffer too small: {buf.numel()} < {required_bytes} bytes"
            )
        ptr = int(buf.data_ptr())
        if ptr == 0 or (ptr % PLAN_HEADER_BYTES) != 0:
            raise ValueError(
                f"PlanRing buffer data_ptr {hex(ptr)} must be non-null and {PLAN_HEADER_BYTES}B-aligned"
            )

    def _build_slot_slices(self, slot_idx: int) -> _SlotSlices:
        base = slot_idx * self.slot_bytes
        slot_buf = self.buffer[base : base + self.slot_bytes]
        core = self.layout.core

        if self.layout.extensions:
            ext_map: dict[str, torch.Tensor] = {}
            for ext in self.layout.extensions:
                dtype = _EXT_DTYPE_BY_BYTES.get(ext.layout.elem_bytes)
                if dtype is None:
                    raise ValueError(
                        f"unsupported extension elem_bytes={ext.layout.elem_bytes} for '{ext.name}'"
                    )
                ext_map[ext.name] = _slice_field_tensor(slot_buf, ext.layout, dtype)
            extensions: Mapping[str, torch.Tensor] = MappingProxyType(ext_map)
        else:
            extensions = _EMPTY_EXTENSIONS

        return _SlotSlices(
            req_slots=_slice_field_tensor(slot_buf, core.req_slots, torch.int32),
            req_generations=_slice_field_tensor(slot_buf, core.req_generations, torch.int32),
            q_lens=_slice_field_tensor(slot_buf, core.q_lens, torch.int32),
            seq_lens=_slice_field_tensor(slot_buf, core.seq_lens, torch.int32),
            token_ids=_slice_field_tensor(slot_buf, core.token_ids, torch.int32),
            page_delta_req_slots=_slice_field_tensor(
                slot_buf, core.page_delta_req_slots, torch.int32
            ),
            page_delta_logical_pages=_slice_field_tensor(
                slot_buf, core.page_delta_logical_pages, torch.int32
            ),
            page_delta_physical_pages=_slice_field_tensor(
                slot_buf, core.page_delta_physical_pages, torch.int32
            ),
            state_op_codes=_slice_field_tensor(slot_buf, core.state_op_codes, torch.int32),
            state_op_slots=_slice_field_tensor(slot_buf, core.state_op_slots, torch.int32),
            state_op_args=_slice_field_tensor(slot_buf, core.state_op_args, torch.int32),
            extensions=extensions,
        )

    def view(self, ring_slot: int, header_tuple: tuple[int, ...]) -> PlanView:
        """Returns zero-copy sliced views for `ring_slot` matching `header_tuple`."""
        if ring_slot < 0 or ring_slot >= self.num_slots:
            raise ValueError(f"ring_slot {ring_slot} out of range 0..{self.num_slots}")

        if len(header_tuple) == 7:
            (
                h_slot,
                h_step_id,
                h_step_mode,
                h_num_requests,
                h_num_tokens,
                h_num_page_updates,
                h_num_state_ops,
            ) = header_tuple
            if h_slot != ring_slot:
                raise ValueError(
                    f"header_tuple ring_slot {h_slot} != requested ring_slot {ring_slot}"
                )
        elif len(header_tuple) == 6:
            (
                h_step_id,
                h_step_mode,
                h_num_requests,
                h_num_tokens,
                h_num_page_updates,
                h_num_state_ops,
            ) = header_tuple
        else:
            raise ValueError(
                f"expected 6- or 7-element header_tuple, got len={len(header_tuple)}"
            )

        (
            step_id,
            collective_epoch,
            runtime_generation,
            step_mode,
            layout_id,
            num_requests,
            num_tokens,
            num_page_updates,
            num_state_ops,
            flags,
            abi_version,
            _r0,
            _r1,
        ) = _HEADER_STRUCT.unpack_from(self._mv, ring_slot * self.slot_bytes)

        if abi_version != ABI_VERSION:
            raise ValueError(
                f"ABI version mismatch in slot {ring_slot}: expected 0x{ABI_VERSION:08x}, got 0x{abi_version:08x}"
            )
        if layout_id != self.layout.layout_id:
            raise ValueError(
                f"layout_id mismatch in slot {ring_slot}: expected {self.layout.layout_id}, got {layout_id}"
            )
        if (
            step_id,
            step_mode,
            num_requests,
            num_tokens,
            num_page_updates,
            num_state_ops,
        ) != (
            h_step_id,
            h_step_mode,
            h_num_requests,
            h_num_tokens,
            h_num_page_updates,
            h_num_state_ops,
        ):
            raise ValueError(
                f"PlanHeader in slot {ring_slot} does not match header_tuple"
            )
        if num_requests > self.layout.max_batch:
            raise ValueError(f"num_requests {num_requests} > max_batch {self.layout.max_batch}")
        if num_tokens > self.layout.max_tokens:
            raise ValueError(f"num_tokens {num_tokens} > max_tokens {self.layout.max_tokens}")
        if num_page_updates > self.layout.max_page_updates:
            raise ValueError(
                f"num_page_updates {num_page_updates} > max_page_updates {self.layout.max_page_updates}"
            )
        if num_state_ops > self.layout.max_state_ops:
            raise ValueError(
                f"num_state_ops {num_state_ops} > max_state_ops {self.layout.max_state_ops}"
            )

        s = self._slot_slices[ring_slot]
        return PlanView(
            ring_slot=ring_slot,
            step_id=step_id,
            collective_epoch=collective_epoch,
            runtime_generation=runtime_generation,
            step_mode=step_mode,
            layout_id=layout_id,
            num_requests=num_requests,
            num_tokens=num_tokens,
            num_page_updates=num_page_updates,
            num_state_ops=num_state_ops,
            flags=flags,
            abi_version=abi_version,
            req_slots=s.req_slots[:num_requests],
            req_generations=s.req_generations[:num_requests],
            q_lens=s.q_lens[:num_requests],
            seq_lens=s.seq_lens[:num_requests],
            token_ids=s.token_ids[:num_tokens],
            page_delta_req_slots=s.page_delta_req_slots[:num_page_updates],
            page_delta_logical_pages=s.page_delta_logical_pages[:num_page_updates],
            page_delta_physical_pages=s.page_delta_physical_pages[:num_page_updates],
            state_op_codes=s.state_op_codes[:num_state_ops],
            state_op_slots=s.state_op_slots[:num_state_ops],
            state_op_args=s.state_op_args[:num_state_ops],
            extensions=s.extensions,
        )
