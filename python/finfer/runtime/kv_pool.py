"""Static GPU paged KV cache pool and resident page table."""

from __future__ import annotations

import torch

from finfer.specs import canonical_device


class KVPool:
    """Pre-allocated static GPU paged KV cache and resident request page table.

    Layout matches FlashInfer ``NHD`` 5-D paged KV cache per layer:
    ``[num_layers, num_pages, 2, page_size, num_kv_heads, head_dim]``.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_pages: int,
        page_size: int = 16,
        max_batch: int = 16,
        max_pages_per_req: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
    ) -> None:
        for name, val in (
            ("num_layers", num_layers),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
            ("num_pages", num_pages),
            ("page_size", page_size),
            ("max_batch", max_batch),
            ("max_pages_per_req", max_pages_per_req),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be > 0, got {val}")

        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.num_pages = int(num_pages)
        # Extra scratch page appended after [0, num_pages) for padded CUDA-graph slots.
        self.scratch_page_id = int(num_pages)
        self.page_size = int(page_size)
        self.max_batch = int(max_batch)
        self.max_pages_per_req = int(max_pages_per_req)
        self.dtype = dtype
        self.device = canonical_device(device)

        # Static 6-D paged KV pool; layer_kv(layer_idx) yields a contiguous 5-D view.
        self.kv_cache = torch.zeros(
            (
                self.num_layers,
                self.num_pages + 1,
                2,
                self.page_size,
                self.num_kv_heads,
                self.head_dim,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        self.page_table_gpu = torch.zeros(
            (self.max_batch, self.max_pages_per_req),
            dtype=torch.int32,
            device=self.device,
        )

        # Pre-allocated GPU staging buffers for zero-alloc apply_page_deltas.
        max_deltas = max(self.num_pages, self.max_batch * self.max_pages_per_req)
        self.delta_req_slots_gpu = torch.zeros(
            max_deltas, dtype=torch.int32, device=self.device
        )
        self.delta_logical_pages_gpu = torch.zeros(
            max_deltas, dtype=torch.int32, device=self.device
        )
        self.delta_physical_pages_gpu = torch.zeros(
            max_deltas, dtype=torch.int32, device=self.device
        )
        self.delta_linear_idx_gpu = torch.zeros(
            max_deltas, dtype=torch.int64, device=self.device
        )

    def layer_kv(self, layer_idx: int) -> torch.Tensor:
        """Returns the 5-D NHD paged KV tensor for ``layer_idx``."""
        return self.kv_cache[layer_idx]

    @property
    def vram_bytes(self) -> int:
        """Total bytes occupied by KV cache, page table, and delta staging."""
        tensors = (
            self.kv_cache,
            self.page_table_gpu,
            self.delta_req_slots_gpu,
            self.delta_logical_pages_gpu,
            self.delta_physical_pages_gpu,
            self.delta_linear_idx_gpu,
        )
        return sum(t.numel() * t.element_size() for t in tensors)
