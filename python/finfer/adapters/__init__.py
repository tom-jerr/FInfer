"""Thin backend adapters for FInfer V2."""

from finfer.adapters.attention_flashinfer import (
    FlashInferAttention,
    FlashInferAttentionAdapter,
)
from finfer.adapters.attention_torch_ref import (
    TorchRefAttention,
    TorchRefAttentionAdapter,
)
from finfer.adapters.base import (
    AttentionAdapter,
    KVStoreAdapterProtocol,
    LinearAdapter,
    NormAdapterProtocol,
    SamplerAdapterProtocol,
)
from finfer.adapters.kv_store import KVStoreAdapter
from finfer.adapters.linear_torch import TorchLinearAdapter
from finfer.adapters.norm import NormAdapter
from finfer.adapters.sampler import SamplerAdapter

__all__ = [
    "AttentionAdapter",
    "FlashInferAttention",
    "FlashInferAttentionAdapter",
    "KVStoreAdapter",
    "KVStoreAdapterProtocol",
    "LinearAdapter",
    "NormAdapter",
    "NormAdapterProtocol",
    "SamplerAdapter",
    "SamplerAdapterProtocol",
    "TorchLinearAdapter",
    "TorchRefAttention",
    "TorchRefAttentionAdapter",
]
