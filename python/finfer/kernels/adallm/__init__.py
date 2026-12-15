"""AdaLLM SM89 low-precision inference kernels (CuTeDSL + SM89 CUDA/PTX)."""

from finfer.kernels.adallm.cutedsl_ops import cutedsl_fp8_kv_append, cutedsl_fp8_quantize
from finfer.kernels.adallm.ops import (
    AdaLLMNVFP4LinearAdapter,
    FP8KVAttentionWorkspace,
    fp8_paged_decode_attention,
    fp8_paged_kv_append,
    fp8_paged_prefill_attention,
    nvfp4_fp8_linear,
)
from finfer.kernels.adallm.quant import (
    dequant_nvfp4_ref,
    pack_nvfp4_weights,
    quantize_fp8_e4m3_per_tensor,
)

__all__ = [
    "AdaLLMNVFP4LinearAdapter",
    "FP8KVAttentionWorkspace",
    "cutedsl_fp8_kv_append",
    "cutedsl_fp8_quantize",
    "dequant_nvfp4_ref",
    "fp8_paged_decode_attention",
    "fp8_paged_kv_append",
    "fp8_paged_prefill_attention",
    "nvfp4_fp8_linear",
    "pack_nvfp4_weights",
    "quantize_fp8_e4m3_per_tensor",
]
