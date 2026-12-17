"""AdaLLM SM89 low-precision inference kernels (CuTeDSL + SM89 CUDA/PTX)."""

from finfer.kernels.adallm.cutedsl_ops import cutedsl_fp8_kv_append, cutedsl_fp8_quantize
from finfer.kernels.adallm.dspark_ops import (
    DSparkMappedRing,
    DSparkPersistentGraph,
    dspark_draft_paged_attn,
    dspark_fused_ctx_kv_write,
    dspark_greedy_accept_truncate,
    dspark_markov_greedy_step,
    dspark_prepare_verify_meta,
)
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
    "DSparkMappedRing",
    "DSparkPersistentGraph",
    "FP8KVAttentionWorkspace",
    "cutedsl_fp8_kv_append",
    "cutedsl_fp8_quantize",
    "dequant_nvfp4_ref",
    "dspark_draft_paged_attn",
    "dspark_fused_ctx_kv_write",
    "dspark_greedy_accept_truncate",
    "dspark_markov_greedy_step",
    "dspark_prepare_verify_meta",
    "fp8_paged_decode_attention",
    "fp8_paged_kv_append",
    "fp8_paged_prefill_attention",
    "nvfp4_fp8_linear",
    "pack_nvfp4_weights",
    "quantize_fp8_e4m3_per_tensor",
]
