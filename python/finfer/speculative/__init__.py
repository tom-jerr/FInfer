"""Speculative decoding helpers."""

from finfer.speculative.dspark import (
    DSparkBudgetPlanner,
    DSparkDeviceState,
    DSparkRunner,
    DeviceStepHandle,
    TokenBlock,
    allocate_verify_lens,
    finalize_emitted_tokens,
    finalize_tokens,
    greedy_accept,
    greedy_accept_tokens_capped_gpu,
    greedy_accept_tokens_gpu,
    greedy_accept_tokens_packed_gpu,
    verify_logit_margins,
)

__all__ = [
    "DSparkBudgetPlanner",
    "DSparkDeviceState",
    "DSparkRunner",
    "DeviceStepHandle",
    "TokenBlock",
    "allocate_verify_lens",
    "finalize_emitted_tokens",
    "finalize_tokens",
    "greedy_accept",
    "greedy_accept_tokens_capped_gpu",
    "greedy_accept_tokens_gpu",
    "greedy_accept_tokens_packed_gpu",
    "verify_logit_margins",
]
