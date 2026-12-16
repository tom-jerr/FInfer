"""Speculative decoding helpers."""

from finfer.speculative.dspark import (
    DSparkDeviceState,
    DSparkRunner,
    DeviceStepHandle,
    TokenBlock,
    finalize_emitted_tokens,
    finalize_tokens,
    greedy_accept,
    greedy_accept_tokens_gpu,
)

__all__ = [
    "DSparkDeviceState",
    "DSparkRunner",
    "DeviceStepHandle",
    "TokenBlock",
    "finalize_emitted_tokens",
    "finalize_tokens",
    "greedy_accept",
    "greedy_accept_tokens_gpu",
]
