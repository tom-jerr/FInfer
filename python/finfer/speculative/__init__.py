"""Speculative decoding helpers."""

from finfer.speculative.dspark import (
    DSparkRunner,
    TokenBlock,
    finalize_tokens,
    greedy_accept,
)

__all__ = [
    "DSparkRunner",
    "TokenBlock",
    "finalize_tokens",
    "greedy_accept",
]
