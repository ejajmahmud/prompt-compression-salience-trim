"""Prompt Compression Salience Trim: clause-level TF-IDF, boilerplate, and tool-header trimmer."""
from .core import (
    ClauseAudit,
    CompressionConfig,
    CompressionError,
    CompressionResult,
    PromptSalienceTrimmer,
    TrajectoryClause,
    estimate_tokens,
)

__version__ = "0.1.0"
__all__ = [
    "ClauseAudit",
    "CompressionConfig",
    "CompressionError",
    "CompressionResult",
    "PromptSalienceTrimmer",
    "TrajectoryClause",
    "estimate_tokens",
]
