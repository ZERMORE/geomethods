"""Sequence aggregation, 2D quadrant triage, and evaluation utilities."""

from .aggregation import (
    ema_smooth,
    ema_top_p,
    evidence_drop,
    loru_relative_rank,
    lowest_w64,
    semantic_step_max,
)
from .evaluation import build_full_report, compute_metrics, paired_bootstrap_delta
from .quadrant import (
    compute_quadrant_scores,
    confidence_gated_fusion,
    percentile_rank_fusion,
)

__all__ = [
    "ema_smooth",
    "ema_top_p",
    "loru_relative_rank",
    "evidence_drop",
    "lowest_w64",
    "semantic_step_max",
    "compute_quadrant_scores",
    "percentile_rank_fusion",
    "confidence_gated_fusion",
    "compute_metrics",
    "paired_bootstrap_delta",
    "build_full_report",
]
