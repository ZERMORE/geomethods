"""Perspective 5: (Entropy, Geometric Fragility) 2D quadrant triage and label-free fusion."""
from __future__ import annotations

import numpy as np

from .aggregation import ema_top_p, lowest_w64


def empirical_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map values onto [0, 1] empirical percentiles of an unlabeled reference array."""
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    if ref.size == 0:
        return np.full_like(values, 0.5, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    left = np.searchsorted(ref, vals, side="left")
    right = np.searchsorted(ref, vals, side="right")
    return 0.5 * (left + right) / float(ref.size)


def percentile_rank_fusion(score_lists: list[np.ndarray], reference_lists: list[np.ndarray]) -> np.ndarray:
    """Label-free equal-weight percentile rank averaging across detector channels."""
    if not score_lists or len(score_lists) != len(reference_lists):
        raise ValueError("Mismatched score and reference lists")
    mapped = [empirical_percentile(s, r) for s, r in zip(score_lists, reference_lists)]
    return np.mean(np.stack(mapped, axis=0), axis=0)


def confidence_gated_fusion(
    base_risk: np.ndarray,
    high_conf_risk: np.ndarray,
    mean_winner_logp: np.ndarray,
    ref_base: np.ndarray,
    ref_high_conf: np.ndarray,
    ref_winner_logp: np.ndarray,
    *,
    sharpness: float = 8.0,
    quantile_center: float = 0.75,
) -> np.ndarray:
    """Smoothly blend cross-layer/fragility detectors as confidence enters the high-confidence regime."""
    p_base = empirical_percentile(base_risk, ref_base)
    p_hc = empirical_percentile(high_conf_risk, ref_high_conf)
    p_conf = empirical_percentile(mean_winner_logp, ref_winner_logp)
    gate = 1.0 / (1.0 + np.exp(-sharpness * (p_conf - quantile_center)))
    return (1.0 - gate) * p_base + gate * p_hc


def compute_quadrant_scores(
    entropy_seq: np.ndarray,
    fragility_seq: np.ndarray,
    *,
    low_entropy_thresh: float,
    high_fragility_thresh: float,
    fragility_scale: float,
) -> dict[str, float]:
    """Compute 2D (Entropy, Geometric Fragility) trajectory scores using unlabeled thresholds.

    - critical_bifurcation: suppresses high-entropy + low-fragility benign synonym hesitation.
    - fragile_low_entropy_rate: fraction of low-entropy tokens exhibiting high geometric fragility.
    - fragile_low_entropy_peak: local peak fragility restricted to low-entropy anchors.
    """
    h = np.asarray(entropy_seq, dtype=np.float64)
    f = np.asarray(fragility_seq, dtype=np.float64)
    if h.size == 0:
        return {
            "critical_bifurcation_top15": 0.0,
            "critical_bifurcation_w64": 0.0,
            "fragile_low_entropy_rate": 0.0,
            "fragile_low_entropy_peak": 0.0,
        }

    # Soft normalized fragility weight in [0, 1]
    scale = max(float(fragility_scale), 1e-6)
    w_frag = 1.0 / (1.0 + np.exp(-(f - high_fragility_thresh) / scale))
    bifurcation_seq = h * w_frag

    low_h_mask = (h <= low_entropy_thresh).astype(np.float64)
    frag_excess = np.maximum(f - high_fragility_thresh, 0.0) / scale
    fragile_low_seq = low_h_mask * w_frag
    fragile_low_intensity = low_h_mask * frag_excess

    return {
        "critical_bifurcation_top15": ema_top_p(bifurcation_seq, top_frac=0.15),
        "critical_bifurcation_w64": lowest_w64(bifurcation_seq, width=64),
        "fragile_low_entropy_rate": float(np.mean(fragile_low_seq)),
        "fragile_low_entropy_peak": ema_top_p(fragile_low_intensity, top_frac=0.15),
    }
