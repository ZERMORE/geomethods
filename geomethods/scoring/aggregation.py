"""Length-unbiased and trajectory-aware sequence aggregation operators (higher = higher risk)."""
from __future__ import annotations

import math

import numpy as np


def ema_smooth(x: np.ndarray, span: int = 5) -> np.ndarray:
    """Causal exponential moving average matching Evidence Drop span=5 (alpha=2/(span+1))."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def ema_top_p(risk_seq: np.ndarray, *, span: int = 5, top_frac: float = 0.15) -> float:
    """EMA smooth followed by mean of highest top_frac tokens (reduces length extreme-value bias)."""
    arr = ema_smooth(risk_seq, span=span)
    if arr.size == 0:
        return 0.0
    k = max(1, min(arr.size, int(math.ceil(arr.size * top_frac))))
    part = np.partition(arr, arr.size - k)[arr.size - k :]
    return float(np.mean(part))


def lowest_w64(risk_seq: np.ndarray, width: int = 64) -> float:
    """Maximum mean risk over any contiguous window of width tokens (baseline reference)."""
    arr = np.asarray(risk_seq, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.size <= width:
        return float(np.mean(arr))
    csum = np.concatenate(([0.0], np.cumsum(arr)))
    means = (csum[width:] - csum[:-width]) / float(width)
    return float(np.max(means))


def evidence_drop(confidence_seq: np.ndarray, *, span: int = 5, max_drops: int = 5) -> float:
    """Evidence Drop baseline: mean magnitude of up to max_drops sharpest negative EMA steps."""
    arr = ema_smooth(confidence_seq, span=span)
    if arr.size < 2:
        return 0.0
    diffs = np.diff(arr)
    neg = diffs[diffs < 0.0]
    if neg.size == 0:
        return 0.0
    k = min(max_drops, neg.size)
    worst = np.partition(neg, k - 1)[:k]
    return float(-np.mean(worst))


def loru_relative_rank(risk_seq: np.ndarray, *, window: int = 32, top_frac: float = 0.15) -> float:
    """Local Relative Uncertainty (LoRU-style): causal sliding-window rank percentiles."""
    arr = np.asarray(risk_seq, dtype=np.float64)
    if arr.size < 2:
        return 0.5
    ranks = np.empty(arr.size, dtype=np.float64)
    for t in range(arr.size):
        start = max(0, t - window + 1)
        win = arr[start : t + 1]
        cur = arr[t]
        less = np.sum(win < cur)
        equal = np.sum(win == cur)
        ranks[t] = (less + 0.5 * equal) / float(win.size)
    # Skip position 0 (window size 1 -> always 0.5) when aggregating spikes
    tail = ranks[1:]
    k = max(1, min(tail.size, int(math.ceil(tail.size * top_frac))))
    part = np.partition(tail, tail.size - k)[tail.size - k :]
    return float(np.mean(part))


def semantic_step_max(
    risk_seq: np.ndarray,
    boundary_mask: np.ndarray | None,
    *,
    min_step_len: int = 3,
) -> float:
    """Aggregate risk per semantic step (delimited by boundary_mask) and take worst step mean."""
    arr = np.asarray(risk_seq, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if boundary_mask is None or len(boundary_mask) != arr.size or not np.any(boundary_mask):
        return float(np.mean(arr))

    steps: list[np.ndarray] = []
    start = 0
    for idx in np.flatnonzero(boundary_mask):
        end = int(idx) + 1
        if end - start >= min_step_len:
            steps.append(arr[start:end])
            start = end
    if start < arr.size:
        if arr.size - start >= min_step_len or not steps:
            steps.append(arr[start:])
        else:
            steps[-1] = np.concatenate((steps[-1], arr[start:]))
    if not steps:
        return float(np.mean(arr))
    return float(max(np.mean(s) for s in steps))
