"""ProcessBench step-level error localization evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np

from .aggregation import ema_top_p, evidence_drop
from .evaluation import compute_metrics


def align_steps_to_tokens(
    tokenizer: Any,
    steps: list[str],
    *,
    separator: str = "\n\n",
) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize ProcessBench steps cumulatively and return (token_ids, step_token_spans)."""
    token_ids: list[int] = []
    spans: list[tuple[int, int]] = []
    text_acc = ""
    for i, step in enumerate(steps):
        prefix = separator if i > 0 else ""
        start_idx = len(token_ids)
        text_acc += prefix + step
        full_ids = tokenizer.encode(text_acc, add_special_tokens=False)
        end_idx = len(full_ids)
        token_ids = full_ids
        spans.append((start_idx, max(start_idx, end_idx)))
    return token_ids, spans


def evaluate_processbench_localization(
    records: list[dict[str, Any]],
    *,
    signal_key: str,
    negate: bool = False,
) -> dict[str, float]:
    """Evaluate step-level error detection AUROC/AP and first-error localization accuracy."""
    step_y, step_s = [], []
    hit_count, err_trace_count = 0, 0

    for rec in records:
        spans = rec["step_spans"]
        seq = np.asarray(rec["channels"][signal_key], dtype=np.float64)
        if negate:
            seq = -seq
        first_err = rec["first_error_step"]
        step_scores = []
        for s_idx, (lo, hi) in enumerate(spans):
            sl = seq[lo:hi]
            val = ema_top_p(sl, top_frac=0.3) if sl.size else 0.0
            step_scores.append(val)
            is_err_step = 1 if (first_err is not None and s_idx >= first_err) else 0
            step_y.append(is_err_step)
            step_s.append(val)
        if first_err is not None and step_scores:
            err_trace_count += 1
            if int(np.argmax(step_scores)) == first_err:
                hit_count += 1

    metrics = compute_metrics(np.array(step_y, dtype=int), np.array(step_s, dtype=float))
    metrics["first_error_top1_acc"] = (100.0 * hit_count / err_trace_count) if err_trace_count else 0.0
    metrics["n_error_traces"] = err_trace_count
    return metrics
