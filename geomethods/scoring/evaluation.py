"""Standardized evaluation: full vs. untruncated, length buckets, Q1-Q4 confidence, bootstrap CI."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, auc


def compute_metrics(y_error: np.ndarray, risk: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_error, dtype=int)
    s = np.asarray(risk, dtype=float)
    if len(np.unique(y)) < 2:
        return {"auroc": float("nan"), "ap": float("nan"), "pr_auc": float("nan")}
    precision, recall, _ = precision_recall_curve(y, s)
    return {
        "auroc": float(roc_auc_score(y, s)) * 100.0,
        "ap": float(average_precision_score(y, s)) * 100.0,
        "pr_auc": float(auc(recall, precision)) * 100.0,
    }


def paired_bootstrap_delta(
    y_error: np.ndarray,
    risk_a: np.ndarray,
    risk_b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Stratified paired bootstrap comparing risk_a - risk_b on AUROC and AP (x100)."""
    y = np.asarray(y_error, dtype=int)
    a = np.asarray(risk_a, dtype=float)
    b = np.asarray(risk_b, dtype=float)
    if len(np.unique(y)) < 2:
        return {"auroc_delta": float("nan"), "ap_delta": float("nan")}

    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)

    da_list, dap_list = [], []
    for _ in range(n_boot):
        p_draw = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_draw = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate((p_draw, n_draw))
        yi = y[idx]
        da_list.append((roc_auc_score(yi, a[idx]) - roc_auc_score(yi, b[idx])) * 100.0)
        dap_list.append((average_precision_score(yi, a[idx]) - average_precision_score(yi, b[idx])) * 100.0)

    return {
        "auroc_delta": float((roc_auc_score(y, a) - roc_auc_score(y, b)) * 100.0),
        "auroc_ci95": np.quantile(da_list, [0.025, 0.975]).tolist(),
        "ap_delta": float((average_precision_score(y, a) - average_precision_score(y, b)) * 100.0),
        "ap_ci95": np.quantile(dap_list, [0.025, 0.975]).tolist(),
    }


def _evaluate_subset(
    y_error: np.ndarray,
    scores: dict[str, np.ndarray],
    *,
    reference_key: str,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": int(len(y_error)),
        "n_errors": int(np.sum(y_error)),
        "error_rate": float(np.mean(y_error)) if len(y_error) else 0.0,
        "metrics": {},
        "paired_vs_reference": {},
    }
    if len(np.unique(y_error)) < 2:
        return out
    for name, arr in sorted(scores.items()):
        out["metrics"][name] = compute_metrics(y_error, arr)
    if n_boot > 0 and reference_key in scores:
        ref = scores[reference_key]
        for name, arr in sorted(scores.items()):
            if name == reference_key:
                continue
            out["paired_vs_reference"][name] = paired_bootstrap_delta(
                y_error, arr, ref, n_boot=n_boot, seed=seed
            )
    return out


def build_full_report(
    y_error: np.ndarray,
    scores: dict[str, np.ndarray],
    lengths: np.ndarray,
    parseable_untruncated: np.ndarray,
    mean_winner_logp: np.ndarray,
    *,
    reference_key: str = "shannon_drop",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate unified report: all, untruncated, confidence quartiles (Q1-Q4), and length buckets."""
    report: dict[str, Any] = {"reference": reference_key}

    report["all"] = _evaluate_subset(y_error, scores, reference_key=reference_key, n_boot=n_boot, seed=seed)

    mask_u = np.asarray(parseable_untruncated, dtype=bool)
    if np.any(mask_u):
        u_scores = {k: v[mask_u] for k, v in scores.items()}
        report["untruncated_parseable"] = _evaluate_subset(
            y_error[mask_u], u_scores, reference_key=reference_key, n_boot=n_boot, seed=seed
        )

    # Confidence quartiles Q1 (lowest) .. Q4 (highest)
    if len(mean_winner_logp) >= 8:
        edges = np.quantile(mean_winner_logp, [0.0, 0.25, 0.5, 0.75, 1.0])
        quartiles: dict[str, Any] = {}
        for q_idx in range(4):
            lo, hi = edges[q_idx], edges[q_idx + 1]
            if q_idx < 3:
                q_mask = (mean_winner_logp >= lo) & (mean_winner_logp < hi)
            else:
                q_mask = (mean_winner_logp >= lo) & (mean_winner_logp <= hi)
            if np.any(q_mask):
                q_scores = {k: v[q_mask] for k, v in scores.items()}
                quartiles[f"Q{q_idx + 1}"] = _evaluate_subset(
                    y_error[q_mask], q_scores, reference_key=reference_key, n_boot=min(n_boot, 500), seed=seed + q_idx
                )
        report["confidence_quartiles"] = quartiles

    # Length buckets
    buckets = [
        ("lt_256", lengths < 256),
        ("256_to_1023", (lengths >= 256) & (lengths < 1024)),
        ("ge_1024", lengths >= 1024),
    ]
    len_report: dict[str, Any] = {}
    for b_name, b_mask in buckets:
        if np.any(b_mask):
            b_scores = {k: v[b_mask] for k, v in scores.items()}
            len_report[b_name] = _evaluate_subset(
                y_error[b_mask], b_scores, reference_key=reference_key, n_boot=0, seed=seed
            )
    report["length_buckets"] = len_report
    return report
