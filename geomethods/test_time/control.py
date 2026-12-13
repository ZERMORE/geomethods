"""Weighted Best-of-N and early-pruning simulation on multi-candidate pools."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def weighted_majority_vote(
    answers: list[str | None],
    weights: np.ndarray,
) -> str | None:
    """Return answer with highest total weight, ignoring None answers unless all are None."""
    totals: dict[str, float] = defaultdict(float)
    for ans, w in zip(answers, weights):
        if ans is None:
            continue
        totals[ans] += float(w)
    if not totals:
        return None
    return max(totals.items(), key=lambda kv: kv[1])[0]


def evaluate_best_of_n(
    candidate_pools: list[dict[str, Any]],
    *,
    risk_keys: tuple[str, ...],
    beta: float = 2.0,
) -> dict[str, Any]:
    """Compare Majority Voting against risk-weighted Best-of-N across candidate pools.

    Each item in candidate_pools has:
        - gold_answer: str
        - candidates: list of {parsed_answer, is_correct, length, risks: {key: float}}
    """
    n_q = len(candidate_pools)
    if n_q == 0:
        raise ValueError("Empty candidate pool")

    maj_hits = 0
    pass_n_hits = 0
    total_tokens = 0
    method_hits: dict[str, int] = {k: 0 for k in risk_keys}

    for item in candidate_pools:
        cands = item["candidates"]
        gold = item["gold_answer"]
        total_tokens += sum(int(c.get("length", 0)) for c in cands)
        answers = [c.get("parsed_answer") for c in cands]

        if any(bool(c.get("is_correct")) for c in cands):
            pass_n_hits += 1

        maj_ans = weighted_majority_vote(answers, np.ones(len(cands), dtype=float))
        if maj_ans is not None and any(c.get("parsed_answer") == maj_ans and c.get("is_correct") for c in cands):
            maj_hits += 1

        for key in risk_keys:
            risks = np.array([float(c["risks"][key]) for c in cands], dtype=float)
            shifted = risks - np.min(risks)
            weights = np.exp(-beta * shifted)
            picked = weighted_majority_vote(answers, weights)
            if picked is not None and any(c.get("parsed_answer") == picked and c.get("is_correct") for c in cands):
                method_hits[key] += 1

    return {
        "n_questions": n_q,
        "total_tokens": total_tokens,
        "pass_at_n": 100.0 * pass_n_hits / n_q,
        "majority_vote": 100.0 * maj_hits / n_q,
        "weighted_vote": {k: 100.0 * v / n_q for k, v in method_hits.items()},
    }


def evaluate_early_pruning(
    candidate_pools: list[dict[str, Any]],
    *,
    risk_key: str,
    keep_frac: float = 0.5,
    prefix_frac: float = 0.5,
) -> dict[str, float]:
    """Simulate pruning the highest-risk (1 - keep_frac) trajectories at prefix_frac of budget."""
    n_q = len(candidate_pools)
    if n_q == 0:
        raise ValueError("Empty candidate pool")

    kept_hits = 0
    pruned_tokens = 0
    full_tokens = 0

    for item in candidate_pools:
        cands = item["candidates"]
        full_tokens += sum(int(c.get("length", 0)) for c in cands)
        prefix_risks = np.array([float(c["prefix_risks"][risk_key]) for c in cands], dtype=float)
        k_keep = max(1, min(len(cands), int(round(len(cands) * keep_frac))))
        keep_idx = np.argsort(prefix_risks)[:k_keep]
        drop_idx = set(range(len(cands))) - set(keep_idx.tolist())

        for i in keep_idx:
            pruned_tokens += int(cands[i].get("length", 0))
        for i in drop_idx:
            pruned_tokens += int(round(int(cands[i].get("length", 0)) * prefix_frac))

        kept_cands = [cands[i] for i in keep_idx]
        picked = weighted_majority_vote([c.get("parsed_answer") for c in kept_cands], np.ones(len(kept_cands)))
        if picked is not None and any(c.get("parsed_answer") == picked and c.get("is_correct") for c in kept_cands):
            kept_hits += 1

    return {
        "accuracy": 100.0 * kept_hits / n_q,
        "token_ratio": float(pruned_tokens) / max(full_tokens, 1),
        "pruned_tokens": pruned_tokens,
        "full_tokens": full_tokens,
    }
