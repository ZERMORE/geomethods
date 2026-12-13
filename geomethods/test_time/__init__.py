"""Test-Time Scaling control: Weighted Best-of-N and early pruning."""

from .control import evaluate_best_of_n, evaluate_early_pruning, weighted_majority_vote

__all__ = [
    "weighted_majority_vote",
    "evaluate_best_of_n",
    "evaluate_early_pruning",
]
