"""Matrix-free geometric decision stability and uncertainty metrics."""

from .baselines import compute_baselines
from .depth_dynamics import compute_component_conflict, compute_depth_trajectory
from .entropy_field import compute_entropy_field
from .polytope import compute_cone_ablation, compute_polytope_stability
from .smoothing import compute_smoothing_stability

__all__ = [
    "compute_baselines",
    "compute_polytope_stability",
    "compute_cone_ablation",
    "compute_entropy_field",
    "compute_smoothing_stability",
    "compute_depth_trajectory",
    "compute_component_conflict",
]
