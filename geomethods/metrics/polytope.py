"""Perspective 1: Decision-cone polytope & multi-boundary stability geometry."""
from __future__ import annotations

import math

import torch


@torch.inference_mode()
def compute_polytope_stability(
    top_logits: torch.Tensor,
    top_probs: torch.Tensor,
    top_weights: torch.Tensor,
    z_norm: torch.Tensor | None,
    alpha: float = 0.1,
    *, cone_only: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute polytope cone conditioning, minimum boundary radius, and escape risk.

    Args:
        top_logits: [B, K] unnormalized logits of Top-K candidates.
        top_probs: [B, K] full-vocab softmax probabilities of Top-K candidates.
        top_weights: [B, K, d] unembedding rows of Top-K candidates.
        z_norm: [B] L2 norm of head input hidden state z_t.
        alpha: relative isotropic noise scale factor (sigma = alpha * ||z|| / sqrt(d)).
    """
    logits_f = top_logits.float()
    probs_f = top_probs.float()
    w = top_weights.float()
    d = w.shape[-1]

    if w.shape[1] < 2:
        zeros = torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
        return {
            "cone_min_margin": zeros,
            "top2_boundary_dist": zeros,
            "cone_effective_dim": zeros,
            "cone_stable": zeros,
            "cone_weight_pr": zeros,
            "cone_null": zeros,
            "cone_angle_residual": zeros,
            "cone_uniform_pr": zeros,
            "cone_fallback": zeros,
            "cone_escape_prob": zeros,
            "top2_unembed_angle": zeros,
        }

    w_a = w[:, :1, :]
    w_comp = w[:, 1:, :]
    diff_w = w_a - w_comp
    diff_norm = diff_w.norm(dim=-1).clamp_min(1e-8)
    margins = (logits_f[:, :1] - logits_f[:, 1:]).clamp_min(0.0)
    dists = margins / diff_norm

    normals = diff_w / diff_norm.unsqueeze(-1)
    proximity_weights = probs_f[:, 1:] / (dists + 1e-4)
    weighted_n = proximity_weights.unsqueeze(-1) * normals
    gram = weighted_n @ weighted_n.transpose(-1, -2)
    tr_g = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    tr_g2 = (gram * gram).sum(dim=(-2, -1))
    cone_effective_dim = torch.where(tr_g2 > 1e-16, tr_g.square() / tr_g2.clamp_min(1e-16), torch.ones_like(tr_g))

    # PR is invariant to global scale. Remove it before taking fourth powers.
    scale = proximity_weights.amax(dim=1, keepdim=True)
    relative = proximity_weights / torch.where(scale > 0, scale, torch.ones_like(scale))
    q = relative.square()
    q = q / q.sum(dim=1, keepdim=True).clamp_min(1.0)
    inv_weight = q.square().sum(dim=1)
    cos2 = (normals @ normals.transpose(-1, -2)).square()
    inv_full = (cos2 * q[:, :, None] * q[:, None, :]).sum(dim=(1, 2))
    valid = inv_full > 0
    inv_full = torch.where(valid, inv_full, torch.ones_like(inv_full))
    inv_weight = torch.where(valid, inv_weight, torch.ones_like(inv_weight))
    inv_null = 0.25 + 0.75 * inv_weight

    cone_scores = {
        "cone_effective_dim": cone_effective_dim,
        "cone_stable": inv_full.reciprocal(),
        "cone_weight_pr": inv_weight.reciprocal(),
        "cone_null": inv_null.reciprocal(),
        "cone_angle_residual": inv_full - inv_null,
        "cone_uniform_pr": cos2.mean(dim=(1, 2)).clamp_min(1e-12).reciprocal(),
        "cone_fallback": (tr_g2 <= 1e-16).float(),
    }
    if cone_only:
        return cone_scores
    assert z_norm is not None
    sigma = (alpha * z_norm.float() / math.sqrt(d)).clamp_min(1e-6)
    escape_prob = 0.5 * torch.erfc(dists / (math.sqrt(2.0) * sigma.unsqueeze(-1))).sum(dim=-1)

    w_a_unit = w_a.squeeze(1) / w_a.squeeze(1).norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w_b_unit = w_comp[:, 0, :] / w_comp[:, 0, :].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    top2_unembed_angle = (1.0 - (w_a_unit * w_b_unit).sum(dim=-1)).clamp(0.0, 2.0)

    return {
        "cone_min_margin": dists.min(dim=-1).values,
        "top2_boundary_dist": dists[:, 0],
        **cone_scores,
        "cone_escape_prob": escape_prob,
        "top2_unembed_angle": top2_unembed_angle,
    }
