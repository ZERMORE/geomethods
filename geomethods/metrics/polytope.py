"""Perspective 1: Decision-cone polytope & multi-boundary stability geometry."""
from __future__ import annotations

import math

import torch


@torch.inference_mode()
def compute_polytope_stability(
    top_logits: torch.Tensor,
    top_probs: torch.Tensor,
    top_weights: torch.Tensor,
    z_norm: torch.Tensor,
    alpha: float = 0.1,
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

    sigma = (alpha * z_norm.float() / math.sqrt(d)).clamp_min(1e-6)
    escape_prob = 0.5 * torch.erfc(dists / (math.sqrt(2.0) * sigma.unsqueeze(-1))).sum(dim=-1)

    w_a_unit = w_a.squeeze(1) / w_a.squeeze(1).norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w_b_unit = w_comp[:, 0, :] / w_comp[:, 0, :].norm(dim=-1, keepdim=True).clamp_min(1e-8)
    top2_unembed_angle = (1.0 - (w_a_unit * w_b_unit).sum(dim=-1)).clamp(0.0, 2.0)

    return {
        "cone_min_margin": dists.min(dim=-1).values,
        "top2_boundary_dist": dists[:, 0],
        "cone_effective_dim": cone_effective_dim,
        "cone_escape_prob": escape_prob,
        "top2_unembed_angle": top2_unembed_angle,
    }


def _gram_participation_ratio(weighted_normals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute raw PR (with 1e-16 threshold), underflow flag, and scale-invariant PR."""
    gram = weighted_normals @ weighted_normals.transpose(-1, -2)
    tr_g = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    tr_g2 = (gram * gram).sum(dim=(-2, -1))
    underflow = tr_g2 <= 1e-16
    pr_raw = torch.where(underflow, torch.ones_like(tr_g), tr_g.square() / tr_g2.clamp_min(1e-16))

    # Rescale vectors by max row norm so PR remains scale-invariant without 1e-16 cutoff
    row_norm = weighted_normals.norm(dim=-1)
    max_norm = row_norm.max(dim=-1, keepdim=True).values
    has_mass = max_norm.squeeze(-1) > 1e-30
    scaled = weighted_normals / max_norm.clamp_min(1e-30).unsqueeze(-1)
    gram_s = scaled @ scaled.transpose(-1, -2)
    tr_s = gram_s.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    tr_s2 = (gram_s * gram_s).sum(dim=(-2, -1))
    pr_norm = torch.where(has_mass & (tr_s2 > 1e-30), tr_s.square() / tr_s2.clamp_min(1e-30), torch.ones_like(tr_s))
    return pr_raw, underflow.float(), pr_norm


def _weight_only_pr(weights: torch.Tensor) -> torch.Tensor:
    """Compute inverse Simpson / 2nd-order Renyi PR D_w = 1 / sum(q_j^2) without angles."""
    max_w = weights.max(dim=-1, keepdim=True).values
    has_mass = max_w.squeeze(-1) > 1e-30
    w_scaled = weights / max_w.clamp_min(1e-30)
    w_sq = w_scaled.square()
    q = w_sq / w_sq.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    sum_q2 = q.square().sum(dim=-1)
    return torch.where(has_mass & (sum_q2 > 1e-30), 1.0 / sum_q2.clamp_min(1e-30), torch.ones_like(sum_q2))


@torch.inference_mode()
def compute_cone_ablation(
    top_logits: torch.Tensor,
    top_probs: torch.Tensor,
    top_weights: torch.Tensor,
    *,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Decompose cone_effective_dim into weight concentration D_w, shared-winner null, and pure angle terms."""
    logits_f = top_logits.float()
    probs_f = top_probs.float()
    w = top_weights.float()
    bsz, k_all, dim = w.shape
    m = k_all - 1

    if m < 1:
        zeros = torch.zeros(bsz, device=w.device, dtype=torch.float32)
        ones = torch.ones(bsz, device=w.device, dtype=torch.float32)
        return {
            "cone_effective_dim": ones,
            "cone_effective_dim_norm": ones,
            "cone_underflow_flag": zeros,
            "cone_weight_pr": ones,
            "cone_null_pr": ones,
            "cone_prob_only_pr": ones,
            "cone_prob_only_null_pr": ones,
            "cone_uniform_angle_pr": ones,
            "cone_shuffled_normal_pr": ones,
            "cone_random_angle_pr": ones,
            "cone_angle_overlap": zeros,
            "cone_angle_residual": zeros,
            "cone_angle_diversity": zeros,
            "cone_mean_cos": zeros,
            "cone_weighted_cos_sq": zeros,
            "cone_min_margin": zeros,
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
    pr_raw, underflow_flag, pr_norm = _gram_participation_ratio(weighted_n)

    # Pure weight concentration D_w and shared-winner orthonormal null D_null = 4 D_w / (D_w + 3)
    d_w = _weight_only_pr(proximity_weights)
    d_null = (4.0 * d_w) / (d_w + 3.0)

    # Pure angle contribution A and excess residual R_angle relative to shared-winner orthonormal null
    angle_overlap = (1.0 / pr_norm.clamp_min(1.0) - 1.0 / d_w.clamp_min(1.0)).clamp_min(0.0)
    angle_residual = (1.0 / pr_norm.clamp_min(1.0)) - (0.25 + 0.75 / d_w.clamp_min(1.0))
    angle_diversity = -angle_residual

    # Normalized weighted average cos^2(theta_jk) for j != k (equals 0.25 under shared-winner orthonormal null)
    off_weight_sum = (1.0 - 1.0 / d_w.clamp_min(1.0)).clamp_min(0.0)
    weighted_cos_sq = torch.where(
        off_weight_sum > 1e-8,
        (angle_overlap / off_weight_sum.clamp_min(1e-8)).clamp(0.0, 1.0),
        torch.full_like(off_weight_sum, 0.25),
    )

    # Probability-only PR (assuming ||w_a - w_j|| = 1, removing real unembedding norms & angles)
    prob_weights = probs_f[:, 1:] / (margins + 1e-4)
    d_prob = _weight_only_pr(prob_weights)
    d_prob_null = (4.0 * d_prob) / (d_prob + 3.0)

    # Unweighted geometry PR and unweighted mean pairwise normal cosine
    cos_mat = normals @ normals.transpose(-1, -2)
    _, _, unif_angle_pr = _gram_participation_ratio(normals)
    if m > 1:
        off_sum = cos_mat.sum(dim=(-2, -1)) - cos_mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        mean_cos = off_sum / float(m * (m - 1))
    else:
        mean_cos = torch.ones(bsz, device=w.device, dtype=torch.float32)

    # Shuffled-normal control: break alignment between weights and boundary normal directions
    perm = torch.roll(torch.arange(m, device=w.device), shifts=1) if m > 1 else torch.arange(m, device=w.device)
    if m > 2:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(m, generator=gen).to(w.device)
        if torch.equal(perm, torch.arange(m, device=w.device)):
            perm = torch.roll(perm, shifts=1)
    _, _, shuffled_pr = _gram_participation_ratio(proximity_weights.unsqueeze(-1) * normals[:, perm, :])

    # Random shared-winner normal control in R^d
    gen_rand = torch.Generator(device="cpu").manual_seed(seed + 1)
    rand_u = torch.randn(k_all, dim, generator=gen_rand, dtype=torch.float32).to(w.device)
    rand_u = rand_u / rand_u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    rand_diff = rand_u[:1, :] - rand_u[1:, :]
    rand_norm = rand_diff / rand_diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    _, _, random_angle_pr = _gram_participation_ratio(proximity_weights.unsqueeze(-1) * rand_norm.unsqueeze(0))

    return {
        "cone_effective_dim": pr_raw,
        "cone_effective_dim_norm": pr_norm,
        "cone_underflow_flag": underflow_flag,
        "cone_weight_pr": d_w,
        "cone_null_pr": d_null,
        "cone_prob_only_pr": d_prob,
        "cone_prob_only_null_pr": d_prob_null,
        "cone_uniform_angle_pr": unif_angle_pr,
        "cone_shuffled_normal_pr": shuffled_pr,
        "cone_random_angle_pr": random_angle_pr,
        "cone_angle_overlap": angle_overlap,
        "cone_angle_residual": angle_residual,
        "cone_angle_diversity": angle_diversity,
        "cone_mean_cos": mean_cos,
        "cone_weighted_cos_sq": weighted_cos_sq,
        "cone_min_margin": dists.min(dim=-1).values,
    }
