"""Perspective 3: Isotropic Gaussian smoothing drift and critical perturbation radius."""
from __future__ import annotations

import math

import torch


def _entropy_from_logp(logp: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    safe = torch.where(p > 0, logp, torch.zeros_like(logp))
    return -(p * safe).sum(dim=-1)


@torch.inference_mode()
def compute_smoothing_stability(
    logits: torch.Tensor,
    logp: torch.Tensor,
    entropy: torch.Tensor,
    z_norm: torch.Tensor,
    w_norm_sq: torch.Tensor,
    hidden_dim: int,
    alphas: tuple[float, ...] = (0.05, 0.1, 0.2),
    top_k_bisect: int = 64,
    entropy_jump_target: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Evaluate smoothed distribution drift under δz ~ N(0, σ^2 I_d) and critical noise radius."""
    logits_f = logits.float()
    logp_f = logp.float()
    p = logp_f.exp()
    w_nsq = w_norm_sq.float()
    rms_z = (z_norm.float() / math.sqrt(hidden_dim)).clamp_min(1e-6)

    out: dict[str, torch.Tensor] = {}
    for alpha in alphas:
        sigma = alpha * rms_z
        shifted = logits_f + 0.5 * sigma.square().unsqueeze(-1) * w_nsq.unsqueeze(0)
        q_logp = shifted.log_softmax(dim=-1)
        h_smooth = _entropy_from_logp(q_logp)
        kl_drift = (p * torch.where(p > 0, logp_f - q_logp, torch.zeros_like(p))).sum(dim=-1)
        tag = f"a{int(round(alpha * 100)):02d}"
        out[f"smooth_entropy_drift_{tag}"] = (h_smooth - entropy.float()).abs()
        out[f"smooth_kl_drift_{tag}"] = kl_drift.clamp_min(0.0)

    # Critical isotropic noise radius σ_crit where smoothed Top-K KL drift reaches target
    k = min(top_k_bisect, logits_f.shape[-1])
    top_l, top_idx = logits_f.topk(k, dim=-1)
    top_w_nsq = w_nsq[top_idx]
    top_logp0 = top_l.log_softmax(dim=-1)
    top_p0 = top_logp0.exp()
    h0_top = _entropy_from_logp(top_logp0)

    lo = torch.zeros_like(rms_z)
    hi = 2.0 * rms_z
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        shifted_top = top_l + 0.5 * mid.square().unsqueeze(-1) * top_w_nsq
        q_mid = shifted_top.log_softmax(dim=-1)
        kl_mid = (top_p0 * (top_logp0 - q_mid)).sum(dim=-1)
        h_mid = _entropy_from_logp(q_mid)
        exceeded = (kl_mid >= 0.1) | ((h_mid - h0_top).abs() >= entropy_jump_target)
        hi = torch.where(exceeded, mid, hi)
        lo = torch.where(exceeded, lo, mid)

    critical_sigma = 0.5 * (lo + hi)
    out["critical_sigma_entropy"] = critical_sigma
    out["critical_alpha_entropy"] = critical_sigma / rms_z
    return out
