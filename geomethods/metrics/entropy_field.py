"""Perspective 2: Differential geometry of the Shannon entropy field H(z)."""
from __future__ import annotations

import torch


@torch.inference_mode()
def compute_entropy_field(
    logp: torch.Tensor,
    entropy: torch.Tensor,
    weight: torch.Tensor,
    w_norm_sq: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute exact full-vocabulary gradient norm ||∇_z H||_2 and Laplacian Δ_z H.

    Uses the exact identity:
        Δ_z H(p) = E_{i~p}[(-log p_i - H(p) - 1) * ||w_i - E_p[w]||_2^2]
    computed without materializing any [V, V] or [d, d] matrices.
    """
    p = logp.float().exp()
    safe_logp = torch.where(p > 0, logp.float(), torch.zeros_like(p))
    centered_surprisal = -safe_logp - entropy.float().unsqueeze(-1)
    g_h = p * centered_surprisal

    grad_z = (g_h.to(weight.dtype) @ weight).float()
    w_bar = (p.to(weight.dtype) @ weight).float()

    w_nsq = w_norm_sq.float()
    term1 = (g_h - p) @ w_nsq
    term2 = -2.0 * (grad_z * w_bar).sum(dim=-1)
    term3 = w_bar.square().sum(dim=-1)
    laplacian = term1 + term2 + term3

    return {
        "entropy_grad_norm": grad_z.norm(dim=-1),
        "entropy_laplacian": laplacian,
        "entropy_laplacian_pos": laplacian.clamp_min(0.0),
    }
