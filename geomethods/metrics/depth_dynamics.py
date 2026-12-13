"""Perspective 4: Cross-layer settling trajectory and MHSA vs. FFN force conflict."""
from __future__ import annotations

import math

import torch


@torch.inference_mode()
def compute_depth_trajectory(
    final_logp: torch.Tensor,
    early_logps: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Measure cross-layer JS divergence, late entropy collapse, winner flips, and settling depth.

    Args:
        final_logp: [B, V] log probabilities at final layer L.
        early_logps: [B, M, V] log probabilities at M tapped layers (ascending depth, ending with L).
    """
    p_final = final_logp.float().exp()
    safe_final = torch.where(p_final > 0, final_logp.float(), torch.zeros_like(p_final))
    h_final = -(p_final * safe_final).sum(dim=-1)  # [B]

    p_early = early_logps.float().exp()  # [B, M, V]
    safe_early = torch.where(p_early > 0, early_logps.float(), torch.zeros_like(p_early))
    h_early = -(p_early * safe_early).sum(dim=-1)  # [B, M]

    # Exclude final layer from cross-layer difference if tapped layers include L
    m_count = early_logps.shape[1]
    if m_count > 1:
        sub_early_logp = early_logps[:, :-1, :].float()
        sub_p_early = p_early[:, :-1, :]
        sub_h_early = h_early[:, :-1]
    else:
        sub_early_logp = early_logps.float()
        sub_p_early = p_early
        sub_h_early = h_early

    mixture = torch.logaddexp(final_logp.float().unsqueeze(1), sub_early_logp) - math.log(2.0)
    kl1 = (p_final.unsqueeze(1) * (final_logp.float().unsqueeze(1) - mixture)).sum(dim=-1)
    kl2 = (sub_p_early * (sub_early_logp - mixture)).sum(dim=-1)
    js = (0.5 * (kl1 + kl2)).clamp(0.0, math.log(2.0))  # [B, M-1]

    entropy_collapse = (sub_h_early - h_final.unsqueeze(1)).clamp_min(0.0)

    winners_early = early_logps.argmax(dim=-1)  # [B, M]
    final_winner = final_logp.argmax(dim=-1, keepdim=True)  # [B, 1]
    flips = (winners_early[:, 1:] != winners_early[:, :-1]).float().sum(dim=-1) if m_count > 1 else torch.zeros_like(h_final)

    matches_final = winners_early == final_winner  # [B, M]
    # Suffix all-match from layer j to end
    suffix_match = torch.flip(torch.cumprod(torch.flip(matches_final.long(), dims=[1]), dim=1), dims=[1]).bool()
    first_match_idx = suffix_match.float().argmax(dim=-1)
    settling_depth_frac = first_match_idx / max(m_count - 1, 1)

    return {
        "cross_layer_js_mean": js.mean(dim=-1),
        "cross_layer_js_max": js.max(dim=-1).values,
        "late_entropy_collapse_max": entropy_collapse.max(dim=-1).values,
        "late_entropy_collapse_mean": entropy_collapse.mean(dim=-1),
        "winner_flip_count": flips,
        "settling_depth_frac": settling_depth_frac,
    }


@torch.inference_mode()
def compute_component_conflict(
    attn_deltas: torch.Tensor,
    mlp_deltas: torch.Tensor,
    top_weights: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Measure MHSA vs. FFN logit-space force conflict on Top-K active candidates.

    Args:
        attn_deltas: [B, C, d] attention residual updates at C tapped conflict layers.
        mlp_deltas: [B, C, d] MLP residual updates at C tapped conflict layers.
        top_weights: [B, K, d] unembedding rows for Top-K candidates.
    """
    w = top_weights.float()
    d_attn = torch.einsum("bcd,bkd->bck", attn_deltas.float(), w)
    d_mlp = torch.einsum("bcd,bkd->bck", mlp_deltas.float(), w)

    # Remove additive shift (invisible to softmax)
    d_attn = d_attn - d_attn.mean(dim=-1, keepdim=True)
    d_mlp = d_mlp - d_mlp.mean(dim=-1, keepdim=True)

    norm_a = d_attn.norm(dim=-1)
    norm_m = d_mlp.norm(dim=-1)
    dot = (d_attn * d_mlp).sum(dim=-1)
    cosine = dot / (norm_a * norm_m).clamp_min(1e-8)

    sum_norm = (d_attn + d_mlp).norm(dim=-1)
    cancel_ratio = sum_norm / (norm_a + norm_m).clamp_min(1e-8)

    return {
        "attn_mlp_cosine_mean": cosine.mean(dim=-1),
        "attn_mlp_cosine_min": cosine.min(dim=-1).values,
        "attn_mlp_cancel_mean": cancel_ratio.mean(dim=-1),
        "attn_mlp_cancel_min": cancel_ratio.min(dim=-1).values,
    }
