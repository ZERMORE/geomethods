"""Standard logit-distribution uncertainty baselines."""
from __future__ import annotations

import torch


@torch.inference_mode()
def compute_baselines(
    logits: torch.Tensor,
    token_ids: torch.Tensor | None = None,
    top_k: int = 20,
) -> dict[str, torch.Tensor]:
    """Compute first-order and varentropy baselines from full-vocab logits [B, V]."""
    logits_f = logits.float()
    logp = logits_f.log_softmax(dim=-1)
    p = logp.exp()
    safe_logp = torch.where(p > 0, logp, torch.zeros_like(logp))
    neg_entropy = (p * safe_logp).sum(dim=-1)
    shannon_entropy = -neg_entropy
    varentropy = (p * (safe_logp - neg_entropy.unsqueeze(-1)).square()).sum(dim=-1)

    k = min(top_k, logits_f.shape[-1])
    top_vals, top_idx = logits_f.topk(k, dim=-1)
    top_logp = top_vals.log_softmax(dim=-1)
    top_p = top_logp.exp()
    safe_top_logp = torch.where(top_p > 0, top_logp, torch.zeros_like(top_logp))
    shannon_top20_neg = (top_p * safe_top_logp).sum(dim=-1)

    winner_logp = logp.gather(-1, top_idx[:, :1]).squeeze(-1)
    logit_margin = top_vals[:, 0] - top_vals[:, 1] if k >= 2 else torch.zeros_like(winner_logp)

    out = {
        "shannon_entropy": shannon_entropy,
        "varentropy": varentropy,
        "sqrt_varentropy": varentropy.clamp_min(0).sqrt(),
        "shannon_top20_neg": shannon_top20_neg,
        "logit_margin": logit_margin,
        "winner_logp": winner_logp,
    }
    if token_ids is not None:
        out["token_logp"] = logp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    return out
