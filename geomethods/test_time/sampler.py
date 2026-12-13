"""Generate N-candidate Test-Time pools with per-token stability traces."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..adapters.datasets import extract_boxed, normalize_math_answer
from ..engine import StabilityExtractor, _new_cache, _unwrap_tensor
from ..io import digest, seal_record, write_json
from ..scoring.aggregation import ema_top_p, evidence_drop, lowest_w64


@torch.inference_mode()
def sample_candidate(
    extractor: StabilityExtractor,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 0,
    stop_ids: set[int] = (),
) -> tuple[list[int], dict[str, np.ndarray], str]:
    """Generate one stochastic trajectory while collecting geometric stability channels."""
    device = extractor.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    cache = _new_cache()
    current = torch.tensor([prompt_ids], device=device, dtype=torch.long)

    layer_buf: dict[int, torch.Tensor] = {}
    attn_buf: dict[int, torch.Tensor] = {}
    mlp_buf: dict[int, torch.Tensor] = {}

    def _hook(store: dict[int, torch.Tensor], key: int):
        def fn(_mod, _inp, out):
            store[key] = _unwrap_tensor(out).detach()

        return fn

    from contextlib import ExitStack

    tokens: list[int] = []
    step_chunks: list[dict[str, np.ndarray]] = []
    stop_reason = "max_new_tokens"

    with ExitStack() as stack:
        for l_idx in extractor.tapped_layers:
            if l_idx != extractor.num_layers:
                h = extractor.decoder.layers[l_idx - 1].register_forward_hook(_hook(layer_buf, l_idx))
                stack.callback(h.remove)
        for l_idx in extractor.conflict_layers:
            layer_mod = extractor.decoder.layers[l_idx - 1]
            ha = layer_mod.self_attn.register_forward_hook(_hook(attn_buf, l_idx))
            hm = layer_mod.mlp.register_forward_hook(_hook(mlp_buf, l_idx))
            stack.callback(ha.remove)
            stack.callback(hm.remove)

        for _ in range(max_new_tokens):
            out = extractor.decoder(
                input_ids=current,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values
            z_last = out.last_hidden_state[:, -1]
            logits = extractor.head(z_last)

            if temperature <= 0:
                next_id = int(logits[0].argmax().item())
            else:
                scaled = logits[0].float() / temperature
                if top_p < 1.0:
                    vals, idxs = scaled.sort(descending=True)
                    probs = vals.softmax(dim=-1)
                    mask = (probs.cumsum(dim=-1) - probs) >= top_p
                    vals[mask] = -torch.inf
                    draw = torch.multinomial(vals.softmax(dim=-1), 1, generator=rng)
                    next_id = int(idxs[draw].item())
                else:
                    draw = torch.multinomial(scaled.softmax(dim=-1), 1, generator=rng)
                    next_id = int(draw.item())

            tokens.append(next_id)
            if next_id in stop_ids:
                stop_reason = "eos"
                break

            tok_tensor = torch.tensor([next_id], device=device, dtype=torch.long)
            sliced_layers = {k: v[:, -1] for k, v in layer_buf.items()}
            sliced_attn = {k: v[:, -1] for k, v in attn_buf.items()}
            sliced_mlp = {k: v[:, -1] for k, v in mlp_buf.items()}
            step_chunks.append(
                extractor.score_batch(
                    z_last,
                    logits,
                    sliced_layers,
                    sliced_attn,
                    sliced_mlp,
                    token_ids=tok_tensor,
                )
            )
            layer_buf.clear()
            attn_buf.clear()
            mlp_buf.clear()
            current = torch.tensor([[next_id]], device=device, dtype=torch.long)

    if not step_chunks:
        return tokens, {}, stop_reason
    keys = list(step_chunks[0].keys())
    merged = {k: np.concatenate([c[k] for c in step_chunks], axis=0) for k in keys}
    return tokens, merged, stop_reason


def summarize_candidate_risks(channels: dict[str, np.ndarray], prefix_frac: float = 0.5) -> tuple[dict[str, float], dict[str, float]]:
    """Compute full and prefix risk dicts for Best-of-N and early-pruning evaluation."""
    if not channels:
        empty = {"shannon_drop": 0.0, "sqrt_varentropy_top15": 0.0, "entropy_laplacian_pos_top15": 0.0, "smooth_kl_drift_a10_top15": 0.0}
        return empty, empty

    def _summarize(ch: dict[str, np.ndarray]) -> dict[str, float]:
        res = {
            "shannon_drop": evidence_drop(ch["shannon_top20_neg"]),
            "sqrt_varentropy_top15": ema_top_p(ch["sqrt_varentropy"], top_frac=0.15),
            "sqrt_varentropy_w64": lowest_w64(ch["sqrt_varentropy"]),
            "entropy_laplacian_pos_top15": ema_top_p(ch["entropy_laplacian_pos"], top_frac=0.15),
            "smooth_kl_drift_a10_top15": ema_top_p(ch["smooth_kl_drift_a10"], top_frac=0.15),
            "neg_mean_logp": float(-np.mean(ch["token_logp"])) if "token_logp" in ch else 0.0,
        }
        if "attn_mlp_cancel_min" in ch:
            res["neg_attn_mlp_cancel_top15"] = ema_top_p(-ch["attn_mlp_cancel_min"], top_frac=0.15)
        return res

    t_len = len(next(iter(channels.values())))
    cut = max(1, int(round(t_len * prefix_frac)))
    prefix_ch = {k: v[:cut] for k, v in channels.items()}
    return _summarize(channels), _summarize(prefix_ch)
