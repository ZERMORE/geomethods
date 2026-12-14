"""Single-pass chunked replay & online generation engine for geometric stability metrics."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .metrics import (
    compute_baselines,
    compute_component_conflict,
    compute_depth_trajectory,
    compute_entropy_field,
    compute_polytope_stability,
    compute_smoothing_stability,
)


def resolve_layer_indices(num_layers: int, offsets: list[int] | tuple[int, ...]) -> list[int]:
    """Convert negative/positive layer offsets into sorted unique 1-based layer indices."""
    resolved = []
    for off in offsets:
        idx = num_layers + 1 + off if off < 0 else off
        if 1 <= idx <= num_layers:
            resolved.append(idx)
    return sorted(set(resolved))


def load_hf_model(
    model_path: str | Path,
    *,
    dtype: str = "bfloat16",
    device: str = "cuda",
    local_files_only: bool = True,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    ).to(device)
    model.eval()
    return model, tokenizer


def _new_cache():
    from transformers.cache_utils import DynamicCache

    return DynamicCache()


def _unwrap_tensor(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


class StabilityExtractor:
    """Computes all 4 geometric stability perspectives in a single batched chunk."""

    def __init__(
        self,
        model: Any,
        *,
        top_k: int = 20,
        cone_only: bool = False,
        noise_alphas: tuple[float, ...] = (0.05, 0.1, 0.2),
        tapped_layer_offsets: tuple[int, ...] = (-12, -8, -4, -2, -1),
        conflict_layer_offsets: tuple[int, ...] = (-4, -3, -2, -1),
    ) -> None:
        self.model = model
        self.decoder = model.model
        self.head = model.get_output_embeddings()
        self.weight = self.head.weight.detach()
        self.num_layers = len(self.decoder.layers)
        self.hidden_dim = int(self.weight.shape[1])
        self.top_k = min(top_k, int(self.weight.shape[0]))
        self.noise_alphas = tuple(noise_alphas)

        self.cone_only = cone_only
        if cone_only:
            self.tapped_layers = []
            self.conflict_layers = []
            return

        tapped = resolve_layer_indices(self.num_layers, tapped_layer_offsets)
        if self.num_layers not in tapped:
            tapped.append(self.num_layers)
        self.tapped_layers = sorted(tapped)
        self.conflict_layers = resolve_layer_indices(self.num_layers, conflict_layer_offsets)

        with torch.inference_mode():
            self.w_norm_sq = self.weight.float().square().sum(dim=-1)

    @torch.inference_mode()
    def score_batch(
        self,
        z_final: torch.Tensor,
        logits_final: torch.Tensor,
        layer_states: dict[int, torch.Tensor],
        attn_states: dict[int, torch.Tensor],
        mlp_states: dict[int, torch.Tensor],
        token_ids: torch.Tensor | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute all metric channels on a batch of token positions [B, ...]."""
        logits_f = logits_final.float()
        logp_final = logits_f.log_softmax(dim=-1)
        if self.cone_only:
            values, idx = logits_f.topk(self.top_k, dim=-1)
            # Keep full-vocabulary normalization for the original fallback threshold.
            scores = compute_polytope_stability(
                values, logp_final.gather(-1, idx).exp(), self.weight[idx],
                None, cone_only=True,
            )
            return {k: v.cpu().numpy() for k, v in scores.items()}

        probs_final = logp_final.exp()
        z_norm = z_final.float().norm(dim=-1)

        # Baselines
        res = compute_baselines(logits_f, token_ids=token_ids, top_k=self.top_k)

        # Top-K unembeddings for polytope & component conflict
        top_logits, top_idx = logits_f.topk(self.top_k, dim=-1)
        top_probs = probs_final.gather(-1, top_idx)
        top_weights = self.weight[top_idx]

        # Perspective 1: Decision-Cone Polytope
        res.update(
            compute_polytope_stability(
                top_logits, top_probs, top_weights, z_norm, alpha=self.noise_alphas[min(1, len(self.noise_alphas) - 1)]
            )
        )

        # Perspective 2: Entropy Field Gradient & Exact Laplacian
        res.update(compute_entropy_field(logp_final, res["shannon_entropy"], self.weight, self.w_norm_sq))

        # Perspective 3: Randomized Smoothing Drift & Critical Radius
        res.update(
            compute_smoothing_stability(
                logits_f,
                logp_final,
                res["shannon_entropy"],
                z_norm,
                self.w_norm_sq,
                self.hidden_dim,
                alphas=self.noise_alphas,
            )
        )

        # Perspective 4a: Cross-layer settling trajectory
        if self.tapped_layers:
            early_logps = []
            for layer_idx in self.tapped_layers:
                if layer_idx == self.num_layers:
                    early_logps.append(logp_final)
                else:
                    normed = self.decoder.norm(layer_states[layer_idx])
                    early_logps.append(self.head(normed).float().log_softmax(dim=-1))
            res.update(compute_depth_trajectory(logp_final, torch.stack(early_logps, dim=1)))

        # Perspective 4b: MHSA vs FFN force conflict on late layers
        if self.conflict_layers:
            attn_stack = torch.stack([attn_states[l] for l in self.conflict_layers], dim=1)
            mlp_stack = torch.stack([mlp_states[l] for l in self.conflict_layers], dim=1)
            res.update(compute_component_conflict(attn_stack, mlp_stack, top_weights))

        res["z_norm"] = z_norm
        return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in res.items()}


@torch.inference_mode()
def replay_trajectory(
    extractor: StabilityExtractor,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    *,
    chunk_size: int = 32,
) -> dict[str, np.ndarray]:
    """Single-pass chunked teacher-forced replay with KV-cache returning [T] metric arrays."""
    if not prompt_token_ids or not generated_token_ids:
        raise ValueError("Empty prompt or generated sequence")

    device = extractor.weight.device
    seq = list(prompt_token_ids) + list(generated_token_ids[:-1])
    first_gen_pos = len(prompt_token_ids) - 1

    layer_buf: dict[int, torch.Tensor] = {}
    attn_buf: dict[int, torch.Tensor] = {}
    mlp_buf: dict[int, torch.Tensor] = {}

    def _hook(store: dict[int, torch.Tensor], key: int):
        def fn(_mod, _inp, out):
            store[key] = _unwrap_tensor(out).detach()

        return fn

    chunks_out: list[dict[str, np.ndarray]] = []
    cache = _new_cache()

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

        for start in range(0, len(seq), chunk_size):
            end = min(start + chunk_size, len(seq))
            input_ids = torch.tensor([seq[start:end]], device=device, dtype=torch.long)
            out = extractor.decoder(
                input_ids=input_ids,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            cache = out.past_key_values

            if end > first_gen_pos:
                take_start = max(first_gen_pos - start, 0)
                take = slice(take_start, None)
                z_slice = out.last_hidden_state[0, take]
                logits_slice = extractor.head(z_slice)

                if extractor.cone_only:
                    chunks_out.append(extractor.score_batch(z_slice, logits_slice, {}, {}, {}))
                    del out
                    continue

                gen_start = (start + take_start) - first_gen_pos
                gen_end = gen_start + z_slice.shape[0]
                tok_tensor = torch.tensor(
                    generated_token_ids[gen_start:gen_end],
                    device=device,
                    dtype=torch.long,
                )

                sliced_layers = {k: v[0, take] for k, v in layer_buf.items()}
                sliced_attn = {k: v[0, take] for k, v in attn_buf.items()}
                sliced_mlp = {k: v[0, take] for k, v in mlp_buf.items()}
                chunks_out.append(
                    extractor.score_batch(
                        z_slice,
                        logits_slice,
                        sliced_layers,
                        sliced_attn,
                        sliced_mlp,
                        token_ids=tok_tensor,
                    )
                )

            layer_buf.clear()
            attn_buf.clear()
            mlp_buf.clear()
            del out

    if not chunks_out:
        raise ValueError("Replay produced zero generated positions")

    keys = list(chunks_out[0].keys())
    merged = {k: np.concatenate([c[k] for c in chunks_out], axis=0) for k in keys}
    expected_len = len(generated_token_ids)
    for k, arr in merged.items():
        if len(arr) != expected_len or not np.isfinite(arr).all():
            raise ValueError(f"Channel {k} misaligned or nonfinite (len={len(arr)} vs {expected_len})")
    return merged
