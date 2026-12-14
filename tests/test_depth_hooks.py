"""Unit tests for single-pass DynamicCache replay and depth/component hooks."""
import importlib.util
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import geomethods.engine as engine_mod
from geomethods.engine import StabilityExtractor, replay_trajectory

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class _TinyAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, past_kv: list | None = None, layer_idx: int = 0):
        q, k, v = self.q(x), self.k(x), self.v(x)
        if past_kv is not None:
            if len(past_kv) > layer_idx:
                pk, pv = past_kv[layer_idx]
                k = torch.cat([pk, k], dim=1)
                v = torch.cat([pv, v], dim=1)
                past_kv[layer_idx] = (k, v)
            else:
                past_kv.append((k, v))
        t_q, t_k = q.shape[1], k.shape[1]
        offset = t_k - t_q
        scores = (q @ k.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
        mask = torch.ones(t_q, t_k, dtype=torch.bool, device=x.device).triu(diagonal=1 + offset)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1) @ v
        return self.o(attn)


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden * 2, bias=False)
        self.fc2 = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor):
        return self.fc2(torch.relu(self.fc1(x)))


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _TinyAttn(hidden)
        self.mlp = _TinyMLP(hidden)

    def forward(self, x: torch.Tensor, past_kv: list | None = None, layer_idx: int = 0):
        x = x + self.self_attn(x, past_kv=past_kv, layer_idx=layer_idx)
        x = x + self.mlp(x)
        return x


class _TinyDecoder(nn.Module):
    def __init__(self, vocab: int, hidden: int, num_layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyBlock(hidden) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache=True, return_dict=True):
        x = self.embed(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, past_kv=past_key_values if use_cache else None, layer_idx=i)
        return SimpleNamespace(last_hidden_state=self.norm(x), past_key_values=past_key_values)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 48, hidden: int = 16, num_layers: int = 4):
        super().__init__()
        self.model = _TinyDecoder(vocab, hidden, num_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def test_single_pass_replay_chunk_invariance(monkeypatch):
    torch.manual_seed(0)
    model = _TinyCausalLM().eval()
    monkeypatch.setattr(engine_mod, "_new_cache", lambda: [])

    extractor = StabilityExtractor(
        model,
        top_k=10,
        noise_alphas=(0.05, 0.1),
        tapped_layer_offsets=(-4, -2, -1),
        conflict_layer_offsets=(-2, -1),
    )
    prompt = [1, 5, 9, 12, 3]
    gen = [7, 14, 21, 28, 35, 42, 11]

    res_chunk2 = replay_trajectory(extractor, prompt, gen, chunk_size=2)
    res_chunk8 = replay_trajectory(extractor, prompt, gen, chunk_size=8)

    lite = StabilityExtractor(model, top_k=extractor.top_k, cone_only=True)
    assert not lite.tapped_layers and not lite.conflict_layers
    scores = replay_trajectory(lite, prompt, gen, chunk_size=2)
    assert set(scores) == {"cone_effective_dim", "cone_stable", "cone_weight_pr",
                           "cone_null", "cone_angle_residual", "cone_uniform_pr", "cone_fallback"}
    for key, values in scores.items():
        torch.testing.assert_close(values, res_chunk2[key], rtol=1e-6, atol=1e-6)

    expected_keys = {
        "shannon_entropy",
        "entropy_grad_norm",
        "entropy_laplacian",
        "cone_effective_dim",
        "smooth_kl_drift_a10",
        "critical_sigma_entropy",
        "cross_layer_js_mean",
        "attn_mlp_cosine_min",
        "attn_mlp_cancel_min",
    }
    assert expected_keys.issubset(res_chunk2.keys())
    for k, arr in res_chunk2.items():
        assert arr.shape == (len(gen),)
        assert torch.allclose(torch.tensor(arr), torch.tensor(res_chunk8[k]), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed in local env")
def test_single_pass_replay_on_tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    extractor = StabilityExtractor(
        model,
        top_k=10,
        noise_alphas=(0.05, 0.1),
        tapped_layer_offsets=(-4, -2, -1),
        conflict_layer_offsets=(-2, -1),
    )
    prompt = [1, 5, 9, 12, 3]
    gen = [7, 14, 21, 28, 35, 42, 11]
    res_chunk2 = replay_trajectory(extractor, prompt, gen, chunk_size=2)
    res_chunk8 = replay_trajectory(extractor, prompt, gen, chunk_size=8)
    for k, arr in res_chunk2.items():
        assert arr.shape == (len(gen),)
        assert torch.allclose(torch.tensor(arr), torch.tensor(res_chunk8[k]), atol=1e-4, rtol=1e-4)
