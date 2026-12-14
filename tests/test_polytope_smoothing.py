"""Unit tests for Perspective 1 (Polytope) & Perspective 3 (Randomized Smoothing)."""
import math
import torch

from geomethods.metrics.polytope import compute_polytope_stability
from geomethods.metrics.smoothing import compute_smoothing_stability


def test_polytope_distinguishes_aligned_vs_orthogonal_boundaries():
    dim = 16
    # Winner near origin so competitor differences control boundary directions
    w_a = torch.zeros(dim)
    w_a[0] = 0.1

    # Case 1: two competitors with nearly identical boundary directions (single-channel)
    w_b1 = torch.zeros(dim)
    w_b1[1] = 2.0
    w_b2 = torch.zeros(dim)
    w_b2[1] = 2.01
    w_b2[2] = 0.01

    # Case 2: two competitors with orthogonal boundary directions
    w_c1 = torch.zeros(dim)
    w_c1[1] = 2.0
    w_c2 = torch.zeros(dim)
    w_c2[2] = 2.0

    weights_1 = torch.stack([w_a, w_b1, w_b2], dim=0).unsqueeze(0)
    weights_2 = torch.stack([w_a, w_c1, w_c2], dim=0).unsqueeze(0)
    top_logits = torch.tensor([[5.0, 4.0, 4.0]])
    top_probs = top_logits.softmax(dim=-1)
    z_norm = torch.tensor([10.0])

    r1 = compute_polytope_stability(top_logits, top_probs, weights_1, z_norm)
    r2 = compute_polytope_stability(top_logits, top_probs, weights_2, z_norm)

    assert r2["cone_effective_dim"].item() > r1["cone_effective_dim"].item() * 1.5
    assert math.isclose(r2["top2_unembed_angle"].item(), 1.0, abs_tol=1e-5)


def test_smoothing_drift_increases_with_noise_and_high_norm_competitor():
    vocab, dim = 12, 8
    torch.manual_seed(3)
    weight = torch.randn(vocab, dim) * 0.2
    # Give token 1 (runner-up) a large weight norm compared to token 0 (winner)
    weight[0] = torch.tensor([1.0] + [0.0] * (dim - 1))
    weight[1] = torch.tensor([0.0, 5.0] + [0.0] * (dim - 2))
    w_norm_sq = weight.square().sum(dim=-1)

    z = torch.tensor([[4.0, 0.7] + [0.0] * (dim - 2)])
    logits = z @ weight.t()
    logp = logits.log_softmax(dim=-1)
    p = logp.exp()
    entropy = -(p * logp).sum(dim=-1)
    z_norm = z.norm(dim=-1)

    out = compute_smoothing_stability(logits, logp, entropy, z_norm, w_norm_sq, dim, alphas=(0.05, 0.1, 0.2))
    assert out["smooth_kl_drift_a20"].item() >= out["smooth_kl_drift_a05"].item()
    assert out["smooth_entropy_drift_a20"].item() >= out["smooth_entropy_drift_a05"].item()
    assert out["critical_sigma_entropy"].item() > 0.0


def test_cone_p0_shared_winner_and_scale():
    logits = torch.tensor([[1., 0., 0.], [30., 0., 0.]])
    out = compute_polytope_stability(logits, logits.softmax(-1),
                                     torch.eye(3).repeat(2, 1, 1), torch.ones(2))
    torch.testing.assert_close(out['cone_weight_pr'], torch.tensor([2., 2.]))
    torch.testing.assert_close(out['cone_stable'], torch.tensor([1.6, 1.6]))
    torch.testing.assert_close(out['cone_null'], out['cone_stable'])
    torch.testing.assert_close(out['cone_angle_residual'], torch.zeros(2))
    torch.testing.assert_close(out['cone_fallback'], torch.tensor([0., 1.]))
    torch.testing.assert_close(out['cone_effective_dim'], torch.tensor([1.6, 1.]))


def test_cone_p0_fixed_weight_angle_change():
    logits = torch.tensor([[1., 0., 0.]]).repeat(2, 1)
    weights = torch.tensor([[[0., 0.], [1., 0.], [0., 1.]],
                            [[0., 0.], [1., 0.], [1., 0.]]])
    out = compute_polytope_stability(logits, logits.softmax(-1), weights, torch.ones(2))
    torch.testing.assert_close(out['cone_weight_pr'], torch.tensor([2., 2.]))
    torch.testing.assert_close(out['cone_stable'], torch.tensor([2., 1.]))
    torch.testing.assert_close(out['cone_angle_residual'], torch.tensor([-.125, .375]))
