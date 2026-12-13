"""Unit tests for Perspective 2: exact closed-form gradient norm and Laplacian of H(z)."""
import torch

from geomethods.metrics.entropy_field import compute_entropy_field


def _entropy_fn(z: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    logits = z @ weight.t()
    logp = logits.log_softmax(dim=-1)
    p = logp.exp()
    return -(p * logp).sum(dim=-1)


def test_entropy_gradient_and_laplacian_match_autograd():
    torch.manual_seed(7)
    vocab, dim = 37, 12
    weight = torch.randn(vocab, dim, dtype=torch.float64) * 0.4
    w_norm_sq = weight.square().sum(dim=-1)

    for scale in (0.2, 1.5, 4.0):
        z = torch.randn(1, dim, dtype=torch.float64, requires_grad=True) * scale
        logits = z @ weight.t()
        logp = logits.log_softmax(dim=-1)
        p = logp.exp()
        entropy = -(p * logp).sum(dim=-1)

        out = compute_entropy_field(logp.detach(), entropy.detach(), weight, w_norm_sq)

        # Autograd gradient norm
        (grad_auto,) = torch.autograd.grad(entropy.sum(), z, create_graph=True)
        assert torch.allclose(out["entropy_grad_norm"], grad_auto.norm(dim=-1).float(), atol=1e-5, rtol=1e-5)

        # Exact autograd Hessian trace (Laplacian)
        hess_trace = 0.0
        for i in range(dim):
            (g2,) = torch.autograd.grad(grad_auto[0, i], z, retain_graph=(i < dim - 1))
            hess_trace = hess_trace + g2[0, i]
        assert torch.allclose(
            out["entropy_laplacian"],
            hess_trace.unsqueeze(0).float(),
            atol=1e-4,
            rtol=1e-4,
        )


def test_entropy_laplacian_vanishes_for_identical_unembeddings():
    vocab, dim = 10, 6
    const_vec = torch.randn(1, dim, dtype=torch.float64)
    weight = const_vec.repeat(vocab, 1)
    w_norm_sq = weight.square().sum(dim=-1)
    z = torch.randn(2, dim, dtype=torch.float64)
    logp = (z @ weight.t()).log_softmax(dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1)

    out = compute_entropy_field(logp, entropy, weight, w_norm_sq)
    assert torch.allclose(out["entropy_grad_norm"], torch.zeros(2), atol=1e-6)
    assert torch.allclose(out["entropy_laplacian"], torch.zeros(2), atol=1e-6)
