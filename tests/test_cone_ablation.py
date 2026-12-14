"""Unit tests for P0 cone weight-vs-angle decomposition and statistical analysis."""
import math
from pathlib import Path

import numpy as np
import torch

from geomethods.cone_ablation import analyze_cone_ablation
from geomethods.io import append_jsonl, digest, seal_record, write_json
from geomethods.metrics.polytope import compute_cone_ablation


def test_cone_orthonormal_null_matches_exact_identities():
    # Strictly orthonormal unembeddings w_0 .. w_5 -> n_j^T n_k = 0.5, cos^2 = 0.25, D_eff = 4 D_w / (D_w + 3)
    k, dim = 6, 16
    w = torch.eye(k, dim).unsqueeze(0)  # [1, 6, 16]
    logits = torch.tensor([[6.0, 5.2, 4.9, 4.5, 4.1, 3.8]])
    probs = logits.softmax(dim=-1)

    out = compute_cone_ablation(logits, probs, w, seed=7)
    d_eff = out["cone_effective_dim_norm"].item()
    d_w = out["cone_weight_pr"].item()
    d_null = out["cone_null_pr"].item()

    assert math.isclose(out["cone_mean_cos"].item(), 0.5, abs_tol=1e-5)
    assert math.isclose(out["cone_weighted_cos_sq"].item(), 0.25, abs_tol=1e-5)
    assert math.isclose(d_eff, d_null, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(out["cone_angle_residual"].item(), 0.0, abs_tol=1e-5)
    assert math.isclose(1.0 / d_eff, 1.0 / d_w + out["cone_angle_overlap"].item(), rel_tol=1e-5, abs_tol=1e-5)


def test_cone_orthogonal_boundaries_match_weight_pr_and_underflow_audit():
    # Winner at origin, competitors along orthogonal axes -> A = 0, d_eff_norm == D_w
    dim = 16
    w = torch.zeros(1, 4, dim)
    w[0, 1, 1] = 2.0
    w[0, 2, 2] = 2.0
    w[0, 3, 3] = 2.0
    logits = torch.tensor([[5.0, 4.0, 3.5, 3.0]])
    probs = logits.softmax(dim=-1)

    out = compute_cone_ablation(logits, probs, w)
    assert math.isclose(out["cone_effective_dim_norm"].item(), out["cone_weight_pr"].item(), rel_tol=1e-5)
    assert math.isclose(out["cone_angle_overlap"].item(), 0.0, abs_tol=1e-5)
    assert out["cone_angle_diversity"].item() > 0.0

    # Extreme confidence triggers tr_g2 <= 1e-16 underflow snap in raw PR, while scale-norm PR stays non-trivial
    extreme_logits = torch.tensor([[30.0, 12.0, 11.5, 11.0]])
    extreme_probs = extreme_logits.softmax(dim=-1)
    out_ext = compute_cone_ablation(extreme_logits, extreme_probs, w)
    assert out_ext["cone_underflow_flag"].item() == 1.0
    assert out_ext["cone_effective_dim"].item() == 1.0
    assert out_ext["cone_effective_dim_norm"].item() > 1.2


def test_analyze_cone_ablation_end_to_end(tmp_path: Path):
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    rng = np.random.default_rng(11)

    rows = []
    for split, n in (("fit", 16), ("test", 36)):
        for i in range(n):
            rid = f"{split}:{i}"
            err = i >= (n // 2)
            t_len = int(rng.integers(80, 200))
            fname = f"{digest(rid)}.npz"

            base = rng.normal(0.0, 0.2, size=t_len) + (0.6 if err else 0.0)
            dw = np.clip(2.0 + 0.3 * base + rng.normal(0, 0.1, size=t_len), 1.0, 10.0)
            dnull = (4.0 * dw) / (dw + 3.0)
            # Inject extra orthogonal angle diversity signal on error trajectories
            ang_div = np.clip((0.15 if err else 0.0) + rng.normal(0, 0.04, size=t_len), -0.3, 0.3)
            inv_deff = np.clip(0.25 + 0.75 / dw - ang_div, 1.0 / dw, 1.0)
            deff_norm = 1.0 / inv_deff
            overlap = np.clip(inv_deff - 1.0 / dw, 0.0, 1.0)

            np.savez_compressed(
                feat_dir / fname,
                shannon_entropy=np.clip(0.5 + 0.1 * base, 0.01, 5.0).astype(np.float32),
                sqrt_varentropy=np.clip(0.4 + 0.1 * base, 0.01, 5.0).astype(np.float32),
                shannon_top20_neg=(-np.clip(0.5 + 0.1 * base, 0.01, 5.0)).astype(np.float32),
                logit_margin=np.clip(2.0 - 0.2 * base, 0.05, 10.0).astype(np.float32),
                winner_logp=(-np.clip(0.2 + 0.05 * base, 0.001, 5.0)).astype(np.float32),
                cone_effective_dim=deff_norm.astype(np.float32),
                cone_effective_dim_norm=deff_norm.astype(np.float32),
                cone_underflow_flag=np.zeros(t_len, dtype=np.float32),
                cone_weight_pr=dw.astype(np.float32),
                cone_null_pr=dnull.astype(np.float32),
                cone_prob_only_pr=dw.astype(np.float32),
                cone_prob_only_null_pr=dnull.astype(np.float32),
                cone_uniform_angle_pr=deff_norm.astype(np.float32),
                cone_shuffled_normal_pr=dnull.astype(np.float32),
                cone_random_angle_pr=dnull.astype(np.float32),
                cone_angle_overlap=overlap.astype(np.float32),
                cone_angle_residual=(-ang_div).astype(np.float32),
                cone_angle_diversity=ang_div.astype(np.float32),
                cone_mean_cos=np.full(t_len, 0.45, dtype=np.float32),
                cone_weighted_cos_sq=np.full(t_len, 0.22, dtype=np.float32),
                cone_min_margin=np.clip(1.0 - 0.1 * base, 0.01, 5.0).astype(np.float32),
            )
            rows.append(
                seal_record(
                    {
                        "id": rid,
                        "split": split,
                        "error": err,
                        "parsed_answer": "42",
                        "stop_reason": "eos",
                        "difficulty": 3.0,
                        "length": t_len,
                        "source_hash": "h",
                        "feature_file": fname,
                    }
                )
            )
    for r in rows:
        append_jsonl(tmp_path / "index.jsonl", r)
    write_json(tmp_path / "manifest.json", {"signature": "s", "complete": True})

    rep = analyze_cone_ablation(tmp_path, bootstrap=20, seed=0)
    assert (tmp_path / "cone_ablation_report.json").exists()
    assert (tmp_path / "cone_ablation_summary.md").exists()
    assert rep["slices"]["CLEAN"]["metrics"]["cone_angle_diversity_top15"]["auroc"] > 75.0
    assert "M2_vs_M1_delta" in rep["conditional_independence"]["CLEAN"]["top15"]
    assert "cone_effective_dim_norm__vs__cone_weight_pr" in rep["correlations"]["token_clean"]
