"""Unit tests for OODmethod adapter, aggregators, 2D quadrant triage, and Test-Time control."""
from pathlib import Path
import numpy as np

from geomethods.adapters.oodmethod import load_oodmethod_source
from geomethods.io import digest, seal_record, write_json
from geomethods.scoring.aggregation import ema_top_p, evidence_drop, loru_relative_rank, semantic_step_max
from geomethods.scoring.evaluation import build_full_report
from geomethods.scoring.quadrant import compute_quadrant_scores, percentile_rank_fusion
from geomethods.test_time.control import evaluate_best_of_n, evaluate_early_pruning


def test_oodmethod_rows_adapter(tmp_path: Path):
    src = tmp_path / "source"
    qdir = tmp_path / "questions"
    (src / "rows").mkdir(parents=True)
    qdir.mkdir(parents=True)

    q_row = {"id": "math:0", "split": "test", "question": "What is 1+1?", "level": "Level 3"}
    q_row["question_hash"] = digest(" ".join(q_row["question"].split()))
    write_json(qdir / "questions.json", [q_row])

    q_sha = digest([q_row])  # file_hash tested via direct adapter without file_hash mismatch when questions_dir=None
    row = seal_record(
        {
            "id": "math:0",
            "split": "test",
            "question": "What is 1+1?",
            "question_hash": q_row["question_hash"],
            "level": "Level 3",
            "error": False,
            "parsed_answer": "2",
            "stop_reason": "eos",
            "prompt_token_ids": [1, 2, 3],
            "generated_token_ids": [4, 5, 6],
            "token_scores": [
                {"position": 0, "token_id": 4, "scores": {}},
                {"position": 1, "token_id": 5, "scores": {}},
                {"position": 2, "token_id": 6, "scores": {}},
            ],
        }
    )
    write_json(src / "rows" / f"{digest('math:0')}.json", row)
    write_json(src / "manifest.json", {"signature": "sig1", "settings": {"model": "/fake/qwen3"}})

    meta, recs = load_oodmethod_source(src)
    assert meta["source_format"] == "full_math_rows"
    assert len(recs) == 1
    assert recs[0]["generated_token_ids"] == [4, 5, 6]


def test_aggregators_quadrant_and_evaluation():
    rng = np.random.default_rng(1)
    y = np.array([0] * 30 + [1] * 10)
    lengths = rng.integers(100, 600, size=40)
    untrunc = np.ones(40, dtype=bool)
    wlp = np.linspace(-2.0, -0.05, 40)

    # Synthetic signal correlated with errors
    base_risk = y * 1.5 + rng.normal(0, 0.3, size=40)
    scores = {
        "shannon_drop": base_risk,
        "entropy_laplacian_pos_top15": base_risk + 0.1 * rng.normal(size=40),
    }
    scores["pct_fusion"] = percentile_rank_fusion(
        [scores["shannon_drop"], scores["entropy_laplacian_pos_top15"]],
        [scores["shannon_drop"], scores["entropy_laplacian_pos_top15"]],
    )

    rep = build_full_report(y, scores, lengths, untrunc, wlp, reference_key="shannon_drop", n_boot=50)
    assert rep["all"]["metrics"]["shannon_drop"]["auroc"] > 90.0
    assert "Q4" in rep["confidence_quartiles"]
    assert "lt_256" in rep["length_buckets"] or "256_to_1023" in rep["length_buckets"]

    seq = np.array([0.1, 0.2, 0.1, 0.9, 0.85, 0.92, 0.2, 0.15])
    nl = np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=bool)
    assert ema_top_p(seq, top_frac=0.25) > 0.5
    assert 0.0 <= loru_relative_rank(seq, window=4) <= 1.0
    assert semantic_step_max(seq, nl, min_step_len=2) > 0.7
    assert evidence_drop(-seq) > 0.1

    q = compute_quadrant_scores(
        np.array([0.05, 0.06, 1.2, 1.1]),
        np.array([2.0, 0.1, 0.05, 2.5]),
        low_entropy_thresh=0.1,
        high_fragility_thresh=1.0,
        fragility_scale=0.2,
    )
    q_benign = compute_quadrant_scores(
        np.array([1.2, 1.2, 1.2, 1.2]),
        np.array([0.05, 0.05, 0.05, 0.05]),
        low_entropy_thresh=0.1,
        high_fragility_thresh=1.0,
        fragility_scale=0.2,
    )
    assert q["fragile_low_entropy_rate"] > 0.2
    assert q["critical_bifurcation_top15"] > q_benign["critical_bifurcation_top15"] * 10.0


def test_test_time_best_of_n_and_pruning():
    pools = [
        {
            "gold_answer": "42",
            "candidates": [
                {"parsed_answer": "41", "is_correct": False, "length": 100, "risks": {"m": 2.0}, "prefix_risks": {"m": 2.0}},
                {"parsed_answer": "41", "is_correct": False, "length": 100, "risks": {"m": 2.0}, "prefix_risks": {"m": 2.0}},
                {"parsed_answer": "42", "is_correct": True, "length": 100, "risks": {"m": 0.1}, "prefix_risks": {"m": 0.1}},
            ],
        }
    ]
    res = evaluate_best_of_n(pools, risk_keys=("m",), beta=3.0)
    assert res["majority_vote"] == 0.0
    assert res["weighted_vote"]["m"] == 100.0

    pruned = evaluate_early_pruning(pools, risk_key="m", keep_frac=0.34, prefix_frac=0.5)
    assert pruned["accuracy"] == 100.0
    assert pruned["token_ratio"] < 0.7


def test_cli_analyze_end_to_end(tmp_path: Path):
    from types import SimpleNamespace
    from geomethods.cli import cmd_analyze
    from geomethods.io import append_jsonl, read_json

    out = tmp_path / "run"
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)

    channels_keys = [
        "shannon_entropy",
        "shannon_top20_neg",
        "sqrt_varentropy",
        "winner_logp",
        "logit_margin",
        "cone_min_margin",
        "cone_effective_dim",
        "cone_escape_prob",
        "top2_unembed_angle",
        "entropy_grad_norm",
        "entropy_laplacian_pos",
        "smooth_entropy_drift_a10",
        "smooth_kl_drift_a10",
        "critical_alpha_entropy",
        "cross_layer_js_mean",
        "late_entropy_collapse_max",
        "winner_flip_count",
        "settling_depth_frac",
        "attn_mlp_cosine_min",
        "attn_mlp_cancel_min",
    ]
    for idx in range(24):
        split = "fit" if idx < 8 else "test"
        err = (idx % 4 == 0)
        t_len = 24
        data = {k: rng.uniform(0.1, 1.0, size=t_len).astype(np.float32) for k in channels_keys}
        if err:
            data["entropy_laplacian_pos"] += 0.8
        data["newline_mask"] = np.array([1 if i % 6 == 5 else 0 for i in range(t_len)], dtype=np.uint8)
        fname = f"row_{idx}.npz"
        np.savez_compressed(feat_dir / fname, **data)
        append_jsonl(
            out / "index.jsonl",
            seal_record(
                {
                    "id": f"q:{idx}",
                    "split": split,
                    "error": err,
                    "parsed_answer": "42",
                    "stop_reason": "eos",
                    "difficulty": 5.0,
                    "length": t_len,
                    "scored_len": t_len,
                    "source_hash": "abc",
                    "feature_file": fname,
                }
            ),
        )

    cmd_analyze(SimpleNamespace(output=out, bootstrap=20, seed=0))
    rep = read_json(out / "report.json")
    assert "all" in rep and "untruncated_parseable" in rep
    assert "gated_base_plus_js" in rep["all"]["metrics"]
    assert (out / "summary.csv").exists()

