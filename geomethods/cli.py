"""Unified CLI for geomethods: single-pass replay, CPU analysis, and test-time evaluation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .adapters import load_oodmethod_source
from .io import (
    append_jsonl,
    check_independent_output,
    check_record,
    collect_environment,
    digest,
    read_json,
    read_jsonl,
    seal_record,
    write_json,
)
from .scoring import (
    build_full_report,
    compute_quadrant_scores,
    confidence_gated_fusion,
    ema_top_p,
    evidence_drop,
    loru_relative_rank,
    lowest_w64,
    percentile_rank_fusion,
    semantic_step_max,
)
from .test_time import evaluate_best_of_n


def _newline_mask(tokenizer: Any, token_ids: list[int]) -> np.ndarray:
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    return np.array(["\n" in tok or "Ċ" in tok for tok in tokens], dtype=bool)


def cmd_replay(args: argparse.Namespace) -> None:
    from tqdm import tqdm

    from .engine import StabilityExtractor, load_hf_model, replay_trajectory

    cfg = read_json(args.config) if args.config else {}
    src, out = check_independent_output(args.source, args.output)
    meta, records = load_oodmethod_source(
        src,
        questions_dir=args.questions,
        splits=("fit", "test"),
        fit_limit=args.fit_limit,
        test_limit=args.test_limit,
        min_difficulty=args.min_difficulty,
        seed=args.seed,
    )
    if not records:
        raise ValueError("No eligible records found to replay")

    model_path = args.model or meta["model"]
    if not model_path:
        raise ValueError("Model path must be provided via --model or source manifest")

    top_k = args.top_k or cfg.get("top_k", 20)
    alphas = tuple(cfg.get("noise_alphas", (0.05, 0.1, 0.2)))
    tapped_offsets = tuple(cfg.get("tapped_layer_offsets", (-12, -8, -4, -2, -1)))
    conflict_offsets = tuple(cfg.get("conflict_layer_offsets", (-4, -3, -2, -1)))
    chunk_size = args.chunk or cfg.get("chunk_size", 32)
    dtype = cfg.get("dtype", "bfloat16")

    settings = {
        "geomethods_version": __version__,
        "source": meta,
        "model_path": str(Path(model_path).resolve()),
        "top_k": top_k,
        "noise_alphas": list(alphas),
        "tapped_layer_offsets": list(tapped_offsets),
        "conflict_layer_offsets": list(conflict_offsets),
        "chunk_size": chunk_size,
        "dtype": dtype,
        "selection_ids": [r["id"] for r in records],
    }
    signature = digest(settings)
    manifest_path = out / "manifest.json"
    index_path = out / "index.jsonl"
    feat_dir = out / "features"

    done_ids: set[str] = set()
    if manifest_path.exists():
        old = read_json(manifest_path)
        if old["signature"] != signature:
            raise ValueError("Existing output directory has mismatched settings")
        if index_path.exists():
            for row in read_jsonl(index_path):
                check_record(row)
                if (feat_dir / row["feature_file"]).exists():
                    done_ids.add(row["id"])
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output directory without manifest.json")

    feat_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_hf_model(model_path, dtype=dtype, device=args.device, local_files_only=True)
    extractor = StabilityExtractor(
        model,
        top_k=top_k,
        noise_alphas=alphas,
        tapped_layer_offsets=tapped_offsets,
        conflict_layer_offsets=conflict_offsets,
    )

    manifest = {
        "signature": signature,
        "settings": settings,
        "environment": collect_environment(),
        "tapped_layers": extractor.tapped_layers,
        "conflict_layers": extractor.conflict_layers,
        "count": len(records),
        "complete": False,
    }
    write_json(manifest_path, manifest)

    for rec in tqdm(records, desc="geomethods replay"):
        if rec["id"] in done_ids:
            continue
        channels = replay_trajectory(
            extractor,
            rec["prompt_token_ids"],
            rec["generated_token_ids"],
            chunk_size=chunk_size,
        )
        channels["newline_mask"] = _newline_mask(tokenizer, rec["generated_token_ids"]).astype(np.uint8)
        feat_name = f"{digest(rec['id'])}.npz"
        np.savez_compressed(feat_dir / feat_name, **channels)

        index_row = seal_record(
            {
                "id": rec["id"],
                "split": rec["split"],
                "error": bool(rec["error"]),
                "parsed_answer": rec["parsed_answer"],
                "stop_reason": rec["stop_reason"],
                "difficulty": rec["difficulty"],
                "length": int(rec["full_generated_len"]),
                "scored_len": int(len(rec["generated_token_ids"])),
                "source_hash": rec["source_hash"],
                "feature_file": feat_name,
            }
        )
        append_jsonl(index_path, index_row)

    manifest["complete"] = True
    write_json(manifest_path, manifest)
    print(f"Replay complete: {len(records)} records -> {out}")


def _extract_trajectory_scores(
    feat: dict[str, np.ndarray],
    *,
    low_h_thresh: float,
    frag_thresh_lap: float,
    frag_scale_lap: float,
    frag_thresh_conf: float,
    frag_scale_conf: float,
) -> dict[str, float]:
    """Convert [T] token channels into a dictionary of trajectory risk scores (higher = higher risk)."""
    h = feat["shannon_entropy"]
    nl = feat.get("newline_mask")
    nl_mask = nl.astype(bool) if nl is not None else None

    scores: dict[str, float] = {
        "length": float(len(h)),
        "shannon_entropy_mean": float(np.mean(h)),
        "shannon_entropy_top15": ema_top_p(h, top_frac=0.15),
        "shannon_drop": evidence_drop(feat["shannon_top20_neg"]),
        "sqrt_varentropy_w64": lowest_w64(feat["sqrt_varentropy"]),
        "sqrt_varentropy_top15": ema_top_p(feat["sqrt_varentropy"], top_frac=0.15),
        "neg_winner_logp_mean": float(-np.mean(feat["winner_logp"])),
        "neg_logit_margin_top15": ema_top_p(-feat["logit_margin"], top_frac=0.15),
        # Perspective 1: Polytope
        "neg_cone_min_margin_top15": ema_top_p(-feat["cone_min_margin"], top_frac=0.15),
        "neg_cone_min_margin_w64": lowest_w64(-feat["cone_min_margin"]),
        "cone_effective_dim_top15": ema_top_p(feat["cone_effective_dim"], top_frac=0.15),
        "cone_escape_prob_top15": ema_top_p(feat["cone_escape_prob"], top_frac=0.15),
        "cone_escape_prob_w64": lowest_w64(feat["cone_escape_prob"]),
        "top2_unembed_angle_mean": float(np.mean(feat["top2_unembed_angle"])),
        # Perspective 2: Entropy field
        "entropy_grad_norm_top15": ema_top_p(feat["entropy_grad_norm"], top_frac=0.15),
        "entropy_grad_norm_w64": lowest_w64(feat["entropy_grad_norm"]),
        "entropy_grad_norm_loru": loru_relative_rank(feat["entropy_grad_norm"]),
        "entropy_laplacian_pos_mean": float(np.mean(feat["entropy_laplacian_pos"])),
        "entropy_laplacian_pos_top15": ema_top_p(feat["entropy_laplacian_pos"], top_frac=0.15),
        "entropy_laplacian_pos_w64": lowest_w64(feat["entropy_laplacian_pos"]),
        "entropy_laplacian_pos_step": semantic_step_max(feat["entropy_laplacian_pos"], nl_mask),
        # Perspective 3: Randomized smoothing
        "smooth_entropy_drift_a10_top15": ema_top_p(feat["smooth_entropy_drift_a10"], top_frac=0.15),
        "smooth_kl_drift_a10_top15": ema_top_p(feat["smooth_kl_drift_a10"], top_frac=0.15),
        "smooth_kl_drift_a10_w64": lowest_w64(feat["smooth_kl_drift_a10"]),
        "neg_critical_alpha_top15": ema_top_p(-feat["critical_alpha_entropy"], top_frac=0.15),
        "neg_critical_alpha_w64": lowest_w64(-feat["critical_alpha_entropy"]),
    }

    # Perspective 4: Depth dynamics (if tapped layers present)
    if "cross_layer_js_mean" in feat:
        scores.update(
            {
                "cross_layer_js_mean": float(np.mean(feat["cross_layer_js_mean"])),
                "cross_layer_js_top15": ema_top_p(feat["cross_layer_js_mean"], top_frac=0.15),
                "late_entropy_collapse_top15": ema_top_p(feat["late_entropy_collapse_max"], top_frac=0.15),
                "winner_flip_count_mean": float(np.mean(feat["winner_flip_count"])),
                "settling_depth_mean": float(np.mean(feat["settling_depth_frac"])),
            }
        )
    if "attn_mlp_cosine_min" in feat:
        neg_cos = -feat["attn_mlp_cosine_min"]
        neg_cancel = -feat["attn_mlp_cancel_min"]
        scores.update(
            {
                "neg_attn_mlp_cosine_mean": float(np.mean(neg_cos)),
                "neg_attn_mlp_cosine_top15": ema_top_p(neg_cos, top_frac=0.15),
                "neg_attn_mlp_cancel_top15": ema_top_p(neg_cancel, top_frac=0.15),
                "neg_attn_mlp_cancel_w64": lowest_w64(neg_cancel),
            }
        )

    # Perspective 5: 2D Quadrant triage
    q_lap = compute_quadrant_scores(
        h,
        feat["entropy_laplacian_pos"],
        low_entropy_thresh=low_h_thresh,
        high_fragility_thresh=frag_thresh_lap,
        fragility_scale=frag_scale_lap,
    )
    for k, v in q_lap.items():
        scores[f"quad_lap_{k}"] = v

    if "attn_mlp_cancel_min" in feat:
        q_conf = compute_quadrant_scores(
            h,
            -feat["attn_mlp_cancel_min"],
            low_entropy_thresh=low_h_thresh,
            high_fragility_thresh=frag_thresh_conf,
            fragility_scale=frag_scale_conf,
        )
        for k, v in q_conf.items():
            scores[f"quad_conflict_{k}"] = v

    return scores


def cmd_analyze(args: argparse.Namespace) -> None:
    out = Path(args.output)
    index_rows = read_jsonl(out / "index.jsonl")
    for r in index_rows:
        check_record(r)

    feat_dir = out / "features"
    fit_rows = [r for r in index_rows if r["split"] == "fit"]
    test_rows = [r for r in index_rows if r["split"] == "test"]
    if not test_rows:
        raise ValueError("No test records found in index.jsonl")
    ref_rows = fit_rows if fit_rows else test_rows

    # Compute unlabeled reference quantiles (strictly no error labels used!)
    ref_h, ref_lap, ref_conf = [], [], []
    for r in ref_rows:
        with np.load(feat_dir / r["feature_file"]) as npz:
            ref_h.append(npz["shannon_entropy"])
            ref_lap.append(npz["entropy_laplacian_pos"])
            if "attn_mlp_cancel_min" in npz:
                ref_conf.append(-npz["attn_mlp_cancel_min"])

    all_h = np.concatenate(ref_h)
    all_lap = np.concatenate(ref_lap)
    low_h_thresh = float(np.quantile(all_h, 0.25))
    frag_thresh_lap = float(np.quantile(all_lap, 0.75))
    frag_scale_lap = float(np.std(all_lap) + 1e-6)

    if ref_conf:
        all_conf = np.concatenate(ref_conf)
        frag_thresh_conf = float(np.quantile(all_conf, 0.75))
        frag_scale_conf = float(np.std(all_conf) + 1e-6)
    else:
        frag_thresh_conf, frag_scale_conf = 0.0, 1.0

    def _collect_split(rows: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        per_metric: dict[str, list[float]] = {}
        y_err, lens, un_trunc, mean_wlp = [], [], [], []
        for r in rows:
            with np.load(feat_dir / r["feature_file"]) as npz:
                feats = {k: npz[k] for k in npz.files}
            sc = _extract_trajectory_scores(
                feats,
                low_h_thresh=low_h_thresh,
                frag_thresh_lap=frag_thresh_lap,
                frag_scale_lap=frag_scale_lap,
                frag_thresh_conf=frag_thresh_conf,
                frag_scale_conf=frag_scale_conf,
            )
            for k, v in sc.items():
                per_metric.setdefault(k, []).append(v)
            y_err.append(int(bool(r["error"])))
            lens.append(int(r["length"]))
            is_clean = (r.get("parsed_answer") is not None) and (r.get("stop_reason") != "max_new_tokens")
            un_trunc.append(is_clean)
            mean_wlp.append(float(np.mean(feats["winner_logp"])))
        return (
            {k: np.array(v, dtype=np.float64) for k, v in per_metric.items()},
            np.array(y_err, dtype=int),
            np.array(lens, dtype=int),
            np.array(un_trunc, dtype=bool),
            np.array(mean_wlp, dtype=np.float64),
        )

    ref_scores, _, _, _, ref_wlp = _collect_split(ref_rows)
    test_scores, y_test, len_test, untrunc_test, wlp_test = _collect_split(test_rows)

    # Add label-free percentile fusions and confidence-gated fusions
    test_scores["fusion_shannon_plus_varentropy_pct"] = percentile_rank_fusion(
        [test_scores["shannon_drop"], test_scores["sqrt_varentropy_top15"]],
        [ref_scores["shannon_drop"], ref_scores["sqrt_varentropy_top15"]],
    )
    test_scores["fusion_shannon_plus_lap_pct"] = percentile_rank_fusion(
        [test_scores["shannon_drop"], test_scores["entropy_laplacian_pos_top15"]],
        [ref_scores["shannon_drop"], ref_scores["entropy_laplacian_pos_top15"]],
    )
    test_scores["fusion_shannon_plus_smooth_kl_pct"] = percentile_rank_fusion(
        [test_scores["shannon_drop"], test_scores["smooth_kl_drift_a10_top15"]],
        [ref_scores["shannon_drop"], ref_scores["smooth_kl_drift_a10_top15"]],
    )
    if "cross_layer_js_mean" in test_scores:
        test_scores["gated_base_plus_js"] = confidence_gated_fusion(
            test_scores["fusion_shannon_plus_varentropy_pct"],
            test_scores["cross_layer_js_mean"],
            wlp_test,
            ref_scores["fusion_shannon_plus_varentropy_pct"]
            if "fusion_shannon_plus_varentropy_pct" in ref_scores
            else percentile_rank_fusion(
                [ref_scores["shannon_drop"], ref_scores["sqrt_varentropy_top15"]],
                [ref_scores["shannon_drop"], ref_scores["sqrt_varentropy_top15"]],
            ),
            ref_scores["cross_layer_js_mean"],
            ref_wlp,
        )
    if "neg_attn_mlp_cancel_top15" in test_scores:
        test_scores["fusion_shannon_plus_conflict_pct"] = percentile_rank_fusion(
            [test_scores["shannon_drop"], test_scores["neg_attn_mlp_cancel_top15"]],
            [ref_scores["shannon_drop"], ref_scores["neg_attn_mlp_cancel_top15"]],
        )

    report = build_full_report(
        y_test,
        test_scores,
        len_test,
        untrunc_test,
        wlp_test,
        reference_key="shannon_drop",
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    write_json(out / "report.json", report)

    # Export compact CSV table
    csv_path = out / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "all_auroc", "all_ap", "untrunc_auroc", "untrunc_ap", "q4_auroc", "q4_ap"])
        all_m = report["all"]["metrics"]
        un_m = report.get("untruncated_parseable", {}).get("metrics", {})
        q4_m = report.get("confidence_quartiles", {}).get("Q4", {}).get("metrics", {})
        for name in sorted(all_m):
            writer.writerow(
                [
                    name,
                    f"{all_m[name]['auroc']:.2f}",
                    f"{all_m[name]['ap']:.2f}",
                    f"{un_m.get(name, {}).get('auroc', float('nan')):.2f}",
                    f"{un_m.get(name, {}).get('ap', float('nan')):.2f}",
                    f"{q4_m.get(name, {}).get('auroc', float('nan')):.2f}",
                    f"{q4_m.get(name, {}).get('ap', float('nan')):.2f}",
                ]
            )
    print(f"Analysis saved -> {out / 'report.json'} & {csv_path}")


def cmd_test_time(args: argparse.Namespace) -> None:
    pools = read_json(args.pool)
    keys = tuple(args.risk_keys.split(","))
    result = evaluate_best_of_n(pools, risk_keys=keys, beta=args.beta)
    write_json(args.output, result)
    print(f"Test-Time evaluation saved -> {args.output}")


def cmd_cone_ablate(args: argparse.Namespace) -> None:
    from .cone_ablation import analyze_cone_ablation, run_cone_ablation_replay

    run_cone_ablation_replay(
        source=args.source,
        questions=args.questions,
        config=args.config,
        model_path=args.model,
        output=args.output,
        chunk=args.chunk,
        top_k=args.top_k,
        fit_limit=args.fit_limit,
        test_limit=args.test_limit,
        device=args.device,
        seed=args.seed,
    )
    if args.bootstrap > 0:
        analyze_cone_ablation(args.output, bootstrap=args.bootstrap, seed=args.seed)


def cmd_cone_analyze(args: argparse.Namespace) -> None:
    from .cone_ablation import analyze_cone_ablation

    analyze_cone_ablation(args.output, bootstrap=args.bootstrap, seed=args.seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geomethods", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("replay", help="Single-pass teacher-forced replay from OODmethod caches")
    p_rep.add_argument("--source", type=Path, required=True)
    p_rep.add_argument("--questions", type=Path, default=None)
    p_rep.add_argument("--config", type=Path, default=None)
    p_rep.add_argument("--model", type=Path, default=None)
    p_rep.add_argument("--output", type=Path, required=True)
    p_rep.add_argument("--chunk", type=int, default=None)
    p_rep.add_argument("--top-k", type=int, default=None)
    p_rep.add_argument("--fit-limit", type=int, default=None)
    p_rep.add_argument("--test-limit", type=int, default=None)
    p_rep.add_argument("--min-difficulty", type=float, default=None)
    p_rep.add_argument("--device", default="cuda")
    p_rep.add_argument("--seed", type=int, default=42)

    p_ana = sub.add_parser("analyze", help="CPU-only aggregation, 2D quadrant & evaluation")
    p_ana.add_argument("--output", type=Path, required=True)
    p_ana.add_argument("--bootstrap", type=int, default=1000)
    p_ana.add_argument("--seed", type=int, default=0)

    p_tt = sub.add_parser("test-time", help="Evaluate Weighted Best-of-N over candidate pools")
    p_tt.add_argument("--pool", type=Path, required=True)
    p_tt.add_argument("--risk-keys", required=True)
    p_tt.add_argument("--beta", type=float, default=2.0)
    p_tt.add_argument("--output", type=Path, required=True)

    p_ca = sub.add_parser("cone-ablate", help="Run hook-free P0 cone weight-vs-angle ablation replay")
    p_ca.add_argument("--source", type=Path, required=True)
    p_ca.add_argument("--questions", type=Path, default=None)
    p_ca.add_argument("--config", type=Path, default=None)
    p_ca.add_argument("--model", type=Path, default=None)
    p_ca.add_argument("--output", type=Path, required=True)
    p_ca.add_argument("--chunk", type=int, default=None)
    p_ca.add_argument("--top-k", type=int, default=None)
    p_ca.add_argument("--fit-limit", type=int, default=None)
    p_ca.add_argument("--test-limit", type=int, default=None)
    p_ca.add_argument("--device", default="cuda")
    p_ca.add_argument("--bootstrap", type=int, default=1000)
    p_ca.add_argument("--seed", type=int, default=42)

    p_can = sub.add_parser("cone-analyze", help="CPU-only P0 cone ablation statistical analysis")
    p_can.add_argument("--output", type=Path, required=True)
    p_can.add_argument("--bootstrap", type=int, default=1000)
    p_can.add_argument("--seed", type=int, default=0)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "replay":
        cmd_replay(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "test-time":
        cmd_test_time(args)
    elif args.command == "cone-ablate":
        cmd_cone_ablate(args)
    elif args.command == "cone-analyze":
        cmd_cone_analyze(args)


if __name__ == "__main__":
    main()
