"""P0 Diagnostic: Cone weight-vs-angle decomposition, null controls, and conditional independence tests."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .adapters import load_oodmethod_source
from .engine import _new_cache, load_hf_model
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
from .metrics import compute_baselines, compute_cone_ablation
from .scoring.aggregation import ema_top_p, evidence_drop, lowest_w64
from .scoring.evaluation import compute_metrics, paired_bootstrap_delta
from .scoring.quadrant import percentile_rank_fusion

ABLATION_CHANNELS: tuple[str, ...] = (
    "cone_effective_dim",
    "cone_effective_dim_norm",
    "cone_weight_pr",
    "cone_null_pr",
    "cone_prob_only_pr",
    "cone_prob_only_null_pr",
    "cone_uniform_angle_pr",
    "cone_shuffled_normal_pr",
    "cone_random_angle_pr",
    "cone_angle_diversity",
    "cone_angle_overlap",
    "neg_cone_min_margin",
    "sqrt_varentropy",
    "shannon_entropy",
    "neg_logit_margin",
)


class ConeAblationExtractor:
    """Hook-free single-pass extractor for P0 cone weight-vs-angle ablation channels."""

    def __init__(self, model: Any, *, top_k: int = 20, seed: int = 42) -> None:
        self.model = model
        self.decoder = model.model
        self.head = model.get_output_embeddings()
        self.weight = self.head.weight.detach()
        self.top_k = min(top_k, int(self.weight.shape[0]))
        self.seed = seed

    @torch.inference_mode()
    def score_batch(self, logits_final: torch.Tensor, token_ids: torch.Tensor | None = None) -> dict[str, np.ndarray]:
        logits_f = logits_final.float()
        probs_final = logits_f.log_softmax(dim=-1).exp()
        res = compute_baselines(logits_f, token_ids=token_ids, top_k=self.top_k)

        top_logits, top_idx = logits_f.topk(self.top_k, dim=-1)
        top_probs = probs_final.gather(-1, top_idx)
        top_weights = self.weight[top_idx]
        res.update(compute_cone_ablation(top_logits, top_probs, top_weights, seed=self.seed))
        return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in res.items()}


@torch.inference_mode()
def replay_cone_trajectory(
    extractor: ConeAblationExtractor,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
    *,
    chunk_size: int = 32,
) -> dict[str, np.ndarray]:
    """Hook-free chunked teacher-forced replay returning [T] cone ablation arrays."""
    if not prompt_token_ids or not generated_token_ids:
        raise ValueError("Empty prompt or generated sequence")

    device = extractor.weight.device
    seq = list(prompt_token_ids) + list(generated_token_ids[:-1])
    first_gen_pos = len(prompt_token_ids) - 1

    chunks_out: list[dict[str, np.ndarray]] = []
    cache = _new_cache()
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
            z_slice = out.last_hidden_state[0, take_start:]
            logits_slice = extractor.head(z_slice)
            gen_start = (start + take_start) - first_gen_pos
            gen_end = gen_start + z_slice.shape[0]
            tok_tensor = torch.tensor(generated_token_ids[gen_start:gen_end], device=device, dtype=torch.long)
            chunks_out.append(extractor.score_batch(logits_slice, token_ids=tok_tensor))
        del out

    keys = list(chunks_out[0].keys())
    merged = {k: np.concatenate([c[k] for c in chunks_out], axis=0) for k in keys}
    expected_len = len(generated_token_ids)
    for k, arr in merged.items():
        if len(arr) != expected_len or not np.isfinite(arr).all():
            raise ValueError(f"Channel {k} misaligned or nonfinite (len={len(arr)} vs {expected_len})")
    return merged


def run_cone_ablation_replay(
    *,
    source: Path,
    questions: Path | None,
    config: Path | None,
    model_path: Path | None,
    output: Path,
    chunk: int | None = None,
    top_k: int | None = None,
    fit_limit: int | None = None,
    test_limit: int | None = None,
    device: str = "cuda",
    seed: int = 42,
) -> None:
    """Run GPU replay extracting lightweight P0 cone ablation features."""
    from tqdm import tqdm

    cfg = read_json(config) if config else {}
    src, out = check_independent_output(source, output)
    meta, records = load_oodmethod_source(
        src,
        questions_dir=questions,
        splits=("fit", "test"),
        fit_limit=fit_limit,
        test_limit=test_limit,
        seed=seed,
    )
    if not records:
        raise ValueError("No eligible records found to replay")

    ckpt = model_path or meta["model"]
    if not ckpt:
        raise ValueError("Model path must be provided via --model or source manifest")

    use_top_k = top_k or cfg.get("top_k", 20)
    use_chunk = chunk or cfg.get("chunk_size", 32)
    dtype = cfg.get("dtype", "bfloat16")

    settings = {
        "mode": "cone_ablation_p0",
        "source": meta,
        "model_path": str(Path(ckpt).resolve()),
        "top_k": use_top_k,
        "chunk_size": use_chunk,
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
            raise ValueError("Existing cone-ablation directory has mismatched settings")
        if index_path.exists():
            for row in read_jsonl(index_path):
                check_record(row)
                if (feat_dir / row["feature_file"]).exists():
                    done_ids.add(row["id"])
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output directory without manifest.json")

    feat_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load_hf_model(ckpt, dtype=dtype, device=device, local_files_only=True)
    extractor = ConeAblationExtractor(model, top_k=use_top_k, seed=seed)
    write_json(
        manifest_path,
        {"signature": signature, "settings": settings, "environment": collect_environment(), "count": len(records), "complete": False},
    )

    for rec in tqdm(records, desc="cone ablation P0"):
        if rec["id"] in done_ids:
            continue
        channels = replay_cone_trajectory(
            extractor,
            rec["prompt_token_ids"],
            rec["generated_token_ids"],
            chunk_size=use_chunk,
        )
        feat_name = f"{digest(rec['id'])}.npz"
        np.savez_compressed(feat_dir / feat_name, **channels)
        row = seal_record(
            {
                "id": rec["id"],
                "split": rec["split"],
                "error": bool(rec["error"]),
                "parsed_answer": rec["parsed_answer"],
                "stop_reason": rec["stop_reason"],
                "difficulty": rec["difficulty"],
                "length": int(rec["full_generated_len"]),
                "source_hash": rec["source_hash"],
                "feature_file": feat_name,
            }
        )
        append_jsonl(index_path, row)

    manifest = read_json(manifest_path)
    manifest["complete"] = True
    write_json(manifest_path, manifest)
    print(f"Cone ablation replay complete: {len(records)} records -> {out}")


def _aggregate_channel(seq: np.ndarray, agg: str) -> float:
    if agg == "mean":
        return float(np.mean(seq))
    if agg == "w64":
        return lowest_w64(seq, width=64)
    if agg == "top05":
        return ema_top_p(seq, top_frac=0.05)
    if agg == "top15":
        return ema_top_p(seq, top_frac=0.15)
    if agg == "top30":
        return ema_top_p(seq, top_frac=0.30)
    raise ValueError(f"Unknown aggregator: {agg}")


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    rho, _ = spearmanr(x, y)
    return float(rho)


def _wald_logistic(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    """Fit standardized logistic regression and return coefficients + Wald z/p for each feature."""
    if len(np.unique(y)) < 2 or len(y) < 20:
        return {"error": "Insufficient class variation"}
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=10.0, max_iter=1000, solver="lbfgs")
    clf.fit(Xs, y)
    probs = np.clip(clf.predict_proba(Xs)[:, 1], 1e-7, 1.0 - 1e-7)
    w_var = probs * (1.0 - probs)
    Xd = np.column_stack([np.ones(len(Xs)), Xs])
    hess = (Xd.T * w_var) @ Xd + 1e-6 * np.eye(Xd.shape[1])
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov)[1:])
    coefs = clf.coef_[0]
    out: dict[str, Any] = {}
    for idx, name in enumerate(feature_names):
        z_val = float(coefs[idx] / max(se[idx], 1e-12))
        p_val = float(math.erfc(abs(z_val) / math.sqrt(2.0)))
        out[name] = {"beta": float(coefs[idx]), "se": float(se[idx]), "z": z_val, "p": p_val}
    return out


def _cv_nested_models(
    y: np.ndarray,
    features: dict[str, np.ndarray],
    *,
    agg: str,
    n_splits: int = 5,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run nested 5-fold CV logistic models testing incremental value of D_w and angle residual."""
    if len(np.unique(y)) < 2 or min(int((y == 0).sum()), int((y == 1).sum())) < n_splits:
        return {"skipped": True, "n": int(len(y)), "n_errors": int(y.sum())}

    ctrl_names = [
        f"shannon_entropy_{agg}",
        f"sqrt_varentropy_{agg}",
        "neg_winner_logp_mean",
        f"neg_logit_margin_{agg}",
        "log_length",
    ]
    groups = {
        "M0_controls": ctrl_names,
        "M1_plus_weight_pr": ctrl_names + [f"cone_weight_pr_{agg}"],
        "M2_plus_angle_div": ctrl_names + [f"cone_weight_pr_{agg}", f"cone_angle_diversity_{agg}"],
        "M3_plus_exact_cone": ctrl_names + [f"cone_effective_dim_norm_{agg}"],
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {"n": int(len(y)), "n_errors": int(y.sum())}

    for m_name, cols in groups.items():
        X = np.column_stack([features[c] for c in cols])
        preds = np.zeros(len(y), dtype=np.float64)
        for tr, va in skf.split(X, y):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr])
            X_va = scaler.transform(X[va])
            clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
            clf.fit(X_tr, y[tr])
            preds[va] = clf.predict_proba(X_va)[:, 1]
        oof_preds[m_name] = preds
        m = compute_metrics(y, preds)
        m["logloss"] = float(log_loss(y, np.clip(preds, 1e-7, 1.0 - 1e-7)))
        summary[m_name] = m

    summary["M2_vs_M1_delta"] = paired_bootstrap_delta(
        y, oof_preds["M2_plus_angle_div"], oof_preds["M1_plus_weight_pr"], n_boot=n_boot, seed=seed
    )
    summary["M3_vs_M0_delta"] = paired_bootstrap_delta(
        y, oof_preds["M3_plus_exact_cone"], oof_preds["M0_controls"], n_boot=n_boot, seed=seed
    )
    X_m2 = np.column_stack([features[c] for c in groups["M2_plus_angle_div"]])
    summary["M2_wald_full"] = _wald_logistic(X_m2, y, groups["M2_plus_angle_div"])
    return summary


def analyze_cone_ablation(
    output: Path,
    *,
    bootstrap: int = 1000,
    seed: int = 0,
    aggs: tuple[str, ...] = ("top15", "w64", "mean", "top05", "top30"),
) -> dict[str, Any]:
    """Run all P0 cone weight-vs-angle diagnostics and save JSON + Markdown summary."""
    out = Path(output)
    index_rows = read_jsonl(out / "index.jsonl")
    for r in index_rows:
        check_record(r)
    feat_dir = out / "features"

    fit_rows = [r for r in index_rows if r["split"] == "fit"]
    test_rows = [r for r in index_rows if r["split"] == "test"]
    if not test_rows:
        raise ValueError("No test rows found in index.jsonl")
    ref_rows = fit_rows if fit_rows else test_rows

    def _collect(rows: list[dict[str, Any]], collect_tokens: bool = False):
        scores: dict[str, list[float]] = {
            "length": [],
            "log_length": [],
            "shannon_drop": [],
            "neg_winner_logp_mean": [],
            "underflow_frac": [],
            "mean_cos_avg": [],
            "weighted_cos_sq_avg": [],
        }
        for ch in ABLATION_CHANNELS:
            for agg in aggs:
                scores[f"{ch}_{agg}"] = []

        y_err, clean, mean_wlp = [], [], []
        tok_buf: dict[str, list[np.ndarray]] = {
            "cone_effective_dim": [],
            "cone_effective_dim_norm": [],
            "cone_weight_pr": [],
            "cone_null_pr": [],
            "cone_prob_only_pr": [],
            "cone_angle_diversity": [],
            "cone_underflow_flag": [],
            "cone_mean_cos": [],
            "cone_weighted_cos_sq": [],
            "sqrt_varentropy": [],
            "shannon_entropy": [],
        }
        tok_err_flag: list[bool] = []

        for r in rows:
            with np.load(feat_dir / r["feature_file"]) as npz:
                data = {k: npz[k] for k in npz.files}
            is_clean = (r.get("parsed_answer") is not None) and (r.get("stop_reason") != "max_new_tokens")
            err_val = int(bool(r["error"]))

            scores["length"].append(float(r["length"]))
            scores["log_length"].append(math.log1p(float(r["length"])))
            scores["shannon_drop"].append(evidence_drop(data["shannon_top20_neg"]))
            scores["neg_winner_logp_mean"].append(float(-np.mean(data["winner_logp"])))
            scores["underflow_frac"].append(float(np.mean(data["cone_underflow_flag"])))
            scores["mean_cos_avg"].append(float(np.mean(data["cone_mean_cos"])))
            scores["weighted_cos_sq_avg"].append(float(np.mean(data["cone_weighted_cos_sq"])))

            for ch in ABLATION_CHANNELS:
                raw_ch = -data["cone_min_margin"] if ch == "neg_cone_min_margin" else (-data["logit_margin"] if ch == "neg_logit_margin" else data[ch])
                for agg in aggs:
                    scores[f"{ch}_{agg}"].append(_aggregate_channel(raw_ch, agg))

            y_err.append(err_val)
            clean.append(is_clean)
            mean_wlp.append(float(np.mean(data["winner_logp"])))

            if collect_tokens and is_clean:
                for tk in tok_buf:
                    tok_buf[tk].append(data[tk])
                tok_err_flag.append(bool(err_val))

        arr_scores = {k: np.array(v, dtype=np.float64) for k, v in scores.items()}
        tok_out = None
        if collect_tokens and tok_buf["cone_effective_dim"]:
            tok_out = {k: np.concatenate(v) for k, v in tok_buf.items()}
            tok_err_mask = np.concatenate([np.full(len(arr), e, dtype=bool) for arr, e in zip(tok_buf["cone_underflow_flag"], tok_err_flag)])
            tok_out["is_error_traj"] = tok_err_mask
        return arr_scores, np.array(y_err, dtype=int), np.array(clean, dtype=bool), np.array(mean_wlp, dtype=np.float64), tok_out

    ref_scores, _, _, _, _ = _collect(ref_rows, collect_tokens=False)
    test_scores, y_test, clean_mask, wlp_test, tok_clean = _collect(test_rows, collect_tokens=True)

    # Label-free percentile fusions with shannon_drop for key w64 & top15 ablation controls
    fusion_bases = [
        "sqrt_varentropy",
        "cone_effective_dim",
        "cone_effective_dim_norm",
        "cone_weight_pr",
        "cone_null_pr",
        "cone_prob_only_pr",
        "cone_shuffled_normal_pr",
        "cone_angle_diversity",
    ]
    for agg in ("top15", "w64"):
        for ch in fusion_bases:
            key = f"{ch}_{agg}"
            fkey = f"sd+{key}"
            test_scores[fkey] = percentile_rank_fusion([test_scores["shannon_drop"], test_scores[key]], [ref_scores["shannon_drop"], ref_scores[key]])

    # Define evaluation slices
    c_wlp = wlp_test[clean_mask]
    q4_edge = float(np.quantile(c_wlp, 0.75)) if len(c_wlp) >= 4 else 0.0
    slices = {
        "ALL": np.ones(len(y_test), dtype=bool),
        "CLEAN": clean_mask,
        "CLEAN_GE1024": clean_mask & (test_scores["length"] >= 1024),
        "CLEAN_Q4": clean_mask & (wlp_test >= q4_edge),
    }

    report: dict[str, Any] = {"slices": {}, "paired_comparisons": {}, "correlations": {}, "geometry_diagnostics": {}, "conditional_independence": {}}

    for s_name, mask in slices.items():
        ys = y_test[mask]
        s_entry: dict[str, Any] = {"n": int(len(ys)), "n_errors": int(ys.sum()), "metrics": {}}
        if len(np.unique(ys)) >= 2:
            for m_key, vals in sorted(test_scores.items()):
                s_entry["metrics"][m_key] = compute_metrics(ys, vals[mask])
        report["slices"][s_name] = s_entry

    # Paired bootstrap comparisons on CLEAN & CLEAN_GE1024
    for s_name in ("CLEAN", "CLEAN_GE1024"):
        mask = slices[s_name]
        ys = y_test[mask]
        if len(np.unique(ys)) < 2:
            continue
        p_out: dict[str, Any] = {}
        for agg in ("top15", "w64"):
            pairs = [
                (f"cone_effective_dim_{agg}", f"cone_weight_pr_{agg}"),
                (f"cone_effective_dim_norm_{agg}", f"cone_weight_pr_{agg}"),
                (f"cone_effective_dim_norm_{agg}", f"cone_null_pr_{agg}"),
                (f"cone_effective_dim_norm_{agg}", f"cone_shuffled_normal_pr_{agg}"),
                (f"cone_effective_dim_norm_{agg}", f"sqrt_varentropy_{agg}"),
                (f"cone_weight_pr_{agg}", f"cone_prob_only_pr_{agg}"),
                (f"cone_angle_diversity_{agg}", f"cone_weight_pr_{agg}"),
                (f"sd+cone_effective_dim_norm_{agg}", f"sd+cone_weight_pr_{agg}"),
                (f"sd+cone_effective_dim_norm_{agg}", f"sd+sqrt_varentropy_{agg}"),
            ]
            for a_k, b_k in pairs:
                p_out[f"{a_k}__vs__{b_k}"] = paired_bootstrap_delta(
                    ys, test_scores[a_k][mask], test_scores[b_k][mask], n_boot=bootstrap, seed=seed
                )
        report["paired_comparisons"][s_name] = p_out

    # Correlations (token-level & sequence-level on CLEAN)
    cm = clean_mask
    seq_corr: dict[str, dict[str, float]] = {}
    for agg in ("top15", "w64"):
        targets = [f"cone_effective_dim_{agg}", f"cone_effective_dim_norm_{agg}"]
        refs = [f"cone_weight_pr_{agg}", f"cone_null_pr_{agg}", f"cone_prob_only_pr_{agg}", f"cone_shuffled_normal_pr_{agg}", f"sqrt_varentropy_{agg}", f"shannon_entropy_{agg}"]
        seq_corr[agg] = {f"{t}__vs__{r}": _safe_spearman(test_scores[t][cm], test_scores[r][cm]) for t in targets for r in refs}
    report["correlations"]["sequence_clean"] = seq_corr

    if tok_clean is not None:
        tok_corr = {}
        for t in ("cone_effective_dim", "cone_effective_dim_norm"):
            for r in ("cone_weight_pr", "cone_null_pr", "cone_prob_only_pr", "sqrt_varentropy", "shannon_entropy"):
                tok_corr[f"{t}__vs__{r}"] = _safe_spearman(tok_clean[t], tok_clean[r])
        report["correlations"]["token_clean"] = tok_corr

        uf = tok_clean["cone_underflow_flag"]
        err_t = tok_clean["is_error_traj"]
        mc = tok_clean["cone_mean_cos"]
        wcs = tok_clean["cone_weighted_cos_sq"]
        report["geometry_diagnostics"] = {
            "n_clean_tokens": int(len(uf)),
            "underflow_rate_all": float(np.mean(uf)),
            "underflow_rate_correct": float(np.mean(uf[~err_t])) if np.any(~err_t) else float("nan"),
            "underflow_rate_error": float(np.mean(uf[err_t])) if np.any(err_t) else float("nan"),
            "mean_cos_stats": {
                "mean": float(np.mean(mc)),
                "p10": float(np.quantile(mc, 0.10)),
                "median": float(np.quantile(mc, 0.50)),
                "p90": float(np.quantile(mc, 0.90)),
            },
            "weighted_cos_sq_stats": {
                "mean": float(np.mean(wcs)),
                "p10": float(np.quantile(wcs, 0.10)),
                "median": float(np.quantile(wcs, 0.50)),
                "p90": float(np.quantile(wcs, 0.90)),
            },
        }

    # Conditional independence tests on CLEAN & CLEAN_GE1024
    for s_name in ("CLEAN", "CLEAN_GE1024"):
        mask = slices[s_name]
        ys = y_test[mask]
        sub_feat = {k: v[mask] for k, v in test_scores.items()}
        report["conditional_independence"][s_name] = {
            agg: _cv_nested_models(ys, sub_feat, agg=agg, n_boot=bootstrap, seed=seed) for agg in ("top15", "w64")
        }

    write_json(out / "cone_ablation_report.json", report)

    # Render concise Markdown report
    lines = ["# P0 Cone Weight-vs-Angle Ablation Report", ""]
    gd = report.get("geometry_diagnostics", {})
    if gd:
        lines.append(
            f"- Clean tokens: `{gd['n_clean_tokens']}` | `tr_g2<=1e-16` trigger rate: `{gd['underflow_rate_all']*100:.2f}%` "
            f"(correct `{gd['underflow_rate_correct']*100:.2f}%` vs error `{gd['underflow_rate_error']*100:.2f}%`)"
        )
        mc_s, wc_s = gd["mean_cos_stats"], gd["weighted_cos_sq_stats"]
        lines.append(
            f"- Pairwise normal cosine (null=0.50): mean `{mc_s['mean']:.3f}`, median `{mc_s['median']:.3f}` [{mc_s['p10']:.3f}, {mc_s['p90']:.3f}]"
        )
        lines.append(
            f"- Weighted cos^2 (null=0.25): mean `{wc_s['mean']:.3f}`, median `{wc_s['median']:.3f}` [{wc_s['p10']:.3f}, {wc_s['p90']:.3f}]"
        )
    lines.append("")
    lines.append("## Ablation Metrics (Top-15% vs w64 on CLEAN & CLEAN_GE1024)")
    lines.append("| Signal | CLEAN top15 | CLEAN w64 | >=1024 top15 | >=1024 w64 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    c_m = report["slices"]["CLEAN"]["metrics"]
    l_m = report["slices"]["CLEAN_GE1024"]["metrics"]
    for ch in ABLATION_CHANNELS:
        def _fmt(d, k):
            m = d.get(k)
            return f"{m['auroc']:.2f}/{m['ap']:.2f}" if m else "—"
        lines.append(f"| `{ch}` | {_fmt(c_m, ch+'_top15')} | {_fmt(c_m, ch+'_w64')} | {_fmt(l_m, ch+'_top15')} | {_fmt(l_m, ch+'_w64')} |")

    summary_md = "\n".join(lines) + "\n"
    (out / "cone_ablation_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"Cone ablation analysis saved -> {out / 'cone_ablation_report.json'} & {out / 'cone_ablation_summary.md'}")
    return report
