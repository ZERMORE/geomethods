"""Zero-copy/zero-regeneration adapter for reading OODmethod generated caches."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from ..io import check_record, digest, file_hash, read_json, read_jsonl


def _infer_format(source_dir: Path) -> str:
    if (source_dir / "rows").is_dir() and (source_dir / "manifest.json").exists():
        return "full_math_rows"
    if (source_dir / "predictions.jsonl").exists() and (source_dir / "manifest.json").exists():
        return "ood_predictions"
    raise ValueError(f"Unrecognized OODmethod result directory: {source_dir}")


def _extract_difficulty(row: dict[str, Any]) -> float | None:
    if "difficulty" in row and row["difficulty"] is not None:
        return float(row["difficulty"])
    level = row.get("level")
    if isinstance(level, str) and level.startswith("Level "):
        return float(level.removeprefix("Level "))
    return None


def _normalize_row_record(row: dict[str, Any], fmt: str) -> dict[str, Any]:
    if fmt == "full_math_rows":
        check_record(row)
        token_scores = row.get("token_scores") or []
        answer_ids = list(row["generated_token_ids"])
        # Verify alignment if token_scores exists
        if token_scores:
            expected = [(i, tok) for i, tok in enumerate(answer_ids[: len(token_scores)])]
            actual = [(t["position"], t["token_id"]) for t in token_scores]
            if actual != expected:
                raise ValueError(f"Token alignment mismatch in OODmethod row: {row.get('id')}")
        scored_len = len(token_scores) if token_scores else len(answer_ids)
        return {
            "id": str(row["id"]),
            "split": row.get("split", "test"),
            "question": row["question"],
            "question_hash": row.get("question_hash") or digest(" ".join(row["question"].split())),
            "prompt_token_ids": list(row["prompt_token_ids"]),
            "generated_token_ids": answer_ids[:scored_len],
            "full_generated_len": len(answer_ids),
            "error": row["error"],
            "parsed_answer": row.get("parsed_answer"),
            "grade_status": row.get("grade_status"),
            "stop_reason": row.get("stop_reason"),
            "response": row.get("response", ""),
            "difficulty": _extract_difficulty(row),
            "source_hash": row.get("record_hash") or digest(row),
        }

    # Legacy ood_predictions format
    is_correct = row["is_correct"]
    error = None if is_correct is None else (not bool(is_correct))
    return {
        "id": str(row["sample_id"]),
        "split": row.get("split", "test"),
        "question": row["question"],
        "question_hash": digest(" ".join(row["question"].split())),
        "prompt_token_ids": list(row["prompt_token_ids"]),
        "generated_token_ids": list(row["generated_token_ids"]),
        "full_generated_len": len(row["generated_token_ids"]),
        "error": error,
        "parsed_answer": row.get("parsed_answer"),
        "grade_status": row.get("grade_status"),
        "stop_reason": row.get("stop_reason"),
        "response": row.get("response", ""),
        "difficulty": None,
        "source_hash": digest(row),
    }


def load_oodmethod_source(
    source_dir: str | Path,
    questions_dir: str | Path | None = None,
    *,
    splits: tuple[str, ...] = ("fit", "test"),
    fit_limit: int | None = None,
    test_limit: int | None = None,
    min_difficulty: float | None = None,
    seed: int = 42,
    include_ungraded: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load verified records from an OODmethod output directory without regenerating."""
    src = Path(source_dir)
    fmt = _infer_format(src)
    manifest = read_json(src / "manifest.json")

    if fmt == "full_math_rows":
        if questions_dir is not None:
            q_dir = Path(questions_dir)
            q_file = q_dir / "questions.json"
            sample_meta = manifest.get("settings", {}).get("sample", {})
            if "questions_sha256" in sample_meta and file_hash(q_file) != sample_meta["questions_sha256"]:
                raise ValueError("questions.json SHA-256 does not match OODmethod manifest")
            questions = read_json(q_file)
            ordered_ids = [q["id"] for q in questions]
        else:
            row_files = sorted((src / "rows").glob("*.json"))
            ordered_ids = None

        raw_records: list[dict[str, Any]] = []
        if ordered_ids is not None:
            for qid in ordered_ids:
                row_path = src / "rows" / f"{digest(qid)}.json"
                if not row_path.exists():
                    continue
                raw_records.append(_normalize_row_record(read_json(row_path), fmt))
        else:
            for row_path in row_files:
                raw_records.append(_normalize_row_record(read_json(row_path), fmt))
    else:
        raw_records = [_normalize_row_record(r, fmt) for r in read_jsonl(src / "predictions.jsonl")]

    # Deterministic selection by question_hash
    limits = {"fit": fit_limit, "test": test_limit}
    counts: Counter[str] = Counter()
    seen_qhash: set[str] = set()
    selected: list[dict[str, Any]] = []

    for rec in sorted(raw_records, key=lambda r: digest([seed, r["question_hash"]])):
        split = rec["split"]
        if split not in splits:
            continue
        if not include_ungraded and rec["error"] is None:
            continue
        if not rec["prompt_token_ids"] or not rec["generated_token_ids"]:
            continue
        if min_difficulty is not None:
            if rec["difficulty"] is None or rec["difficulty"] < min_difficulty:
                continue
        if rec["question_hash"] in seen_qhash:
            continue
        lim = limits.get(split)
        if lim is not None and counts[split] >= lim:
            continue
        seen_qhash.add(rec["question_hash"])
        counts[split] += 1
        selected.append(rec)

    meta = {
        "source_dir": str(src.resolve()),
        "source_format": fmt,
        "source_signature": manifest.get("signature"),
        "model": manifest.get("settings", {}).get("model") or manifest.get("config", {}).get("model"),
        "counts": dict(counts),
    }
    return meta, selected


def iter_oodmethod_records(source_dir: str | Path, **kwargs: Any) -> Iterator[dict[str, Any]]:
    _, records = load_oodmethod_source(source_dir, **kwargs)
    yield from records
