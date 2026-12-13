"""Dataset loaders and minimal answer extraction helpers."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..io import digest


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} span handling nested braces."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : pos].strip()
    return None


def normalize_math_answer(ans: str | None) -> str | None:
    if ans is None:
        return None
    cleaned = re.sub(r"\s+", "", ans.strip())
    if cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
        cleaned = cleaned[1:-1]
    return cleaned or None


def load_processbench(
    path: str | Path,
    *,
    subsets: tuple[str, ...] = ("gsm8k", "math", "olympiadbench", "omnimath"),
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load ProcessBench JSON/JSONL records with step boundaries and first-error labels."""
    src = Path(path)
    records: list[dict[str, Any]] = []
    if src.is_dir():
        files = [src / f"{name}.json" for name in subsets if (src / f"{name}.json").exists()]
        if not files:
            files = sorted(src.glob("*.jsonl")) + sorted(src.glob("*.json"))
    else:
        files = [src]

    for fpath in files:
        if fpath.suffix == ".jsonl":
            rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            loaded = json.loads(fpath.read_text(encoding="utf-8"))
            rows = loaded if isinstance(loaded, list) else [loaded]
        for idx, row in enumerate(rows):
            steps = row.get("steps") or []
            label = int(row.get("label", -1))
            records.append(
                {
                    "id": str(row.get("id", f"{fpath.stem}:{idx}")),
                    "subset": row.get("generator") or fpath.stem,
                    "problem": row.get("problem", ""),
                    "steps": list(steps),
                    "first_error_step": None if label < 0 else label,
                    "error": label >= 0,
                    "question_hash": digest(" ".join(str(row.get("problem", "")).split())),
                }
            )
            if limit is not None and len(records) >= limit:
                return records
    return records
