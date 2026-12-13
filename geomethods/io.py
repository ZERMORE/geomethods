"""Auditable experiment I/O, hashing, atomic writes, and environment capture."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_hash(path: str | Path) -> str:
    """Streamed SHA-256 hash of a file."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    """Atomic JSON write with NaN/Inf protection."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(dest)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def seal_record(row: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in row.items() if k != "record_hash"}
    return {**clean, "record_hash": digest(clean)}


def check_record(row: dict[str, Any]) -> None:
    expected = digest({k: v for k, v in row.items() if k != "record_hash"})
    if row.get("record_hash") != expected:
        raise ValueError(f"Record integrity check failed for {row.get('id', 'unknown')}")


def check_independent_output(source: str | Path, output: str | Path) -> tuple[Path, Path]:
    src = Path(source).resolve()
    out = Path(output).resolve()
    if src == out or src in out.parents or out in src.parents:
        raise ValueError("Output directory must be independent from source directory")
    return src, out


def collect_environment() -> dict[str, Any]:
    import numpy
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
    }
