#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "ProcessBench evaluation helper: run pytest or custom python driver using geomethods.scoring.processbench"
python -c "import geomethods.scoring.processbench as pb; print('ProcessBench module ready:', pb.__file__)"
