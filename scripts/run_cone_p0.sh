#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
log_dir=/home/wxh/wdl/data/logs/geomethods
export GEOM_RESULTS_ROOT=/home/wxh/wdl/data/results/geomethods/cone_p0_v1
export CONE_ONLY=1 PYTHONUNBUFFERED=1
mkdir -p "$log_dir" "$GEOM_RESULTS_ROOT"
exec >>"$log_dir/cone_p0.log" 2>&1
exec 8>"$GEOM_RESULTS_ROOT/run.lock"
flock -n 8 || { echo "Cone P0 is already running"; exit 1; }
trap 'echo "[$(date -Is)] Cone P0 exit=$?"' EXIT
echo "[$(date -Is)] Starting Cone P0 pid=$$"
for pair in qwen3/math qwen25/math qwen3/omni; do
  echo "[$(date -Is)] Replaying $pair"
  bash scripts/run_replay_reuse.sh full "${pair%/*}" "${pair#*/}"
done
echo "[$(date -Is)] Starting paired bootstrap"
python -m scripts.cone_p0 "$GEOM_RESULTS_ROOT" --out "$GEOM_RESULTS_ROOT/analysis" --boot 3000
