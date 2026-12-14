#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

phase="${1:-help}"
model="${2:-qwen3}"
task="${3:-math}"

data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
src_root="${OOD_SOURCE_ROOT:-$data/results/OODmethod/full-math-fisher-v1}"
q_root="${OOD_QUESTIONS_ROOT:-$data/datasets/full-math-fisher-v1}"
out_root="${GEOM_RESULTS_ROOT:-$data/results/geomethods}"

case "$model/$task" in
  qwen3/math)
    cfg="configs/qwen3_math.json"
    ckpt="${QWEN3_MODEL_PATH:-}"
    src="$src_root/qwen3-math"
    qdir="$q_root/math"
    ;;
  qwen25/math)
    cfg="configs/qwen25_math.json"
    ckpt="${QWEN25_MODEL_PATH:-}"
    src="$src_root/qwen25-math"
    qdir="$q_root/math"
    ;;
  qwen3/omni)
    cfg="configs/qwen3_omni.json"
    ckpt="${QWEN3_MODEL_PATH:-}"
    src="$src_root/qwen3-omni"
    qdir="$q_root/omni"
    ;;
  llama31/math)
    cfg="configs/llama31_math.json"
    ckpt="${LLAMA31_MODEL_PATH:-}"
    src="$src_root/llama31-math"
    qdir="$q_root/math"
    ;;
  *)
    echo "Supported model/task: qwen3 math, qwen25 math, qwen3 omni, llama31 math" >&2
    exit 2
    ;;
esac

case "$phase" in
  smoke)
    out="$out_root/${model}_${task}_smoke"
    limits=(--fit-limit "${SMOKE_FIT:-4}" --test-limit "${SMOKE_TEST:-8}")
    ;;
  pilot)
    out="$out_root/${model}_${task}_pilot"
    limits=(--fit-limit "${PILOT_FIT:-120}" --test-limit "${PILOT_TEST:-240}")
    ;;
  full)
    out="$out_root/${model}_${task}_full"
    limits=()
    ;;
  analyze)
    sub="${4:-full}"
    out="$out_root/${model}_${task}_${sub}"
    exec python -m geomethods analyze --output "$out" --bootstrap "${BOOTSTRAP:-1000}"
    ;;
  *)
    echo "Usage: bash scripts/run_replay_reuse.sh {smoke|pilot|full|analyze} {qwen3|qwen25|llama31} {math|omni} [smoke|pilot|full]" >&2
    exit 2
    ;;
esac

mkdir -p "$out_root"
exec 9>"$out.lock"
flock -n 9 || { echo "Output already locked: $out" >&2; exit 1; }

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

model_args=()
if [[ -n "$ckpt" ]]; then
  model_args=(--model "$ckpt")
fi
q_args=()
if [[ -f "$qdir/questions.json" ]]; then
  q_args=(--questions "$qdir")
fi

extra=()
if [[ "${CONE_ONLY:-0}" == 1 ]]; then
  extra+=(--cone-only)
fi
python -u -m geomethods replay "${extra[@]}" \
  --source "$src" \
  "${q_args[@]}" \
  --config "$cfg" \
  --output "$out" \
  --device "${DEVICE:-cuda}" \
  "${limits[@]}" "${model_args[@]}"

if [[ "${CONE_ONLY:-0}" == 1 ]]; then
  exit 0
fi
boot="${BOOTSTRAP:-1000}"
if [[ "$phase" == smoke ]]; then
  boot=0
fi
exec python -m geomethods analyze --output "$out" --bootstrap "$boot"
