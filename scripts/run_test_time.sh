#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

pool="${1:?Usage: bash scripts/run_test_time.sh <pool.json> <out.json>}"
out="${2:?Usage: bash scripts/run_test_time.sh <pool.json> <out.json>}"
keys="${RISK_KEYS:-shannon_drop,sqrt_varentropy_top15,entropy_laplacian_pos_top15,smooth_kl_drift_a10_top15,neg_attn_mlp_cancel_top15,neg_mean_logp}"

exec python -m geomethods test-time --pool "$pool" --risk-keys "$keys" --beta "${BETA:-2.0}" --output "$out"
