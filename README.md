# geomethods: Geometric Decision Stability Around Entropy

Standalone research codebase for analyzing **decision stability and perturbation sensitivity** around LLM predictive uncertainty (*Certain about Uncertainty*), designed to run seamlessly inside the `ood-repro` conda environment and reuse existing `OODmethod` generation caches on the GPU server.

## Five Geometric Perspectives Implemented

1. **Decision-Cone Polytope Geometry (`geomethods/metrics/polytope.py`)**:
   Top-$K$ Euclidean boundary distances, normalized boundary-normal Gram effective dimension (`cone_effective_dim`, separating single-channel synonym ties from multi-directional corners), first-order Gaussian escape risk (`cone_escape_prob`), and Top-2 unembedding semantic angle (`top2_unembed_angle`).
2. **Differential Geometry of the Entropy Field (`geomethods/metrics/entropy_field.py`)**:
   Zero-sampling, exact full-vocabulary gradient norm $\|\nabla_{z_t} H(p_t)\|_2$ and exact closed-form Laplacian $\Delta_{z_t} H(p_t) = \mathbb{E}_{p_t}[(-\log p_{i,t} - H_t - 1)\|w_i - \bar{w}_{p_t}\|_2^2]$ distinguishing sharp fragile confidence valleys from broad flat plateaus.
3. **Randomized Smoothing & Critical Radius (`geomethods/metrics/smoothing.py`)**:
   Perturbation-smoothed entropy drift $H(\tilde{p}_t(\sigma)) - H(p_t)$, KL drift, and critical noise radius $\sigma_{\text{crit}}(t)$ under layer-scaled isotropic representation noise $\delta z \sim \mathcal{N}(0, \sigma^2 I_d)$.
4. **Depth-wise Force Conflict & Settling (`geomethods/metrics/depth_dynamics.py`)**:
   Single-pass hooks on late Transformer layers measuring MHSA vs. FFN logit-force cosine conflict (`attn_mlp_cosine`), cancellation ratio (`attn_mlp_cancel_ratio`), decision settling depth (`settling_depth`), late entropy collapse, and cross-layer JS divergence.
5. **2D Quadrant Triage & Unbiased Aggregation (`geomethods/scoring/{quadrant,aggregation}.py`)**:
   $(H_t, \mathcal{F}_t)$ 2D separation of *fragile low-entropy errors* vs. *critical bifurcations* vs. *benign high-entropy phrasing*, aggregated via length-unbiased `ema_top_p`, `loru_relative_rank`, and `semantic_step_max`, evaluated on both full and untruncated subsets, length buckets, and confidence quartiles (Q1–Q4).

## Server Quickstart (`ood-qwen3` / `ood-repro` env)

```bash
cd ~/projects/geomethods
conda activate ood-qwen3   # Qwen3 使用 ood-qwen3；Qwen2.5 使用 ood-repro
pip install -e . --no-deps
pytest -q

export DATA_ROOT=/mnt/data/wxh/wdl
# 无需手动指定 MODEL_PATH，脚本会自动从 OODmethod 的 full-math-fisher-v1/manifest.json 读取服务器权重路径

# 1. Smoke test reusing OODmethod Qwen3 MATH generated rows (4 fit + 8 test)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_replay_reuse.sh smoke qwen3 math

# 2. Full replay & save compact per-token geometric features
CUDA_VISIBLE_DEVICES=0 bash scripts/run_replay_reuse.sh full qwen3 math

# 3. CPU-only analysis (can run locally after syncing results back)
bash scripts/run_replay_reuse.sh analyze qwen3 math
```
