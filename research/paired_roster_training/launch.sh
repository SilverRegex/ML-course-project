#!/usr/bin/env bash
set -euo pipefail
base=research/paired_roster_training
root=${1:-$base/run}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if test -e "$root/motion_norm" || test -e "$root/full_gram"; then echo 'Use a fresh run directory; refusing to overwrite the evidence.' >&2; exit 1; fi
mkdir -p "$root/logs"
if ! test -f "$root/packed/manifest.json"; then CUDA_VISIBLE_DEVICES='' taskset -c 32-49 .venv-neural/bin/python -Bu "$base/prepare.py" "$root/packed" >"$root/logs/prepare.log" 2>&1; fi
CUDA_VISIBLE_DEVICES=2 taskset -c 34-35 .venv-neural/bin/python -Bu "$base/fit.py" "$root" motion_norm >"$root/logs/motion_norm.log" 2>&1 & control=$!
CUDA_VISIBLE_DEVICES=3 taskset -c 36-37 .venv-neural/bin/python -Bu "$base/fit.py" "$root" full_gram >"$root/logs/full_gram.log" 2>&1 & treatment=$!
while kill -0 "$control" 2>/dev/null || kill -0 "$treatment" 2>/dev/null; do
    date -Is; nvidia-smi -i 2,3 --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; tail -n 1 "$root/logs/motion_norm.log" "$root/logs/full_gram.log"; sleep 5
done
wait "$control"; wait "$treatment"
export CUDA_VISIBLE_DEVICES=''
taskset -c 32-35 .venv-neural/bin/python -Bu "$base/score.py" seal "$root" >"$root/logs/seal.log" 2>&1
taskset -c 36-39 .venv-neural/bin/python -Bu "$base/score.py" score "$root" >"$root/logs/score.log" 2>&1
taskset -c 32-47 .venv-neural/bin/python -Bu "$base/verify.py" "$root" >"$root/logs/verify.log" 2>&1
