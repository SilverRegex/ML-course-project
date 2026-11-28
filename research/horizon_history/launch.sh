#!/usr/bin/env bash
set -euo pipefail
study=research/horizon_history
run=${1:-$study/run}
test ! -e "$run/six_tokens" && test ! -e "$run/repeat_final"
mkdir -p "$run/logs"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ ! -f "$run/packed/manifest.json" ]]; then
  CUDA_VISIBLE_DEVICES='' taskset -c 32-43 .venv-neural/bin/python -Bu "$study/pack.py" "$run/packed" --workers 12 >"$run/logs/pack.log" 2>&1
fi
CUDA_VISIBLE_DEVICES=2 taskset -c 48-49 .venv-neural/bin/python -Bu "$study/fit.py" six_tokens "$run" >"$run/logs/six_tokens.log" 2>&1 & treatment=$!
CUDA_VISIBLE_DEVICES=3 taskset -c 50-51 .venv-neural/bin/python -Bu "$study/fit.py" repeat_final "$run" >"$run/logs/repeat_final.log" 2>&1 & control=$!
printf 'Started %s on GPU 2 and %s on GPU 3 at %s\n' "$treatment" "$control" "$(date -Is)"
while kill -0 "$treatment" 2>/dev/null || kill -0 "$control" 2>/dev/null; do
  date -Is; nvidia-smi -i 2,3 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  tail -n 1 "$run/logs/six_tokens.log" "$run/logs/repeat_final.log"
  sleep 10
done
wait "$treatment"; wait "$control"
printf 'Both sealed at %s\n' "$(date -Is)"
