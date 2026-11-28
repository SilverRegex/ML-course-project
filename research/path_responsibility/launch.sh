#!/usr/bin/env bash
set -eu
study=research/path_responsibility
run=${1:-$study/run}
mkdir -p "$run/logs"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ ! -f "$run/packed/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES='' taskset -c 32-49 .venv-neural/bin/python -Bu "$study/prepare.py" "$run/packed" >"$run/logs/prepare.log" 2>&1
fi
CUDA_VISIBLE_DEVICES=2 taskset -c 48-49 .venv-neural/bin/python -Bu "$study/fit.py" direct "$run" >"$run/logs/direct.log" 2>&1 & direct=$!
CUDA_VISIBLE_DEVICES=3 taskset -c 50-51 .venv-neural/bin/python -Bu "$study/fit.py" distilled "$run" >"$run/logs/distilled.log" 2>&1 & distilled=$!
echo "$(date -Is): direct PID $direct GPU 2, distilled PID $distilled GPU 3"
while kill -0 "$direct" 2>/dev/null || kill -0 "$distilled" 2>/dev/null; do
    date -Is; nvidia-smi -i 2,3 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    tail -n 1 "$run/logs/direct.log" "$run/logs/distilled.log";sleep 5
done
wait "$direct";wait "$distilled";echo "All six heads sealed at $(date -Is)"
