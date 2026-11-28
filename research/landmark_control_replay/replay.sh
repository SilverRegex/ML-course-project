#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$here/raw"}
[[ $(realpath -m "$out") == "$here/"* && ! -e "$out" ]]
mkdir -p "$out/logs"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done' EXIT
for week in 17 18; do
  for part in 0 1 2 3; do
    "$root/.venv-neural/bin/python" -Bu "$here/replay.py" worker "$out" --week "$week" --shard "$part" >"$out/logs/${week}_$part.log" 2>&1 &
    pids+=("$!")
  done
done
for _ in "${pids[@]}"; do wait -n; done
trap - EXIT
"$root/.venv-neural/bin/python" -Bu "$here/replay.py" collect "$out"
