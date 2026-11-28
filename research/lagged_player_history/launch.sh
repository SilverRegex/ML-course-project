#!/usr/bin/env bash
set -euo pipefail
base=research/lagged_player_history
run=$base/run
release=$run/release
python=.venv-neural/bin/python
test ! -e "$run" || { echo 'Refusing to overwrite an existing study run.' >&2; exit 1; }
mkdir -p "$release/$base" "$release/jobs" "$run/logs"
git archive d307fa79c516317d834f4ace7feafc2560ce9790 scripts src research/discovery_20261127_normalization.json research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py | tar -xC "$release"
cp "$base"/{model.py,train.py,admit.py,protocol.md} "$release/$base/"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES='' taskset -c 32-35 "$python" -Bu "$release/$base/admit.py" data/cache/leading_reference "$run/cpu.json" synchronous delayed >"$run/logs/cpu_gate.log" 2>&1 & cpu=$!
CUDA_VISIBLE_DEVICES=2 taskset -c 36-39 "$python" -Bu "$release/$base/admit.py" data/cache/leading_reference "$run/cuda2.json" synchronous >"$run/logs/cuda2_gate.log" 2>&1 & first=$!
CUDA_VISIBLE_DEVICES=3 taskset -c 40-43 "$python" -Bu "$release/$base/admit.py" data/cache/leading_reference "$run/cuda3.json" delayed >"$run/logs/cuda3_gate.log" 2>&1 & second=$!
wait "$cpu"; wait "$first"; wait "$second"
"$python" -Bu "$base/campaign.py" >"$run/logs/campaign.log" 2>&1 & campaign=$!
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 48-53 "$python" -Bu "$base/replay.py" audit >"$run/logs/raw_input_audit.log" 2>&1
"$python" -Bu "$base/after_fit.py" >"$run/logs/after_fit.log" 2>&1 & replay=$!
wait "$campaign"; wait "$replay"
