#!/usr/bin/env bash
set -euo pipefail
study=research/flight_regime_experts
out=${1:-$study/pilot}
[[ $out == "$study/"* && ! -e $out ]] || exit 2
mkdir "$out" "$out/tmp"
export TMPDIR="$PWD/$out/tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0
python=.venv-neural/bin/python
bash "$study/monitor.sh" "$$" >"$out/monitor.log" 2>&1 & monitor=$!
children=()
trap 'kill "$monitor" "${children[@]}" 2>/dev/null || true' EXIT
trap 'exit 143' TERM
for arm in routed average; do
  if [[ $arm == routed ]]; then card=4; cpus=80-90; else card=5; cpus=92-102; fi
  CUDA_VISIBLE_DEVICES=$card taskset -c "$cpus" "$python" -Bu "$study/fit.py" "$arm" "$out" >"$out/$arm.log" 2>&1 & children+=("$!")
done
wait -n "${children[@]}"; wait "${children[0]}"; wait "${children[1]}"; children=()
CUDA_VISIBLE_DEVICES=7 taskset -c 104-111 "$python" -Bu "$study/replay.py" "$out" >"$out/replay.log" 2>&1
CUDA_VISIBLE_DEVICES='' taskset -c 104-107 "$python" -Bu "$study/score.py" "$out" >"$out/score.log" 2>&1
CUDA_VISIBLE_DEVICES='' taskset -c 104-107 "$python" -Bu "$study/verify.py" "$out" >"$out/verification.log" 2>&1
