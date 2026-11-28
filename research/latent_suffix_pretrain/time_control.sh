#!/usr/bin/env bash
set -euo pipefail
study=research/latent_suffix_pretrain; out=${1:?primary run required}; [[ $out == "$study/"* ]] || exit 2
export TMPDIR="$PWD/$out/tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
(while :; do
  size=$(du -sb "$study"|cut -f1); echo "$(date -Is) bytes=$size"; nvidia-smi -i 5 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
  if (( size>535000000 )); then echo 'ALARM disk cap'; kill -TERM "$$"; exit 1; fi; sleep 10
done) >"$out/timing_monitor.log" 2>&1 & monitor=$!; trap 'kill "$monitor" 2>/dev/null || true' EXIT
for action in fit replay score; do
  if [[ $action == fit ]]; then card=5; cpus=92-102; else card=''; cpus=78-89; fi
  CUDA_VISIBLE_DEVICES=$card taskset -c "$cpus" .venv-neural/bin/python -Bu "$study/time_control.py" "$action" "$PWD/$out" >"$out/timing_$action.log" 2>&1
done
