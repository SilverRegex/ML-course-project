#!/usr/bin/env bash
set -euo pipefail
study=research/latent_suffix_pretrain; out=${1:?fresh or packed run directory under this study required}
[[ $out == "$study/"* ]] || exit 2
mkdir -p "$out/tmp"
python=.venv-neural/bin/python
export TMPDIR="$PWD/$out/tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
(while :; do
  size=$(du -sb "$study" | cut -f1); free=$(df -B1 --output=avail "$study" | tail -1 | tr -d ' '); echo "$(date -Is) bytes=$size disk_free=$free"
  nvidia-smi -i 4,5 --query-gpu=index,uuid,utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits
  if (( size>535000000 || free<64000000 )); then echo 'ALARM: disk cap/reserve'; kill -TERM "$$"; exit 1; fi
  sleep 10
done) >"$out/monitor.log" 2>&1 & monitor=$!
children=();trap 'kill "$monitor" "${children[@]}" 2>/dev/null || true' EXIT;trap 'exit 143' TERM
if [[ ! -e "$out/pack/manifest.json" ]]; then CUDA_VISIBLE_DEVICES='' taskset -c 78-93 "$python" -Bu "$study/pack.py" "$out" >"$out/pack.log" 2>&1; fi
run() { CUDA_VISIBLE_DEVICES=$2 taskset -c "$3" "$python" -Bu "$study/train.py" "$1" "$out" >"$out/$1.log" 2>&1; }
run latent 4 80-90 & children+=("$!")
(run coordinate 5 92-102 && run native 5 92-102) & children+=("$!")
wait -n "${children[@]}"; wait "${children[0]}"; wait "${children[1]}"; children=()
CUDA_VISIBLE_DEVICES='' taskset -c 78-89 "$python" -Bu "$study/evaluate.py" replay "$out" >"$out/replay.log" 2>&1
CUDA_VISIBLE_DEVICES='' taskset -c 78-82 "$python" -Bu "$study/evaluate.py" score "$out" >"$out/score.log" 2>&1
