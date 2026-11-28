#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd); root=$(cd "$study/../.." && pwd); out=$(realpath -m "${1:?fresh local output required}")
[[ $(dirname "$out") == "$study" && ! -e "$out" ]] || exit 2
mkdir -p "$out/logs"; export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
pids=(); monitor=''; trap 'kill "${pids[@]}" "$monitor" 2>/dev/null || true' EXIT; trap 'exit 143' TERM
(while :; do
 bytes=$(du -sb "$study"|cut -f1); echo "$(date -Is) bytes=$bytes sealed=$(find "$out" -name seal.json | wc -l)"; if (( bytes>188000000 )); then echo 'ALARM disk budget'; kill -TERM "$$"; exit 1; fi; sleep 5
done) >"$out/logs/monitor.log" 2>&1 & monitor=$!
for week in 17 18; do for part in 0 1 2 3; do
 "$root/.venv-neural/bin/python" -Bu "$study/replay.py" worker "$out" --week "$week" --part "$part" >"$out/logs/w${week}_$part.log" 2>&1 & pids+=("$!")
done; done
for pid in "${pids[@]}"; do wait "$pid"; done
pids=(); "$root/.venv-neural/bin/python" -Bu "$study/replay.py" collect "$out"
