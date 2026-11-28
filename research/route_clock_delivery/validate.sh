#!/usr/bin/env bash
set -euo pipefail
study=$(cd "$(dirname "$0")" && pwd); root=$(cd "$study/../.." && pwd); out="$root/runtime/route_clock_delivery"; run=${1:?fresh validation directory name}
[[ "$run" =~ ^[a-zA-Z0-9_]+$ && ! -e "$out/$run" ]] || exit 2
dest="$out/$run"; mkdir -p "$dest/logs"; pids=(); monitor=''; trap 'kill "$monitor" "${pids[@]}" 2>/dev/null || true' EXIT; trap 'exit 143' TERM
(while :; do
 size=$(( $(du -sb "$out"|cut -f1)+$(du -sb "$study"|cut -f1) )); echo "$(date -Is) bytes=$size sealed=$(find "$dest" -name seal.json | wc -l)"; if (( size>=245000000 )); then echo 'ALARM: disk cap'; kill -TERM "$$"; exit 1; fi; sleep 5
done) >"$dest/logs/monitor.log" 2>&1 & monitor=$!
runpy() { env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="$dest" CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 no_grpc_proxy=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1 "$root/.venv-neural/bin/python" -IBu "$@"; }
worker() { name=$1; shift; mkdir "$dest/$name"; runpy "$study/worker.py" "$1" "$dest/$name" "${@:2}" >"$dest/logs/$name.log" 2>&1; }
worker gateway gateway & pids+=("$!"); worker original original & pids+=("$!"); for pid in "${pids[@]}"; do wait "$pid"; done; pids=()
runpy "$study/audit.py" mock "$dest"
for week in 17 18; do for part in 0 1; do worker "w${week}_$part" raw --week "$week" --part "$part" & pids+=("$!"); done; done
for pid in "${pids[@]}"; do wait "$pid"; done; pids=()
runpy "$study/audit.py" seal "$dest"; runpy "$study/audit.py" compare "$dest"
