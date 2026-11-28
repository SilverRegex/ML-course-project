#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$here/run"}
[[ $(realpath -m "$out") == "$here/"* && ! -e "$out" ]]
mkdir -p "$out/logs" "$out/tmp"
export TMPDIR="$out/tmp" PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_DISABLE=1
export USE_PYTORCH_KERNEL_CACHE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
pids=()
finish() { for child in "${pids[@]}"; do kill "$child" 2>/dev/null || :; done; }
trap finish EXIT
for arm in supervised consistent; do
    card=4; [[ $arm != consistent ]] || card=5
    CUDA_VISIBLE_DEVICES=$card "$root/.venv-neural/bin/python" -Bu "$here/fit.py" "$arm" "$out" >"$out/logs/$arm.log" 2>&1 &
    pids+=("$!")
done
printf 'Dispatched %s supervised PID=%s consistent PID=%s\n' "$(date -Is)" "${pids[0]}" "${pids[1]}"
while kill -0 "${pids[0]}" 2>/dev/null || kill -0 "${pids[1]}" 2>/dev/null; do
    for index in 0 1; do
        arm=supervised; [[ $index == 0 ]] || arm=consistent
        if ! kill -0 "${pids[index]}" 2>/dev/null && [[ ! -s "$out/$arm/fit.json" ]]; then
            echo "FAILED $arm; see $out/logs/$arm.log"; exit 1
        fi
        if [[ ! -s "$out/$arm/fit.json" && $(( $(date +%s) - $(stat -c %Y "$out/logs/$arm.log") )) -gt 180 ]]; then
            echo "FAILED stale $arm heartbeat"; exit 1
        fi
    done
    size=$(du -sb "$here" | cut -f1); [[ $size -lt 350000000 ]]
    { date -Is; nvidia-smi -i 4,5 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; echo "directory_bytes=$size"; } >>"$out/logs/monitor.log"
    sleep 10
done
for child in "${pids[@]}"; do wait "$child"; done
trap - EXIT
echo "Both fixed fits finished $(date -Is)"
