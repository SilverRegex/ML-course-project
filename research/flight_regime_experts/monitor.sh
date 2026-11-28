#!/usr/bin/env bash
set -eu
study=research/flight_regime_experts
while kill -0 "$1" 2>/dev/null; do
  stamp=$(date -Is); used=$(du -sb "$study" | cut -f1); free=$(df -B1 --output=avail "$study" | tail -1 | tr -d ' ')
  printf '%s bytes=%s disk_free=%s\n' "$stamp" "$used" "$free"
  nvidia-smi -i 4,5,7 --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
  if (( used > 790*1024*1024 || free < 64*1024*1024 )); then echo 'ALARM: disk cap or reserve' >&2; kill -TERM "$1"; exit 1; fi
  sleep 10
done
