#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$PWD/research/crossfit_correction/tmp"
mkdir -p "$TMPDIR"
exec .venv-neural/bin/python -Bu research/crossfit_correction/consumer.py "$@"
