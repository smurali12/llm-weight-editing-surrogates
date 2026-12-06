#!/usr/bin/env bash
# Baseline sweep runner with single-threaded BLAS backends per worker process.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export WSP_FIT_SUBSTEPS="${WSP_FIT_SUBSTEPS:-10}"

if [ "${1:-}" = "--ext" ]; then
  shift
  exec python3 -m src.baselines_ext --workers "${WORKERS:-4}" "$@"
else
  exec python3 -m src.baselines --workers "${WORKERS:-4}" "$@"
fi
