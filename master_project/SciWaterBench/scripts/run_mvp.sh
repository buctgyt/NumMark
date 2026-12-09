#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
exec ../downstream/sdeim_python/.venv/bin/python -m owb.runner
