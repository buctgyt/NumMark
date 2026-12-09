#!/bin/bash
set -euo pipefail
cd /home/gaoyutao/OISSTv2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec .venv-rp1-k1/bin/python -u scripts/rp1/finalize_training_supplement_v1.py >> reports/rp1_training_supplement_20261116_v1/finalizer.log 2>&1
