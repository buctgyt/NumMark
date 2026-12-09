#!/bin/bash
set -euo pipefail
cd /home/gaoyutao/OISSTv2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec .venv-rp1-k1/bin/python -u scripts/rp1/run_forecast_four_batch_v1.py >> reports/rp1_forecast_four_20261117_v1/supervisor.log 2>&1
