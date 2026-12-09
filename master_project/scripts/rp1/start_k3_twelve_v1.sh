#!/bin/bash
set -euo pipefail
cd /home/gaoyutao/OISSTv2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv-rp1-k1/bin/python -u scripts/rp1/run_k3_twelve_v1.py run >> reports/rp1_k3_twelve_20261117_v1/supervisor.log 2>&1
