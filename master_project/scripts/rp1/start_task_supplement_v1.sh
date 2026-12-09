#!/bin/bash
set -euo pipefail
cd /home/gaoyutao/OISSTv2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv-rp1-k1/bin/python -u scripts/rp1/run_task_supplement_v1.py run >> reports/rp1_task_supplement_20261116_v1/supervisor.log 2>&1
