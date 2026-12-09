#!/bin/bash
set -eu
cd /home/gaoyutao/OISSTv2
exec /home/gaoyutao/OISSTv2/.venv-rp1-k2/bin/python -u scripts/rp1/run_k2_gpu_recovery_pipeline_v1.py >> reports/rp1_k2_deepar_20261115_v4_gpu/supervisor.log 2>&1
