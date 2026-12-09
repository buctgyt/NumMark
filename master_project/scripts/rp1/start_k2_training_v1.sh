#!/bin/bash
set -eu
cd /home/gaoyutao/OISSTv2
exec .venv-rp1-k1/bin/python -u scripts/rp1/run_k2_training_v1.py "${1:-run}" >> reports/rp1_k2_training_20261116_v1/supervisor.log 2>&1
