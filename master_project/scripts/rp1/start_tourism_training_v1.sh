#!/bin/bash
set -eu
cd /home/gaoyutao/OISSTv2
exec .venv-rp1-k1/bin/python -u scripts/rp1/run_tourism_training_parallel_v1.py >> reports/rp1_tourism_training_20261116_v1/supervisor.log 2>&1
