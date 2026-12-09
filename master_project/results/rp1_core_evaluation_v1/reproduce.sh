#!/usr/bin/env bash
set -euo pipefail
cd "/home/gaoyutao/OISSTv2"
.venv/bin/python scripts/rp1/run_core_evaluation_v1.py --output results/rp1_core_evaluation_v1_replay --device cuda:1
