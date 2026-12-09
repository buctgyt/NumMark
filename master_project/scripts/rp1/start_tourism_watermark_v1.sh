#!/bin/bash
set -eu
cd /home/gaoyutao/OISSTv2
exec .venv-rp1-k1/bin/python -u scripts/rp1/run_tourism_watermark_v1.py run >> reports/rp1_tourism_watermark_20261116_v1/supervisor.log 2>&1
