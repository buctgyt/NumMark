#!/bin/bash
set -eu
cd /home/gaoyutao/OISSTv2
exec .venv-rp1-k1/bin/python -u scripts/rp1/resume_tourism_utility_v1.py >> reports/rp1_tourism_watermark_20261116_v1/utility_continuation.log 2>&1
