#!/usr/bin/env bash
set -euo pipefail
cd /home/gaoyutao/OISSTv2
rp1_output=${1:?Usage: bash reproduce.sh results/NEW_DIRECTORY [cuda:1]}
rp1_device=${2:-cuda:1}
if [[ -e "$rp1_output" ]]; then
    echo "Refusing an existing output directory: $rp1_output" >&2
    exit 1
fi
for rp1_stage in initialize daily_controls repetitions reconstruction report; do
    .venv/bin/python scripts/rp1/run_targeted_validation_v2.py --output "$rp1_output" --stage "$rp1_stage" --device "$rp1_device"
done
downstream/sdeim_python/.venv/bin/python scripts/rp1/summarize_targeted_validation_v2.py "$rp1_output"
.venv/bin/python scripts/rp1/verify_targeted_validation_v2.py "$rp1_output"
