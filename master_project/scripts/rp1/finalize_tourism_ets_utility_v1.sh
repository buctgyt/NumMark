#!/bin/bash
set -euo pipefail
cd /home/gaoyutao/OISSTv2
while [ ! -f reports/rp1_tourism_ets_utility_20261119_v1/completed.json ]; do sleep 20; done
R_LIBS_USER="$PWD/.env-rp1-tourism-ets-library" .env-rp1-k2-author/bin/Rscript scripts/rp1/audit_tourism_ets_models_v1.R "$PWD"
.venv-rp1-k2/bin/python scripts/rp1/summarize_tourism_ets_utility_v1.py
MPLCONFIGDIR=/tmp/rp1_ets_mpl PYTHONPATH=/tmp/rp1_ppt_deps python scripts/rp1/plot_tourism_ets_utility_v1.py

.venv-rp1-k2/bin/python scripts/rp1/export_tourism_ets_workbook_v1.py
