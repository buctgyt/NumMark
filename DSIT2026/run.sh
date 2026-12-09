#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
case "${1:-help}" in
  fig2|fig3|figures|table3)
    export NUMMARK_DEMO_OUTPUT="$(mktemp -d "./outputs-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
    "$py" -B papers/dsit2026/advisor_demo/paper_item.py "$1"; echo "Saved to $NUMMARK_DEMO_OUTPUT" ;;
  watermarks)
    if [[ ! -e reports/rp1_k1_baselines_20261114/htru2/data/test.npz ]]; then
      echo 'Live extraction needs prepared data and fitted parameters. See README.md. Full recorded results are in 06_run_outputs/watermarks/.' >&2; exit 2
    fi
    shift
    export NUMMARK_DEMO_OUTPUT="$(mktemp -d "./outputs-watermarks-XXXXXX")"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B papers/dsit2026/advisor_demo/watermarks.py "$@" ;;
  *) echo 'Use ./run.sh fig2, fig3, table3, figures or watermarks.' ;;
esac
