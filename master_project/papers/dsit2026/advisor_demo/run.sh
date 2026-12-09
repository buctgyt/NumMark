#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
root="$(cd "$here/../../.." && pwd -P)"
case_name=${1:-all}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$root/.venv-rp1-k1/bin/python"
case "$case_name" in
  htru2|dry_bean|sst|heatwave) cmd=("$py" -B "$here/quick.py" "$case_name") ;;
  fig2|fig3|figures) cmd=("$root/apps/watermark-console/.venv-api/bin/python" -B "$here/paper_item.py" "$case_name") ;;
  watermarks) cmd=("$py" -B "$here/watermarks.py" "${@:2}") ;;
  table3) cmd=("$py" -B "$here/paper_item.py" "$case_name") ;;
  all|class|uses|attack) cmd=("$py" -B "$here/demo.py" "$case_name") ;;
  *) echo '用法：run.sh [fig2|fig3|table3|all|class|attack|uses|figures|htru2|dry_bean|sst|heatwave|watermarks]' >&2; exit 2 ;;
esac
parent="$root/DSIT2026/06_run_outputs/$case_name"
if [[ "$case_name" == watermarks && $# -gt 1 ]]; then parent="$parent/selected_runs"; fi
mkdir -p "$parent"
run_dir="$(mktemp -d "$parent/$(date +%Y%m%d-%H%M%S)-XXXXXX")"
export NUMMARK_DEMO_OUTPUT="$run_dir"
if "${cmd[@]}" 2>&1 | tee "$run_dir/run.log"; then
    ln -sfnT -- "$(basename "$run_dir")" "$parent/latest_success"
    echo "结果已保存至 $run_dir"
else
    echo "运行未完成，诊断日志位于 $run_dir/run.log" >&2
    exit 1
fi
