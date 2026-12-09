from __future__ import annotations

import argparse
from pathlib import Path

from .runner import CampaignRunner


def main() -> int:
    parser = argparse.ArgumentParser(description="OceanWaterBench RQ3 v1.46 preflight and model-construction dry-run")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default="results/rq3_preflight_v1.46")
    args = parser.parse_args()
    summary = CampaignRunner(Path(args.repo_root), Path(args.output_root)).run()
    print(f"status={summary['status']} runner_closed={summary['runner_closed']} metric_wrapper_closed={summary['metric_wrapper_closed']} training_allowed={summary['training_allowed']}")
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
