"""Prepare three numerical tabular datasets and replayable clean-task baselines."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.numerical_tabular_v1 import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(workers=args.workers), ensure_ascii=False, indent=2))
