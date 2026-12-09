#!/usr/bin/env python3
"""RP1 Stage 3 CLI. Paths in configurations are relative to the project root."""
import os
from pathlib import Path
import sys

# Avoid oversubscribing shared CPU nodes in small engineering runs.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from watermark.benchmark.cli import main

if __name__ == "__main__":
    sys.exit(main())
