"""Download, precheck and baseline three real numerical sequence datasets."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from watermark.benchmark.numerical_timeseries_v1 import main

if __name__ == "__main__":
    main()
