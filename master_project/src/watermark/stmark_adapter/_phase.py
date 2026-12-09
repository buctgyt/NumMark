"""Loader for the already-pinned ST-Mark phase modules; no algorithm code."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "SciWaterBench", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from SciWaterBench.reproduction_phase1 import stmark_phase1 as phase


def load_modules(config: dict):
    """Load the exact source snapshot selected by the existing phase runner."""
    resolution = float(config.get("grid_resolution", 1.0))
    emb = phase.module("watermark_embedding_sst", resolution)
    ext = phase.module("watermark_extraction_sst", resolution)
    return emb, ext
