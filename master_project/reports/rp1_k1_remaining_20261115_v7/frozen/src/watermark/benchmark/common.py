"""Small, explicit contracts for benchmark execution and provenance."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class Incompatible(ValueError):
    """A declared input does not meet an adapter's implementation boundary."""


def resolve(path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(json_value(value), ensure_ascii=False,
                                   indent=2, allow_nan=False) + "\n")


def legacy(name):
    # Keep old implementations in place; new CLI does not import old runners.
    for p in (ROOT, ROOT / "SciWaterBench", ROOT / "scripts/rp1",
              ROOT / "v2_srp_watermark/src"):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    return importlib.import_module(name)


def quality(original, candidate):
    if original.shape != candidate.shape or not np.isfinite(candidate).all():
        raise ValueError("Quality requires aligned, finite arrays")
    delta = np.asarray(candidate, float) - original
    absolute = np.abs(delta)
    return {"rmse": float(np.sqrt(np.mean(delta ** 2))),
            "mae": float(absolute.mean()), "max_abs": float(absolute.max()),
            "changed_fraction": float(np.mean(delta != 0)),
            "absolute_change_quantiles": dict(zip(
                ["p50", "p90", "p99"], np.quantile(absolute, [.5, .9, .99]).tolist()))}
