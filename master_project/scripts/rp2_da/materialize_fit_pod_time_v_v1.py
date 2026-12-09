#!/usr/bin/env python3
"""Materialize the fit-only POD time rows consumed by RP2-A Option A.

The RP1 frozen Original S-DEIM artifacts already contain the fit anomaly
matrix, the fit-only spatial POD columns and their singular values.  This
command derives ``V_F = X_F.T @ U_F / sigma`` in float64 and writes a new,
RP2-owned artifact with explicit provenance.  It never opens NetCDF, reads
evaluation/Test values, imports a solver, or creates a watermark candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original"
DEFAULT_OUTPUT = ROOT / "results/rp2_independent_confirmation_v2/fit_only_pod"
FIT_SHAPE = (44219, 1253)
POD_RANK = 300


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reject_path(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlinked dependency is forbidden: {path}")
    lowered = str(path).lower()
    if any(token in lowered for token in ("/test", "validation", "eval", "phase7")):
        raise ValueError(f"Evaluation/Test/Phase7 dependency is forbidden: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.source if args.source.is_absolute() else ROOT / args.source
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)

    paths = {name: source / name for name in ("train_anomalies.npy", "Phi_300.npy", "singular_values.npy")}
    try:
        for path in paths.values():
            reject_path(path)
            if not path.is_file():
                raise FileNotFoundError(path)
        x = np.load(paths["train_anomalies.npy"], mmap_mode="r", allow_pickle=False)
        u = np.load(paths["Phi_300.npy"], mmap_mode="r", allow_pickle=False)
        sigma = np.load(paths["singular_values.npy"], mmap_mode="r", allow_pickle=False)
        if x.shape != FIT_SHAPE or u.shape != (FIT_SHAPE[0], POD_RANK) or sigma.shape[0] < POD_RANK:
            raise ValueError(f"unexpected fit POD shapes: X={x.shape}, U={u.shape}, sigma={sigma.shape}")
        if any(array.dtype != np.dtype("float64") for array in (x, u, sigma)):
            raise TypeError("fit anomaly, POD and singular values must be float64")
        if not np.isfinite(sigma[:POD_RANK]).all() or np.any(sigma[:POD_RANK] <= 0):
            raise ValueError("fit singular values must be positive and finite")

        # The multiplication is fit-only: no eval array is opened here.
        v = np.asarray(x.T @ np.asarray(u), dtype=np.float64)
        v /= np.asarray(sigma[:POD_RANK], dtype=np.float64)[None, :]
        if v.shape != (FIT_SHAPE[1], POD_RANK) or not np.isfinite(v).all():
            raise ValueError(f"derived V_F has invalid shape or values: {v.shape}")

        v_path = output / "V_fit_1253x300.npy"
        np.save(v_path, v)
        provenance = {
            "schema_version": "rp2_fit_only_pod_time_v_v1",
            "status": "FIT_ONLY_V_READY",
            "fit_only": True,
            "fit_indices": [0, 1253],
            "basis_scope": [0, 1253],
            "test_access": False,
            "source_scope": "RP1 frozen Original fit anomalies only",
            "recipe": "V_F = X_F.T @ U_F / singular_values_F in float64",
            "pod_rank": POD_RANK,
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "sign_gauge": "native exact_pod GESDD gauge is inherited from the frozen U_F/Phi_300 triplet; no sign postprocessing",
            "source_files": {
                name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "shape": list(np.load(path, mmap_mode="r", allow_pickle=False).shape)}
                for name, path in paths.items()
            },
            "output": {"path": str(v_path.relative_to(ROOT)), "sha256": sha256(v_path)},
            "solver_imported": False,
            "solver_executed": False,
            "candidate_generated": False,
            "next_action": "Pass this V_F and provenance to prepare_fit_only_option_a_v2.py; review q95 manifest before candidate construction.",
        }
        manifest_path = output / "fit_only_pod_manifest.json"
        manifest_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": provenance["status"], "output": str(manifest_path), "v_shape": list(v.shape)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        manifest = {
            "schema_version": "rp2_fit_only_pod_time_v_v1",
            "status": "BLOCKED_FIT_ONLY_POD_DERIVATION",
            "fit_only": True,
            "fit_indices": [0, 1253],
            "test_access": False,
            "solver_imported": False,
            "solver_executed": False,
            "candidate_generated": False,
            "blocker": {"id": "FIT_ONLY_POD_DERIVATION_FAILED", "reason": f"{type(exc).__name__}: {exc}"},
        }
        (output / "fit_only_pod_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
