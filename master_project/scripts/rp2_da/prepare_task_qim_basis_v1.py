#!/usr/bin/env python3
"""Prepare the fit-only task-aware QIM direction basis.

This script is deliberately a construction step.  It reads only the already
registered fit-season energy/task Grams and never opens OISST evaluation data,
labels, model outputs, or a watermarked candidate.  It produces a reproducible
240-column basis for the QIM prototype; it does not embed or decode a message.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.rp2_da.task_qim import task_aware_directions, task_cost_matrix

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "results/rp2_independent_confirmation_v2/development"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> np.ndarray:
    value = np.load(path, allow_pickle=False)
    if value.ndim != 2 and value.ndim != 3:
        raise ValueError(f"unexpected Gram rank for {path}: {value.shape}")
    return np.asarray(value, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--count", type=int, default=240)
    args = parser.parse_args()
    base = args.base if args.base.is_absolute() else ROOT / args.base
    output = args.output or base / "task_qim_basis"
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "task_qim_basis_manifest.json"
    paths = {
        "energy": base / "energy_gram" / "energy_gram_normalized.npy",
        "y": base / "task_grams" / "Y_gram.npy",
        "q": base / "task_grams" / "Q_gram.npy",
        "teachers": base / "task_grams" / "J_gram.npy",
    }
    try:
        for path in paths.values():
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        energy = load(paths["energy"])
        y = load(paths["y"])
        q = load(paths["q"])
        teachers = load(paths["teachers"])
        if teachers.ndim != 3 or teachers.shape[0] != 5:
            raise ValueError(f"expected five teacher Grams, got {teachers.shape}")
        if energy.shape != (480, 480) or y.shape != energy.shape or q.shape != energy.shape:
            raise ValueError("all fit-only Grams must be 480x480")
        if args.count != 240:
            raise ValueError("the registered redesign carries exactly 240 coded bits")
        e, cost = task_cost_matrix(energy, y, q, [teachers[i] for i in range(5)])
        directions, eigenvalues = task_aware_directions(e, cost, count=args.count)
        w_path = output / "W_task_qim.npy"
        eig_path = output / "task_cost_eigenvalues.npy"
        c_path = output / "task_cost_matrix_trace_normalized.npy"
        np.save(w_path, directions)
        np.save(eig_path, eigenvalues)
        np.save(c_path, cost)
        orthogonality = float(np.linalg.norm(directions.T @ e @ directions - np.eye(args.count), ord=np.inf))
        manifest = {
            "schema_version": "rp2_task_qim_basis_v1",
            "status": "FIT_ONLY_TASK_QIM_BASIS_READY",
            "method_id": "RP2-TA-QIM-OISST-LSTM-SDEIM-DESIGN-v1",
            "fit_indices": [0, 1253],
            "fit_pair_indices": [0, 1248],
            "test_access": False,
            "eval_source_opened": False,
            "eval_labels_opened": False,
            "candidate_generated": False,
            "embedding": False,
            "detection": False,
            "downstream_evaluation": False,
            "direction_count": args.count,
            "input_grams": {key: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                            for key, path in paths.items()},
            "artifacts": {
                "W_task_qim": {"path": str(w_path.relative_to(ROOT)), "sha256": sha256(w_path), "shape": list(directions.shape)},
                "task_cost_eigenvalues": {"path": str(eig_path.relative_to(ROOT)), "sha256": sha256(eig_path), "shape": list(eigenvalues.shape)},
                "task_cost_matrix": {"path": str(c_path.relative_to(ROOT)), "sha256": sha256(c_path), "shape": list(cost.shape)},
            },
            "construction": {
                "task_terms": ["LSTM reconstruction Y", "SDEIM sensor reconstruction Q", "mean of five teacher Jacobian Grams"],
                "normalization": "each Gram trace-normalized before equal-weight averaging",
                "basis_rule": "lowest generalized eigenvalues of C w = lambda E w",
                "metric": "W.T @ E @ W = I",
                "teacher_aggregation": "mean for construction; worst teacher is reported independently",
            },
            "next_action": "Run fit-only rank/energy pre-screen and freeze a QIM step from the physical benchmark before any evaluation-period embedding.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)),
                          "orthogonality_inf": orthogonality, "largest_selected_eigenvalue": float(eigenvalues[-1])}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {
            "schema_version": "rp2_task_qim_basis_v1", "status": "BLOCKED_FIT_ONLY_TASK_QIM_BASIS",
            "fit_indices": [0, 1253], "test_access": False, "eval_source_opened": False,
            "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}",
        }
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
