#!/usr/bin/env python3
"""Fit-only rank and budget pre-screen for the task-aware QIM redesign.

The screen is intentionally conservative: it uses the spectral maximum of
each fit-only quadratic form, so the reported task costs are upper bounds for
any QIM displacement inside the coordinate box.  It does not read an
evaluation SST matrix and it does not create an embedded candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/rp2_independent_confirmation_v2/development"
RHO = 0.00105
BITS = 240


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--rho", type=float, default=RHO)
    args = parser.parse_args()
    base = args.base if args.base.is_absolute() else ROOT / args.base
    output = args.output or base / "task_qim_basis"
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "task_qim_prescreen_manifest.json"
    try:
        w_path = output / "W_task_qim.npy"
        e_path = base / "energy_gram" / "energy_gram_normalized.npy"
        y_path = base / "task_grams" / "Y_gram.npy"
        q_path = base / "task_grams" / "Q_gram.npy"
        j_path = base / "task_grams" / "J_gram.npy"
        paths = {"W": w_path, "E": e_path, "Y": y_path, "Q": q_path, "J": j_path}
        for path in paths.values():
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        w = np.asarray(np.load(w_path, allow_pickle=False), dtype=np.float64)
        e = np.asarray(np.load(e_path, allow_pickle=False), dtype=np.float64)
        y = np.asarray(np.load(y_path, allow_pickle=False), dtype=np.float64)
        q = np.asarray(np.load(q_path, allow_pickle=False), dtype=np.float64)
        teachers = np.asarray(np.load(j_path, allow_pickle=False), dtype=np.float64)
        if w.shape != (480, BITS) or e.shape != (480, 480) or y.shape != e.shape or q.shape != e.shape:
            raise ValueError("fit-only matrix dimensions do not match the registered 480/240 design")
        if teachers.shape != (5, 480, 480):
            raise ValueError("exactly five teacher Grams are required")
        if not np.isfinite(args.rho) or args.rho <= 0:
            raise ValueError("rho must be positive")
        energy_metric_error = float(np.linalg.norm(w.T @ e @ w - np.eye(BITS), ord=np.inf))
        if energy_metric_error > 1e-7:
            raise ValueError(f"W is not E-orthonormal: {energy_metric_error:.3e}")
        def max_eig(a: np.ndarray) -> float:
            projected = (w.T @ ((a + a.T) / 2.0) @ w)
            return float(np.linalg.eigvalsh((projected + projected.T) / 2.0)[-1])
        max_cost = {
            "lstm_Y": max_eig(y), "sdeim_Q": max_eig(q),
            **{f"teacher_{i}": max_eig(teachers[i]) for i in range(5)},
        }
        eta_values = (0.25, 0.5, 0.75, 1.0)
        rows = []
        for eta in eta_values:
            step = 2.0 * eta / np.sqrt(BITS)
            rows.append({
                "eta_qim": eta,
                "step": float(step),
                "max_normalized_energy": float(eta * eta),
                "field_rms_bound_celsius": float(args.rho * eta),
                "task_cost_upper_bounds": {key: float(eta * eta * value) for key, value in max_cost.items()},
            })
        manifest = {
            "schema_version": "rp2_task_qim_prescreen_v1",
            "status": "FIT_ONLY_TASK_QIM_PRESCREEN_READY",
            "method_id": "RP2-TA-QIM-OISST-LSTM-SDEIM-DESIGN-v1",
            "fit_indices": [0, 1253], "fit_pair_indices": [0, 1248],
            "test_access": False, "eval_source_opened": False,
            "candidate_generated": False, "embedding": False,
            "detection": False, "downstream_evaluation": False,
            "rho_celsius": float(args.rho),
            "input_hashes": {key: sha256(path) for key, path in paths.items()},
            "direction_rank": int(np.linalg.matrix_rank(w, tol=1e-10)),
            "energy_metric_error_inf": energy_metric_error,
            "projected_spectral_maxima": max_cost,
            "screen_rows": rows,
            "interpretation": {
                "budget": "eta_qim<=1 has a conservative normalized field-energy bound within rho",
                "task_cost": "spectral upper bounds, not measured downstream errors",
                "not_yet_checked": ["host coefficient extraction", "QIM carrier solve", "quantization attack BER/CRC", "sensor-null rank", "future-period LSTM-SDEIM"],
            },
            "next_action": "Define and test the fixed host-to-feature operator on one fit-only 52-week block; do not tune eta on evaluation data.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)),
                          "direction_rank": manifest["direction_rank"], "energy_metric_error_inf": energy_metric_error,
                          "eta1_rms_bound": rows[-1]["field_rms_bound_celsius"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {"schema_version": "rp2_task_qim_prescreen_v1", "status": "BLOCKED_FIT_ONLY_TASK_QIM_PRESCREEN",
                  "fit_indices": [0, 1253], "test_access": False, "eval_source_opened": False,
                  "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
