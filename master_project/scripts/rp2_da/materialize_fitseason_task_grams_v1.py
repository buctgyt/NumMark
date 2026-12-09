#!/usr/bin/env python3
"""Materialize fit-only RP2-A task Grams and sensor response.

This step is intentionally separate from candidate solving.  It builds the
new fit operator from the locked fit-only factors, computes the exact sensor
map, and evaluates the five frozen teacher tangent functionals.  It never
opens the evaluation SST matrix and never constructs a candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.rp2_da.fitseason_dictionary import FitSeasonDictionaryOperator
from src.watermark.rp2_da.fitseason_task import task_grams

ROOT = Path(__file__).resolve().parents[2]
BASIS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
DICT = ROOT / "results/rp2_independent_confirmation_v2/development/dictionary/carrier_fit_embed001.npz"
TEACHERS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_teachers"
OUT = ROOT / "results/rp2_independent_confirmation_v2/development/task_grams"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis", type=Path, default=BASIS)
    p.add_argument("--support", type=Path, default=SUPPORT)
    p.add_argument("--dictionary", type=Path, default=DICT)
    p.add_argument("--teachers", type=Path, default=TEACHERS)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    basis = args.basis if args.basis.is_absolute() else ROOT / args.basis
    support = args.support if args.support.is_absolute() else ROOT / args.support
    dictionary = args.dictionary if args.dictionary.is_absolute() else ROOT / args.dictionary
    teachers = args.teachers if args.teachers.is_absolute() else ROOT / args.teachers
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "fitseason_task_grams_manifest.json"
    try:
        for path in (basis / "fit_only_basis_manifest.json",
                     support / "option_a_temporal_support_manifest.json",
                     dictionary,
                     teachers / "fit_only_teachers_manifest.json"):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        bmeta = json.loads((basis / "fit_only_basis_manifest.json").read_text())
        smeta = json.loads((support / "option_a_temporal_support_manifest.json").read_text())
        tmeta = json.loads((teachers / "fit_only_teachers_manifest.json").read_text())
        if bmeta.get("status") != "FIT_ONLY_BASIS_READY" or bmeta.get("test_access") is not False:
            raise ValueError("fit-only basis is not ready")
        if smeta.get("status") != "OPTION_A_TEMPORAL_SUPPORT_READY" or smeta.get("test_access") is not False:
            raise ValueError("fit-only temporal support is not ready")
        if tmeta.get("status") != "FIT_ONLY_TEACHERS_READY" or tmeta.get("test_access") is not False:
            raise ValueError("all five fit-only teachers are not ready")
        q_s = load(basis / "Q_s.npy")
        q_tau = load(support / "Q_tau_fit.npy")
        j_fit = load(support / "J_fit.npy")
        sensors = load(basis / "sensor_indices.npy")
        with np.load(dictionary, allow_pickle=False) as table:
            op = FitSeasonDictionaryOperator(
                Q_s=q_s, Q_tau=q_tau, J=j_fit, sensor_indices=sensors,
                carrier_offsets=table["carrier_offsets"],
                carrier_indices=table["carrier_indices"],
                carrier_signs=table["carrier_signs"], coded_signs=table["coded_signs"],
            )
        response_path = output / "sensor_response_fit.npy"
        if response_path.exists():
            response = load(response_path)
        else:
            response = op.sensor_matrix()
            np.save(response_path, response)
        if response.shape != (100, 1253, 480) or response.dtype != np.float64:
            raise ValueError(f"sensor response shape/dtype mismatch: {response.shape} {response.dtype}")
        # Identity keeps the dictionary coefficient parameterization explicit;
        # no legacy 832-pair inverse or full-Train map is reused.
        inverse = np.eye(480, dtype=np.float64)
        grams, report = task_grams(
            basis, response, inverse, teacher_dir=teachers, device=args.device,
        )
        for name, value in grams.items():
            np.save(output / f"{name}_gram.npy", np.asarray(value, dtype=np.float64))
        np.save(output / "inverse_energy_factor.npy", inverse)
        manifest = {
            "schema_version": "rp2_fitseason_task_grams_v1",
            "status": "FIT_ONLY_TASK_GRAMS_READY",
            "fit_indices": [0, 1253], "fit_pair_indices": [0, 1248],
            "test_access": False, "eval_source_opened": False,
            "candidate_generated": False, "solver_executed": False,
            "device": args.device, "parameterization": "480 fitseason dictionary coefficients",
            "operator": {"dictionary": str(dictionary.relative_to(ROOT)), "sha256": sha256(dictionary),
                         "basis_manifest_sha256": sha256(basis / "fit_only_basis_manifest.json"),
                         "support_manifest_sha256": sha256(support / "option_a_temporal_support_manifest.json")},
            "teachers_manifest": {"path": str((teachers / "fit_only_teachers_manifest.json").relative_to(ROOT)),
                                  "sha256": sha256(teachers / "fit_only_teachers_manifest.json")},
            "sensor_response": {"path": str(response_path.relative_to(ROOT)), "sha256": sha256(response_path),
                                "shape": list(response.shape), "dtype": str(response.dtype)},
            "grams": {name: {"path": str((output / f"{name}_gram.npy").relative_to(ROOT)),
                              "sha256": sha256(output / f"{name}_gram.npy"), "shape": list(np.asarray(value).shape),
                              "dtype": str(np.asarray(value).dtype)} for name, value in grams.items()},
            "report": report,
            "next_action": "Combine these fit-only Grams with a newly materialized exact detection map and energy Gram; do not solve yet.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)),
                          "gram_shapes": {name: list(np.asarray(value).shape) for name, value in grams.items()}}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {"schema_version": "rp2_fitseason_task_grams_v1", "status": "BLOCKED_FIT_ONLY_TASK_GRAMS",
                  "fit_indices": [0, 1253], "test_access": False, "eval_source_opened": False,
                  "candidate_generated": False, "solver_executed": False,
                  "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
