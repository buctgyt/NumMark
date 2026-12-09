#!/usr/bin/env python3
"""Solve the locked Full RP2-A fit-only candidate problem.

This script is the first candidate-producing step.  It reads only fit-only
Grams, compressed detection factors, and fit operator factors.  A candidate is
written only after Clarabel's status, every detection cone, normalized energy,
and the exact fit field read-back pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.rp2_da.fitseason_dictionary import FitSeasonDictionaryOperator
from src.watermark.rp2_da.fitseason_solver import DetectionConstraint, solve_fitseason_problem

ROOT = Path(__file__).resolve().parents[2]
BASIS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
DICT = ROOT / "results/rp2_independent_confirmation_v2/development/dictionary/carrier_fit_embed001.npz"
GRAMS = ROOT / "results/rp2_independent_confirmation_v2/development/task_grams"
ENERGY = ROOT / "results/rp2_independent_confirmation_v2/development/energy_gram"
DETECTION = ROOT / "results/rp2_independent_confirmation_v2/development/detection_soc"
OUT = ROOT / "results/rp2_independent_confirmation_v2/development/candidates/FULL_RP2_A_embed001"
N, M, P, D = 44219, 1253, 624, 480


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
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=["FULL_RP2_A", "TASK_OFF_A", "V2_ONLY_A"], default="FULL_RP2_A")
    p.add_argument("--no-energy-cap", action="store_true", help="diagnostic only: omit the locked normalized energy cap")
    p.add_argument("--diagnostic-only", action="store_true", help="write solver feasibility result without accepting a candidate")
    args = p.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "candidate_manifest.json"
    try:
        required = [
            BASIS / "fit_only_basis_manifest.json", SUPPORT / "option_a_temporal_support_manifest.json",
            DICT, GRAMS / "fitseason_task_grams_manifest.json", ENERGY / "energy_gram_normalized.npy",
            ENERGY / "fitseason_energy_gram_manifest.json", DETECTION / "fitseason_detection_soc_manifest.json",
            DETECTION / "R_all.npy", DETECTION / "score_affine_all.npy", DETECTION / "row_counts.npy",
        ]
        for path in required:
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        print("candidate: inputs present", flush=True)
        gmeta = json.loads((GRAMS / "fitseason_task_grams_manifest.json").read_text())
        emeta = json.loads((ENERGY / "fitseason_energy_gram_manifest.json").read_text())
        dmeta = json.loads((DETECTION / "fitseason_detection_soc_manifest.json").read_text())
        if gmeta.get("status") != "FIT_ONLY_TASK_GRAMS_READY" or gmeta.get("test_access") is not False:
            raise ValueError("fit-only task Grams are not ready")
        if emeta.get("status") != "FIT_ONLY_ENERGY_GRAM_READY" or emeta.get("test_access") is not False:
            raise ValueError("fit-only energy Gram is not ready")
        if dmeta.get("status") != "FIT_ONLY_DETECTION_SOC_READY" or dmeta.get("test_access") is not False:
            raise ValueError("fit-only detection SOC is not ready")
        q_s = load(BASIS / "Q_s.npy"); q_tau = load(SUPPORT / "Q_tau_fit.npy"); j_fit = load(SUPPORT / "J_fit.npy")
        sensors = load(BASIS / "sensor_indices.npy")
        with np.load(DICT, allow_pickle=False) as t:
            operator = FitSeasonDictionaryOperator(q_s, q_tau, j_fit, sensors, t["carrier_offsets"], t["carrier_indices"], t["carrier_signs"], t["coded_signs"])
        print("candidate: operator validated", flush=True)
        energy = load(ENERGY / "energy_gram_normalized.npy")
        gy, gq, gj = load(GRAMS / "Y_gram.npy"), load(GRAMS / "Q_gram.npy"), load(GRAMS / "J_gram.npy")
        factors = load(DETECTION / "R_all.npy")
        scores = load(DETECTION / "score_affine_all.npy")
        row_counts = load(DETECTION / "row_counts.npy")
        if energy.shape != (D, D) or gy.shape != (D, D) or gq.shape != (D, D) or gj.shape != (5, D, D):
            raise ValueError("fit Gram dimensions do not match 480 coefficient contract")
        if factors.shape != (240, D + 1, D + 1) or scores.shape != (240, D + 1) or row_counts.shape != (240,):
            raise ValueError("compressed detection dimensions do not match")
        print("candidate: grams and detection loaded", flush=True)
        detections = []
        for bit in range(240):
            nrows = int(row_counts[bit]); alpha = .05 * np.sqrt(nrows)
            detections.append(DetectionConstraint(
                norm_matrix=factors[bit, :, :D], norm_offset=factors[bit, :, D],
                score=scores[bit, :D], score_offset=float(scores[bit, D]),
                alpha=alpha, floor=alpha * 1e-12 * np.sqrt(nrows), name=f"bit_{bit:03d}"))
        print("candidate: constraints built", flush=True)
        energy_cap = None if args.no_energy_cap else 1.0
        if args.mode == "FULL_RP2_A":
            result = solve_fitseason_problem(
                energy_gram=energy, task_y_gram=gy, task_q_gram=gq,
                teacher_grams={90: gj[0], 91: gj[1], 92: gj[2], 93: gj[3], 94: gj[4]},
                mode=args.mode, detection=detections, energy_cap=energy_cap,
            )
        else:
            result = solve_fitseason_problem(
                energy_gram=energy, mode=args.mode, detection=detections, energy_cap=energy_cap,
            )
        print(f"candidate: solver returned {result.status}", flush=True)
        base = {"schema_version": "rp2_fitseason_candidate_v1", "method": "RP2-DA-OISST-FITSEASON-ROBUST-v1.82", "profile": args.mode, "energy_cap": energy_cap, "diagnostic_only": bool(args.diagnostic_only), "fit_indices": [0, M], "fit_pair_indices": [0, 1248], "test_access": False, "eval_source_opened": False, "device": args.device, "solver_status": result.status, "clarabel_status": result.clarabel_status, "solver_metadata": result.metadata, "violations": result.violations, "candidate_generated": False}
        if args.diagnostic_only:
            # Clarabel may return AlmostSolved after reaching a numerically
            # feasible point while declining the strict candidate contract
            # (which accepts only the exact ``Solved`` status).  Preserve that
            # distinction: this is a feasibility diagnostic, not a candidate.
            near_feasible = bool(result.z is not None and result.violations and
                                 max(result.violations.values()) <= 1e-5)
            base.update(status=("DIAGNOSTIC_FEASIBLE_NUMERICAL" if near_feasible else "DIAGNOSTIC_INFEASIBLE"), diagnostic_result=True, near_feasible=near_feasible)
            if result.z is not None:
                np.save(output / "diagnostic_z.npy", np.asarray(result.z, dtype=np.float64))
                base["diagnostic_z_path"] = str((output / "diagnostic_z.npy").relative_to(ROOT))
            manifest_path.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(base, ensure_ascii=False)); return 0 if result.accepted else 2
        if not result.accepted or result.z is None:
            base.update(status="CANDIDATE_GENERATION_FAILED", failure_reason="SOLVER_OR_HARD_GATE_FAILURE")
            manifest_path.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(base, ensure_ascii=False)); return 2
        z = np.asarray(result.z, dtype=np.float64)
        if z.shape != (D,) or not np.isfinite(z).all():
            raise ValueError("solver returned invalid coefficient vector")
        # Exact fit field read-back: this is the physical object behind the
        # normalized energy Gram, not a solver proxy.
        field = operator.apply(z)
        rms = float(np.sqrt(np.mean(field * field)))
        max_abs = float(np.max(np.abs(field)))
        pair = operator.apply_pair(z)
        rep_spatial = float(np.linalg.norm(operator.Q_s.T @ pair) / max(1.0, np.linalg.norm(pair)))
        rep_temporal = float(np.linalg.norm(pair @ operator.Q_tau) / max(1.0, np.linalg.norm(pair)))
        if rms > 0.00105 * (1 + 2e-6) or max_abs > 0.01 * (1 + 2e-6) or rep_spatial > 2e-8 or rep_temporal > 2e-8:
            base.update(status="CANDIDATE_GENERATION_FAILED", failure_reason="FIT_FIELD_READBACK_GATE_FAILURE", fit_readback={"rms_celsius": rms, "max_abs_celsius": max_abs, "representation_spatial_residual": rep_spatial, "representation_temporal_residual": rep_temporal})
            manifest_path.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(base, ensure_ascii=False)); return 2
        np.save(output / "coefficients_z.npy", z)
        np.save(output / "fit_field.npy", field)
        base.update(status="CANDIDATE_READY_PRE_EVAL", candidate_generated=True, coefficient_path=str((output / "coefficients_z.npy").relative_to(ROOT)), fit_field_path=str((output / "fit_field.npy").relative_to(ROOT)), fit_readback={"rms_celsius": rms, "max_abs_celsius": max_abs, "representation_spatial_residual": rep_spatial, "representation_temporal_residual": rep_temporal}, input_hashes={"task_grams": sha256(GRAMS / "fitseason_task_grams_manifest.json"), "energy": sha256(ENERGY / "energy_gram_normalized.npy"), "detection": sha256(DETECTION / "fitseason_detection_soc_manifest.json")})
        manifest_path.write_text(json.dumps(base, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(base, ensure_ascii=False)); return 0
    except Exception as exc:
        report = {"schema_version": "rp2_fitseason_candidate_v1", "status": "BLOCKED_FIT_ONLY_CANDIDATE", "fit_indices": [0, M], "test_access": False, "eval_source_opened": False, "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
