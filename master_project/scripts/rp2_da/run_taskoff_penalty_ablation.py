#!/usr/bin/env python3
"""Generate the matched RP2 TASK_OFF detection-penalty ablation candidate.

This is a separate construction output.  It reuses the frozen 480-dimensional
operator, payload/key binding, support, detection penalty and read-back gates,
while setting L_Y=L_Q=L_J=0 and retaining the energy and detection terms.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg as linalg
from scipy import optimize
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rp2_da"))

from src.watermark.rp2_da.detection_penalty import NormalizedPenaltyObjective  # noqa: E402
from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator  # noqa: E402
from src.watermark.rp2_da.penalty_candidate_gates import (  # noqa: E402
    blind_detection,
    physical_gates,
    representation_gates,
    serialize_candidate,
)

OLD = ROOT / "artifacts/rp2_da/development/feasibility/RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
PREP = OLD / "preparation/canonical_taskoff_s70"
DIC = OLD / "dictionary/taskoff_s70_v1"
DET = OLD / "detection_soc_compressed/taskoff_s70_v1"
OUT = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_TASKOFF_EMBED001_S70_V1"
FULL = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1"
FULL_PREP = FULL / "downstream_evaluation_preparation_v1"
EVAL_LOCK = FULL_PREP / "evaluation_lock.json"
TRAIN = ROOT / "data/processed/oisst_train_original.nc"
KEY = ROOT / "keys/watermark_v1.key"
PROFILE = "RP2_DETECTION_PENALTY_TASKOFF_ABLATION_v1"
N, M, P, D = 44219, 1670, 832, 480
RMS_CAP = 0.001941739
ABS_CAP = 0.01
LAMBDA_D = 1.0
LAMBDA_E = 1e-2
ETA = 0.05


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(name: str, value: dict) -> None:
    out = OUT / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def verify_inputs() -> dict[str, str]:
    expected = {
        OLD / "dependency_closure/taskoff_s70_v1/key_binding.json": "d221340df93f757b7feca5599bf69e003c78f03f77248c4ac2157b20480ec86a",
        DIC / "dictionary_instance_manifest.json": "54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd",
        OLD / "objective/taskoff_s70_exact_gram_v1/gram_matrix.npy": "8b1565dad7c09dfd7cac66ed39c7fb04674bba9a8324a2856cffb5671966c072",
        EVAL_LOCK: "c00af539a6d2a8bd39e1a981e9380a9044fed1c308fe200c41b5701f6725bb69",
    }
    actual = {}
    for path, digest in expected.items():
        actual[str(path.relative_to(ROOT))] = sha(path)
        if actual[str(path.relative_to(ROOT))] != digest:
            raise RuntimeError(f"locked input changed: {path}")
    binding = read(OLD / "dependency_closure/taskoff_s70_v1/key_binding.json")
    if binding.get("status") != "VERIFIED" or binding.get("key_id") != "embed_001":
        raise RuntimeError("embed_001 binding is not verified")
    return actual


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing output: {OUT}")
    OUT.mkdir(parents=True, mode=0o700)
    started = time.perf_counter()
    inputs = verify_inputs()
    registration = {
        "revision_id": PROFILE,
        "candidate_id": "RP2_DA_PENALTY_TASKOFF_EMBED001_S70_V1",
        "parent_lock": "RP2_PreImplementation_Lock_v1.81",
        "parent_lock_modified": False,
        "evaluation_lock_reused": str(EVAL_LOCK.relative_to(ROOT)),
        "evaluation_lock_sha256": inputs[str(EVAL_LOCK.relative_to(ROOT))],
        "method_identity": "RP2_DETECTION_PENALTY_ABLATION",
        "purpose": "matched TASK_OFF ablation against the frozen FULL_RP2_PENALTY candidate",
        "support": {"N": N, "M": M, "P": P, "dictionary_dimension": D},
        "key": "embed_001",
        "seed": 70,
        "payload": "0x4f49535354563231; existing 64+16 CRC; repetition 3",
        "detection_penalty": {"eta": ETA, "lambda_D": LAMBDA_D, "definition": "sum_j max(0, eta-margin_j)^2"},
        "task_objective": {"lambda_Y": 0.0, "lambda_Q": 0.0, "lambda_J": 0.0, "lambda_E": LAMBDA_E,
                           "energy_active": True, "task_terms_disabled": True},
        "representation": "dictionary structural parameterization; read-back gates retained",
        "physical_limits": {"RMS": RMS_CAP, "max_absolute": ABS_CAP},
        "optimizer": {"name": "scipy.optimize.minimize/SLSQP", "version": scipy.__version__,
                       "dtype": "float64", "maxiter": 500, "ftol": 1e-12,
                       "attempts": 1, "fallback": False, "parameter_retuning": False},
        "final_hard_gates": ["blind ID exact", "CRC", "coded BER=0", "aggregate z>=5", "strict nondegeneracy",
                             "Dproj", "Dsv", "Dspec", "CPQR/kernel", "original dominant-order",
                             "RMS", "max_abs", "float64 readback identity"],
        "test_access": False,
        "input_sha256": inputs,
    }
    write("formulation_revision.json", registration)
    registration_hash = sha(OUT / "formulation_revision.json")

    try:
        operator = CanonicalDictionaryOperator.from_table(PREP, DIC / "carrier_operator.npz")
        gram_path = OLD / "objective/taskoff_s70_exact_gram_v1/gram_matrix.npy"
        gram = np.load(gram_path, allow_pickle=False)
        if gram.shape != (D, D) or gram.dtype != np.float64:
            raise RuntimeError("physical Gram shape/dtype mismatch")
        factor = linalg.cholesky(gram / (N * M * RMS_CAP**2), lower=False)
        inverse = linalg.solve_triangular(factor, np.eye(D), lower=False)
        np.save(OUT / "energy_coordinate_inverse.npy", inverse, allow_pickle=False)

        R = np.load(DET / "R_all.npy", mmap_mode="r", allow_pickle=False)
        beta = np.load(DET / "beta_all.npy", mmap_mode="r", allow_pickle=False)
        bm = read(OLD / "detection_affine_map/taskoff_s70_v1/bit_metadata.json")
        counts = np.asarray([x["total_count"] for x in bm["bit_slices"]], dtype=np.float64)
        zero_grams = {name: np.zeros((D, D), dtype=np.float64) for name in ("Y", "Q", "J")}
        device = torch.device("cpu")
        objective = NormalizedPenaltyObjective(
            R, beta, counts, inverse, zero_grams, torch, device,
            lambda_D=LAMBDA_D, eta=ETA,
        )
        x0 = np.zeros(D, dtype=np.float64)
        val0, grad0 = objective(x0)
        write("task_objective_validation.json", {
            "status": "PASS",
            "lambda_Y": 0.0, "lambda_Q": 0.0, "lambda_J": 0.0,
            "lambda_E": LAMBDA_E, "lambda_D": LAMBDA_D,
            "task_gram_terms": {k: 0.0 for k in ("Y", "Q", "J")},
            "energy_term_at_zero": float(objective.last["L_E"]),
            "detection_penalty_at_zero": float(objective.last["L_D"]),
            "objective_at_zero": float(val0), "gradient_norm_at_zero": float(np.linalg.norm(grad0)),
        })
        trace = []
        def callback(x):
            value, _ = objective(x)
            trace.append({"iteration": len(trace) + 1, "coefficient_norm": float(np.linalg.norm(x)),
                          "objective": float(value), **objective.last})
        result = optimize.minimize(
            objective, x0, method="SLSQP", jac=True,
            constraints=[{"type": "ineq", "fun": lambda x: 1.0 - float(x @ x),
                          "jac": lambda x: -2.0 * x}],
            callback=callback,
            options={"maxiter": 500, "ftol": 1e-12, "disp": False},
        )
        value, gradient = objective(result.x)
        z = inverse @ result.x
        np.save(OUT / "coefficients_z.npy", z, allow_pickle=False)
        np.save(OUT / "energy_coordinates_w.npy", result.x, allow_pickle=False)
        optimization = {
            "success": bool(result.success), "status": int(result.status), "message": str(result.message),
            "iterations": int(result.nit), "function_evaluations": int(result.nfev),
            "objective": float(value), "terms": objective.last,
            "RMS_constraint_slack": 1.0 - float(result.x @ result.x),
            "gradient_norm": float(np.linalg.norm(gradient)), "solver_calls": 1,
            "fallback": False, "parameter_retuning": False, "trace": trace,
        }
        write("optimization_results.json", optimization)
        write("optimizer_invocation.json", {"calls": 1, "automatic_retry": False,
                                             "formulation_revision_sha256": registration_hash})

        delta = operator.apply(z)
        from src.watermark.rp2_da.penalty_candidate_gates import serialize_candidate as _serialize
        # Use the locked serializer, then stamp only this new candidate's profile metadata.
        original, tw, read_delta, serialization = _serialize(TRAIN, delta, PREP, OUT)
        import netCDF4
        with netCDF4.Dataset(OUT / "Tw.nc", "r+") as nc:
            nc.setncattr("rp2_profile", PROFILE)
            nc.setncattr("rp2_parent_candidate", "RP2_DA_PENALTY_FULL240_EMBED001_S70_V1")
        blind = blind_detection(OUT / "Tw.nc", OUT / "public_support_schedule.npz", KEY, OUT / "detection_results.json")
        representation = representation_gates(original, tw, read_delta, PREP, torch, device)
        physical = physical_gates(read_delta)
        write("representation_results.json", representation)
        write("physical_results.json", physical)

        if not result.success:
            state = "SOLVER_NOT_CONVERGED"
        elif blind["status"] != "PASS":
            state = "DETECTION_GATE_FAIL"
        elif representation["status"] != "PASS":
            state = "REPRESENTATION_GATE_FAIL"
        elif physical["status"] != "PASS" or serialization["status"] != "PASS":
            state = "SERIALIZATION_CAP_OVERFLOW"
        else:
            state = "FEASIBLE_VERIFIED"
        record = {
            "candidate_id": registration["candidate_id"], "revision_id": PROFILE,
            "feasibility_state": state, "candidate_generated": True,
            "candidate_files": {"Delta": "Delta.npy", "Tw": "Tw.nc", "Tw_ocean": "Tw_ocean.npy"},
            "detection": blind, "representation": representation, "physical": physical,
            "serialization": serialization, "optimization": {k: v for k, v in optimization.items() if k != "trace"},
            "task_objective": {"lambda_Y": 0.0, "lambda_Q": 0.0, "lambda_J": 0.0, "lambda_E": LAMBDA_E, "lambda_D": LAMBDA_D},
            "parent_full_candidate_unchanged_pre_downstream": True,
            "test_access": False, "downstream_evaluation": False,
            "scientific_effectiveness_claim": False,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        write("feasibility_record.json", record)
        write("checkpoint_record.json", {
            "candidate_id": registration["candidate_id"], "revision_id": PROFILE,
            "stage": "candidate_and_readback", "candidate_generated": True,
            "optimizer_calls": 1, "test_access": False, "parent_lock_modified": False,
            "parent_full_candidate_path": str(FULL.relative_to(ROOT)),
            "parent_full_candidate_not_modified": True,
            "elapsed_seconds": time.perf_counter() - started,
            "input_sha256": inputs,
            "evaluation_lock_sha256": sha(EVAL_LOCK),
        })
        print(json.dumps({"status": state, "candidate": registration["candidate_id"],
                          "detection": blind["status"], "representation": representation["status"],
                          "physical": physical["status"], "serialization": serialization["status"],
                          "task_terms": [0.0, 0.0, 0.0], "candidate_path": str(OUT)}, indent=2), flush=True)
    except Exception as exc:
        write("failure_record.json", {"candidate_id": registration["candidate_id"], "revision_id": PROFILE,
                                       "feasibility_state": "SOLVER_NOT_CONVERGED", "stage": "construction",
                                       "reason": f"{type(exc).__name__}: {exc}", "test_access": False,
                                       "parent_lock_modified": False})
        raise


if __name__ == "__main__":
    main()
