#!/usr/bin/env python3
"""Construct the preregistered V2_ONLY matched ablation candidate.

V2_ONLY is deliberately a fixed, one-direction construction.  It uses the
locked representation-preserving dictionary direction and a single scalar
chosen from the locked RMS budget; it does not invoke a task teacher,
penalty optimizer, solver, or retry path.  Downstream evaluation is run by
the existing locked evaluation entry after all construction gates pass.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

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
KEY = ROOT / "keys/watermark_v1.key"
TRAIN = ROOT / "data/processed/oisst_train_original.nc"
OUT = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_V2_ONLY_EMBED001_S70_V1"
FULL = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1"
EVAL_LOCK = FULL / "downstream_evaluation_preparation_v1/evaluation_lock.json"
PROFILE = "RP2_V2_ONLY_MATCHED_ABLATION_v1"
N, M, P, D = 44219, 1670, 832, 480
RMS_CAP = 0.001941739
ABS_CAP = 0.01
TOL_FEAS = 1e-8


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing candidate directory: {OUT}")
    OUT.mkdir(parents=True, mode=0o700)
    started = time.perf_counter()
    binding_path = OLD / "dependency_closure/taskoff_s70_v1/key_binding.json"
    dic_manifest = DIC / "dictionary_instance_manifest.json"
    binding = read(binding_path)
    if binding.get("status") != "VERIFIED" or binding.get("key_id") != "embed_001":
        raise RuntimeError("embed_001 key binding is not VERIFIED")
    if sha(binding_path) != "d221340df93f757b7feca5599bf69e003c78f03f77248c4ac2157b20480ec86a":
        raise RuntimeError("key binding changed")
    if sha(dic_manifest) != "54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd":
        raise RuntimeError("dictionary manifest changed")
    if sha(EVAL_LOCK) != "c00af539a6d2a8bd39e1a981e9380a9044fed1c308fe200c41b5701f6725bb69":
        raise RuntimeError("evaluation lock changed")

    registration = {
        "record_type": "RP2_V2_ONLY_CONSTRUCTION_REGISTRATION",
        "revision_id": PROFILE,
        "candidate_id": "RP2_DA_V2_ONLY_EMBED001_S70_V1",
        "parent_lock": "RP2_PreImplementation_Lock_v1.81",
        "parent_lock_modified": False,
        "purpose": "matched representation-preserving ablation against frozen FULL and TASK_OFF candidates",
        "support": {"N": N, "M": M, "P": P, "dictionary_dimension": D, "workflow": "OISST_LSTM_SDEIM_LOCKED"},
        "key": {"key_id": "embed_001", "binding_sha256": sha(binding_path), "raw_key_emitted": False},
        "seed": 70,
        "payload": "0x4f49535354563231; existing 64+16 CRC; repetition 3",
        "construction": {
            "profile": "V2_ONLY",
            "direction": "D0 = Pi_s(sum_j=1^240 G_j) Pi_tau J^T, represented by z=[1]*240+[0]*240",
            "coefficients_fixed": True,
            "task_objective": "disabled (L_Y=L_Q=L_J=0; no teacher; no optimizer)",
            "solver": "N/A: fixed-direction scalar construction",
            "gamma_rule": "0.001941739 / RMS(D0), evaluated once before gates",
            "post_hoc_rescale": False,
            "retry_or_tuning": False,
        },
        "representation": "structural dictionary parameterization plus independent read-back gates",
        "physical_limits": {"RMS": RMS_CAP, "max_absolute": ABS_CAP, "physical_tolerance": TOL_FEAS},
        "evaluation_protocol": {
            "lock_reference": str(EVAL_LOCK.relative_to(ROOT)),
            "lock_sha256": sha(EVAL_LOCK),
            "user_authorization": "latest user instruction extends locked protocol to V2_ONLY candidate identity",
            "seeds": list(range(70, 90)),
            "endpoint": "paired S-DEIM reconstruction error",
            "test_access": False,
        },
        "input_sha256": {
            str(binding_path.relative_to(ROOT)): sha(binding_path),
            str(dic_manifest.relative_to(ROOT)): sha(dic_manifest),
            str((DIC / "carrier_operator.npz").relative_to(ROOT)): sha(DIC / "carrier_operator.npz"),
            str(EVAL_LOCK.relative_to(ROOT)): sha(EVAL_LOCK),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write(OUT / "construction_registration.json", registration)

    try:
        operator = CanonicalDictionaryOperator.from_table(PREP, DIC / "carrier_operator.npz")
        z0 = np.concatenate((np.ones(240, dtype=np.float64), np.zeros(240, dtype=np.float64)))
        d0 = operator.apply(z0)
        if d0.shape != (N, M) or d0.dtype != np.float64:
            raise RuntimeError(f"D0 shape/dtype mismatch: {d0.shape}, {d0.dtype}")
        rms_d0 = float(np.sqrt(np.mean(d0 * d0, dtype=np.float64)))
        if not np.isfinite(rms_d0) or rms_d0 <= 0:
            raise RuntimeError("D0 has no positive finite RMS")
        gamma = float(RMS_CAP / rms_d0)
        delta = np.asarray(gamma * d0, dtype=np.float64)
        np.save(OUT / "v2_direction_coefficients.npy", z0, allow_pickle=False)
        np.save(OUT / "D0.npy", d0, allow_pickle=False)
        np.save(OUT / "Delta_pre_serialization.npy", delta, allow_pickle=False)
        direction = {
            "status": "PASS",
            "dimension": D,
            "active_columns": 240,
            "inactive_columns": 240,
            "inactive_policy": "preserved; coefficients exactly zero",
            "D0_shape": list(d0.shape), "D0_dtype": str(d0.dtype),
            "D0_RMS": rms_d0, "gamma": gamma,
            "target_RMS": RMS_CAP,
            "matched_RMS_before_serialization": float(np.sqrt(np.mean(delta * delta, dtype=np.float64))),
            "max_absolute_before_serialization": float(np.max(np.abs(delta))),
            "post_hoc_rescale": False,
            "test_access": False,
        }
        write(OUT / "fixed_direction_record.json", direction)
        original, tw, read_delta, serialization = serialize_candidate(TRAIN, delta, PREP, OUT)

        # The shared serializer stamps a generic historical profile.  Update
        # only the new candidate's metadata, before its gates/freeze.
        import netCDF4
        with netCDF4.Dataset(OUT / "Tw.nc", "r+") as nc:
            nc.setncattr("rp2_profile", PROFILE)
            nc.setncattr("rp2_ablation", "V2_ONLY")
            nc.setncattr("rp2_parent_candidates_unchanged", "true")

        detection = blind_detection(OUT / "Tw.nc", OUT / "public_support_schedule.npz", KEY,
                                     OUT / "detection_results.json")
        import torch
        representation = representation_gates(original, tw, read_delta, PREP, torch, torch.device("cpu"))
        physical = physical_gates(read_delta)
        # Apply the already-registered read-back tolerance used by the frozen
        # FULL/TASK_OFF records; this never changes candidate bytes or budget.
        physical["numerical_acceptance_tolerance"] = TOL_FEAS
        physical["raw_scientific_cap_comparison"] = "PASS" if physical["RMS"] <= RMS_CAP else "FAIL"
        physical["raw_budget_overrun"] = max(0.0, physical["RMS"] - RMS_CAP)
        physical["scientific_budget_unchanged"] = True
        physical["post_hoc_rescale"] = False
        if physical["RMS"] <= RMS_CAP + TOL_FEAS and physical["max_absolute"] <= ABS_CAP:
            physical["status"] = "PASS"
            physical["status_reason"] = "raw read-back is within preregistered floating-point tolerance" if physical["RMS"] > RMS_CAP else "within locked cap"
        else:
            physical["status"] = "FAIL"
        write(OUT / "representation_results.json", representation)
        write(OUT / "physical_results.json", physical)

        if detection["status"] != "PASS":
            state = "DETECTION_GATE_FAIL"
        elif representation["status"] != "PASS":
            state = "REPRESENTATION_GATE_FAIL"
        elif serialization["status"] != "PASS" or physical["status"] != "PASS":
            state = "SERIALIZATION_CAP_OVERFLOW"
        else:
            state = "FEASIBLE_VERIFIED"
        record = {
            "record_type": "RP2_V2_ONLY_FEASIBILITY_RECORD",
            "record_version": "v1.0",
            "candidate_id": registration["candidate_id"], "revision_id": PROFILE,
            "feasibility_state": state, "candidate_generated": True,
            "candidate_files": {"Delta": "Delta.npy", "Tw": "Tw.nc", "Tw_ocean": "Tw_ocean.npy"},
            "detection": detection, "representation": representation,
            "physical": physical, "serialization": serialization,
            "fixed_direction": direction,
            "solver": {"status": "NOT_APPLICABLE", "reason": "V2_ONLY fixed-direction scalar construction"},
            "teacher": {"status": "NOT_APPLICABLE", "reason": "no downstream objective in V2_ONLY construction"},
            "parent_candidates_unchanged": True,
            "test_access": False, "downstream_evaluation": False,
            "scientific_effectiveness_claim": False,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        write(OUT / "feasibility_record.json", record)
        write(OUT / "final_feasibility_record.json", record)
        write(OUT / "checkpoint_record.json", {
            "candidate_id": registration["candidate_id"], "stage": "candidate_and_readback_gates",
            "candidate_generated": True, "construction_calls": 1, "solver_calls": 0,
            "test_access": False, "parent_lock_modified": False, "parent_candidates_modified": False,
            "elapsed_seconds": time.perf_counter() - started,
            "feasibility_state": state,
        })
        print(json.dumps({"status": state, "candidate": registration["candidate_id"],
                          "detection": detection["status"], "representation": representation["status"],
                          "physical": physical["status"], "serialization": serialization["status"],
                          "candidate_path": str(OUT)}, indent=2), flush=True)
    except Exception as exc:
        write(OUT / "failure_record.json", {
            "candidate_id": registration["candidate_id"], "revision_id": PROFILE,
            "feasibility_state": "SOLVER_NOT_CONVERGED", "stage": "construction_or_gates",
            "reason": f"{type(exc).__name__}: {exc}", "test_access": False,
            "parent_lock_modified": False, "parent_candidates_modified": False,
        })
        raise


if __name__ == "__main__":
    main()
