#!/usr/bin/env python3
"""One matched FULL-penalty construction with the hard sensor-null equality.

All 480 dictionary coefficients remain present.  The exact observation map
is compressed into an equivalent full-rank equality only after rank and
factorization checks.  Failed gates prohibit downstream Test execution.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

# Fixed deterministic CPU construction policy, also used by TASK_OFF.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import scipy
from scipy import linalg, optimize
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
from src.watermark.rp2_da.detection_penalty import (
    NormalizedPenaltyObjective, sensor_dictionary, validate_sensor_map,
)
from src.watermark.rp2_da.penalty_candidate_gates import (
    serialize_candidate, representation_gates, physical_gates, blind_detection,
)

BASE = ROOT / "artifacts/rp2_da/development/feasibility"
OLD = BASE / "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
PREP = OLD / "preparation/canonical_taskoff_s70"
DIC = OLD / "dictionary/taskoff_s70_v1"
DET = OLD / "detection_soc_compressed/taskoff_s70_v1"
FULL = BASE / "RP2_DA_PENALTY_FULL240_EMBED001_S70_V1"
TASKOFF = BASE / "RP2_DA_PENALTY_TASKOFF_EMBED001_S70_V1"
V2 = BASE / "RP2_DA_V2_ONLY_EMBED001_S70_V1"
EVAL_LOCK = FULL / "downstream_evaluation_preparation_v1/evaluation_lock.json"
CELL = "RP2_DA_PENALTY_SENSOR_NULL_EMBED001_S70_V1"
OUT = BASE / CELL
TRAIN = ROOT / "data/processed/oisst_train_original.nc"
KEY = ROOT / "keys/watermark_v1.key"
SEEDS = list(range(70, 90))
SCALE = 0.01
TOL = 1e-8


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def progress(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def positive_gram_certificate(matrix):
    """Conservative lower bound for a materialized float64 map's sigma_min.

    Account for Gram summation, Cholesky reconstruction and inverse error.
    This certifies the supplied numerical map, not unbounded input error.
    Operator formation is checked separately against apply/adjoint probes.
    """
    rows, columns = matrix.shape
    gram = matrix.T @ matrix
    gram = (gram + gram.T) / 2
    chol = linalg.cholesky(gram, lower=True)
    inverse = linalg.solve_triangular(chol, np.eye(columns), lower=True)
    unit = np.finfo(float).eps / 2
    gamma_rows = rows * unit / (1 - rows * unit)
    gamma_cols = columns * unit / (1 - columns * unit)
    gram_error = gamma_rows * float(np.sum(matrix * matrix))
    inverse_error_raw = linalg.norm(np.eye(columns) - chol @ inverse, "fro")
    inverse_error = float(inverse_error_raw + 32 * gamma_cols *
                          (linalg.norm(chol, "fro") * linalg.norm(inverse, "fro") + np.sqrt(columns)))
    reconstruction = float(linalg.norm(gram - chol @ chol.T, "fro"))
    chol_padding = float(32 * gamma_cols * (linalg.norm(chol, "fro")**2 + linalg.norm(gram, "fro")))
    lower = float((max(0., 1 - inverse_error) / linalg.norm(inverse, "fro"))**2
                  - gram_error - reconstruction - chol_padding)
    eigenvalues = linalg.eigvalsh(gram)
    singular = np.sqrt(np.maximum(eigenvalues, 0))
    tolerance = max(matrix.shape) * np.finfo(float).eps * singular[-1]
    report = {
        "status": "PASS" if lower > 0 and inverse_error < 1 else "FAIL",
        "scope": "positive-definiteness of the supplied float64 sensor map; formation parity checked separately",
        "shape": list(matrix.shape), "dtype": str(matrix.dtype),
        "rank": int(np.count_nonzero(singular > tolerance)),
        "nullity": int(columns - np.count_nonzero(singular > tolerance)),
        "rank_tolerance": float(tolerance), "singular_min_estimate": float(singular[0]),
        "singular_max_estimate": float(singular[-1]),
        "condition_estimate": float(singular[-1] / singular[0]),
        "lambda_min_lower_bound": lower,
        "sigma_min_lower_bound": float(np.sqrt(lower)) if lower > 0 else None,
        "gram_roundoff_bound": gram_error, "inverse_residual_with_padding": inverse_error,
        "cholesky_reconstruction_residual": reconstruction, "cholesky_roundoff_padding": chol_padding,
    }
    return gram, chol.T, report


def blocked_evaluation(state):
    reason = f"pre-Test eligibility failed: {state}; SENSOR_NULL has no gate-accepted candidate"
    slots = [{"seed": s, "status": "NOT_RUN", "reason": reason,
              "original": None, "watermarked": None, "paired_delta_RE": None} for s in SEEDS]
    common = {"candidate_id": CELL, "workflow_id": "OISST_LSTM_SDEIM_LOCKED",
              "status": "NOT_RUN_PRETEST_GATE_FAILURE", "reason": reason,
              "seeds": SEEDS, "scheduled_pairs": 20, "valid_pairs": 0,
              "missing_pairs": 20, "test_access": False, "evaluation_lock_modified": False}
    write("downstream_evaluation_execution_v1/paired_summary.json", common | {
        "mean_delta_RE": None, "confidence_interval_90": None, "per_seed": slots,
        "epsilon_RE": .005, "alpha": .05, "composite_score": False})
    write("downstream_evaluation_execution_v1/tost_result.json", common | {
        "metric": "mean reconstruction error", "epsilon_RE": .005, "alpha": .05,
        "lower_p_value": None, "upper_p_value": None, "statistically_equivalent": None})
    write("downstream_evaluation_execution_v1/downstream_evaluation_record.json", common)
    full_summary = FULL / "downstream_evaluation_preparation_v1/downstream_evaluation_execution_v1/paired_summary.json"
    full_re = read(full_summary)["RE"]
    write("full_vs_sensor_null_comparison.json", {
        "status": "NOT_ESTIMABLE", "reason": reason, "scheduled_pairs": 20, "valid_pairs": 0,
        "full_candidate": FULL.name, "sensor_null_candidate": CELL,
        "full_existing_RE": full_re, "full_reference_sha256": sha(full_summary),
        "sensor_null_mean_delta_RE": None, "signed_FULL_minus_SENSOR_NULL": None,
        "absolute_drift_contrast": None, "confidence_interval": None,
        "observation_pathway_sufficiency": "NOT_IDENTIFIED_BY_THIS_CONTROL",
        "interpretation": "No matched gate-accepted SENSOR_NULL watermark exists in this attempt. Zero perturbation equivalence cannot test the observation mechanism.",
        "no_effectiveness_or_superiority_claim": True, "test_access_this_run": False,
    })


def worker():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    start = time.monotonic()
    stage, calls, generated = "identity", 0, False
    protected = {}
    torch.set_num_threads(1)
    torch.manual_seed(70)
    np.random.seed(70)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Bound wall time without scientific-parameter adaptation.
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("21600 second execution limit")))
    signal.alarm(21600)
    try:
        for folder in (FULL, TASKOFF, V2):
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    protected[str(path.relative_to(ROOT))] = sha(path)
        checkpoint = read(FULL / "checkpoint_record.json")
        for name, expected in checkpoint["input_sha256"].items():
            actual = sha(ROOT / name)
            if actual != expected:
                raise ValueError(f"FULL construction input changed: {name}")
            protected[name] = actual
        if sha(EVAL_LOCK) != "c00af539a6d2a8bd39e1a981e9380a9044fed1c308fe200c41b5701f6725bb69":
            raise ValueError("Evaluation lock changed")
        lock = read(EVAL_LOCK)
        for record in lock["candidate_identity"]["artifacts"].values():
            if sha(ROOT / record["path"]) != record["sha256"]:
                raise ValueError(f"FULL candidate changed: {record['path']}")
        if lock["evaluation_contract"]["paired_seed_list"] != SEEDS:
            raise ValueError("Seed mismatch")
        binding = read(OLD / "dependency_closure/taskoff_s70_v1/key_binding.json")
        if binding["status"] != "VERIFIED" or binding["key_id"] != "embed_001":
            raise ValueError("Key binding mismatch")
        parent = read(FULL / "formulation_revision.json")
        if parent["task_weights"] != {"Y": 1., "Q": 1., "J": 1.} or parent["lambda_D"] != 1.:
            raise ValueError("Parent objective mismatch")
        registration = {
            "candidate_id": CELL, "profile": "SENSOR_NULL", "parent_profile": FULL.name,
            "authority": "User authorizes matched SENSOR_NULL ablation of the frozen FULL penalty construction",
            "scientific_lock": "RP2_PreImplementation_Lock_v1.81", "scientific_lock_modified": False,
            "new_hard_constraint": "S^T Delta = 0; S fixed from full Original Train CPQR",
            "equality_acceptance": {"scale_degC": SCALE, "normalized_infinity_tolerance": TOL},
            "equality_implementation": "Use the exact float64 sensor restriction H=S^TD and its positive Gram Cholesky factor; retain 480 coefficients and every equality direction; do not prune",
            "rank_deficiency_policy": "stop with diagnostic record if positive Gram certificate fails; no equality truncation or fallback",
            "task_weights": parent["task_weights"], "lambda_D": 1., "lambda_E": .01,
            "detection_penalty_eta": .05, "task_Grams": "reuse immutable FULL Grams from the same frozen teachers; evaluate, do not hardcode zero",
            "optimizer": parent["optimizer"], "optimizer_attempts": 1,
            "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                        "torch": torch.__version__, "device": "cpu", "construction_threads": 1,
                        "deterministic_algorithms": True, "tf32": False},
            "dictionary_dimension": 480, "support": {"N": 44219, "M": 1670, "P": 832},
            "payload": "0x4f49535354563231", "key": "embed_001", "construction_seed": 70,
            "teacher_seeds": [90, 91, 92, 93, 94], "teacher_fit": "frozen full Original Train; no retraining",
            "RMS_budget": .001941739, "max_abs_budget": .01,
            "readback_RMS_tolerance": TOL, "same_FINAL_detection_gate_as_FULL": True,
            "trust_ball": False, "original_dominant_order_gate": "||R+Delta||2 <= sigma_300-0.1",
            "evaluation_protocol": lock["evaluation_contract"], "evaluation_lock_sha256": sha(EVAL_LOCK),
            "evaluation_authority": "User extends the frozen protocol to SENSOR_NULL after all pre-Test gates pass",
            "failure_policy": "retain failed candidate; no tuning/retry; downstream metrics null and scheduled seed slots retained",
            "prohibited": ["dictionary change", "post-hoc sensor zeroing", "clipping", "rescale", "threshold change", "Test before gates"],
            "registered_utc": datetime.now(timezone.utc).isoformat(), "test_access": False,
        }
        write("construction_registration.json", registration)
        write("protected_inputs_before.json", protected)
        progress(stage="identities_verified", protected_files=len(protected))
        stage = "sensor_restriction"
        operator = CanonicalDictionaryOperator.from_table(PREP, DIC / "carrier_operator.npz")
        response = sensor_dictionary(operator, lambda done, total: progress(stage=stage, done=done, total=total))
        parity = validate_sensor_map(operator, response)
        write("sensor_operator_validation.json", parity)
        H = response.reshape(100 * 1670, 480)
        np.save(OUT / "sensor_restriction_matrix.npy", H, allow_pickle=False)
        _, _, rank = positive_gram_certificate(H)
        write("sensor_rank_certificate.json", rank)
        if rank["status"] != "PASS" or rank["rank"] != 480:
            raise RuntimeError("Sensor restriction positive rank certificate unavailable; no constraints removed")

        physical_gram = np.load(OLD / "objective/taskoff_s70_exact_gram_v1/gram_matrix.npy", allow_pickle=False)
        factor = linalg.cholesky(physical_gram / (44219 * 1670 * .001941739**2), lower=False)
        inverse = np.load(FULL / "energy_coordinate_inverse.npy", allow_pickle=False)
        if linalg.norm(factor @ inverse - np.eye(480), "fro") > 1e-10:
            raise ValueError("FULL energy coordinates do not match current dictionary Gram")
        Hw = H @ inverse
        _, equality, energy_rank = positive_gram_certificate(Hw)
        write("sensor_energy_rank_certificate.json", energy_rank)
        if energy_rank["status"] != "PASS":
            raise RuntimeError("Energy-coordinate sensor rank cannot be verified")
        # Normalize rows by strictly positive constants; the zero set is unchanged.
        scales = np.linalg.norm(equality, axis=1)
        if not np.all(scales > 0):
            raise ValueError("Invalid equality row scale")
        equality /= scales[:, None]
        np.save(OUT / "sensor_equality_matrix.npy", equality, allow_pickle=False)
        np.save(OUT / "sensor_equality_row_scales.npy", scales, allow_pickle=False)
        checks = []
        for probe in ((np.arange(480) % 17 - 8).astype(float), np.where(np.arange(480) % 2, 1., -1.)):
            probe /= linalg.norm(probe)
            left = float(linalg.norm(Hw @ probe)**2)
            right = float(linalg.norm(scales * (equality @ probe))**2)
            checks.append(abs(left - right) / max(left, right, 1e-300))
        if max(checks) > 1e-10:
            raise ValueError("Compressed equality is not equivalent to exact sensor restriction")
        std = np.load(PREP / "input_std.npy", allow_pickle=False)
        normalized = Hw.reshape(100, 1670, 480) / std[:, None, None]
        gy = normalized.reshape(-1, 480).T @ normalized.reshape(-1, 480) / (100 * 1670)
        grams = {name: np.load(FULL / f"task_Gram_{name}.npy", allow_pickle=False) for name in ("Y", "Q", "J")}
        gram_parity = float(linalg.norm(gy - grams["Y"], "fro") / linalg.norm(grams["Y"], "fro"))
        if gram_parity > 1e-10:
            raise ValueError("FULL cached task Gram differs from exact sensor map/normalization")
        write("sensor_equality_validation.json", {
            "status": "PASS", "dimension": 480, "pruning": False,
            "sensor_operator_parity": parity, "equality_energy_relative_errors": checks,
            "cached_FULL_LY_Gram_relative_error": gram_parity,
            "exact_equality_nullity": 0, "consequence": "S^TDz=0 implies z=0 for the verified full-column-rank numerical map",
            "task_weights_still_active": True, "soft_sensor_penalty": False})
        del response, H, Hw, normalized, gy
        progress(stage="sensor_constraint_ready", rank=rank["rank"], nullity=rank["nullity"],
                 sigma_min=rank["singular_min_estimate"], certified_sigma_min=rank["sigma_min_lower_bound"])
        stage = "optimization"
        counts = np.array([x["total_count"] for x in read(OLD / "detection_affine_map/taskoff_s70_v1/bit_metadata.json")["bit_slices"]], dtype=float)
        objective = NormalizedPenaltyObjective(np.load(DET / "R_all.npy", mmap_mode="r"),
                    np.load(DET / "beta_all.npy", mmap_mode="r"), counts, inverse, grams,
                    torch, torch.device("cpu"), lambda_D=1., eta=.05)
        calls = 1
        write("optimizer_invocation.json", {"calls": calls, "automatic_retry": False,
              "registration_sha256": sha(OUT / "construction_registration.json")})
        result = optimize.minimize(objective, np.zeros(480), method="SLSQP", jac=True,
            constraints=[{"type": "ineq", "fun": lambda x: 1.-float(x@x), "jac": lambda x: -2*x},
                         {"type": "eq", "fun": lambda x: equality @ x, "jac": lambda x: equality}],
            options={"maxiter": 500, "ftol": 1e-12, "disp": False})
        value, gradient = objective(result.x)
        z = inverse @ result.x
        multipliers = linalg.solve(equality.T, -gradient)
        stat = float(linalg.norm(gradient + equality.T @ multipliers) / max(1., linalg.norm(gradient)))
        optimization = {"success": bool(result.success), "status": int(result.status), "message": str(result.message),
            "iterations": int(result.nit), "function_evaluations": int(result.nfev), "objective": value,
            "terms": objective.last, "task_weights": {"Y": 1., "Q": 1., "J": 1.},
            "RMS_constraint_slack": 1.-float(result.x@result.x),
            "equality_residual_inf": float(np.max(np.abs(equality@result.x))),
            "coefficient_norm": float(linalg.norm(z)), "stationarity_relative_residual": stat,
            "optimizer_calls": calls, "fallback": False, "parameter_retuning": False,
            "global_claim_scope": "singleton equality feasible set when sensor rank certificate PASS; this is not a detection-feasible watermark"}
        np.save(OUT / "coefficients_z.npy", z, allow_pickle=False)
        np.save(OUT / "energy_coordinates_w.npy", result.x, allow_pickle=False)
        write("optimization_results.json", optimization)
        progress(stage="optimization_complete", **optimization)
        stage = "candidate_and_gates"
        delta = operator.apply(z)
        original, tw, read_delta, serialization = serialize_candidate(TRAIN, delta, PREP, OUT)
        generated = True
        import netCDF4
        with netCDF4.Dataset(OUT / "Tw.nc", "r+") as nc:
            nc.setncattr("rp2_profile", "SENSOR_NULL")
            nc.setncattr("rp2_parent_candidate", FULL.name)
            nc.setncattr("rp2_sensor_null_constraint", "S^T Delta = 0, fixed Original Train S")
        sensor_delta = read_delta[operator.sensor_indices]
        residual = float(np.max(np.abs(sensor_delta)))
        null_gate = {"status": "PASS" if residual / SCALE <= TOL else "FAIL",
            "raw_inf_norm": residual, "raw_frobenius_norm": float(linalg.norm(sensor_delta, "fro")),
            "normalized_inf_residual": residual / SCALE, "scale_degC": SCALE, "tolerance": TOL,
            "relative_frobenius_to_Delta": float(linalg.norm(sensor_delta, "fro") / linalg.norm(read_delta, "fro")) if np.any(read_delta) else None,
            "relative_residual_note": "null if Delta is exactly zero; absolute scaled check still applies",
            "zero_perturbation": bool(not np.any(read_delta)), "readback_used": True}
        write("sensor_null_results.json", null_gate)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--blind-check"], check=True)
        detection = read(OUT / "detection_results.json")
        progress(stage="blind_detection", status=detection["status"], coded_BER=detection["coded_BER"],
                 z_score=detection["z_score"], sensor_null=null_gate)
        representation = representation_gates(original, tw, read_delta, PREP, torch, torch.device("cpu"),
                                              progress=lambda row: progress(**row))
        physical = physical_gates(read_delta)
        physical.update(numerical_acceptance_tolerance=TOL, scientific_budget_unchanged=True,
                        raw_scientific_cap_comparison=physical["status"])
        if physical["RMS"] <= .001941739 + TOL and physical["max_absolute"] <= .01:
            physical["status"] = "PASS"
        write("representation_results.json", representation)
        write("physical_results.json", physical)
        if not result.success:
            state = "SOLVER_NOT_CONVERGED"
        elif null_gate["status"] != "PASS":
            state = "REPRESENTATION_GATE_FAIL"
        elif detection["status"] != "PASS":
            state = "DETECTION_GATE_FAIL"
        elif representation["status"] != "PASS":
            state = "REPRESENTATION_GATE_FAIL"
        elif physical["status"] != "PASS" or serialization["status"] != "PASS":
            state = "SERIALIZATION_CAP_OVERFLOW"
        else:
            state = "FEASIBLE_VERIFIED"
        record = {"candidate_id": CELL, "profile": "SENSOR_NULL", "parent": FULL.name,
            "feasibility_state": state, "candidate_generated": True, "accepted_watermark": state == "FEASIBLE_VERIFIED",
            "candidate_files": {"Delta": "Delta.npy", "Tw": "Tw.nc"},
            "sensor_null": null_gate, "detection": detection, "representation": representation,
            "physical": physical, "serialization": serialization, "optimization": optimization,
            "sensor_rank": rank, "test_access": False, "downstream_evaluation": False,
            "reason": "SENSOR_NULL_GATE_FAILURE" if state != "FEASIBLE_VERIFIED" else None,
            "scientific_effectiveness_claim": False, "scientific_lock_modified": False,
            "created_utc": datetime.now(timezone.utc).isoformat()}
        write("feasibility_record.json", record)
        write("final_feasibility_record.json", record)
        if state != "FEASIBLE_VERIFIED":
            write("failure_record.json", record)
            blocked_evaluation(state)
        write("candidate_freeze.json", {"candidate_id": CELL, "accepted": state == "FEASIBLE_VERIFIED",
            "files": {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}, "test_access": False})
        progress(stage="construction_finished", state=state, downstream_eligible=state == "FEASIBLE_VERIFIED")
    except Exception as exc:
        write("failure_record.json", {"candidate_id": CELL, "stage": stage,
              "state": "DATA_CONTRACT_MISMATCH" if stage == "identity" else "SOLVER_NOT_CONVERGED",
              "error": f"{type(exc).__name__}: {exc}", "test_access": False, "candidate_generated": generated})
        raise
    finally:
        signal.alarm(0)
        unchanged = {path: sha(ROOT / path) == before for path, before in protected.items()}
        write("checkpoint_record.json", {"candidate_id": CELL, "stage": stage, "optimizer_calls": calls,
              "candidate_generated": generated, "elapsed_seconds": time.monotonic()-start,
              "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              "protected_files_checked": len(protected), "protected_files_all_unchanged": all(unchanged.values()),
              "changed_protected_paths": [p for p,v in unchanged.items() if not v],
              "test_access": False, "new_scientific_lock": False})
        if not all(unchanged.values()):
            raise RuntimeError("Protected file changed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--blind-check"]:
        blind_detection(OUT / "Tw.nc", OUT / "public_support_schedule.npz", KEY, OUT / "detection_results.json")
    elif not sys.argv[1:]:
        worker()
    else:
        raise SystemExit("No override or retry flags are accepted")
