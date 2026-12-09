#!/usr/bin/env python3
"""Execute the locked RP2 Original/Watermarked LSTM-S-DEIM evaluation.

The runner is deliberately isolated from the construction namespace.  It reads
only the frozen candidate and the single locked OISST Test endpoint, writes all
execution outputs below the candidate preparation directory, and rechecks the
candidate/lock digests after execution.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "downstream/sdeim_python"
sys.path.insert(0, str(BASE / "src"))

from sdeim.ab import absolute_metrics, load_authorized_ocean_matrix
from sdeim.data import load_ocean_layout, ocean_sensor_coordinates
from sdeim.equivalence import paired_equivalence_statistics
from sdeim.kernel import build_kernel, kernel_diagnostics, optimal_coordinates
from sdeim.lstm import denormalize, fit_normalization, normalize, predict_with_burn_in, train_lstm_sequence
from sdeim.metrics import reconstruction_metrics
from sdeim.pod import exact_pod, orthonormality_error
from sdeim.reconstruct import sdeim
from sdeim.sensors import cpqr_sensors

CANDIDATE = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1"
PREP = CANDIDATE / "downstream_evaluation_preparation_v1"
LOCK_PATH = PREP / "evaluation_lock.json"
OUTPUT = PREP / "downstream_evaluation_execution_v1"
ORIGINAL_TRAIN = ROOT / "data/processed/oisst_train_original.nc"
TEST = ROOT / "data/processed/oisst_test_original.nc"
MASK = ROOT / "data/lsmask.nc"
WATERMARKED_TRAIN = CANDIDATE / "Tw.nc"
SEEDS = list(range(70, 90))
MODES = 300
SENSORS = 100
BURN_IN = 50
EPOCHS = 300
LR = 0.01
DROP_PERIOD = 50
DROP_FACTOR = 0.1
WEIGHT_DECAY = 1e-4
STD_DDOF = 1
TORCH_THREADS = 32
EPSILON_RE = 0.005
ALPHA = 0.05
BOOTSTRAP_SEED = 20260922
CANDIDATE_ID = "RP2_DA_PENALTY_FULL240_EMBED001_S70_V1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",  # locked native S-DEIM training path
        "torch_threads": TORCH_THREADS,
        "deterministic_algorithms": True,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "pid": os.getpid(),
    }


def hash_set(paths: list[Path]) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def verify_lock_and_candidate() -> dict[str, Any]:
    lock = json.loads(LOCK_PATH.read_text())
    if lock["status"] != "READY_FOR_DOWNSTREAM_EXECUTION":
        raise RuntimeError(f"evaluation lock is not executable: {lock['status']}")
    if lock["evaluation_contract"]["workflow_id"] != "OISST_LSTM_SDEIM_LOCKED":
        raise RuntimeError("workflow identity mismatch")
    if lock["evaluation_contract"]["paired_seed_list"] != SEEDS:
        raise RuntimeError("paired seed list mismatch")
    if lock["evaluation_contract"]["metrics"]["equivalence_margin_epsilon_RE"] != EPSILON_RE:
        raise RuntimeError("equivalence margin mismatch")
    if lock["evaluation_contract"]["metrics"]["significance_alpha"] != ALPHA:
        raise RuntimeError("alpha mismatch")
    tracked = [
        CANDIDATE / "Delta.npy", CANDIDATE / "Tw.nc",
        CANDIDATE / "feasibility_record.json", CANDIDATE / "final_feasibility_record.json",
        CANDIDATE / "detection_results.json", CANDIDATE / "representation_results.json",
        CANDIDATE / "physical_results.json", CANDIDATE / "serialization_results.json",
        CANDIDATE / "checkpoint_record.json", LOCK_PATH,
    ]
    for path in tracked:
        if not path.is_file():
            raise RuntimeError(f"missing locked input: {path}")
    return {
        "lock_sha256": sha256(LOCK_PATH),
        "candidate_inputs": hash_set(tracked[:-1]),
        "lock_status": lock["status"],
        "test_access_scope": "single locked common 57-week endpoint only",
    }


def prepare_branch(label: str, source: Path, ocean_indices: np.ndarray, absolute_test: np.ndarray,
                   full_mask: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict[str, Any]:
    started = time.perf_counter()
    raw_train = load_authorized_ocean_matrix(source, ocean_indices, "sst")
    branch_mean = raw_train.mean(axis=1, dtype=np.float64)
    train = raw_train - branch_mean[:, None]
    test = absolute_test - branch_mean[:, None]
    del raw_train

    pod_start = time.perf_counter()
    phi, singular, explained, cumulative = exact_pod(train, MODES)
    pod_seconds = time.perf_counter() - pod_start
    sensors = cpqr_sensors(phi, SENSORS)
    b, b_plus, z = build_kernel(phi, sensors)
    train_inputs = np.asarray(train[sensors, :])
    test_inputs = np.asarray(test[sensors, :])
    targets = optimal_coordinates(phi, z, train)
    input_stats = fit_normalization(train_inputs, STD_DDOF)
    target_stats = fit_normalization(targets, STD_DDOF)

    branch_dir = OUTPUT / "branch_preparation" / label
    branch_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "train_mean.npy": branch_mean,
        "Phi_300.npy": phi,
        "singular_values.npy": singular,
        "explained_variance.npy": explained,
        "cumulative_explained_variance.npy": cumulative,
        "cpqr_sensor_indices.npy": sensors,
        "B.npy": b,
        "B_pseudoinverse.npy": b_plus,
        "Z.npy": z,
        "input_mean.npy": input_stats.mean,
        "input_std.npy": input_stats.std,
        "target_mean.npy": target_stats.mean,
        "target_std.npy": target_stats.std,
        "train_sensor_observations.npy": train_inputs,
        "train_kernel_targets.npy": targets,
        "sensor_lat_lon.npy": ocean_sensor_coordinates(ocean_indices, sensors, lat, lon),
    }
    for name, value in arrays.items():
        np.save(branch_dir / name, value)
    provenance = {
        "branch": label,
        "source_path": str(source.relative_to(ROOT)),
        "source_role": "Original Train" if label == "original" else "frozen candidate Tw",
        "support": {"N": int(train.shape[0]), "M": int(train.shape[1]), "modes": MODES, "sensors": SENSORS},
        "dtype": "float64",
        "pod_method": "scipy.linalg.svd gesdd economy",
        "pod_seconds": pod_seconds,
        "pod_orthonormality_error": orthonormality_error(phi),
        "kernel": kernel_diagnostics(b, z),
        "normalization": {"ddof": STD_DDOF, "input_replaced_std_count": input_stats.replaced_std_count,
                          "target_replaced_std_count": target_stats.replaced_std_count},
        "array_sha256": hash_set([branch_dir / name for name in arrays]),
        "prepared_seconds": time.perf_counter() - started,
    }
    write_json(branch_dir / "preparation_provenance.json", provenance)
    return {
        "label": label, "train": train, "test": test, "mean": branch_mean,
        "phi": phi, "singular": singular, "sensors": sensors, "b_plus": b_plus, "z": z,
        "train_inputs": train_inputs, "test_inputs": test_inputs, "targets": targets,
        "input_stats": input_stats, "target_stats": target_stats,
        "provenance": provenance,
    }


def run_branch_seed(state: dict[str, Any], seed: int, absolute_test: np.ndarray) -> dict[str, Any]:
    label = state["label"]
    model_dir = OUTPUT / "models" / label / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    # set_deterministic is intentionally local to this branch/seed.
    import random
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(TORCH_THREADS)

    started = time.perf_counter()
    x_norm = normalize(state["train_inputs"], state["input_stats"])
    y_norm = normalize(state["targets"], state["target_stats"])
    model, losses, learning_rates = train_lstm_sequence(
        x_norm, y_norm, 300, EPOCHS, LR, DROP_PERIOD, DROP_FACTOR,
        WEIGHT_DECAY, seed, TORCH_THREADS, verbose_every=0,
    )
    predicted_norm = predict_with_burn_in(
        model,
        normalize(state["train_inputs"][:, -BURN_IN:], state["input_stats"]),
        normalize(state["test_inputs"], state["input_stats"]),
    )
    predicted = denormalize(predicted_norm, state["target_stats"])
    reconstruction = sdeim(state["phi"], state["b_plus"], state["z"], state["test_inputs"], predicted)
    anomaly = reconstruction_metrics(reconstruction, state["test"])
    absolute = absolute_metrics(reconstruction, state["mean"], absolute_test)

    torch.save({
        "model_state_dict": model.state_dict(), "seed": seed, "branch": label,
        "input_size": int(state["train_inputs"].shape[0]), "hidden_size": 300,
        "output_size": int(state["targets"].shape[0]),
    }, model_dir / "trained_lstm.pt")
    np.save(model_dir / "training_loss.npy", np.asarray(losses, dtype=np.float64))
    np.save(model_dir / "learning_rates.npy", np.asarray(learning_rates, dtype=np.float64))
    for name, value in (("input_mean", state["input_stats"].mean), ("input_std", state["input_stats"].std),
                        ("target_mean", state["target_stats"].mean), ("target_std", state["target_stats"].std)):
        np.save(model_dir / f"{name}.npy", value)

    elapsed = time.perf_counter() - started
    model_files = [model_dir / name for name in (
        "trained_lstm.pt", "training_loss.npy", "learning_rates.npy",
        "input_mean.npy", "input_std.npy", "target_mean.npy", "target_std.npy")]
    return {
        "branch": label,
        "seed": int(seed),
        "model_identity": {
            "path": str((model_dir / "trained_lstm.pt").relative_to(ROOT)),
            "sha256": sha256(model_dir / "trained_lstm.pt"),
            "architecture": "one-layer unidirectional LSTM input=100 hidden=300 output=200 dropout=0",
            "dtype": "float32 native training/inference",
        },
        "training_provenance": {
            "seed": int(seed), "epochs": EPOCHS, "optimizer": "Adam", "learning_rate": LR,
            "drop_period": DROP_PERIOD, "drop_factor": DROP_FACTOR,
            "weight_decay": WEIGHT_DECAY, "torch_threads": TORCH_THREADS,
            "deterministic": True, "branch_independent": True,
            "final_training_loss": float(losses[-1]), "minimum_training_loss": float(min(losses)),
            "elapsed_seconds": elapsed,
            "model_artifact_sha256": hash_set(model_files),
        },
        "reconstruction_error": {
            "anomaly_endpoint": anomaly,
            "absolute_sst": absolute,
            "RE": float(anomaly["mean_relative_error"]),
            "RMSE": float(anomaly["rmse"]),
            "MAE": float(anomaly["mae"]),
        },
    }


def paired_metric(original: list[float], watermarked: list[float], name: str) -> dict[str, Any]:
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(watermarked, dtype=np.float64)
    delta = b - a
    stats = paired_equivalence_statistics(delta, EPSILON_RE, ALPHA,
                                          bootstrap_iterations=100_000,
                                          bootstrap_seed=BOOTSTRAP_SEED)
    return {
        "metric": name,
        "original": a.tolist(),
        "watermarked": b.tolist(),
        "paired_delta_watermarked_minus_original": delta.tolist(),
        "mean_original": float(a.mean()), "mean_watermarked": float(b.mean()),
        "mean_delta": float(delta.mean()),
        "confidence_interval_90": stats["parametric_90ci"],
        "confidence_interval_95": stats["parametric_95ci"],
        "tost": stats["tost"],
        "equivalence_margin": EPSILON_RE,
        "alpha": ALPHA,
        "statistically_equivalent": stats["statistically_equivalent"],
    }


def main() -> None:
    global CANDIDATE, PREP, LOCK_PATH, OUTPUT, WATERMARKED_TRAIN, CANDIDATE_ID
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", default=str(CANDIDATE))
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--evaluation-lock", default=str(LOCK_PATH))
    parser.add_argument("--candidate-id", default=CANDIDATE_ID)
    args = parser.parse_args()
    CANDIDATE = Path(args.candidate_dir).resolve()
    PREP = CANDIDATE.parent
    LOCK_PATH = Path(args.evaluation_lock).resolve()
    OUTPUT = Path(args.output_dir).resolve()
    WATERMARKED_TRAIN = CANDIDATE / "Tw.nc"
    CANDIDATE_ID = args.candidate_id
    pre = verify_lock_and_candidate()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run_record = {
        "record_type": "RP2_DOWNSTREAM_EVALUATION_RECORD",
        "record_version": "v1.0",
        "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_lock": str(LOCK_PATH.relative_to(ROOT)),
        "workflow_id": "OISST_LSTM_SDEIM_LOCKED",
        "candidate_id": CANDIDATE_ID,
        "seeds": SEEDS,
        "endpoint_host_block": "DOWNSTREAM_TEST_LOCAL_0_56",
        "test_scope": {"path": str(TEST.relative_to(ROOT)), "local_indices": [0, 56], "weeks": 57},
        "environment": environment_info(),
        "pre_execution_integrity": pre,
    }
    write_json(OUTPUT / "execution_record_start.json", run_record)

    full_mask, ocean_indices, lat, lon = load_ocean_layout(MASK, "mask", 1)
    absolute_test = load_authorized_ocean_matrix(TEST, ocean_indices, "sst")
    original = prepare_branch("original", ORIGINAL_TRAIN, ocean_indices, absolute_test, full_mask, lat, lon)
    watermarked = prepare_branch("watermarked", WATERMARKED_TRAIN, ocean_indices, absolute_test, full_mask, lat, lon)
    write_json(OUTPUT / "branch_preparation_summary.json", {
        "workflow_id": "OISST_LSTM_SDEIM_LOCKED",
        "original": original["provenance"], "watermarked": watermarked["provenance"],
        "test_shape": list(absolute_test.shape), "test_scope": "locked local indices 0-56",
    })

    pairs = []
    for seed in SEEDS:
        print(f"seed={seed} branch=original", flush=True)
        original_result = run_branch_seed(original, seed, absolute_test)
        print(f"seed={seed} branch=watermarked", flush=True)
        watermarked_result = run_branch_seed(watermarked, seed, absolute_test)
        pair = {
            "seed": seed, "original": original_result, "watermarked": watermarked_result,
            "paired_delta": {
                "RE": watermarked_result["reconstruction_error"]["RE"] - original_result["reconstruction_error"]["RE"],
                "RMSE": watermarked_result["reconstruction_error"]["RMSE"] - original_result["reconstruction_error"]["RMSE"],
                "MAE": watermarked_result["reconstruction_error"]["MAE"] - original_result["reconstruction_error"]["MAE"],
                "absolute_RMSE": watermarked_result["reconstruction_error"]["absolute_sst"]["rmse"] - original_result["reconstruction_error"]["absolute_sst"]["rmse"],
                "absolute_MAE": watermarked_result["reconstruction_error"]["absolute_sst"]["mae"] - original_result["reconstruction_error"]["absolute_sst"]["mae"],
            },
        }
        write_json(OUTPUT / "per_seed_results" / f"seed_{seed}.json", pair)
        pairs.append(pair)
        print({"seed": seed, "RE_original": pair["original"]["reconstruction_error"]["RE"],
               "RE_watermarked": pair["watermarked"]["reconstruction_error"]["RE"],
               "delta_RE": pair["paired_delta"]["RE"]}, flush=True)

    re_o = [p["original"]["reconstruction_error"]["RE"] for p in pairs]
    re_w = [p["watermarked"]["reconstruction_error"]["RE"] for p in pairs]
    rmse_o = [p["original"]["reconstruction_error"]["RMSE"] for p in pairs]
    rmse_w = [p["watermarked"]["reconstruction_error"]["RMSE"] for p in pairs]
    mae_o = [p["original"]["reconstruction_error"]["MAE"] for p in pairs]
    mae_w = [p["watermarked"]["reconstruction_error"]["MAE"] for p in pairs]
    paired_summary = {
        "scheduled_pairs": 20, "valid_pairs": len(pairs), "seeds": SEEDS,
        "endpoint": "paired S-DEIM reconstruction error",
        "RE": paired_metric(re_o, re_w, "mean reconstruction error"),
        "RMSE": paired_metric(rmse_o, rmse_w, "anomaly RMSE"),
        "MAE": paired_metric(mae_o, mae_w, "anomaly MAE"),
        "equivalence_margin_epsilon_RE": EPSILON_RE,
        "alpha": ALPHA,
        "inference_unit": "paired model seed",
        "test_access": True,
        "composite_score": False,
    }
    write_json(OUTPUT / "paired_summary.json", paired_summary)
    write_json(OUTPUT / "tost_result.json", paired_summary["RE"]["tost"] | {
        "metric": "mean reconstruction error",
        "epsilon_RE": EPSILON_RE,
        "alpha": ALPHA,
        "confidence_interval_90": paired_summary["RE"]["confidence_interval_90"],
        "statistically_equivalent": paired_summary["RE"]["statistically_equivalent"],
    })

    post = verify_lock_and_candidate()
    run_record.update({
        "status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "branch_preparation": {
            "original": "branch_preparation/original/preparation_provenance.json",
            "watermarked": "branch_preparation/watermarked/preparation_provenance.json",
        },
        "paired_summary": "paired_summary.json",
        "tost_result": "tost_result.json",
        "per_seed_results": "per_seed_results/seed_70.json ... seed_89.json",
        "post_execution_integrity": post,
        "candidate_unchanged": pre["candidate_inputs"] == post["candidate_inputs"],
        "evaluation_lock_unchanged": pre["lock_sha256"] == post["lock_sha256"],
        "candidate_modified": False,
        "watermark_reoptimized": False,
    })
    write_json(OUTPUT / "downstream_evaluation_record.json", run_record)
    print(json.dumps({
        "status": run_record["status"],
        "valid_pairs": len(pairs),
        "mean_delta_RE": paired_summary["RE"]["mean_delta"],
        "ci90_RE": paired_summary["RE"]["confidence_interval_90"],
        "tost": paired_summary["RE"]["tost"],
        "candidate_unchanged": run_record["candidate_unchanged"],
        "evaluation_lock_unchanged": run_record["evaluation_lock_unchanged"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
