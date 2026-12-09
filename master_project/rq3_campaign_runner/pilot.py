from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

from .contract import (
    BRANCHES,
    METHODS,
    MODEL_SEEDS,
    MODES,
    OCEAN_POINTS,
    SENSORS,
    TRAIN_WEEKS,
    TEST_WEEKS,
    branch_contracts,
)
from .hashing import sha256_file
from .metrics import evaluate_common
from .preflight import validate_inputs
from .schema import validate_schema


def _load_sdeim(repo: Path):
    source = repo / "downstream/sdeim_python/src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from sdeim.kernel import build_kernel, optimal_coordinates
    from sdeim.lstm import (
        KernelLSTM,
        denormalize,
        fit_normalization,
        normalize,
        predict_with_burn_in,
        train_lstm_sequence,
    )
    from sdeim.pod import exact_pod, orthonormality_error
    from sdeim.reconstruct import sdeim
    from sdeim.sensors import cpqr_sensors
    from sdeim.utils import set_deterministic
    import torch
    return {
        "build_kernel": build_kernel,
        "optimal_coordinates": optimal_coordinates,
        "KernelLSTM": KernelLSTM,
        "denormalize": denormalize,
        "fit_normalization": fit_normalization,
        "normalize": normalize,
        "predict_with_burn_in": predict_with_burn_in,
        "train_lstm_sequence": train_lstm_sequence,
        "exact_pod": exact_pod,
        "orthonormality_error": orthonormality_error,
        "sdeim": sdeim,
        "cpqr_sensors": cpqr_sensors,
        "set_deterministic": set_deterministic,
        "torch": torch,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_ocean_matrix(path: Path, ocean_indices: np.ndarray, *, packed: bool) -> np.ndarray:
    """Decode one locked branch into physical ocean-point × time layout."""
    matrix = np.empty((len(ocean_indices), TRAIN_WEEKS), dtype=np.float64)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            raw = np.asarray(data["sst"])
            if raw.shape != (TRAIN_WEEKS, 180, 360):
                raise ValueError(f"unexpected NPZ train shape {raw.shape}: {path}")
            scale = 0.01 if packed else 1.0
            flat = raw.reshape(TRAIN_WEEKS, -1).astype(np.float64, copy=False)
            matrix[:, :] = (flat[:, ocean_indices] * scale).T
        return matrix
    with netCDF4.Dataset(path) as nc:
        var = nc.variables["sst"]
        if tuple(var.shape) != (TRAIN_WEEKS, 180, 360):
            raise ValueError(f"unexpected NetCDF train shape {var.shape}: {path}")
        var.set_auto_maskandscale(False)
        scale = float(getattr(var, "scale_factor", 1.0)) if packed else 1.0
        offset = float(getattr(var, "add_offset", 0.0)) if packed else 0.0
        for t in range(TRAIN_WEEKS):
            raw = np.asarray(var[t], dtype=np.float64).reshape(-1, order="C")
            matrix[:, t] = raw[ocean_indices] * scale + offset
    return matrix


def _load_test_matrix(path: Path, ocean_indices: np.ndarray, *, stage: str) -> np.ndarray:
    if stage != "inference":
        raise RuntimeError("DATA_ACCESS_GUARD: Test may only be read during inference stage")
    matrix = np.empty((len(ocean_indices), TEST_WEEKS), dtype=np.float64)
    with netCDF4.Dataset(path) as nc:
        var = nc.variables["sst"]
        if tuple(var.shape) != (TEST_WEEKS, 180, 360):
            raise ValueError(f"unexpected Test shape {var.shape}")
        var.set_auto_maskandscale(False)
        scale = float(getattr(var, "scale_factor", 1.0))
        offset = float(getattr(var, "add_offset", 0.0))
        for t in range(TEST_WEEKS):
            raw = np.asarray(var[t], dtype=np.float64).reshape(-1, order="C")
            matrix[:, t] = raw[ocean_indices] * scale + offset
    return matrix


def _load_ocean_indices(repo: Path) -> np.ndarray:
    with netCDF4.Dataset(repo / "data/lsmask.nc") as nc:
        mask = np.asarray(nc.variables["mask"][0])
    indices = np.flatnonzero(mask.reshape(-1, order="C") == 1).astype(np.int64)
    if len(indices) != OCEAN_POINTS:
        raise ValueError(f"unexpected ocean count {len(indices)}")
    return indices


def _hash_artifacts(repo: Path, contracts) -> dict[str, str]:
    return {contract.name: sha256_file(repo / contract.artifact_rel) for contract in contracts if contract.artifact_rel}


def _save_fit(
    fit_dir: Path,
    *,
    mean: np.ndarray,
    phi: np.ndarray,
    sensors: np.ndarray,
    b_plus: np.ndarray,
    z: np.ndarray,
    input_norm,
    target_norm,
    burn_in_inputs: np.ndarray,
    singular_values: np.ndarray,
    explained: np.ndarray,
    cumulative_explained: np.ndarray,
    model,
    losses: list[float],
    learning_rates: list[float],
    torch,
    summary: dict[str, Any],
) -> None:
    fit_dir.mkdir(parents=True, exist_ok=True)
    np.save(fit_dir / "mean.npy", mean)
    np.save(fit_dir / "phi_rank300.npy", phi)
    np.save(fit_dir / "sensors.npy", sensors)
    np.save(fit_dir / "b_plus.npy", b_plus)
    np.save(fit_dir / "z.npy", z)
    np.save(fit_dir / "burn_in_inputs_normalized.npy", burn_in_inputs)
    np.savez(
        fit_dir / "normalization.npz",
        input_mean=input_norm.mean,
        input_std=input_norm.std,
        input_replaced_std_count=np.asarray(input_norm.replaced_std_count, dtype=np.int64),
        target_mean=target_norm.mean,
        target_std=target_norm.std,
        target_replaced_std_count=np.asarray(target_norm.replaced_std_count, dtype=np.int64),
    )
    np.savez(fit_dir / "pod_spectrum.npz", singular_values=singular_values, explained=explained, cumulative_explained=cumulative_explained)
    torch.save({"epoch": 300, "seed": 0, "model_state_dict": model.state_dict()}, fit_dir / "checkpoint_epoch_300.pt")
    _write_json(fit_dir / "training_history.json", {"losses": losses, "learning_rates": learning_rates, "epoch_count": len(losses), "checkpoint_epoch": 300})
    _write_json(fit_dir / "fit_summary.json", summary)


def _load_norm(path: Path):
    # Importing the dataclass is safe and does not train or read data.
    from downstream.sdeim_python.src.sdeim.lstm import Normalization  # type: ignore
    with np.load(path, allow_pickle=False) as data:
        return (
            Normalization(np.asarray(data["input_mean"]), np.asarray(data["input_std"]), int(data["input_replaced_std_count"])),
            Normalization(np.asarray(data["target_mean"]), np.asarray(data["target_std"]), int(data["target_replaced_std_count"])),
        )


def _load_normalization(repo: Path, path: Path):
    source = repo / "downstream/sdeim_python/src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from sdeim.lstm import Normalization
    with np.load(path, allow_pickle=False) as data:
        return (
            Normalization(np.asarray(data["input_mean"]), np.asarray(data["input_std"]), int(data["input_replaced_std_count"])),
            Normalization(np.asarray(data["target_mean"]), np.asarray(data["target_std"]), int(data["target_replaced_std_count"])),
        )


def run_pilot(repo_root: str | Path, output_root: str | Path) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    fit_root = output / "fits"
    prediction_root = output / "predictions"
    state: dict[str, Any] = {"schema_version": "rq3_pilot_state_v1.47", "stage": "preflight", "test_read": False, "events": []}

    def event(name: str, **fields: Any) -> None:
        state["events"].append({"event": name, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields})
        _write_json(output / "pilot_state.json", state)

    event("preflight_started")
    preflight = validate_inputs(repo)
    _write_json(output / "preflight_report.json", preflight)
    if preflight["status"] != "PASS":
        state["stage"] = "blocked_preflight"
        state["errors"] = preflight.get("errors", [])
        _write_json(output / "pilot_state.json", state)
        return {"status": "FAIL", "training_completed": False, "test_read": False, "errors": state["errors"]}
    event("preflight_complete")

    contracts = branch_contracts(json.loads((repo / "results/rq2_artifact_v1.42/artifact_index.json").read_text(encoding="utf-8")))
    ocean_indices = _load_ocean_indices(repo)
    artifact_hash_before = _hash_artifacts(repo, contracts)
    _write_json(output / "artifact_hash_before.json", artifact_hash_before)
    sdeim = _load_sdeim(repo)
    branch_results: list[dict[str, Any]] = []
    training_failed = False

    # Training stage: this loop never opens the Test file.
    for contract in contracts:
        branch_start = time.perf_counter()
        event("training_branch_started", branch=contract.name, seed=0)
        fit_dir = fit_root / contract.name.replace("/", "_") / "seed_0"
        try:
            train_path = repo / "data/processed/oisst_train_original.nc" if contract.name == "Original" else repo / contract.artifact_rel
            packed = contract.name == "Original" or train_path.suffix == ".npz"
            load_start = time.perf_counter()
            fields = _load_ocean_matrix(train_path, ocean_indices, packed=packed)
            load_seconds = time.perf_counter() - load_start
            mean = fields.mean(axis=1, dtype=np.float64)
            anomalies = fields - mean[:, None]

            pod_start = time.perf_counter()
            phi_view, singular_values, explained, cumulative_explained = sdeim["exact_pod"](anomalies, MODES)
            phi = np.array(phi_view, dtype=np.float64, copy=True)
            del phi_view
            sensors = sdeim["cpqr_sensors"](phi, SENSORS)
            b, b_plus, z = sdeim["build_kernel"](phi, sensors)
            pod_seconds = time.perf_counter() - pod_start
            diagnostics = {
                "B_rank": int(np.linalg.matrix_rank(b)),
                "null_dimension": int(z.shape[1]),
                "phi_orthonormality_error": float(sdeim["orthonormality_error"](phi)),
                "Z_orthonormality_error": float(np.linalg.norm(z.T @ z - np.eye(z.shape[1]), ord=2)),
                "BZ_error": float(np.linalg.norm(b @ z, ord=2)),
            }
            if diagnostics["B_rank"] != SENSORS or z.shape != (MODES, MODES - SENSORS):
                raise ValueError(f"kernel rank/shape invalid: {diagnostics}")

            target = sdeim["optimal_coordinates"](phi, z, anomalies)
            inputs = anomalies[sensors, :]
            input_norm = sdeim["fit_normalization"](inputs, ddof=1)
            target_norm = sdeim["fit_normalization"](target, ddof=1)
            inputs_normalized = sdeim["normalize"](inputs, input_norm)
            target_normalized = sdeim["normalize"](target, target_norm)
            burn_in_inputs = inputs_normalized[:, -50:].copy()

            train_start = time.perf_counter()
            sdeim["set_deterministic"](0)
            model, losses, learning_rates = sdeim["train_lstm_sequence"](
                inputs_normalized,
                target_normalized,
                hidden_size=300,
                epochs=300,
                learning_rate=0.01,
                drop_period=50,
                drop_factor=0.1,
                weight_decay=1e-4,
                seed=0,
                threads=32,
                verbose_every=50,
            )
            training_seconds = time.perf_counter() - train_start
            summary = {
                "schema_version": "rq3_fit_summary_v1.47",
                "branch": contract.name,
                "seed": 0,
                "independent_fit": True,
                "cross_branch_reuse": False,
                "pod_entry": "sdeim.pod:exact_pod",
                "sensor_entry": "sdeim.sensors:cpqr_sensors",
                "kernel_entries": ["sdeim.kernel:build_kernel", "sdeim.kernel:optimal_coordinates"],
                "normalization_entry": "sdeim.lstm:fit_normalization",
                "matrix_shape": [OCEAN_POINTS, TRAIN_WEEKS],
                "phi_shape": list(phi.shape),
                "sensor_count": int(len(sensors)),
                "z_shape": list(z.shape),
                "normalization_replaced_std": {"input": input_norm.replaced_std_count, "target": target_norm.replaced_std_count},
                "diagnostics": diagnostics,
                "training": {"epochs": len(losses), "checkpoint_epoch": 300, "final_loss": float(losses[-1]), "runtime_seconds": training_seconds},
                "load_runtime_seconds": load_seconds,
                "pod_runtime_seconds": pod_seconds,
                "test_read": False,
            }
            _save_fit(fit_dir, mean=mean, phi=phi, sensors=sensors, b_plus=b_plus, z=z, input_norm=input_norm, target_norm=target_norm, burn_in_inputs=burn_in_inputs, singular_values=singular_values, explained=explained, cumulative_explained=cumulative_explained, model=model, losses=losses, learning_rates=learning_rates, torch=sdeim["torch"], summary=summary)
            branch_result = {**summary, "status": "PASS", "fit_dir": str(fit_dir.relative_to(repo)), "branch_runtime_seconds": time.perf_counter() - branch_start}
            branch_results.append(branch_result)
            event("training_branch_complete", branch=contract.name, seed=0, runtime_seconds=branch_result["branch_runtime_seconds"])
            del model, target_normalized, inputs_normalized, target, inputs, anomalies, fields, phi, b, b_plus, z, mean
            gc.collect()
        except Exception as exc:
            training_failed = True
            branch_result = {"branch": contract.name, "seed": 0, "status": "FAIL", "error": repr(exc), "branch_runtime_seconds": time.perf_counter() - branch_start, "test_read": False}
            branch_results.append(branch_result)
            event("training_branch_failed", branch=contract.name, seed=0, error=repr(exc))
            break

    _write_json(output / "training_summary.json", {"schema_version": "rq3_training_summary_v1.47", "status": "FAIL" if training_failed else "PASS", "branches": branch_results, "test_read": False})
    if training_failed:
        state["stage"] = "training_failed_no_test_read"
        state["errors"] = [row.get("error") for row in branch_results if row.get("status") == "FAIL"]
        _write_json(output / "pilot_state.json", state)
        return {"status": "FAIL", "training_completed": False, "test_read": False, "branches": branch_results, "errors": state["errors"]}

    state["stage"] = "training_complete"
    event("all_training_complete", branch_count=len(branch_results))
    # Reload Original Train only after training, then enter the guarded inference stage.
    original_train = _load_ocean_matrix(repo / "data/processed/oisst_train_original.nc", ocean_indices, packed=True)
    state["stage"] = "inference"
    event("inference_stage_entered")
    test_path = repo / "data/processed/oisst_test_original.nc"
    test_truth = _load_test_matrix(test_path, ocean_indices, stage=state["stage"])
    state["test_read"] = True
    event("test_read_for_inference", shape=list(test_truth.shape))
    metric_schema = json.loads((repo / "schemas/rq3_metrics_output_v1.46.json").read_text(encoding="utf-8"))
    inference_results = []
    for contract in contracts:
        fit_dir = fit_root / contract.name.replace("/", "_") / "seed_0"
        infer_start = time.perf_counter()
        mean = np.load(fit_dir / "mean.npy")
        phi = np.load(fit_dir / "phi_rank300.npy")
        sensors = np.load(fit_dir / "sensors.npy")
        b_plus = np.load(fit_dir / "b_plus.npy")
        z = np.load(fit_dir / "z.npy")
        burn_in_inputs = np.load(fit_dir / "burn_in_inputs_normalized.npy")
        input_norm, target_norm = _load_normalization(repo, fit_dir / "normalization.npz")
        model = sdeim["KernelLSTM"](100, 300, 200).to("cpu")
        checkpoint = sdeim["torch"].load(fit_dir / "checkpoint_epoch_300.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        observations = (test_truth - mean[:, None])[sensors, :]
        observations_normalized = sdeim["normalize"](observations, input_norm)
        xi_normalized = sdeim["predict_with_burn_in"](model, burn_in_inputs, observations_normalized)
        xi = sdeim["denormalize"](xi_normalized, target_norm)
        anomaly_prediction = sdeim["sdeim"](phi, b_plus, z, observations, xi)
        prediction = anomaly_prediction + mean[:, None]
        if prediction.shape != (OCEAN_POINTS, TEST_WEEKS):
            raise ValueError(f"prediction shape mismatch for {contract.name}: {prediction.shape}")
        branch_prediction_dir = prediction_root / contract.name.replace("/", "_") / "seed_0"
        branch_prediction_dir.mkdir(parents=True, exist_ok=True)
        np.save(branch_prediction_dir / "prediction_physical.npy", prediction)
        metrics = evaluate_common(prediction, test_truth, original_train)
        schema_errors = validate_schema(metrics, metric_schema)
        if schema_errors:
            raise ValueError(f"metric schema failed for {contract.name}: {schema_errors}")
        inference_results.append({"branch": contract.name, "seed": 0, "status": "PASS", "prediction_shape": list(prediction.shape), "metrics": metrics, "inference_runtime_seconds": time.perf_counter() - infer_start, "checkpoint_epoch": int(checkpoint["epoch"]), "test_read": True})
        _write_json(branch_prediction_dir / "metrics.json", inference_results[-1])
        del model, prediction, metrics, phi, b_plus, z, observations, observations_normalized, xi_normalized, xi, mean
        gc.collect()
    del original_train, test_truth
    artifact_hash_after = _hash_artifacts(repo, contracts)
    _write_json(output / "artifact_hash_after.json", artifact_hash_after)
    hashes_unchanged = artifact_hash_before == artifact_hash_after
    _write_json(output / "inference_summary.json", {"schema_version": "rq3_inference_summary_v1.47", "status": "PASS" if hashes_unchanged else "FAIL", "branches": inference_results, "artifact_hashes_unchanged": hashes_unchanged, "test_read": True})
    state["stage"] = "complete" if hashes_unchanged else "artifact_integrity_failure"
    state["artifact_hashes_unchanged"] = hashes_unchanged
    event("pilot_complete", artifact_hashes_unchanged=hashes_unchanged)
    total_runtime = sum(float(row.get("branch_runtime_seconds", 0.0)) for row in branch_results) + sum(float(row.get("inference_runtime_seconds", 0.0)) for row in inference_results)
    result = {
        "schema_version": "rq3_training_pilot_v1.47",
        "status": "PASS" if hashes_unchanged else "FAIL",
        "training_completed": True,
        "training_branches": branch_results,
        "inference_branches": inference_results,
        "artifact_hashes_unchanged": hashes_unchanged,
        "test_read": True,
        "total_recorded_runtime_seconds": total_runtime,
        "full_25_fits_allowed": hashes_unchanged,
        "errors": [] if hashes_unchanged else ["artifact hash changed after pilot"],
    }
    _write_json(output / "summary.json", result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RQ3 v1.47 single-seed training pilot")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default="results/rq3_pilot_v1.47")
    args = parser.parse_args()
    result = run_pilot(args.repo_root, args.output_root)
    print(json.dumps({k: result[k] for k in ("status", "training_completed", "artifact_hashes_unchanged", "test_read", "full_25_fits_allowed") if k in result}, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)
