#!/usr/bin/env python3
"""Run confirmatory seeds 10--29 and a Watermarked fixed-sensor control."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.ab import load_authorized_ocean_matrix
from sdeim.data import load_ocean_layout, ocean_sensor_coordinates
from sdeim.equivalence import paired_equivalence_statistics
from sdeim.kernel import build_kernel, kernel_diagnostics, optimal_coordinates
from sdeim.lstm import denormalize, fit_normalization, normalize, predict_with_burn_in, train_lstm_sequence
from sdeim.metrics import reconstruction_metrics
from sdeim.pod import exact_pod
from sdeim.reconstruct import optimal_sdeim, qdeim, sdeim
from sdeim.sensors import cpqr_sensors
from sdeim.utils import load_config, set_deterministic, write_json


FROZEN_HASHES = {
    "results/original_baseline.json": "7bcbe0f2f6198e8c32d723d1002a784065cba0dde47dd062a54e7294145552c2",
    "artifacts/original/Phi_300.npy": "c6524c74a75e2849d851e795c320245c14f9fdbf96bded56a706d7f575cde64f",
    "artifacts/original/train_mean.npy": "b8c7d5b18ae2f998b4a518b06167830c15a30e9749054429fed74694695f7f45",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen() -> dict:
    checks = {}
    for relative, expected in FROZEN_HASHES.items():
        path = BASE / relative
        actual = sha256(path)
        checks[relative] = {"expected": expected, "actual": actual, "match": actual == expected}
    if not all(item["match"] for item in checks.values()):
        raise RuntimeError("A frozen Original artifact checksum changed")
    return checks


def save_state(directory: Path, state: dict, ocean_indices: np.ndarray,
               lat: np.ndarray, lon: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in state.items():
        if isinstance(value, np.ndarray):
            np.save(directory / f"{name}.npy", value)
    np.save(directory / "sensor_lat_lon.npy", ocean_sensor_coordinates(
        ocean_indices, state["cpqr_sensor_indices"], lat, lon
    ))


def prepare_watermarked_states(cfg: dict) -> tuple[dict, dict, np.ndarray, dict]:
    data, paths = cfg["data"], cfg["paths"]
    full_mask, ocean_indices, lat, lon = load_ocean_layout(
        data["mask"], data["mask_variable"], int(data["ocean_value"])
    )
    wm_raw = load_authorized_ocean_matrix(data["watermarked_train"], ocean_indices, data["sst_variable"])
    absolute_test = load_authorized_ocean_matrix(data["test"], ocean_indices, data["sst_variable"])
    wm_mean = wm_raw.mean(axis=1, dtype=np.float64)
    wm_train = wm_raw - wm_mean[:, None]
    wm_test = absolute_test - wm_mean[:, None]
    m, r = int(cfg["model"]["modes"]), int(cfg["model"]["sensors"])
    started = time.perf_counter()
    phi, singular, explained, cumulative = exact_pod(wm_train, m)
    svd_seconds = time.perf_counter() - started

    full_sensors = cpqr_sensors(phi, r)
    original_sensors = np.load(Path(paths["frozen_original"]) / "cpqr_sensor_indices.npy")
    states = []
    for label, sensors in (("watermarked_full", full_sensors),
                           ("watermarked_fixed_sensors", original_sensors)):
        b, b_plus, z = build_kernel(phi, sensors)
        train_inputs = np.asarray(wm_train[sensors, :])
        test_inputs = np.asarray(wm_test[sensors, :])
        targets = optimal_coordinates(phi, z, wm_train)
        input_stats = fit_normalization(train_inputs, int(cfg["lstm"]["std_ddof"]))
        target_stats = fit_normalization(targets, int(cfg["lstm"]["std_ddof"]))
        state = {
            "train_anomalies": wm_train, "test_anomalies": wm_test,
            "train_mean": wm_mean, "Phi_300": phi,
            "singular_values": singular, "explained_variance": explained,
            "cumulative_explained_variance": cumulative,
            "cpqr_sensor_indices": np.asarray(sensors), "B": b,
            "B_pseudoinverse": b_plus, "Z": z,
            "train_sensor_observations": train_inputs,
            "test_sensor_observations": test_inputs,
            "train_kernel_targets": targets,
            "input_mean": input_stats.mean, "input_std": input_stats.std,
            "target_mean": target_stats.mean, "target_std": target_stats.std,
            "ocean_indices": ocean_indices, "ocean_mask_full_vector": full_mask,
            "lat": lat, "lon": lon,
        }
        save_state(Path(paths["artifacts"]) / label, state, ocean_indices, lat, lon)
        states.append(state)
    diagnostics = {
        "watermarked_train_shape": list(wm_train.shape),
        "svd_seconds": svd_seconds,
        "full_sensor_kernel": kernel_diagnostics(states[0]["B"], states[0]["Z"]),
        "fixed_sensor_kernel": kernel_diagnostics(states[1]["B"], states[1]["Z"]),
        "full_vs_fixed_sensor_intersection": int(len(np.intersect1d(full_sensors, original_sensors))),
    }
    return states[0], states[1], absolute_test, diagnostics


def load_original_state(absolute_test: np.ndarray, cfg: dict) -> dict:
    directory = Path(cfg["paths"]["frozen_original"])
    names = ("train_anomalies", "train_mean", "Phi_300", "cpqr_sensor_indices",
             "B", "B_pseudoinverse", "Z")
    state = {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in names}
    state["test_anomalies"] = absolute_test - np.asarray(state["train_mean"])[:, None]
    sensors = np.asarray(state["cpqr_sensor_indices"])
    state["train_sensor_observations"] = np.asarray(state["train_anomalies"][sensors, :])
    state["test_sensor_observations"] = np.asarray(state["test_anomalies"][sensors, :])
    state["train_kernel_targets"] = optimal_coordinates(
        state["Phi_300"], state["Z"], state["train_anomalies"]
    )
    return state


def linear_metrics(state: dict) -> dict:
    truth = state["test_anomalies"]
    observations = state["test_sensor_observations"]
    q = qdeim(state["Phi_300"], state["B_pseudoinverse"], observations)
    optimal = optimal_sdeim(state["Phi_300"], state["B_pseudoinverse"], state["Z"], observations, truth)
    return {"qdeim": reconstruction_metrics(q, truth),
            "optimal_sdeim": reconstruction_metrics(optimal, truth)}


def train_predict_lstm(label: str, seed: int, state: dict, cfg: dict, output: Path) -> dict:
    set_deterministic(seed)
    output.mkdir(parents=True, exist_ok=True)
    inputs = state["train_sensor_observations"]
    test_inputs = state["test_sensor_observations"]
    targets = state["train_kernel_targets"]
    lstm_cfg = cfg["lstm"]
    input_stats = fit_normalization(inputs, int(lstm_cfg["std_ddof"]))
    target_stats = fit_normalization(targets, int(lstm_cfg["std_ddof"]))
    started = time.perf_counter()
    model, losses, learning_rates = train_lstm_sequence(
        normalize(inputs, input_stats), normalize(targets, target_stats),
        int(lstm_cfg["hidden_size"]), int(lstm_cfg["epochs"]),
        float(lstm_cfg["learning_rate"]), int(lstm_cfg["drop_period"]),
        float(lstm_cfg["drop_factor"]), float(lstm_cfg["weight_decay"]),
        seed, int(lstm_cfg["torch_threads"]), verbose_every=0,
    )
    burn = int(cfg["model"]["burn_in"])
    predicted_norm = predict_with_burn_in(
        model, normalize(inputs[:, -burn:], input_stats), normalize(test_inputs, input_stats)
    )
    predicted = denormalize(predicted_norm, target_stats)
    reconstruction = sdeim(
        state["Phi_300"], state["B_pseudoinverse"], state["Z"], test_inputs, predicted
    )
    metrics = reconstruction_metrics(reconstruction, state["test_anomalies"])
    elapsed = time.perf_counter() - started
    torch.save({"model_state_dict": model.state_dict(), "seed": seed, "branch": label,
                "hidden_size": int(lstm_cfg["hidden_size"])}, output / "trained_lstm.pt")
    np.save(output / "training_loss.npy", np.asarray(losses))
    np.save(output / "learning_rates.npy", np.asarray(learning_rates))
    for name, value in (("input_mean", input_stats.mean), ("input_std", input_stats.std),
                        ("target_mean", target_stats.mean), ("target_std", target_stats.std)):
        np.save(output / f"{name}.npy", value)
    return {"label": label, "seed": seed, "metrics": metrics,
            "final_training_loss": losses[-1], "minimum_training_loss": min(losses),
            "elapsed_seconds": elapsed, "burn_in_weeks": burn}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/equivalence.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    seeds = [int(seed) for seed in cfg["confirmatory_seeds"]]
    if seeds != list(range(10, 30)):
        raise ValueError("Confirmatory seeds must remain exactly 10--29")
    if float(cfg["equivalence_margin"]) != 0.005:
        raise ValueError("Pre-specified equivalence margin must remain 0.005")
    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)
    frozen_before = verify_frozen()
    wm_full, wm_fixed, absolute_test, prep = prepare_watermarked_states(cfg)
    original = load_original_state(absolute_test, cfg)
    linear = {"original": linear_metrics(original), "watermarked_full": linear_metrics(wm_full),
              "watermarked_fixed_sensors": linear_metrics(wm_fixed)}
    pairs = []
    artifact_root = Path(cfg["paths"]["artifacts"])
    per_seed_results = results_dir / "per_seed"
    per_seed_results.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        print(f"seed {seed}: Original", flush=True)
        original_result = train_predict_lstm("original", seed, original, cfg,
                                             artifact_root / "models/original" / f"seed_{seed}")
        print(f"seed {seed}: Watermarked full pipeline", flush=True)
        full_result = train_predict_lstm("watermarked_full", seed, wm_full, cfg,
                                         artifact_root / "models/watermarked_full" / f"seed_{seed}")
        print(f"seed {seed}: Watermarked fixed sensors", flush=True)
        fixed_result = train_predict_lstm("watermarked_fixed_sensors", seed, wm_fixed, cfg,
                                          artifact_root / "models/watermarked_fixed_sensors" / f"seed_{seed}")
        original_re = original_result["metrics"]["mean_relative_error"]
        full_re = full_result["metrics"]["mean_relative_error"]
        fixed_re = fixed_result["metrics"]["mean_relative_error"]
        pair = {
            "seed": seed, "original": original_result,
            "watermarked_full": full_result, "watermarked_fixed_sensors": fixed_result,
            "primary_delta_full_minus_original": full_re - original_re,
            "fixed_sensor_delta_minus_original": fixed_re - original_re,
            "full_minus_fixed_sensor": full_re - fixed_re,
        }
        pairs.append(pair)
        write_json(per_seed_results / f"seed_{seed}.json", pair)
        print({"seed": seed, "original": original_re, "full": full_re,
               "fixed": fixed_re, "primary_delta": full_re - original_re}, flush=True)

    primary_deltas = np.asarray([p["primary_delta_full_minus_original"] for p in pairs])
    fixed_deltas = np.asarray([p["fixed_sensor_delta_minus_original"] for p in pairs])
    full_fixed = np.asarray([p["full_minus_fixed_sensor"] for p in pairs])
    stats = paired_equivalence_statistics(
        primary_deltas, float(cfg["equivalence_margin"]), float(cfg["alpha"]),
        int(cfg["bootstrap"]["iterations"]), int(cfg["bootstrap"]["seed"]),
    )
    fixed_stats = paired_equivalence_statistics(
        fixed_deltas, float(cfg["equivalence_margin"]), float(cfg["alpha"]),
        int(cfg["bootstrap"]["iterations"]), int(cfg["bootstrap"]["seed"]) + 1,
    )
    full_fixed_summary = {
        "mean_full_minus_fixed": float(full_fixed.mean()),
        "std_full_minus_fixed": float(full_fixed.std(ddof=1)),
        "per_seed": full_fixed.tolist(),
    }
    frozen_after = verify_frozen()
    confirmatory = {
        "study_role": "confirmatory; exploratory seeds 0--9 excluded",
        "seeds": seeds, "pairs": pairs, "preparation": prep,
        "frozen_artifacts_before": frozen_before, "frozen_artifacts_after": frozen_after,
        "frozen_artifacts_unchanged": frozen_before == frozen_after,
        "protocol": {"m": 300, "r": 100, "hidden": 300, "epochs": 300,
                     "initial_lr": 0.01, "lr_drop_period": 50,
                     "lr_drop_factor": 0.1, "burn_in": 50,
                     "early_stopping": False, "equivalence_margin": 0.005},
    }
    write_json(results_dir / "confirmatory_seeds_10_29.json", confirmatory)
    write_json(results_dir / "tost_results.json", stats)
    fixed_payload = {
        "mechanism_control_not_primary_endpoint": True,
        "linear_metrics": linear,
        "lstm_fixed_vs_original_statistics": fixed_stats,
        "full_vs_fixed_lstm": full_fixed_summary,
        "per_seed": [{"seed": p["seed"],
                      "original_re": p["original"]["metrics"]["mean_relative_error"],
                      "full_re": p["watermarked_full"]["metrics"]["mean_relative_error"],
                      "fixed_re": p["watermarked_fixed_sensors"]["metrics"]["mean_relative_error"],
                      "fixed_minus_original": p["fixed_sensor_delta_minus_original"],
                      "full_minus_fixed": p["full_minus_fixed_sensor"]} for p in pairs],
    }
    write_json(results_dir / "fixed_sensor_control.json", fixed_payload)
    print({"primary": stats, "fixed_mean_delta": fixed_stats["mean_delta"],
           "full_minus_fixed": full_fixed_summary["mean_full_minus_fixed"]}, flush=True)


if __name__ == "__main__":
    main()
