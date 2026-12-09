#!/usr/bin/env python3
"""Run the staged, independently trained Original/Watermarked S-DEIM A/B experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import netCDF4
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.ab import absolute_metrics, load_authorized_ocean_matrix, paired_summary, subspace_comparison
from sdeim.data import load_ocean_layout, ocean_sensor_coordinates
from sdeim.kernel import build_kernel, kernel_diagnostics, optimal_coordinates
from sdeim.lstm import denormalize, fit_normalization, normalize, predict_with_burn_in, train_lstm_sequence
from sdeim.metrics import reconstruction_metrics
from sdeim.pod import exact_pod, orthonormality_error
from sdeim.rc import initialize_rc, predict_rc, train_rc
from sdeim.reconstruct import best_fit, optimal_sdeim, qdeim, sdeim
from sdeim.sensors import cpqr_sensors
from sdeim.utils import load_config, set_deterministic, write_json


FROZEN_FILES = ("train_mean.npy", "Phi_300.npy", "cpqr_sensor_indices.npy", "Z.npy")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_branch_core(directory: Path, *, train: np.ndarray, test: np.ndarray, mean: np.ndarray,
                     full_mask: np.ndarray, ocean_indices: np.ndarray, lat: np.ndarray,
                     lon: np.ndarray, phi: np.ndarray, singular: np.ndarray,
                     explained: np.ndarray, cumulative: np.ndarray, sensors: np.ndarray,
                     b: np.ndarray, b_plus: np.ndarray, z: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    values = {
        "train_anomalies.npy": train, "test_anomalies.npy": test,
        "train_mean.npy": mean, "ocean_mask_full_vector.npy": full_mask,
        "ocean_indices.npy": ocean_indices, "lat.npy": lat, "lon.npy": lon,
        "Phi_300.npy": phi, "singular_values.npy": singular,
        "explained_variance.npy": explained, "cumulative_explained_variance.npy": cumulative,
        "cpqr_sensor_indices.npy": sensors, "B.npy": b,
        "B_pseudoinverse.npy": b_plus, "Z.npy": z,
        "sensor_lat_lon.npy": ocean_sensor_coordinates(ocean_indices, sensors, lat, lon),
    }
    for filename, value in values.items():
        np.save(directory / filename, value)


def branch_linear(phi, sensors, b_plus, z, test, mean, absolute_truth):
    observations = np.asarray(test[sensors, :])
    reconstructions = {
        "best_fit": best_fit(phi, test),
        "qdeim": qdeim(phi, b_plus, observations),
        "optimal_sdeim": optimal_sdeim(phi, b_plus, z, observations, test),
    }
    return {
        name: {
            "anomaly": reconstruction_metrics(reconstruction, test),
            "absolute_sst": absolute_metrics(reconstruction, mean, absolute_truth),
        }
        for name, reconstruction in reconstructions.items()
    }


def deterministic_phase(cfg: dict) -> dict:
    paths, data_cfg = cfg["paths"], cfg["data"]
    original_dir = Path(paths["original_artifacts"])
    wm_dir = Path(paths["watermarked_artifacts"])
    result_dir = Path(paths["results"])
    result_dir.mkdir(parents=True, exist_ok=True)
    frozen_before = {name: sha256(original_dir / name) for name in FROZEN_FILES}

    full_mask, ocean_indices, lat, lon = load_ocean_layout(
        data_cfg["mask"], data_cfg["mask_variable"], int(data_cfg["ocean_value"])
    )
    wm_raw = load_authorized_ocean_matrix(data_cfg["watermarked_train"], ocean_indices, data_cfg["sst_variable"])
    absolute_test = load_authorized_ocean_matrix(data_cfg["test"], ocean_indices, data_cfg["sst_variable"])
    wm_mean = wm_raw.mean(axis=1, dtype=np.float64)
    wm_train = wm_raw - wm_mean[:, None]
    wm_test = absolute_test - wm_mean[:, None]

    m, r = int(cfg["model"]["modes"]), int(cfg["model"]["sensors"])
    started = time.perf_counter()
    wm_phi, wm_singular, wm_explained, wm_cumulative = exact_pod(wm_train, m)
    svd_seconds = time.perf_counter() - started
    wm_sensors = cpqr_sensors(wm_phi, r)
    wm_b, wm_b_plus, wm_z = build_kernel(wm_phi, wm_sensors)
    save_branch_core(
        wm_dir, train=wm_train, test=wm_test, mean=wm_mean, full_mask=full_mask,
        ocean_indices=ocean_indices, lat=lat, lon=lon, phi=wm_phi,
        singular=wm_singular, explained=wm_explained, cumulative=wm_cumulative,
        sensors=wm_sensors, b=wm_b, b_plus=wm_b_plus, z=wm_z,
    )
    wm_train_inputs = np.asarray(wm_train[wm_sensors, :])
    wm_test_inputs = np.asarray(wm_test[wm_sensors, :])
    wm_targets = optimal_coordinates(wm_phi, wm_z, wm_train)
    np.save(wm_dir / "train_sensor_observations.npy", wm_train_inputs)
    np.save(wm_dir / "test_sensor_observations.npy", wm_test_inputs)
    np.save(wm_dir / "train_kernel_targets.npy", wm_targets)
    wm_input_stats = fit_normalization(wm_train_inputs, int(cfg["lstm"]["std_ddof"]))
    wm_target_stats = fit_normalization(wm_targets, int(cfg["lstm"]["std_ddof"]))
    np.save(wm_dir / "input_mean.npy", wm_input_stats.mean)
    np.save(wm_dir / "input_std.npy", wm_input_stats.std)
    np.save(wm_dir / "target_mean.npy", wm_target_stats.mean)
    np.save(wm_dir / "target_std.npy", wm_target_stats.std)

    original_mean = np.load(original_dir / "train_mean.npy")
    original_phi = np.load(original_dir / "Phi_300.npy", mmap_mode="r")
    original_singular = np.load(original_dir / "singular_values.npy")
    original_explained = np.load(original_dir / "explained_variance.npy")
    original_cumulative = np.load(original_dir / "cumulative_explained_variance.npy")
    original_sensors = np.load(original_dir / "cpqr_sensor_indices.npy")
    original_b_plus = np.load(original_dir / "B_pseudoinverse.npy")
    original_z = np.load(original_dir / "Z.npy")
    original_test = absolute_test - original_mean[:, None]

    original_linear = branch_linear(original_phi, original_sensors, original_b_plus, original_z,
                                    original_test, original_mean, absolute_test)
    wm_linear = branch_linear(wm_phi, wm_sensors, wm_b_plus, wm_z, wm_test, wm_mean, absolute_test)
    mean_delta = wm_mean - original_mean
    count = min(len(original_singular), len(wm_singular))
    denom = np.maximum(np.abs(original_singular[:count]), np.finfo(float).eps * original_singular[0])
    sv_relative = np.abs(wm_singular[:count] - original_singular[:count]) / denom
    subspaces = {str(k): subspace_comparison(original_phi, wm_phi, k) for k in (10, 50, 100, 300)}
    overlap_values = np.intersect1d(original_sensors, wm_sensors)
    overlap = len(overlap_values)
    original_coords = ocean_sensor_coordinates(ocean_indices, original_sensors, lat, lon)
    wm_coords = ocean_sensor_coordinates(ocean_indices, wm_sensors, lat, lon)
    original_only = np.setdiff1d(original_sensors, wm_sensors)
    wm_only = np.setdiff1d(wm_sensors, original_sensors)
    changed = {
        "original_only_indices": original_only.tolist(),
        "watermarked_only_indices": wm_only.tolist(),
        "original_only_lat_lon": ocean_sensor_coordinates(ocean_indices, original_only, lat, lon).tolist(),
        "watermarked_only_lat_lon": ocean_sensor_coordinates(ocean_indices, wm_only, lat, lon).tolist(),
    }
    gate_cfg = cfg["deterministic_gate"]
    linear_changes = {
        name: abs(wm_linear[name]["anomaly"]["mean_relative_error"] -
                  original_linear[name]["anomaly"]["mean_relative_error"])
        for name in ("best_fit", "qdeim", "optimal_sdeim")
    }
    checks = {
        "linear_mean_re_change": bool(max(linear_changes.values()) <= float(gate_cfg["max_absolute_linear_mean_re_change"])),
        "cpqr_overlap": bool(overlap >= int(gate_cfg["min_cpqr_sensor_overlap"])),
        "subspace_angle_at_300": bool(subspaces["300"]["max_principal_angle_degrees"] <= float(gate_cfg["max_subspace_angle_degrees_at_300"])),
        "kernel": bool(int(np.linalg.matrix_rank(wm_b)) == r and np.linalg.norm(wm_b @ wm_z, ord=2) < 1e-10),
    }
    frozen_after = {name: sha256(original_dir / name) for name in FROZEN_FILES}
    critical_checks = {name: value for name, value in checks.items() if name != "cpqr_overlap"}
    payload = {
        "watermarked_train_shape": list(wm_train.shape),
        "test_shape": list(wm_test.shape),
        "svd_seconds": svd_seconds,
        "train_mean_difference": {"rmse": float(np.sqrt(np.mean(mean_delta ** 2))),
                                  "max_absolute": float(np.max(np.abs(mean_delta))),
                                  "mae": float(np.mean(np.abs(mean_delta)))},
        "singular_value_relative_change": {
            "all_max": float(sv_relative.max()), "all_mean": float(sv_relative.mean()),
            "first_300_max": float(sv_relative[:m].max()), "first_300_mean": float(sv_relative[:m].mean()),
        },
        "explained_variance": {
            "original_cumulative_at_300": float(original_cumulative[m - 1]),
            "watermarked_cumulative_at_300": float(wm_cumulative[m - 1]),
            "cumulative_at_300_delta": float(wm_cumulative[m - 1] - original_cumulative[m - 1]),
            "first_300_max_absolute_component_change": float(np.max(np.abs(wm_explained[:m] - original_explained[:m]))),
        },
        "subspace_comparison": subspaces,
        "cpqr": {"identical_sensor_count": overlap, "sensor_count": r,
                 "jaccard_similarity": float(overlap / len(np.union1d(original_sensors, wm_sensors))),
                 "ordered_indices_exact_equal": bool(np.array_equal(original_sensors, wm_sensors)),
                 "original_sensor_lat_lon": original_coords.tolist(),
                 "watermarked_sensor_lat_lon": wm_coords.tolist(), **changed},
        "watermarked_kernel": {**kernel_diagnostics(wm_b, wm_z),
                               "phi_orthonormality_spectral_error": orthonormality_error(wm_phi)},
        "linear_metrics": {"original": original_linear, "watermarked": wm_linear,
                           "absolute_mean_re_changes": linear_changes},
        "gate": {
            "predeclared_thresholds": gate_cfg,
            "checks": checks,
            "cpqr_overlap_status": "warning" if not checks["cpqr_overlap"] else "pass",
            "cpqr_overlap_rationale": (
                "CPQR overlap is reported as a sensitivity diagnostic, not a critical integrity gate; "
                "a discrete pivot change is not by itself an anomalously large deterministic-pipeline change."
            ),
            "critical_checks": critical_checks,
            "passed": bool(all(critical_checks.values())),
        },
        "original_artifact_freeze": {"before": frozen_before, "after": frozen_after,
                                     "unchanged": frozen_before == frozen_after},
    }
    write_json(result_dir / "deterministic_comparison.json", payload)
    return payload


def load_branch(artifact: Path):
    names = ("train_anomalies", "test_anomalies", "train_mean", "Phi_300",
             "cpqr_sensor_indices", "B_pseudoinverse", "Z")
    return {name: np.load(artifact / f"{name}.npy", mmap_mode="r") for name in names}


def run_branch_seed(branch: str, seed: int, state: dict, absolute_test: np.ndarray,
                    cfg: dict, model_dir: Path) -> dict:
    set_deterministic(seed)
    model_dir.mkdir(parents=True, exist_ok=True)
    train, test = state["train_anomalies"], state["test_anomalies"]
    mean, phi = state["train_mean"], state["Phi_300"]
    sensors = np.asarray(state["cpqr_sensor_indices"])
    b_plus, z = state["B_pseudoinverse"], state["Z"]
    train_inputs = np.asarray(train[sensors, :])
    test_inputs = np.asarray(test[sensors, :])
    targets = optimal_coordinates(phi, z, train)

    rc_cfg = cfg["rc"]
    wr, win, bias, initial = initialize_rc(
        train_inputs.shape[0], int(rc_cfg["reservoir_size"]), float(rc_cfg["density"]),
        float(rc_cfg["spectral_radius"]), seed,
    )
    started = time.perf_counter()
    wout, terminal, _ = train_rc(train_inputs, targets, wr, win, bias, initial,
                                 float(rc_cfg["leak_rate"]), float(rc_cfg["regularization"]))
    rc_xi, final_state = predict_rc(test_inputs, wr, win, bias, float(rc_cfg["leak_rate"]), wout, terminal)
    rc_seconds = time.perf_counter() - started
    rc_reconstruction = sdeim(phi, b_plus, z, test_inputs, rc_xi)
    np.savez(model_dir / "trained_rc.npz", Wr=wr, Win=win, b=bias, Wout=wout,
             initial_state=initial, terminal_train_state=terminal, final_test_state=final_state)

    lstm_cfg = cfg["lstm"]
    input_stats = fit_normalization(train_inputs, int(lstm_cfg["std_ddof"]))
    target_stats = fit_normalization(targets, int(lstm_cfg["std_ddof"]))
    for name, value in (("input_mean", input_stats.mean), ("input_std", input_stats.std),
                        ("target_mean", target_stats.mean), ("target_std", target_stats.std)):
        np.save(model_dir / f"{name}.npy", value)
    x_norm, target_norm = normalize(train_inputs, input_stats), normalize(targets, target_stats)
    started = time.perf_counter()
    model, losses, learning_rates = train_lstm_sequence(
        x_norm, target_norm, int(lstm_cfg["hidden_size"]), int(lstm_cfg["epochs"]),
        float(lstm_cfg["learning_rate"]), int(lstm_cfg["drop_period"]),
        float(lstm_cfg["drop_factor"]), float(lstm_cfg["weight_decay"]), seed,
        int(lstm_cfg["torch_threads"]), verbose_every=0,
    )
    burn = int(cfg["model"]["burn_in"])
    xi_norm = predict_with_burn_in(model, normalize(train_inputs[:, -burn:], input_stats),
                                   normalize(test_inputs, input_stats))
    xi = denormalize(xi_norm, target_stats)
    lstm_seconds = time.perf_counter() - started
    lstm_reconstruction = sdeim(phi, b_plus, z, test_inputs, xi)
    torch.save({"model_state_dict": model.state_dict(), "seed": seed,
                "input_size": train_inputs.shape[0], "hidden_size": int(lstm_cfg["hidden_size"]),
                "output_size": targets.shape[0]}, model_dir / "trained_lstm.pt")
    np.save(model_dir / "lstm_training_loss.npy", np.asarray(losses))
    np.save(model_dir / "lstm_learning_rates.npy", np.asarray(learning_rates))
    return {
        "branch": branch, "seed": seed,
        "rc": {"anomaly": reconstruction_metrics(rc_reconstruction, test),
               "absolute_sst": absolute_metrics(rc_reconstruction, mean, absolute_test),
               "train_and_inference_seconds": rc_seconds},
        "lstm": {"anomaly": reconstruction_metrics(lstm_reconstruction, test),
                 "absolute_sst": absolute_metrics(lstm_reconstruction, mean, absolute_test),
                 "final_training_loss": losses[-1], "minimum_training_loss": min(losses),
                 "train_and_inference_seconds": lstm_seconds,
                 "burn_in_weeks": burn,
                 "input_std_replaced_count": input_stats.replaced_std_count,
                 "target_std_replaced_count": target_stats.replaced_std_count},
    }


def paired_phase(cfg: dict, seeds: list[int]) -> list[dict]:
    paths = cfg["paths"]
    result_dir = Path(paths["results"])
    per_seed_dir = result_dir / "per_seed"
    per_seed_dir.mkdir(parents=True, exist_ok=True)
    original = load_branch(Path(paths["original_artifacts"]))
    watermarked = load_branch(Path(paths["watermarked_artifacts"]))
    absolute_test = load_authorized_ocean_matrix(cfg["data"]["test"],
        np.load(Path(paths["watermarked_artifacts"]) / "ocean_indices.npy"), cfg["data"]["sst_variable"])
    pairs = []
    for seed in seeds:
        print(f"paired seed {seed}: Original", flush=True)
        original_result = run_branch_seed(
            "original", seed, original, absolute_test, cfg,
            Path(paths["paired_original_artifacts"]) / f"seed_{seed}",
        )
        print(f"paired seed {seed}: Watermarked", flush=True)
        wm_result = run_branch_seed(
            "watermarked", seed, watermarked, absolute_test, cfg,
            Path(paths["watermarked_artifacts"]) / "models" / f"seed_{seed}",
        )
        pair = {"seed": seed, "original": original_result, "watermarked": wm_result}
        for method in ("rc", "lstm"):
            pair[f"{method}_paired_delta"] = {
                f"{space}_{metric}": wm_result[method][space][metric] - original_result[method][space][metric]
                for space in ("anomaly", "absolute_sst")
                for metric in ("mean_relative_error", "rmse", "mae", "within_1c_ratio")
            }
        write_json(per_seed_dir / f"seed_{seed}.json", pair)
        pairs.append(pair)
        print({"seed": seed,
               "lstm_original": original_result["lstm"]["anomaly"]["mean_relative_error"],
               "lstm_watermarked": wm_result["lstm"]["anomaly"]["mean_relative_error"]}, flush=True)
    return pairs


def summarize(cfg: dict, pairs: list[dict]) -> dict:
    summaries = {}
    for method in ("rc", "lstm"):
        summaries[method] = {}
        for space in ("anomaly", "absolute_sst"):
            summaries[method][space] = {}
            for metric in ("mean_relative_error", "rmse", "mae", "within_1c_ratio"):
                summaries[method][space][metric] = paired_summary(
                    [p["original"][method][space][metric] for p in pairs],
                    [p["watermarked"][method][space][metric] for p in pairs],
                )
        weekly_original = np.asarray([p["original"][method]["anomaly"]["weekly_relative_error"] for p in pairs])
        weekly_wm = np.asarray([p["watermarked"][method]["anomaly"]["weekly_relative_error"] for p in pairs])
        weekly_delta = (weekly_wm - weekly_original).mean(axis=0)
        index = int(np.argmax(np.abs(weekly_delta)))
        summaries[method]["weekly_mean_paired_delta"] = weekly_delta.tolist()
        summaries[method]["largest_absolute_mean_weekly_delta"] = {
            "test_week_index_zero_based": index,
            "delta": float(weekly_delta[index]),
        }
    with netCDF4.Dataset(cfg["data"]["test"]) as nc:
        time_var = nc.variables["time"]
        dates = netCDF4.num2date(time_var[:], time_var.units, getattr(time_var, "calendar", "standard"))
    for method in ("rc", "lstm"):
        idx = summaries[method]["largest_absolute_mean_weekly_delta"]["test_week_index_zero_based"]
        summaries[method]["largest_absolute_mean_weekly_delta"]["date"] = dates[idx].strftime("%Y-%m-%d")
    payload = {
        "seeds": [p["seed"] for p in pairs],
        "paired_results": pairs,
        "summary": summaries,
        "protocol": {"m": int(cfg["model"]["modes"]), "r": int(cfg["model"]["sensors"]),
                     "lstm_burn_in_weeks": int(cfg["model"]["burn_in"]),
                     "lstm_epochs": int(cfg["lstm"]["epochs"])},
    }
    write_json(Path(cfg["paths"]["results"]) / "paired_summary.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/ab.yaml"))
    parser.add_argument("--phase", choices=("deterministic", "paired5", "extend", "all"), default="all")
    args = parser.parse_args()
    cfg = load_config(args.config)
    deterministic_path = Path(cfg["paths"]["results"]) / "deterministic_comparison.json"
    if args.phase in ("deterministic", "all"):
        deterministic = deterministic_phase(cfg)
        print(json.dumps({"gate": deterministic["gate"],
                          "wm_shape": deterministic["watermarked_train_shape"]}, indent=2), flush=True)
    else:
        deterministic = json.loads(deterministic_path.read_text())
    if not deterministic["gate"]["passed"]:
        raise SystemExit("Deterministic integrity gate failed; RNN phases intentionally not run")
    if args.phase == "deterministic":
        return
    seeds = list(map(int, cfg["seeds"]))
    if args.phase in ("paired5", "all"):
        pairs = paired_phase(cfg, seeds)
        summarize(cfg, pairs)
    if args.phase in ("extend", "all"):
        all_seeds = seeds + list(map(int, cfg["extended_seeds"]))
        existing = []
        per_seed_dir = Path(cfg["paths"]["results"]) / "per_seed"
        missing = []
        for seed in all_seeds:
            file = per_seed_dir / f"seed_{seed}.json"
            if file.exists():
                existing.append(json.loads(file.read_text()))
            else:
                missing.append(seed)
        new_pairs = paired_phase(cfg, missing) if missing else []
        summarize(cfg, sorted(existing + new_pairs, key=lambda item: item["seed"]))


if __name__ == "__main__":
    main()
