#!/usr/bin/env python3
"""Frozen three-arm paired LSTM-S-DEIM experiment for seeds 30--39."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy.stats
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.ab import absolute_metrics, load_authorized_ocean_matrix
from sdeim.kernel import optimal_coordinates
from sdeim.lstm import denormalize, fit_normalization, normalize, predict_with_burn_in, train_lstm_sequence
from sdeim.metrics import reconstruction_metrics
from sdeim.reconstruct import sdeim
from sdeim.utils import environment_info, load_config, set_deterministic, write_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen(cfg: dict) -> dict:
    checks = {}
    for relative, expected in cfg["frozen_sha256"].items():
        path = ROOT / relative
        actual = sha256(path)
        checks[relative] = {"expected": expected, "actual": actual, "match": actual == expected}
    if not all(item["match"] for item in checks.values()):
        failed = [name for name, item in checks.items() if not item["match"]]
        raise RuntimeError(f"Frozen checksum mismatch: {failed}")
    return checks


def load_branch(directory: Path, train: np.ndarray, absolute_test: np.ndarray) -> dict:
    names = ("train_mean", "Phi_300", "cpqr_sensor_indices", "B_pseudoinverse", "Z")
    state = {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in names}
    sensors = np.asarray(state["cpqr_sensor_indices"])
    test = absolute_test - np.asarray(state["train_mean"])[:, None]
    state.update({
        "train": train, "test": test,
        "train_inputs": np.asarray(train[sensors, :]),
        "test_inputs": np.asarray(test[sensors, :]),
    })
    state["targets"] = optimal_coordinates(state["Phi_300"], state["Z"], train)
    return state


def comparison(a: np.ndarray, b: np.ndarray) -> dict:
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diff = b64 - a64
    scale = float(max(1.0, np.max(np.abs(a64))))
    tolerance = float(256.0 * np.finfo(np.float64).eps * scale)
    return {
        "shape": list(a64.shape), "bitwise_equal": bool(np.array_equal(a64, b64)),
        "max_abs_difference": float(np.max(np.abs(diff))),
        "rmse_difference": float(np.sqrt(np.mean(np.square(diff)))),
        "relative_frobenius_difference": float(np.linalg.norm(diff) / np.linalg.norm(a64)),
        "float64_numerical_tolerance": tolerance,
        "equal_within_float64_numerical_tolerance": bool(np.max(np.abs(diff)) <= tolerance),
    }


def validate_targets(original: dict, v1: dict, v2: dict, ddof: int) -> dict:
    target_stats = {name: fit_normalization(state["targets"], ddof)
                    for name, state in (("original", original), ("v1", v1), ("v2", v2))}
    normalized = {name: normalize(state["targets"], target_stats[name])
                  for name, state in (("original", original), ("v1", v1), ("v2", v2))}
    direct = comparison(original["targets"], v2["targets"])
    normalized_cmp = comparison(normalized["original"], normalized["v2"])
    original_f32 = normalized["original"].astype(np.float32)
    v2_f32 = normalized["v2"].astype(np.float32)
    original_z = np.asarray(original["Z"])
    v2_z = np.asarray(v2["Z"])
    z_cosines = np.clip(scipy.linalg.svdvals(original_z.T @ v2_z), -1.0, 1.0)
    z_angles = np.degrees(np.arccos(z_cosines))
    v2_targets_in_original_z_basis = original_z.T @ (v2_z @ v2["targets"])
    v2_data_targets_with_original_representation = optimal_coordinates(
        original["Phi_300"], original["Z"], v2["train"]
    )
    original_physical_kernel_basis = np.asarray(original["Phi_300"]) @ original_z
    v2_physical_kernel_basis = np.asarray(v2["Phi_300"]) @ v2_z
    physical_cosines = np.clip(scipy.linalg.svdvals(
        original_physical_kernel_basis.T @ v2_physical_kernel_basis
    ), -1.0, 1.0)
    physical_angles = np.degrees(np.arccos(physical_cosines))
    v2_targets_in_original_physical_basis = (
        original_physical_kernel_basis.T @ v2_physical_kernel_basis @ v2["targets"]
    )
    original_kernel_contribution = original_physical_kernel_basis @ original["targets"]
    v2_kernel_contribution = v2_physical_kernel_basis @ v2["targets"]
    return {
        "definition": "xi_hat = Z.T @ Phi_300.T @ train_anomaly",
        "original_vs_v2_raw_targets": direct,
        "original_vs_v2_target_mean": comparison(target_stats["original"].mean, target_stats["v2"].mean),
        "original_vs_v2_target_std": comparison(target_stats["original"].std, target_stats["v2"].std),
        "original_vs_v2_normalized_targets": normalized_cmp,
        "original_vs_v2_normalized_targets_float32": {
            "bitwise_equal": bool(np.array_equal(original_f32, v2_f32)),
            "max_abs_difference": float(np.max(np.abs(v2_f32 - original_f32))),
            "different_element_count": int(np.count_nonzero(v2_f32 != original_f32)),
            "element_count": int(original_f32.size),
        },
        "kernel_basis_subspace": {
            "max_principal_angle_degrees": float(z_angles.max()),
            "mean_principal_angle_degrees": float(z_angles.mean()),
            "projector_frobenius_difference": float(np.linalg.norm(
                original_z @ original_z.T - v2_z @ v2_z.T
            )),
        },
        "v2_native_targets_mapped_to_original_Z_basis": comparison(
            original["targets"], v2_targets_in_original_z_basis
        ),
        "physical_kernel_basis_subspace": {
            "max_principal_angle_degrees": float(physical_angles.max()),
            "mean_principal_angle_degrees": float(physical_angles.mean()),
            "projector_frobenius_difference": float(np.sqrt(max(
                0.0, 2.0 * original_z.shape[1] - 2.0 * np.square(physical_cosines).sum()
            ))),
        },
        "v2_native_targets_mapped_to_original_physical_kernel_basis": comparison(
            original["targets"], v2_targets_in_original_physical_basis
        ),
        "v2_data_target_using_frozen_original_Phi_and_Z": comparison(
            original["targets"], v2_data_targets_with_original_representation
        ),
        "physical_kernel_reconstruction_contribution": comparison(
            original_kernel_contribution, v2_kernel_contribution
        ),
        "original_vs_v1_raw_targets": comparison(original["targets"], v1["targets"]),
    }


def train_branch(label: str, seed: int, state: dict, cfg: dict, output: Path) -> dict:
    set_deterministic(seed)
    output.mkdir(parents=True, exist_ok=True)
    lc = cfg["lstm"]
    input_stats = fit_normalization(state["train_inputs"], int(lc["std_ddof"]))
    target_stats = fit_normalization(state["targets"], int(lc["std_ddof"]))
    started = time.perf_counter()
    model, losses, rates = train_lstm_sequence(
        normalize(state["train_inputs"], input_stats), normalize(state["targets"], target_stats),
        int(lc["hidden_size"]), int(lc["epochs"]), float(lc["learning_rate"]),
        int(lc["drop_period"]), float(lc["drop_factor"]), float(lc["weight_decay"]),
        seed, int(lc["torch_threads"]), verbose_every=0,
    )
    burn = int(cfg["model"]["burn_in"])
    prediction_norm = predict_with_burn_in(
        model, normalize(state["train_inputs"][:, -burn:], input_stats),
        normalize(state["test_inputs"], input_stats),
    )
    prediction = denormalize(prediction_norm, target_stats)
    reconstruction = sdeim(
        state["Phi_300"], state["B_pseudoinverse"], state["Z"],
        state["test_inputs"], prediction,
    )
    anomaly = reconstruction_metrics(reconstruction, state["test"])
    absolute = absolute_metrics(
        reconstruction, np.asarray(state["train_mean"]),
        state["test"] + np.asarray(state["train_mean"])[:, None],
    )
    torch.save({"model_state_dict": model.state_dict(), "seed": seed, "branch": label},
               output / "trained_lstm.pt")
    np.save(output / "training_loss.npy", np.asarray(losses))
    np.save(output / "learning_rates.npy", np.asarray(rates))
    for name, value in (("input_mean", input_stats.mean), ("input_std", input_stats.std),
                        ("target_mean", target_stats.mean), ("target_std", target_stats.std)):
        np.save(output / f"{name}.npy", value)
    return {
        "branch": label, "seed": seed, "anomaly": anomaly, "absolute_sst": absolute,
        "final_training_loss": float(losses[-1]), "minimum_training_loss": float(min(losses)),
        "elapsed_seconds": float(time.perf_counter() - started), "burn_in_weeks": burn,
    }


def paired_stats(a: list[float], b: list[float], label: str) -> dict:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    delta = y - x
    n = len(delta); mean = float(delta.mean()); sd = float(delta.std(ddof=1))
    half = float(scipy.stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {
        "comparison": label, "n": n, "reference": x.tolist(), "comparison_values": y.tolist(),
        "paired_delta": delta.tolist(), "mean_reference": float(x.mean()),
        "mean_comparison": float(y.mean()), "mean_delta": mean, "std_delta": sd,
        "delta_95ci": [mean - half, mean + half],
    }


def summarize(pairs: list[dict]) -> dict:
    endpoints = {
        "mean_relative_error": ("anomaly", "mean_relative_error"),
        "absolute_rmse": ("absolute_sst", "rmse"),
        "absolute_mae": ("absolute_sst", "mae"),
        "absolute_within_1c_ratio": ("absolute_sst", "within_1c_ratio"),
    }
    output = {}
    for endpoint, path in endpoints.items():
        values = {branch: [item[branch][path[0]][path[1]] for item in pairs]
                  for branch in ("original", "v1", "v2")}
        output[endpoint] = {
            "v1_minus_original": paired_stats(values["original"], values["v1"], "v1_minus_original"),
            "v2_minus_original": paired_stats(values["original"], values["v2"], "v2_minus_original"),
            "v2_minus_v1": paired_stats(values["v1"], values["v2"], "v2_minus_v1"),
        }
    re = output["mean_relative_error"]
    v1_delta = np.asarray(re["v1_minus_original"]["paired_delta"])
    v2_delta = np.asarray(re["v2_minus_original"]["paired_delta"])
    v1 = abs(re["v1_minus_original"]["mean_delta"])
    v2 = abs(re["v2_minus_original"]["mean_delta"])
    output["same_rms_downstream_comparison"] = {
        "v1_mean_delta_re": re["v1_minus_original"]["mean_delta"],
        "v2_mean_delta_re": re["v2_minus_original"]["mean_delta"],
        "absolute_effect_ratio_v2_over_v1": float(v2 / v1) if v1 else None,
        "absolute_effect_reduction_v2_vs_v1": float(v1 - v2),
        "v1_mean_absolute_paired_delta_re": float(np.mean(np.abs(v1_delta))),
        "v2_mean_absolute_paired_delta_re": float(np.mean(np.abs(v2_delta))),
        "v1_rms_paired_delta_re": float(np.sqrt(np.mean(np.square(v1_delta)))),
        "v2_rms_paired_delta_re": float(np.sqrt(np.mean(np.square(v2_delta)))),
        "v1_median_absolute_paired_delta_re": float(np.median(np.abs(v1_delta))),
        "v2_median_absolute_paired_delta_re": float(np.median(np.abs(v2_delta))),
        "v2_smaller_absolute_delta_seed_count": int(np.sum(np.abs(v2_delta) < np.abs(v1_delta))),
        "v1_smaller_absolute_delta_seed_count": int(np.sum(np.abs(v1_delta) < np.abs(v2_delta))),
        "paired_absolute_delta_v2_minus_v1": paired_stats(
            np.abs(v1_delta).tolist(), np.abs(v2_delta).tolist(),
            "abs(v2-original)_minus_abs(v1-original)",
        ),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/v1_v2_lstm_ab.yaml"))
    parser.add_argument("--stage", choices=("targets", "summarize", "all"), default="all")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seeds = [int(value) for value in cfg["seeds"]]
    if seeds != list(range(30, 40)):
        raise ValueError("This frozen experiment requires seeds 30--39 exactly")
    if args.stage == "summarize":
        results_root = Path(cfg["outputs"]["results"])
        payload_path = results_root / "paired_seeds_30_39.json"
        payload = json.loads(payload_path.read_text())
        pairs = [json.loads((results_root / "per_seed" / f"seed_{seed}.json").read_text())
                 for seed in seeds]
        payload["summary"] = summarize(pairs)
        write_json(payload_path, payload)
        write_json(results_root / "summary.json", payload["summary"])
        print({"status": "SUMMARY_COMPLETE",
               "same_rms": payload["summary"]["same_rms_downstream_comparison"]}, flush=True)
        return
    before = verify_frozen(cfg)
    output_root = Path(cfg["outputs"]["artifacts"])
    results_root = Path(cfg["outputs"]["results"])
    results_root.mkdir(parents=True, exist_ok=True)
    original_dir, v1_dir, v2_dir = (Path(cfg["branches"][name]) for name in ("original", "v1", "v2"))
    ocean_indices = np.load(original_dir / "ocean_indices.npy")
    absolute_test = load_authorized_ocean_matrix(cfg["data"]["test"], ocean_indices, cfg["data"]["sst_variable"])
    original_train = np.load(original_dir / "train_anomalies.npy", mmap_mode="r")
    v1_train = np.load(v1_dir / "train_anomalies.npy", mmap_mode="r")
    v2_raw = load_authorized_ocean_matrix(cfg["data"]["v2_candidate"], ocean_indices, cfg["data"]["sst_variable"])
    v2_mean = np.load(v2_dir / "train_mean.npy")
    v2_train = v2_raw - v2_mean[:, None]
    states = {
        "original": load_branch(original_dir, original_train, absolute_test),
        "v1": load_branch(v1_dir, v1_train, absolute_test),
        "v2": load_branch(v2_dir, v2_train, absolute_test),
    }
    identity = validate_targets(states["original"], states["v1"], states["v2"], int(cfg["lstm"]["std_ddof"]))
    write_json(results_root / "v2_target_identity.json", identity)
    print({"target_identity": identity["original_vs_v2_raw_targets"],
           "normalized_float32": identity["original_vs_v2_normalized_targets_float32"]}, flush=True)
    if args.stage == "targets":
        print({"status": "TARGET_VALIDATION_COMPLETE", "frozen_inputs_unchanged": before == verify_frozen(cfg)}, flush=True)
        return
    pairs = []
    for seed in seeds:
        result = {"seed": seed}
        for branch in ("original", "v1", "v2"):
            print(f"seed={seed} branch={branch} start", flush=True)
            result[branch] = train_branch(branch, seed, states[branch], cfg, output_root / branch / f"seed_{seed}")
            print({"seed": seed, "branch": branch,
                   "mean_re": result[branch]["anomaly"]["mean_relative_error"],
                   "final_loss": result[branch]["final_training_loss"],
                   "seconds": result[branch]["elapsed_seconds"]}, flush=True)
        result["delta_re_v1_minus_original"] = result["v1"]["anomaly"]["mean_relative_error"] - result["original"]["anomaly"]["mean_relative_error"]
        result["delta_re_v2_minus_original"] = result["v2"]["anomaly"]["mean_relative_error"] - result["original"]["anomaly"]["mean_relative_error"]
        result["delta_re_v2_minus_v1"] = result["v2"]["anomaly"]["mean_relative_error"] - result["v1"]["anomaly"]["mean_relative_error"]
        pairs.append(result)
        write_json(results_root / "per_seed" / f"seed_{seed}.json", result)
    summary = summarize(pairs)
    after = verify_frozen(cfg)
    payload = {
        "study": cfg["study"], "seeds": seeds, "environment": environment_info(),
        "protocol": {"m": 300, "r": 100, "hidden": 300, "epochs": 300,
                     "initial_lr": 0.01, "drop_period": 50, "drop_factor": 0.1,
                     "weight_decay": 1e-4, "burn_in": 50, "early_stopping": False},
        "watermark_rms": {"v1": 0.0019417393326670199, "v2": 0.0019417389999999998},
        "target_identity": identity, "pairs": pairs, "summary": summary,
        "frozen_checks_before": before, "frozen_checks_after": after,
        "frozen_inputs_unchanged": before == after,
    }
    write_json(results_root / "paired_seeds_30_39.json", payload)
    write_json(results_root / "summary.json", summary)
    print({"status": "COMPLETE", "same_rms": summary["same_rms_downstream_comparison"],
           "frozen_inputs_unchanged": before == after}, flush=True)


if __name__ == "__main__":
    main()
