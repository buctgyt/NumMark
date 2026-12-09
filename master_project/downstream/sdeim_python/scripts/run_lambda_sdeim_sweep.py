#!/usr/bin/env python3
"""Stages B/C: deterministic S-DEIM, selective LSTM, and limited fixed-sensor control."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
import torch
import yaml

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(ROOT / "src"))

from sdeim.ab import absolute_metrics, load_authorized_ocean_matrix, subspace_comparison
from sdeim.data import load_ocean_layout, ocean_sensor_coordinates
from sdeim.kernel import build_kernel, kernel_diagnostics, optimal_coordinates
from sdeim.lstm import denormalize, fit_normalization, normalize, predict_with_burn_in, train_lstm_sequence
from sdeim.metrics import reconstruction_metrics
from sdeim.pod import exact_pod
from sdeim.reconstruct import best_fit, optimal_sdeim, qdeim, sdeim
from sdeim.sensors import cpqr_sensors
from sdeim.utils import load_config, set_deterministic, write_json
from watermark.sweep import lambda_label


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    seen = set()
    for row in rows:
        for name in row:
            if name not in seen:
                fieldnames.append(name)
                seen.add(name)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def verify_reuse(cfg: dict) -> dict:
    expected = cfg["reuse_lambda_1e3_sha256"]
    files = {
        "deterministic_json": BASE / "results/ab_comparison/deterministic_comparison.json",
        "Phi_300": Path(cfg["paths"]["reused_lambda_1e3"]) / "Phi_300.npy",
        "train_mean": Path(cfg["paths"]["reused_lambda_1e3"]) / "train_mean.npy",
        "cpqr_sensor_indices": Path(cfg["paths"]["reused_lambda_1e3"]) / "cpqr_sensor_indices.npy",
        "tost_results": BASE / "results/equivalence/tost_results.json",
        "confirmatory_results": BASE / "results/equivalence/confirmatory_seeds_10_29.json",
    }
    checks = {name: {"path": str(path), "actual": sha256(path), "expected": expected[name]}
              for name, path in files.items()}
    for item in checks.values():
        item["match"] = item["actual"] == item["expected"]
    if not all(item["match"] for item in checks.values()):
        raise RuntimeError("lambda=1e-3 S-DEIM reuse checksum mismatch")
    return checks


def branch_linear(phi, sensors, b_plus, z, test):
    observations = np.asarray(test[sensors, :])
    recon = {
        "best_fit": best_fit(phi, test),
        "qdeim": qdeim(phi, b_plus, observations),
        "optimal_sdeim": optimal_sdeim(phi, b_plus, z, observations, test),
    }
    return {name: reconstruction_metrics(value, test) for name, value in recon.items()}


def save_core(directory: Path, values: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in values.items():
        if isinstance(value, np.ndarray):
            np.save(directory / f"{name}.npy", value)


def deterministic_stage(cfg: dict, screening: list[dict]) -> list[dict]:
    paths = cfg["paths"]
    results_dir = Path(paths["results"])
    artifact_root = Path(paths["sweep_artifacts"])
    original_dir = Path(paths["frozen_original"])
    full_mask, ocean_idx, lat, lon = load_ocean_layout(
        cfg["mask"], cfg["mask_variable"], int(cfg["ocean_value"])
    )
    absolute_test = load_authorized_ocean_matrix(cfg["test"], ocean_idx, cfg["sst_variable"])
    original_mean = np.load(original_dir / "train_mean.npy")
    original_phi = np.load(original_dir / "Phi_300.npy", mmap_mode="r")
    original_singular = np.load(original_dir / "singular_values.npy")
    original_sensors = np.load(original_dir / "cpqr_sensor_indices.npy")
    original_b_plus = np.load(original_dir / "B_pseudoinverse.npy")
    original_z = np.load(original_dir / "Z.npy")
    original_test = absolute_test - original_mean[:, None]
    original_linear = branch_linear(original_phi, original_sensors, original_b_plus, original_z, original_test)
    reuse_checks = verify_reuse(cfg)
    write_json(results_dir / "details/lambda_1e-3_sdeim_reuse_checks.json", reuse_checks)
    previous = json.loads((BASE / "results/ab_comparison/deterministic_comparison.json").read_text())
    rows = []
    m, r = int(cfg["model"]["modes"]), int(cfg["model"]["sensors"])
    for screen in screening:
        lam = float(screen["lambda"])
        label = screen["lambda_label"]
        candidate = Path(screen["candidate"])
        print(f"Stage B lambda={label}", flush=True)
        if label == "1e-3":
            subspaces = previous["subspace_comparison"]
            linear = {name: previous["linear_metrics"]["watermarked"][name]["anomaly"]
                      for name in ("best_fit", "qdeim", "optimal_sdeim")}
            row = {
                "lambda": lam, "lambda_label": label, "reused": True,
                "singular_first300_relative_max": previous["singular_value_relative_change"]["first_300_max"],
                "singular_first300_relative_mean": previous["singular_value_relative_change"]["first_300_mean"],
                "pod10_max_angle_deg": subspaces["10"]["max_principal_angle_degrees"],
                "pod10_normalized_distance": subspaces["10"]["normalized_projector_distance"],
                "pod50_max_angle_deg": subspaces["50"]["max_principal_angle_degrees"],
                "pod50_normalized_distance": subspaces["50"]["normalized_projector_distance"],
                "pod100_max_angle_deg": subspaces["100"]["max_principal_angle_degrees"],
                "pod100_normalized_distance": subspaces["100"]["normalized_projector_distance"],
                "pod300_max_angle_deg": subspaces["300"]["max_principal_angle_degrees"],
                "pod300_normalized_distance": subspaces["300"]["normalized_projector_distance"],
                "cpqr_overlap": previous["cpqr"]["identical_sensor_count"],
                "cpqr_jaccard": previous["cpqr"]["jaccard_similarity"],
                "best_fit_re": linear["best_fit"]["mean_relative_error"],
                "best_fit_delta": linear["best_fit"]["mean_relative_error"] - original_linear["best_fit"]["mean_relative_error"],
                "qdeim_re": linear["qdeim"]["mean_relative_error"],
                "qdeim_delta": linear["qdeim"]["mean_relative_error"] - original_linear["qdeim"]["mean_relative_error"],
                "optimal_sdeim_re": linear["optimal_sdeim"]["mean_relative_error"],
                "optimal_sdeim_delta": linear["optimal_sdeim"]["mean_relative_error"] - original_linear["optimal_sdeim"]["mean_relative_error"],
                "artifact_dir": paths["reused_lambda_1e3"],
            }
            rows.append(row)
            continue

        wm_raw = load_authorized_ocean_matrix(candidate, ocean_idx, cfg["sst_variable"])
        wm_mean = wm_raw.mean(axis=1, dtype=np.float64)
        train = wm_raw - wm_mean[:, None]
        test = absolute_test - wm_mean[:, None]
        started = time.perf_counter()
        phi, singular, explained, cumulative = exact_pod(train, m)
        svd_seconds = time.perf_counter() - started
        sensors = cpqr_sensors(phi, r)
        b, b_plus, z = build_kernel(phi, sensors)
        linear = branch_linear(phi, sensors, b_plus, z, test)
        train_inputs = np.asarray(train[sensors, :])
        test_inputs = np.asarray(test[sensors, :])
        targets = optimal_coordinates(phi, z, train)
        input_stats = fit_normalization(train_inputs, int(cfg["lstm"]["std_ddof"]))
        target_stats = fit_normalization(targets, int(cfg["lstm"]["std_ddof"]))
        artifact_dir = artifact_root / f"lambda_{label}"
        save_core(artifact_dir, {
            "train_mean": wm_mean, "Phi_300": phi, "singular_values": singular,
            "explained_variance": explained, "cumulative_explained_variance": cumulative,
            "cpqr_sensor_indices": sensors, "B": b, "B_pseudoinverse": b_plus, "Z": z,
            "train_sensor_observations": train_inputs, "test_sensor_observations": test_inputs,
            "train_kernel_targets": targets, "input_mean": input_stats.mean,
            "input_std": input_stats.std, "target_mean": target_stats.mean,
            "target_std": target_stats.std, "ocean_indices": ocean_idx,
            "ocean_mask_full_vector": full_mask, "lat": lat, "lon": lon,
            "sensor_lat_lon": ocean_sensor_coordinates(ocean_idx, sensors, lat, lon),
        })
        subspaces = {str(k): subspace_comparison(original_phi, phi, k) for k in (10, 50, 100, 300)}
        denom = np.maximum(np.abs(original_singular[:m]), np.finfo(float).eps * original_singular[0])
        relative = np.abs(singular[:m] - original_singular[:m]) / denom
        overlap = len(np.intersect1d(original_sensors, sensors))
        details = {
            "lambda": lam, "candidate": str(candidate), "candidate_sha256": sha256(candidate),
            "svd_seconds": svd_seconds, "subspaces": subspaces,
            "kernel": kernel_diagnostics(b, z), "linear": linear,
            "cpqr_overlap": overlap, "cpqr_jaccard": overlap / len(np.union1d(original_sensors, sensors)),
        }
        write_json(results_dir / f"details/deterministic_lambda_{label}.json", details)
        rows.append({
            "lambda": lam, "lambda_label": label, "reused": False,
            "singular_first300_relative_max": float(relative.max()),
            "singular_first300_relative_mean": float(relative.mean()),
            **{f"pod{k}_max_angle_deg": subspaces[str(k)]["max_principal_angle_degrees"] for k in (10, 50, 100, 300)},
            **{f"pod{k}_normalized_distance": subspaces[str(k)]["normalized_projector_distance"] for k in (10, 50, 100, 300)},
            "cpqr_overlap": overlap, "cpqr_jaccard": details["cpqr_jaccard"],
            "best_fit_re": linear["best_fit"]["mean_relative_error"],
            "best_fit_delta": linear["best_fit"]["mean_relative_error"] - original_linear["best_fit"]["mean_relative_error"],
            "qdeim_re": linear["qdeim"]["mean_relative_error"],
            "qdeim_delta": linear["qdeim"]["mean_relative_error"] - original_linear["qdeim"]["mean_relative_error"],
            "optimal_sdeim_re": linear["optimal_sdeim"]["mean_relative_error"],
            "optimal_sdeim_delta": linear["optimal_sdeim"]["mean_relative_error"] - original_linear["optimal_sdeim"]["mean_relative_error"],
            "artifact_dir": str(artifact_dir),
        })
        del wm_raw, train, test, phi, targets, train_inputs, test_inputs
    save_csv(results_dir / "deterministic_sdeim.csv", rows)
    return rows


def load_training_state(artifact_dir: Path, candidate: Path, absolute_test: np.ndarray,
                        ocean_idx: np.ndarray, sst_name: str) -> dict:
    mean = np.load(artifact_dir / "train_mean.npy")
    raw = load_authorized_ocean_matrix(candidate, ocean_idx, sst_name)
    train = raw - mean[:, None]
    test = absolute_test - mean[:, None]
    names = ("Phi_300", "cpqr_sensor_indices", "B_pseudoinverse", "Z")
    state = {name: np.load(artifact_dir / f"{name}.npy", mmap_mode="r") for name in names}
    sensors = np.asarray(state["cpqr_sensor_indices"])
    state.update({
        "train": train, "test": test, "mean": mean,
        "train_inputs": np.asarray(train[sensors, :]),
        "test_inputs": np.asarray(test[sensors, :]),
    })
    state["targets"] = optimal_coordinates(state["Phi_300"], state["Z"], train)
    return state


def load_original_state(cfg: dict, absolute_test: np.ndarray) -> dict:
    directory = Path(cfg["paths"]["frozen_original"])
    train = np.load(directory / "train_anomalies.npy", mmap_mode="r")
    mean = np.load(directory / "train_mean.npy")
    test = absolute_test - mean[:, None]
    state = {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in (
        "Phi_300", "cpqr_sensor_indices", "B_pseudoinverse", "Z"
    )}
    sensors = np.asarray(state["cpqr_sensor_indices"])
    state.update({"train": train, "test": test, "mean": mean,
                  "train_inputs": np.asarray(train[sensors, :]),
                  "test_inputs": np.asarray(test[sensors, :])})
    state["targets"] = optimal_coordinates(state["Phi_300"], state["Z"], train)
    return state


def train_lstm(label: str, seed: int, state: dict, cfg: dict, output: Path) -> dict:
    set_deterministic(seed)
    output.mkdir(parents=True, exist_ok=True)
    lstm_cfg = cfg["lstm"]
    input_stats = fit_normalization(state["train_inputs"], int(lstm_cfg["std_ddof"]))
    target_stats = fit_normalization(state["targets"], int(lstm_cfg["std_ddof"]))
    started = time.perf_counter()
    model, losses, learning_rates = train_lstm_sequence(
        normalize(state["train_inputs"], input_stats), normalize(state["targets"], target_stats),
        int(lstm_cfg["hidden_size"]), int(lstm_cfg["epochs"]), float(lstm_cfg["learning_rate"]),
        int(lstm_cfg["drop_period"]), float(lstm_cfg["drop_factor"]),
        float(lstm_cfg["weight_decay"]), seed, int(lstm_cfg["torch_threads"]), verbose_every=0,
    )
    burn = int(cfg["model"]["burn_in"])
    predicted_norm = predict_with_burn_in(
        model, normalize(state["train_inputs"][:, -burn:], input_stats),
        normalize(state["test_inputs"], input_stats),
    )
    predicted = denormalize(predicted_norm, target_stats)
    reconstruction = sdeim(
        state["Phi_300"], state["B_pseudoinverse"], state["Z"], state["test_inputs"], predicted
    )
    anomaly = reconstruction_metrics(reconstruction, state["test"])
    absolute = absolute_metrics(reconstruction, state["mean"], state["test"] + state["mean"][:, None])
    torch.save({"model_state_dict": model.state_dict(), "seed": seed, "label": label}, output / "trained_lstm.pt")
    np.save(output / "training_loss.npy", np.asarray(losses))
    np.save(output / "learning_rates.npy", np.asarray(learning_rates))
    np.save(output / "input_mean.npy", input_stats.mean)
    np.save(output / "input_std.npy", input_stats.std)
    np.save(output / "target_mean.npy", target_stats.mean)
    np.save(output / "target_std.npy", target_stats.std)
    return {"seed": seed, "label": label, "anomaly": anomaly, "absolute_sst": absolute,
            "final_loss": losses[-1], "elapsed_seconds": time.perf_counter() - started}


def aggregate_pairs(lam: float, label: str, pairs: list[dict], source: str) -> dict:
    deltas = np.asarray([item["watermarked"]["anomaly"]["mean_relative_error"] -
                         item["original"]["anomaly"]["mean_relative_error"] for item in pairs])
    n = len(deltas)
    mean = float(deltas.mean())
    sd = float(deltas.std(ddof=1))
    half = float(scipy.stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {
        "lambda": lam, "lambda_label": label, "source": source, "n_seeds": n,
        "seeds": ";".join(str(item["seed"]) for item in pairs),
        "original_mean_re": float(np.mean([item["original"]["anomaly"]["mean_relative_error"] for item in pairs])),
        "watermarked_mean_re": float(np.mean([item["watermarked"]["anomaly"]["mean_relative_error"] for item in pairs])),
        "mean_delta_re": mean, "sd_delta_re": sd,
        "delta_re_95ci_low": mean - half, "delta_re_95ci_high": mean + half,
        "watermarked_absolute_rmse": float(np.mean([item["watermarked"]["absolute_sst"]["rmse"] for item in pairs])),
        "watermarked_absolute_mae": float(np.mean([item["watermarked"]["absolute_sst"]["mae"] for item in pairs])),
        "watermarked_within_1c_ratio": float(np.mean([item["watermarked"]["absolute_sst"]["within_1c_ratio"] for item in pairs])),
    }


def reused_lambda_1e3_lstm(cfg: dict) -> tuple[dict, list[dict]]:
    confirm = json.loads((BASE / "results/equivalence/confirmatory_seeds_10_29.json").read_text())
    pairs = []
    for item in confirm["pairs"]:
        pairs.append({"seed": item["seed"],
                      "original": {"anomaly": item["original"]["metrics"], "absolute_sst": item["original"]["metrics"]},
                      "watermarked": {"anomaly": item["watermarked_full"]["metrics"], "absolute_sst": item["watermarked_full"]["metrics"]}})
    return aggregate_pairs(1e-3, "1e-3", pairs, "reused_confirmatory_seeds_10_29"), pairs


def lstm_stage(cfg: dict, screening: list[dict], deterministic: list[dict]) -> tuple[list[dict], list[str]]:
    passing = [row for row in screening if row["correct_crc_pass"] == "True" and float(row["correct_coded_ber"]) == 0.0]
    passing.sort(key=lambda row: float(row["lambda"]))
    candidates = passing[:3]
    labels = [row["lambda_label"] for row in candidates]
    print(f"Stage C candidates: {labels}", flush=True)
    ocean_idx = np.load(Path(cfg["paths"]["frozen_original"]) / "ocean_indices.npy")
    absolute_test = load_authorized_ocean_matrix(cfg["test"], ocean_idx, cfg["sst_variable"])
    original = load_original_state(cfg, absolute_test)
    seeds = [int(seed) for seed in cfg["screening_seeds"]]
    artifact_root = Path(cfg["paths"]["sweep_artifacts"]) / "models"
    results_dir = Path(cfg["paths"]["results"])
    original_results = {}
    for seed in seeds:
        print(f"Stage C Original seed={seed}", flush=True)
        original_results[seed] = train_lstm("original", seed, original, cfg,
                                            artifact_root / "original" / f"seed_{seed}")
    rows = []
    reused, _ = reused_lambda_1e3_lstm(cfg)
    if "1e-3" in labels:
        rows.append(reused)
    by_label = {row["lambda_label"]: row for row in screening}
    for label in labels:
        if label == "1e-3":
            continue
        screen = by_label[label]
        artifact_dir = Path(cfg["paths"]["sweep_artifacts"]) / f"lambda_{label}"
        state = load_training_state(artifact_dir, Path(screen["candidate"]), absolute_test, ocean_idx, cfg["sst_variable"])
        pairs = []
        for seed in seeds:
            print(f"Stage C lambda={label} seed={seed}", flush=True)
            wm_result = train_lstm(label, seed, state, cfg, artifact_root / f"lambda_{label}" / f"seed_{seed}")
            pair = {"seed": seed, "original": original_results[seed], "watermarked": wm_result}
            pairs.append(pair)
            write_json(results_dir / f"details/lstm_lambda_{label}_seed_{seed}.json", pair)
        rows.append(aggregate_pairs(float(screen["lambda"]), label, pairs, "screening_seeds_30_34"))
        del state
    rows.sort(key=lambda row: float(row["lambda"]))
    save_csv(results_dir / "lstm_screening.csv", rows)
    return rows, labels


def fixed_sensor_controls(cfg: dict, screening: list[dict], deterministic: list[dict], candidates: list[str]) -> dict:
    det = {row["lambda_label"]: row for row in deterministic}
    selected = [label for label in candidates[:2] if int(float(det[label]["cpqr_overlap"])) < int(cfg["fixed_sensor_overlap_trigger"])]
    payload = {"overlap_trigger": int(cfg["fixed_sensor_overlap_trigger"]), "selected": selected, "controls": {}}
    if "1e-3" in selected:
        payload["controls"]["1e-3"] = {
            "source": "reused_20_seed_equivalence_fixed_sensor_control",
            "result": json.loads((BASE / "results/equivalence/fixed_sensor_control.json").read_text()),
        }
    # Only the second-smallest candidate can require a new screening control.
    for label in selected:
        if label == "1e-3":
            continue
        ocean_idx = np.load(Path(cfg["paths"]["frozen_original"]) / "ocean_indices.npy")
        absolute_test = load_authorized_ocean_matrix(cfg["test"], ocean_idx, cfg["sst_variable"])
        original = load_original_state(cfg, absolute_test)
        screen = next(row for row in screening if row["lambda_label"] == label)
        regular_dir = Path(cfg["paths"]["sweep_artifacts"]) / f"lambda_{label}"
        mean = np.load(regular_dir / "train_mean.npy")
        phi = np.load(regular_dir / "Phi_300.npy", mmap_mode="r")
        original_sensors = np.load(Path(cfg["paths"]["frozen_original"]) / "cpqr_sensor_indices.npy")
        b, b_plus, z = build_kernel(phi, original_sensors)
        raw = load_authorized_ocean_matrix(Path(screen["candidate"]), ocean_idx, cfg["sst_variable"])
        train = raw - mean[:, None]
        test = absolute_test - mean[:, None]
        state = {"Phi_300": phi, "cpqr_sensor_indices": original_sensors,
                 "B_pseudoinverse": b_plus, "Z": z, "train": train, "test": test, "mean": mean,
                 "train_inputs": np.asarray(train[original_sensors, :]),
                 "test_inputs": np.asarray(test[original_sensors, :])}
        state["targets"] = optimal_coordinates(phi, z, train)
        original_linear = branch_linear(original["Phi_300"], original_sensors, original["B_pseudoinverse"], original["Z"], original["test"])
        fixed_linear = branch_linear(phi, original_sensors, b_plus, z, test)
        pairs = []
        for seed in [int(value) for value in cfg["screening_seeds"]]:
            regular_pair = json.loads((Path(cfg["paths"]["results"]) /
                f"details/lstm_lambda_{label}_seed_{seed}.json").read_text())
            original_result = regular_pair["original"]
            wm_result = train_lstm(f"lambda_{label}_fixed_sensors", seed, state, cfg,
                Path(cfg["paths"]["sweep_artifacts"]) / "models" / f"lambda_{label}_fixed_sensors" / f"seed_{seed}")
            pairs.append({"seed": seed, "original": original_result, "watermarked": wm_result})
        payload["controls"][label] = {
            "source": "screening_seeds_30_34",
            "kernel": kernel_diagnostics(b, z),
            "qdeim_delta": fixed_linear["qdeim"]["mean_relative_error"] - original_linear["qdeim"]["mean_relative_error"],
            "optimal_sdeim_delta": fixed_linear["optimal_sdeim"]["mean_relative_error"] - original_linear["optimal_sdeim"]["mean_relative_error"],
            "lstm": aggregate_pairs(float(screen["lambda"]), label, pairs, "fixed_sensor_screening_seeds_30_34"),
        }
    write_json(Path(cfg["paths"]["results"]) / "details/fixed_sensor_controls.json", payload)
    return payload


def plot_line(x, y, ylabel, output, *, percent=False):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(x, y, marker="o")
    ax.set_xscale("log")
    ax.set_xlabel("Watermark strength λ")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    if percent:
        ax.set_ylim(-0.03, 1.03)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def outputs_and_plots(cfg: dict, screening: list[dict], deterministic: list[dict], lstm: list[dict]) -> list[dict]:
    by_det = {row["lambda_label"]: row for row in deterministic}
    by_lstm = {row["lambda_label"]: row for row in lstm}
    tradeoff = []
    for screen in screening:
        label = screen["lambda_label"]
        row = dict(screen)
        row.update({f"sdeim_{key}": value for key, value in by_det[label].items() if key not in ("lambda", "lambda_label")})
        if label in by_lstm:
            row.update({f"lstm_{key}": value for key, value in by_lstm[label].items() if key not in ("lambda", "lambda_label")})
        tradeoff.append(row)
    save_csv(Path(cfg["paths"]["results"]) / "lambda_tradeoff.csv", tradeoff)
    figures = Path(cfg["paths"]["figures"])
    figures.mkdir(parents=True, exist_ok=True)
    x = np.asarray([float(row["lambda"]) for row in screening])
    plot_line(x, [float(row["correct_z"]) for row in screening], "Correct-key z-score", figures / "lambda_vs_z_score.png")
    plot_line(x, [float(row["block_success_rate"]) for row in screening], "Block detection success rate", figures / "lambda_vs_block_detection.png", percent=True)
    plot_line(x, [float(row["watermark_rmse"]) for row in screening], "Watermark RMSE (°C)", figures / "lambda_vs_watermark_rmse.png")
    plot_line(x, [float(by_det[row["lambda_label"]]["pod300_normalized_distance"]) for row in screening], "POD-300 normalized projector distance", figures / "lambda_vs_pod300_distance.png")
    plot_line(x, [float(by_det[row["lambda_label"]]["cpqr_overlap"]) for row in screening], "CPQR sensor overlap / 100", figures / "lambda_vs_cpqr_overlap.png")
    lx = np.asarray([float(row["lambda"]) for row in lstm])
    ly = np.asarray([float(row["mean_delta_re"]) for row in lstm])
    low = np.asarray([float(row["delta_re_95ci_low"]) for row in lstm])
    high = np.asarray([float(row["delta_re_95ci_high"]) for row in lstm])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(lx, ly, yerr=np.vstack((ly - low, high - ly)), marker="o", capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log"); ax.set_xlabel("Watermark strength λ"); ax.set_ylabel("LSTM ΔRE (WM − Original)")
    ax.grid(True, which="both", alpha=0.3); fig.tight_layout()
    fig.savefig(figures / "lambda_vs_lstm_delta_re.png", dpi=180); plt.close(fig)
    return tradeoff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/lambda_sweep.yaml"))
    parser.add_argument("--stage", choices=("deterministic", "lstm", "summarize", "all"), default="all")
    args = parser.parse_args()
    cfg = load_config(args.config)
    screening = read_csv(Path(cfg["watermark_screening_csv"]))
    if args.stage == "summarize":
        deterministic = read_csv(Path(cfg["paths"]["results"]) / "deterministic_sdeim.csv")
        lstm = read_csv(Path(cfg["paths"]["results"]) / "lstm_screening.csv")
        outputs_and_plots(cfg, screening, deterministic, lstm)
        print({"summary_only": True, "rows": len(screening), "lstm_candidates": len(lstm)}, flush=True)
        return
    if args.stage in ("deterministic", "all"):
        deterministic = deterministic_stage(cfg, screening)
    else:
        deterministic = read_csv(Path(cfg["paths"]["results"]) / "deterministic_sdeim.csv")
    if args.stage == "deterministic":
        return
    lstm, candidates = lstm_stage(cfg, screening, deterministic)
    fixed_sensor_controls(cfg, screening, deterministic, candidates)
    outputs_and_plots(cfg, screening, deterministic, lstm)
    print({"candidates": candidates, "lstm": lstm}, flush=True)


if __name__ == "__main__":
    main()
