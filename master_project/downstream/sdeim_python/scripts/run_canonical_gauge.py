#!/usr/bin/env python3
"""Canonical null-space gauge validation and small paired mechanism experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy.linalg
import scipy.stats
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.ab import absolute_metrics, load_authorized_ocean_matrix
from sdeim.canonical_gauge import canonical_null_basis, null_projector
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
        actual = sha256(ROOT / relative)
        checks[relative] = {"expected": expected, "actual": actual, "match": actual == expected}
    failed = [name for name, item in checks.items() if not item["match"]]
    if failed:
        raise RuntimeError(f"Frozen checksum mismatch: {failed}")
    return checks


def difference(a: np.ndarray, b: np.ndarray) -> dict:
    delta = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    return {"frobenius_norm": float(np.linalg.norm(delta)),
            "spectral_norm": float(np.linalg.norm(delta, 2)),
            "max_abs": float(np.max(np.abs(delta)))}


def array_comparison(a: np.ndarray, b: np.ndarray, multiplier: int) -> dict:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    delta = y - x
    scale = float(max(1.0, np.max(np.abs(x))))
    tolerance = float(multiplier * np.finfo(np.float64).eps * scale)
    return {
        "shape": list(x.shape), "max_abs_difference": float(np.max(np.abs(delta))),
        "rmse_difference": float(np.sqrt(np.mean(np.square(delta)))),
        "relative_frobenius_difference": float(np.linalg.norm(delta) / np.linalg.norm(x)),
        "float64_tolerance": tolerance,
        "equal_within_float64_tolerance": bool(np.max(np.abs(delta)) <= tolerance),
        "bitwise_equal": bool(np.array_equal(x, y)),
    }


def prepare(cfg: dict) -> tuple[dict, dict, np.ndarray, dict]:
    od, vd = Path(cfg["branches"]["original"]), Path(cfg["branches"]["v2"])
    sensors_o = np.load(od / "cpqr_sensor_indices.npy")
    sensors_v = np.load(vd / "cpqr_sensor_indices.npy")
    if not np.array_equal(sensors_o, sensors_v):
        raise RuntimeError("Canonical mechanism experiment requires the observed 100/100 sensor match")
    phi_o = np.load(od / "Phi_300.npy", mmap_mode="r")
    phi_v = np.load(vd / "Phi_300.npy", mmap_mode="r")
    b_o, b_v = np.asarray(phi_o[sensors_o, :]), np.asarray(phi_v[sensors_v, :])
    z_o, p_o, diag_o = canonical_null_basis(b_o)
    z_v, p_v, diag_v = canonical_null_basis(b_v)
    bplus_o, _ = null_projector(b_o); bplus_v, _ = null_projector(b_v)
    ocean = np.load(od / "ocean_indices.npy")
    absolute_test = load_authorized_ocean_matrix(cfg["data"]["test"], ocean, cfg["data"]["sst_variable"])
    train_o = np.load(od / "train_anomalies.npy", mmap_mode="r")
    mean_o = np.load(od / "train_mean.npy")
    raw_v = load_authorized_ocean_matrix(cfg["data"]["v2_candidate"], ocean, cfg["data"]["sst_variable"])
    mean_v = np.load(vd / "train_mean.npy")
    train_v = raw_v - mean_v[:, None]
    states = {}
    for label, phi, bplus, z, train, mean in (
        ("original", phi_o, bplus_o, z_o, train_o, mean_o),
        ("v2", phi_v, bplus_v, z_v, train_v, mean_v),
    ):
        test = absolute_test - mean[:, None]
        states[label] = {
            "Phi_300": phi, "B_pseudoinverse": bplus, "Z_c": z,
            "train": train, "test": test, "train_mean": mean,
            "train_inputs": np.asarray(train[sensors_o, :]),
            "test_inputs": np.asarray(test[sensors_o, :]),
        }
        states[label]["targets"] = optimal_coordinates(phi, z, train)

    ddof = int(cfg["lstm"]["std_ddof"])
    stats_o = fit_normalization(states["original"]["targets"], ddof)
    stats_v = fit_normalization(states["v2"]["targets"], ddof)
    norm_o = normalize(states["original"]["targets"], stats_o)
    norm_v = normalize(states["v2"]["targets"], stats_v)
    multiplier = int(cfg["validation"]["float64_tolerance_eps_multiplier"])
    target_check = array_comparison(states["original"]["targets"], states["v2"]["targets"], multiplier)
    normalized_check = array_comparison(norm_o, norm_v, multiplier)
    normalized_check["float32_different_element_count"] = int(np.count_nonzero(
        norm_o.astype(np.float32) != norm_v.astype(np.float32)
    ))
    normalized_check["element_count"] = int(norm_o.size)
    validation = {
        "B_v2_minus_original": difference(b_o, b_v),
        "P_N_v2_minus_original": difference(p_o, p_v),
        "canonical_original": diag_o, "canonical_v2": diag_v,
        "pivot_indices_identical": diag_o["pivot_indices"] == diag_v["pivot_indices"],
        "canonical_target": target_check, "normalized_target": normalized_check,
        "target_validation_passed": bool(
            target_check["equal_within_float64_tolerance"] and
            normalized_check["equal_within_float64_tolerance"]
        ),
        "tolerance_policy": f"{multiplier} * eps(float64) * max(1,max_abs(reference))",
    }
    artifact_root = Path(cfg["outputs"]["artifacts"])
    for label, b, p, state, stats in (
        ("original", b_o, p_o, states["original"], stats_o),
        ("v2", b_v, p_v, states["v2"], stats_v),
    ):
        directory = artifact_root / label
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in (("B", b), ("P_N", p), ("Z_c", state["Z_c"]),
                            ("canonical_targets", state["targets"]),
                            ("target_mean", stats.mean), ("target_std", stats.std)):
            np.save(directory / f"{name}.npy", value)
    write_json(Path(cfg["outputs"]["results"]) / "validation.json", validation)
    return states["original"], states["v2"], absolute_test, validation


def train(label: str, seed: int, state: dict, absolute_test: np.ndarray,
          cfg: dict, output: Path) -> dict:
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
    prediction = denormalize(predict_with_burn_in(
        model, normalize(state["train_inputs"][:, -burn:], input_stats),
        normalize(state["test_inputs"], input_stats),
    ), target_stats)
    reconstruction = sdeim(state["Phi_300"], state["B_pseudoinverse"], state["Z_c"],
                            state["test_inputs"], prediction)
    anomaly = reconstruction_metrics(reconstruction, state["test"])
    absolute = absolute_metrics(reconstruction, state["train_mean"], absolute_test)
    torch.save({"model_state_dict": model.state_dict(), "seed": seed, "branch": label,
                "mechanism": "canonical_gauge"}, output / "trained_lstm.pt")
    np.save(output / "training_loss.npy", np.asarray(losses))
    np.save(output / "learning_rates.npy", np.asarray(rates))
    return {"seed": seed, "branch": label, "anomaly": anomaly, "absolute_sst": absolute,
            "final_training_loss": float(losses[-1]),
            "elapsed_seconds": float(time.perf_counter() - started)}


def summarize(pairs: list[dict], native: dict) -> dict:
    delta = np.asarray([item["delta_re_v2_minus_original"] for item in pairs])
    mean, sd = float(delta.mean()), float(delta.std(ddof=1))
    half = float(scipy.stats.t.ppf(0.975, len(delta) - 1) * sd / np.sqrt(len(delta)))
    return {
        "n": len(delta), "seeds": [item["seed"] for item in pairs],
        "original_mean_re": float(np.mean([item["original"]["anomaly"]["mean_relative_error"] for item in pairs])),
        "v2_mean_re": float(np.mean([item["v2"]["anomaly"]["mean_relative_error"] for item in pairs])),
        "paired_delta": delta.tolist(), "mean_delta": mean, "std_delta": sd,
        "mean_absolute_delta": float(np.mean(np.abs(delta))),
        "rms_delta": float(np.sqrt(np.mean(np.square(delta)))),
        "delta_95ci": [mean - half, mean + half],
        "previous_native_seeds_30_39": {
            "mean_delta": native["v2_mean_delta_re"],
            "mean_absolute_delta": native["v2_mean_absolute_paired_delta_re"],
            "rms_delta": native["v2_rms_paired_delta_re"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/canonical_gauge.yaml"))
    parser.add_argument("--stage", choices=("validate", "all"), default="all")
    args = parser.parse_args(); cfg = load_config(args.config)
    seeds = [int(value) for value in cfg["seeds"]]
    if seeds != list(range(40, 45)):
        raise ValueError("Canonical mechanism seeds must remain 40--44")
    before = verify_frozen(cfg)
    original, v2, absolute_test, validation = prepare(cfg)
    print({"validation_passed": validation["target_validation_passed"],
           "B": validation["B_v2_minus_original"],
           "P_N": validation["P_N_v2_minus_original"],
           "target": validation["canonical_target"],
           "normalized": validation["normalized_target"]}, flush=True)
    if args.stage == "validate":
        print({"status": "VALIDATION_COMPLETE", "frozen_unchanged": before == verify_frozen(cfg)}, flush=True)
        return
    if not validation["target_validation_passed"]:
        raise SystemExit("Canonical target validation failed; paired LSTM experiment not started")
    artifact_root = Path(cfg["outputs"]["artifacts"]) / "models"
    results_root = Path(cfg["outputs"]["results"]); pairs = []
    for seed in seeds:
        pair = {"seed": seed}
        for label, state in (("original", original), ("v2", v2)):
            print(f"seed={seed} branch={label} start", flush=True)
            pair[label] = train(label, seed, state, absolute_test, cfg,
                                artifact_root / label / f"seed_{seed}")
            print({"seed": seed, "branch": label,
                   "mean_re": pair[label]["anomaly"]["mean_relative_error"],
                   "loss": pair[label]["final_training_loss"],
                   "seconds": pair[label]["elapsed_seconds"]}, flush=True)
        pair["delta_re_v2_minus_original"] = (
            pair["v2"]["anomaly"]["mean_relative_error"] -
            pair["original"]["anomaly"]["mean_relative_error"]
        )
        pairs.append(pair); write_json(results_root / "per_seed" / f"seed_{seed}.json", pair)
    prior = json.loads((BASE / "results/v1_v2_lstm_ab/summary.json").read_text())
    summary = summarize(pairs, prior["same_rms_downstream_comparison"])
    after = verify_frozen(cfg)
    payload = {"study": cfg["study"], "environment": environment_info(),
               "protocol": cfg["lstm"] | cfg["model"], "validation": validation,
               "pairs": pairs, "summary": summary, "frozen_checks_before": before,
               "frozen_checks_after": after, "frozen_inputs_unchanged": before == after}
    write_json(results_root / "paired_seeds_40_44.json", payload)
    write_json(results_root / "summary.json", summary)
    print({"status": "COMPLETE", "summary": summary,
           "frozen_inputs_unchanged": before == after}, flush=True)


if __name__ == "__main__":
    main()
