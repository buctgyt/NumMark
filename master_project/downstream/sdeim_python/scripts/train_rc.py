#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.kernel import optimal_coordinates
from sdeim.metrics import reconstruction_metrics
from sdeim.rc import initialize_rc, predict_rc, train_rc
from sdeim.reconstruct import sdeim
from sdeim.utils import load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/baseline.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    artifact = Path(cfg["artifacts"])
    result_dir = Path(cfg["results"])
    train = np.load(artifact / "train_anomalies.npy", mmap_mode="r")
    test = np.load(artifact / "test_anomalies.npy", mmap_mode="r")
    phi = np.load(artifact / "Phi_300.npy", mmap_mode="r")
    sensors = np.load(artifact / "cpqr_sensor_indices.npy")
    b_plus = np.load(artifact / "B_pseudoinverse.npy")
    z = np.load(artifact / "Z.npy")
    train_inputs = np.asarray(train[sensors, :])
    test_inputs = np.asarray(test[sensors, :])
    targets = optimal_coordinates(phi, z, train)
    np.save(artifact / "train_sensor_observations.npy", train_inputs)
    np.save(artifact / "test_sensor_observations.npy", test_inputs)
    np.save(artifact / "train_kernel_targets.npy", targets)

    rc = cfg["rc"]
    wr, win, bias, initial = initialize_rc(
        train_inputs.shape[0], int(rc["reservoir_size"]), float(rc["density"]),
        float(rc["spectral_radius"]), int(cfg["seed"]),
    )
    start = time.perf_counter()
    wout, terminal, _ = train_rc(
        train_inputs, targets, wr, win, bias, initial,
        float(rc["leak_rate"]), float(rc["regularization"]),
    )
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predictions, final_state = predict_rc(
        test_inputs, wr, win, bias, float(rc["leak_rate"]), wout, terminal,
    )
    inference_seconds = time.perf_counter() - start
    reconstruction = sdeim(phi, b_plus, z, test_inputs, predictions)
    metrics = reconstruction_metrics(reconstruction, test)
    np.savez(
        artifact / "trained_rc.npz", Wr=wr, Win=win, b=bias, Wout=wout,
        initial_state=initial, terminal_train_state=terminal,
        final_test_state=final_state, leak_rate=float(rc["leak_rate"]),
        regularization=float(rc["regularization"]),
    )
    payload = {
        "algorithm": "official_RC_train/RC_pred_equivalent",
        "seed": int(cfg["seed"]),
        "reservoir_size": int(rc["reservoir_size"]),
        "density": float(rc["density"]),
        "actual_nonzero_density": float(np.count_nonzero(wr) / wr.size),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(wr)))),
        "leak_rate": float(rc["leak_rate"]),
        "regularization": float(rc["regularization"]),
        "normalization": False,
        "test_state_initialization": "terminal state after all 1670 Train weeks (official code); no separate 50-week RC burn-in",
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "metrics": metrics,
    }
    write_json(result_dir / "rc_baseline.json", payload)
    print({"mean_re": metrics["mean_relative_error"], "within_1c": metrics["within_1c_ratio"], "train_seconds": train_seconds})


if __name__ == "__main__":
    main()

