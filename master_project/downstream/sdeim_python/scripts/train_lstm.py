#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.kernel import optimal_coordinates
from sdeim.lstm import denormalize, fit_normalization, normalize, predict_with_burn_in, train_lstm_sequence
from sdeim.metrics import reconstruction_metrics
from sdeim.reconstruct import sdeim
from sdeim.utils import load_config, set_deterministic, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/baseline.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_deterministic(int(cfg["seed"]))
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
    lstm_cfg = cfg["lstm"]
    input_stats = fit_normalization(train_inputs, int(lstm_cfg["std_ddof"]))
    target_stats = fit_normalization(targets, int(lstm_cfg["std_ddof"]))
    x_norm = normalize(train_inputs, input_stats)
    y_norm = normalize(targets, target_stats)
    np.save(artifact / "input_mean.npy", input_stats.mean)
    np.save(artifact / "input_std.npy", input_stats.std)
    np.save(artifact / "target_mean.npy", target_stats.mean)
    np.save(artifact / "target_std.npy", target_stats.std)

    start = time.perf_counter()
    model, losses, learning_rates = train_lstm_sequence(
        x_norm, y_norm, int(lstm_cfg["hidden_size"]), int(lstm_cfg["epochs"]),
        float(lstm_cfg["learning_rate"]), int(lstm_cfg["drop_period"]),
        float(lstm_cfg["drop_factor"]), float(lstm_cfg["weight_decay"]),
        int(cfg["seed"]), int(lstm_cfg["torch_threads"]), verbose_every=10,
    )
    train_seconds = time.perf_counter() - start
    burn_in = int(cfg["model"]["burn_in"])
    burn_inputs = normalize(train_inputs[:, -burn_in:], input_stats)
    test_norm = normalize(test_inputs, input_stats)
    start = time.perf_counter()
    xi_normalized = predict_with_burn_in(model, burn_inputs, test_norm)
    inference_seconds = time.perf_counter() - start
    xi = denormalize(xi_normalized, target_stats)
    reconstruction = sdeim(phi, b_plus, z, test_inputs, xi)
    metrics = reconstruction_metrics(reconstruction, test)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_size": train_inputs.shape[0],
        "hidden_size": int(lstm_cfg["hidden_size"]),
        "output_size": targets.shape[0],
        "seed": int(cfg["seed"]),
    }
    torch.save(checkpoint, artifact / "trained_lstm.pt")
    np.save(artifact / "lstm_training_loss.npy", np.asarray(losses))
    np.save(artifact / "lstm_learning_rates.npy", np.asarray(learning_rates))
    payload = {
        "algorithm": "PyTorch faithful counterpart of official train_lstm.m/LSTM_pred.m",
        "input_size": train_inputs.shape[0],
        "hidden_size": int(lstm_cfg["hidden_size"]),
        "output_size": targets.shape[0],
        "layers": int(lstm_cfg["layers"]),
        "epochs": int(lstm_cfg["epochs"]),
        "optimizer": "Adam",
        "initial_learning_rate": float(lstm_cfg["learning_rate"]),
        "drop_period": int(lstm_cfg["drop_period"]),
        "drop_factor": float(lstm_cfg["drop_factor"]),
        "weight_decay_weights_only": float(lstm_cfg["weight_decay"]),
        "early_stopping": False,
        "burn_in_weeks": burn_in,
        "normalization": "Train-only per-feature mean and sample std (ddof=1)",
        "input_std_replaced_count": input_stats.replaced_std_count,
        "target_std_replaced_count": target_stats.replaced_std_count,
        "final_training_loss": losses[-1],
        "minimum_training_loss": min(losses),
        "training_loss": losses,
        "learning_rates": learning_rates,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "device": "cpu",
        "metrics": metrics,
    }
    write_json(result_dir / "lstm_baseline.json", payload)
    print({"mean_re": metrics["mean_relative_error"], "within_1c": metrics["within_1c_ratio"], "final_loss": losses[-1], "train_seconds": train_seconds})


if __name__ == "__main__":
    main()

