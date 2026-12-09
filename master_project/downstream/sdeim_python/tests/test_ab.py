from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1]
ORIGINAL = BASE / "artifacts/original"
WATERMARKED = BASE / "artifacts/watermarked"


def test_watermarked_branch_artifacts_are_complete_and_independent():
    train = np.load(WATERMARKED / "train_anomalies.npy", mmap_mode="r")
    test = np.load(WATERMARKED / "test_anomalies.npy", mmap_mode="r")
    phi = np.load(WATERMARKED / "Phi_300.npy", mmap_mode="r")
    sensors = np.load(WATERMARKED / "cpqr_sensor_indices.npy")
    z = np.load(WATERMARKED / "Z.npy")
    assert train.shape == (44219, 1670)
    assert test.shape == (44219, 57)
    assert phi.shape == (44219, 300)
    assert sensors.shape == (100,)
    assert z.shape == (300, 200)
    assert not np.array_equal(sensors, np.load(ORIGINAL / "cpqr_sensor_indices.npy"))


def test_watermarked_kernel_and_train_normalization():
    b = np.load(WATERMARKED / "B.npy")
    z = np.load(WATERMARKED / "Z.npy")
    train_inputs = np.load(WATERMARKED / "train_sensor_observations.npy")
    input_mean = np.load(WATERMARKED / "input_mean.npy")
    input_std = np.load(WATERMARKED / "input_std.npy")
    assert np.linalg.norm(b @ z, ord=2) < 1e-10
    normalized = (train_inputs - input_mean[:, None]) / input_std[:, None]
    assert np.max(np.abs(normalized.mean(axis=1))) < 1e-12
    assert np.max(np.abs(normalized.std(axis=1, ddof=1) - 1.0)) < 1e-12


def test_all_paired_seed_models_exist():
    for seed in range(10):
        for root in (BASE / "artifacts/paired_original", WATERMARKED / "models"):
            directory = root / f"seed_{seed}"
            assert (directory / "trained_rc.npz").is_file()
            assert (directory / "trained_lstm.pt").is_file()
            assert np.load(directory / "lstm_training_loss.npy").shape == (300,)
