from pathlib import Path

import numpy as np

from sdeim.data import matlab_unvectorize, matlab_vectorize


BASE = Path(__file__).resolve().parents[1]
ARTIFACT = BASE / "artifacts/original"


def test_matlab_vectorize_roundtrip():
    grid = np.arange(180 * 360, dtype=np.float64).reshape(180, 360)
    assert np.array_equal(matlab_unvectorize(matlab_vectorize(grid)), grid)
    assert np.array_equal(matlab_vectorize(grid), grid.reshape(-1, order="C"))


def test_actual_shapes_and_land_exclusion():
    train = np.load(ARTIFACT / "train_anomalies.npy", mmap_mode="r")
    test = np.load(ARTIFACT / "test_anomalies.npy", mmap_mode="r")
    full_mask = np.load(ARTIFACT / "ocean_mask_full_vector.npy")
    indices = np.load(ARTIFACT / "ocean_indices.npy")
    assert train.shape == (44219, 1670)
    assert test.shape == (44219, 57)
    assert len(indices) == 44219
    assert np.all(full_mask[indices])


def test_actual_train_anomalies_are_temporally_centered():
    train = np.load(ARTIFACT / "train_anomalies.npy", mmap_mode="r")
    assert np.max(np.abs(np.mean(train, axis=1))) < 2e-14
