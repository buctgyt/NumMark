import numpy as np

from sdeim.lstm import denormalize, fit_normalization, normalize


def test_train_statistics_roundtrip_and_no_test_leakage():
    rng = np.random.default_rng(8)
    train = rng.standard_normal((10, 50))
    test = rng.standard_normal((10, 12)) + 100
    stats = fit_normalization(train, ddof=1)
    normalized_test = normalize(test, stats)
    assert np.allclose(denormalize(normalized_test, stats), test)
    assert np.allclose(stats.mean, train.mean(axis=1))
    assert not np.allclose(stats.mean, test.mean(axis=1))


def test_near_zero_std_is_replaced_without_using_test():
    train = np.vstack((np.ones(20), np.arange(20)))
    stats = fit_normalization(train, ddof=1)
    assert stats.replaced_std_count == 1
    assert stats.std[0] == 1.0


def test_actual_normalization_artifact_dimensions():
    from pathlib import Path
    artifact = Path(__file__).resolve().parents[1] / "artifacts/original"
    assert np.load(artifact / "input_mean.npy").shape == (100,)
    assert np.load(artifact / "input_std.npy").shape == (100,)
    assert np.load(artifact / "target_mean.npy").shape == (200,)
    assert np.load(artifact / "target_std.npy").shape == (200,)
