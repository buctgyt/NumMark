"""The streamed evaluator must retain the existing scientific metric meaning."""
import zipfile

import numpy as np
import pytest

from scripts.rp2_da.evaluate_task_qim_downstream_v1 import read_packed_prefix, score_coefficients
from downstream.sdeim_python.src.sdeim.metrics import reconstruction_metrics
from downstream.sdeim_python.src.sdeim.reconstruct import sdeim


def test_streamed_downstream_metrics_equal_sdeim_and_report_output_drift():
    rng = np.random.default_rng(810)
    # More than one spatial chunk catches incorrect metric denominators and
    # aggregation of weekly relative errors across partial spatial fields.
    phi, _ = np.linalg.qr(rng.normal(size=(2051, 6)))
    b_plus = rng.normal(size=(6, 2))
    z = rng.normal(size=(6, 4))
    obs = rng.normal(size=(2, 19))
    xi = rng.normal(size=(4, 19))
    changed_obs = obs + rng.normal(scale=.01, size=obs.shape)
    changed_xi = xi + rng.normal(scale=.01, size=xi.shape)
    truth = rng.normal(size=(2051, 19))
    original = sdeim(phi, b_plus, z, obs, xi)
    candidate = sdeim(phi, b_plus, z, changed_obs, changed_xi)
    actual = score_coefficients(phi, b_plus @ changed_obs + z @ changed_xi,
                                b_plus @ obs + z @ xi, truth)
    expected = reconstruction_metrics(candidate, truth)
    for a, b in (("RE", "mean_relative_error"), ("RMSE", "rmse"), ("MAE", "mae")):
        np.testing.assert_allclose(actual[a], expected[b], rtol=1e-13)
    np.testing.assert_allclose(actual["weekly_RE"], expected["weekly_relative_error"], rtol=1e-13)
    np.testing.assert_allclose(actual["reconstruction_difference_RMS"],
                                np.sqrt(np.mean((candidate - original) ** 2)), rtol=1e-13)
    np.testing.assert_allclose(actual["reconstruction_difference_max_abs"],
                                np.max(np.abs(candidate - original)), rtol=1e-13)
    identity = score_coefficients(phi, b_plus @ obs + z @ xi, b_plus @ obs + z @ xi, truth)
    assert identity["reconstruction_difference_RMS"] == 0.0
    assert identity["reconstruction_difference_max_abs"] == 0.0


def test_native_prefix_does_not_request_future_sst_values(tmp_path, monkeypatch):
    raw = np.arange(42, dtype=np.int16).reshape(7, 2, 3)
    path = tmp_path / "artifact.npz"
    np.savez_compressed(path, sst=raw)
    requested = []
    original_read = zipfile.ZipExtFile.read

    def checked_read(self, n=-1):
        requested.append(n)
        return original_read(self, n)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", checked_read)
    actual = read_packed_prefix(path, stop=3, expected_shape=raw.shape)
    np.testing.assert_array_equal(actual, raw[:3])
    assert requested[-1] == 3 * 2 * 3 * 2
    assert -1 not in requested


def test_native_prefix_rejects_wrong_dtype(tmp_path):
    path = tmp_path / "artifact.npz"
    np.savez(path, sst=np.zeros((7, 2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="packed SST header"):
        read_packed_prefix(path, stop=3, expected_shape=(7, 2, 3))
