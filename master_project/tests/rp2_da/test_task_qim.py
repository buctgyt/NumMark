import numpy as np

from src.watermark.rp2_da.task_qim import (
    QIMSpec,
    max_normalized_energy,
    qim_decode_coefficients,
    qim_decode_features,
    qim_embed_coefficients,
    qim_embed_features,
    task_aware_directions,
)


def test_qim_round_trip_and_bound():
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=8, dtype=np.uint8)
    spec = QIMSpec(0.2, np.linspace(0.0, 0.19, 8), bit_count=8)
    target, delta = qim_embed_features(rng.normal(size=8), bits, spec)
    decoded, confidence = qim_decode_features(target, spec)
    assert np.array_equal(decoded, bits)
    assert np.all(np.abs(delta) <= 0.1 + 1e-12)
    assert np.all(confidence >= 0)
    assert np.isclose(max_normalized_energy(0.2, 8), 0.08)


def test_task_aware_directions_are_energy_orthonormal():
    e = np.diag([1.0, 2.0, 3.0, 4.0])
    c = np.diag([4.0, 3.0, 2.0, 1.0])
    w, values = task_aware_directions(e, c, count=2)
    assert w.shape == (4, 2)
    assert values.shape == (2,)
    assert np.allclose(w.T @ e @ w, np.eye(2), atol=1e-10)
    assert np.all(np.diff(values) >= -1e-12)


def test_coefficient_qim_round_trip_has_metric_energy_bound():
    rng = np.random.default_rng(11)
    e = np.diag([1.0, 2.0, 3.0, 4.0])
    c = np.diag([4.0, 3.0, 2.0, 1.0])
    w, _ = task_aware_directions(e, c, count=2)
    bits = np.array([1, 0], dtype=np.uint8)
    spec = QIMSpec(0.4, np.array([0.03, 0.11]), bit_count=2)
    host = rng.normal(size=4)
    watermarked, _, feature_delta = qim_embed_coefficients(host, e, w, bits, spec)
    decoded, _ = qim_decode_coefficients(watermarked, e, w, spec)
    assert np.array_equal(decoded, bits)
    assert np.allclose(w.T @ e @ (watermarked - host), feature_delta)
    assert float((watermarked - host) @ e @ (watermarked - host)) <= max_normalized_energy(spec.step, 2) + 1e-12
