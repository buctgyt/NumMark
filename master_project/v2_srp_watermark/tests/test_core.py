import numpy as np

from srpwm.core import build_spatial_basis, build_temporal_basis, project_carrier


def test_projection_enforces_spatial_temporal_and_pair_constraints():
    rng = np.random.default_rng(7)
    u, _ = np.linalg.qr(rng.standard_normal((30, 4)))
    v, _ = np.linalg.qr(rng.standard_normal((12, 4)))
    area = rng.random(30); area /= np.linalg.norm(area)
    qs = build_spatial_basis(u, area)
    _, qt = build_temporal_basis(v)
    raw = rng.choice([-1, 1], size=(30, 6)).astype(np.int8)
    d0, metrics = project_carrier(raw, qt, qs)
    assert np.linalg.norm(u.T @ d0) / np.linalg.norm(d0) < 1e-12
    assert np.linalg.norm(d0 @ v) / np.linalg.norm(d0) < 1e-12
    assert np.linalg.norm(area @ d0) < 1e-12
    assert np.max(np.linalg.norm(d0[:, 0::2] + d0[:, 1::2], axis=0)) < 1e-12
    assert 0.0 < metrics["carrier_energy_retention_ratio"] < 1.0


def test_temporal_basis_shape():
    rng = np.random.default_rng(3)
    v, _ = np.linalg.qr(rng.standard_normal((20, 5)))
    w, qt = build_temporal_basis(v)
    assert w.shape == (10, 5)
    assert qt.shape == (10, 5)
    assert np.linalg.norm(qt.T @ qt - np.eye(5)) < 1e-12
