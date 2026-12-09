from pathlib import Path

import numpy as np

from sdeim.kernel import build_kernel
from sdeim.reconstruct import optimal_sdeim, qdeim, sdeim
from sdeim.sensors import cpqr_sensors


BASE = Path(__file__).resolve().parents[1]
ARTIFACT = BASE / "artifacts/original"


def test_actual_phi_kernel_and_sensor_dimensions():
    phi = np.load(ARTIFACT / "Phi_300.npy", mmap_mode="r")
    sensors = np.load(ARTIFACT / "cpqr_sensor_indices.npy")
    b = np.load(ARTIFACT / "B.npy")
    z = np.load(ARTIFACT / "Z.npy")
    assert phi.shape == (44219, 300)
    assert len(sensors) == 100 and len(np.unique(sensors)) == 100
    assert b.shape == (100, 300)
    assert z.shape == (300, 200)
    assert np.linalg.norm(phi.T @ phi - np.eye(300), ord=2) < 1e-10
    assert np.linalg.norm(z.T @ z - np.eye(200), ord=2) < 1e-10
    assert np.linalg.norm(b @ z, ord=2) < 1e-10


def test_m_equals_r_has_empty_nullspace():
    rng = np.random.default_rng(4)
    phi, _ = np.linalg.qr(rng.standard_normal((80, 12)))
    sensors = cpqr_sensors(phi, 12)
    _, _, z = build_kernel(phi, sensors)
    assert z.shape == (12, 0)


def test_reconstruction_shapes_and_optimal_not_worse_than_perturbed_learned():
    rng = np.random.default_rng(5)
    phi, _ = np.linalg.qr(rng.standard_normal((100, 20)))
    sensors = cpqr_sensors(phi, 8)
    b, b_plus, z = build_kernel(phi, sensors)
    truth = rng.standard_normal((100, 7))
    obs = truth[sensors]
    q = qdeim(phi, b_plus, obs)
    opt = optimal_sdeim(phi, b_plus, z, obs, truth)
    xi_opt = z.T @ phi.T @ truth
    learned = sdeim(phi, b_plus, z, obs, xi_opt + 0.2 * rng.standard_normal(xi_opt.shape))
    assert q.shape == opt.shape == learned.shape == truth.shape
    assert np.linalg.norm(opt - truth) <= np.linalg.norm(learned - truth) + 1e-12

