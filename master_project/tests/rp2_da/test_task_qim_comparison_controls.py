"""Numerical checks for task-free control directions used in the comparison."""
import numpy as np

from scripts.rp2_da.prepare_task_qim_downstream_branches_v1 import control_directions


def test_controls_have_equal_energy_metric_and_reproducible_seed():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(12, 12))
    energy = a.T @ a + np.eye(12)
    first = control_directions(energy, 6, 123)
    repeated = control_directions(energy, 6, 123)
    changed = control_directions(energy, 6, 124)
    feature_change = rng.normal(size=6)
    for name, w in first.items():
        np.testing.assert_allclose(w.T @ energy @ w, np.eye(6), atol=1e-12)
        coefficient_change = w @ feature_change
        np.testing.assert_allclose(coefficient_change @ energy @ coefficient_change,
                                   feature_change @ feature_change, atol=1e-12)
        np.testing.assert_array_equal(w, repeated[name])
    np.testing.assert_array_equal(first["task_off"], changed["task_off"])
    assert not np.allclose(first["random_direction"], changed["random_direction"])
