import numpy as np

from sdeim.equivalence import paired_equivalence_statistics


def test_tost_accepts_tightly_equivalent_deltas():
    deltas = np.linspace(-0.001, 0.001, 20)
    result = paired_equivalence_statistics(deltas, 0.005, bootstrap_iterations=1000)
    assert result["tost"]["lower_p_value"] < 0.05
    assert result["tost"]["upper_p_value"] < 0.05
    assert result["statistically_equivalent"] is True


def test_tost_rejects_non_equivalent_deltas():
    deltas = np.linspace(0.005, 0.007, 20)
    result = paired_equivalence_statistics(deltas, 0.005, bootstrap_iterations=1000)
    assert result["tost"]["upper_p_value"] >= 0.05
    assert result["statistically_equivalent"] is False
