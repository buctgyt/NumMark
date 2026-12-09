import numpy as np

from sdeim.canonical_gauge import canonical_null_basis


def test_canonical_null_basis_is_deterministic_orthonormal_and_null():
    rng = np.random.default_rng(51)
    b = rng.standard_normal((5, 12))
    z1, p1, d1 = canonical_null_basis(b)
    z2, p2, d2 = canonical_null_basis(b.copy())
    assert np.array_equal(z1, z2)
    assert np.array_equal(p1, p2)
    assert d1["pivot_indices"] == d2["pivot_indices"]
    assert z1.shape == (12, 7)
    assert np.linalg.norm(z1.T @ z1 - np.eye(7), 2) < 1e-12
    assert np.linalg.norm(b @ z1, 2) < 1e-12


def test_canonical_gauge_is_equivariant_to_coefficient_column_signs():
    rng = np.random.default_rng(73)
    b = rng.standard_normal((6, 15))
    signs = rng.choice([-1.0, 1.0], size=15)
    z1, _, d1 = canonical_null_basis(b)
    z2, _, d2 = canonical_null_basis(b * signs[None, :])
    assert d1["pivot_indices"] == d2["pivot_indices"]
    assert np.max(np.abs(z2 - signs[:, None] * z1)) < 2e-12

    phi, _ = np.linalg.qr(rng.standard_normal((40, 15)))
    fields = rng.standard_normal((40, 20))
    target1 = z1.T @ phi.T @ fields
    target2 = z2.T @ (phi * signs[None, :]).T @ fields
    assert np.max(np.abs(target2 - target1)) < 2e-12
