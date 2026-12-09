"""Meaningful numerical tests for the isolated RP2-A dictionary."""
from __future__ import annotations

import numpy as np
import pytest
from src.watermark.rp2_da.fitseason_dictionary import DIMENSION, FitSeasonDictionaryOperator, build_fitseason_carrier_table


def _operator() -> FitSeasonDictionaryOperator:
    n_points, n_pairs, n_weeks, rank = 48, 2, 4, 2
    q_s, _ = np.linalg.qr(np.arange(n_points * rank, dtype=np.float64).reshape(n_points, rank) + 1.0)
    q_tau = np.array([[1.0], [0.0]], dtype=np.float64)
    # Adjacent antithetic pair columns; one extra temporal coordinate remains.
    j = np.zeros((n_weeks, n_pairs), dtype=np.float64)
    j[0, 0], j[1, 0] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    j[2, 1], j[3, 1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    blocks, locals_ = np.array([0, 0]), np.array([0, 1])
    table = build_fitseason_carrier_table(b"0123456789abcdef", blocks, locals_, n_points=n_points)
    return FitSeasonDictionaryOperator(q_s, q_tau, j, np.array([0, 7, 31]), *table, n_points=n_points, allow_test_dimensions=True)


def test_apply_and_adjoint_are_frobenius_adjoint() -> None:
    op = _operator(); rng = np.random.default_rng(4)
    z = rng.normal(size=DIMENSION).astype(np.float64)
    x = rng.normal(size=(op.n_points, op.n_weeks)).astype(np.float64)
    np.testing.assert_allclose(np.vdot(op.apply(z), x), np.vdot(z, op.adjoint(x)), rtol=2e-10, atol=2e-10)


def test_sensor_delta_matches_full_apply_and_matrix() -> None:
    op = _operator(); z = np.linspace(-1.0, 1.0, DIMENSION, dtype=np.float64)
    expected = op.apply(z)[op.sensor_indices]
    np.testing.assert_allclose(op.sensor_delta(z), expected, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(np.einsum("rmd,d->rm", op.sensor_matrix(), z), expected, rtol=2e-10, atol=2e-10)


def test_validation_rejects_bad_rank_and_nonorthogonal_factors() -> None:
    op = _operator(); bad_tau = np.zeros((op.n_pairs, 27), dtype=np.float64)
    with pytest.raises(ValueError, match="q must be <= 26"):
        FitSeasonDictionaryOperator(op.Q_s, bad_tau, op.J, op.sensor_indices, op.carrier_offsets, op.carrier_indices, op.carrier_signs, op.coded_signs, n_points=op.n_points, allow_test_dimensions=True)
    with pytest.raises(ValueError, match="not orthonormal"):
        FitSeasonDictionaryOperator(op.Q_s * 2.0, op.Q_tau, op.J, op.sensor_indices, op.carrier_offsets, op.carrier_indices, op.carrier_signs, op.coded_signs, n_points=op.n_points, allow_test_dimensions=True)


def test_field_validation_uses_configured_point_count() -> None:
    op = _operator()
    with pytest.raises(ValueError, match=r"shape \(48, 4\)"):
        op.adjoint(np.zeros((44219, op.n_weeks), dtype=np.float64))


def test_private_npz_round_trip(tmp_path) -> None:
    op = _operator()
    path = tmp_path / "private_operator.npz"
    np.savez(path, Q_s=op.Q_s, Q_tau=op.Q_tau, J=op.J,
             sensor_indices=op.sensor_indices, carrier_offsets=op.carrier_offsets,
             carrier_indices=op.carrier_indices, carrier_signs=op.carrier_signs,
             coded_signs=op.coded_signs)
    loaded = FitSeasonDictionaryOperator.from_npz(path, allow_test_dimensions=True)
    z = np.arange(DIMENSION, dtype=np.float64)
    np.testing.assert_array_equal(loaded.apply(z), op.apply(z))
