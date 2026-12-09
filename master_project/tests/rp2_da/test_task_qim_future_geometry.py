import numpy as np
from scripts.rp2_da.task_qim_future_geometry_v1 import exact_dictionary_gram
from src.watermark.rp2_da.fitseason_dictionary import (
    FitSeasonDictionaryOperator, build_fitseason_carrier_table,
)
from src.watermark.rp2_da.task_qim import QIMSpec, qim_embed_coefficients, qim_decode_coefficients


def test_sparse_gram_equals_explicit_projected_dictionary():
    rng = np.random.default_rng(84)
    n, p = 19, 7
    qs = np.linalg.qr(rng.normal(size=(n, 3)))[0]
    qt = np.linalg.qr(rng.normal(size=(p, 2)))[0]
    j = np.zeros((2 * p, p)); j[2 * np.arange(p), np.arange(p)] = 1 / np.sqrt(2)
    j[2 * np.arange(p) + 1, np.arange(p)] = -1 / np.sqrt(2)
    table = build_fitseason_carrier_table(b"test-only-geometry-key", np.zeros(p, dtype=np.int64),
                                         np.arange(p, dtype=np.int64), n_points=n)
    op = FitSeasonDictionaryOperator(qs, qt, j, np.array([2, 9], dtype=np.int64),
                                    *table, n_points=n, allow_test_dimensions=True)
    actual = exact_dictionary_gram(op)
    explicit = np.stack([op.apply(np.eye(480)[i]).ravel() for i in range(480)], axis=1)
    np.testing.assert_allclose(actual, explicit.T @ explicit, atol=2e-14)


def test_transfer_keeps_fit_features_when_new_host_projection_changes():
    rng = np.random.default_rng(56)
    d, bits = 8, 4
    a = rng.normal(size=(14, d)); efit = a.T @ a
    values, vectors = np.linalg.eigh(efit)
    w = ((vectors / np.sqrt(values)) @ vectors.T)[:, :bits]
    new_dictionary = rng.normal(size=(17, d))
    eeval = new_dictionary.T @ new_dictionary
    host_field = rng.normal(size=17)
    host = np.linalg.solve(eeval, new_dictionary.T @ host_field)
    payload = np.array([1, 0, 1, 1], dtype=np.uint8)
    spec = QIMSpec(.05, np.array([.01, .02, .03, .04]), bits)
    embedded, _, _ = qim_embed_coefficients(host, efit, w, payload, spec)
    saved = host_field + new_dictionary @ (embedded - host)
    recovered = np.linalg.solve(eeval, new_dictionary.T @ saved)
    decoded, _ = qim_decode_coefficients(recovered, efit, w, spec)
    np.testing.assert_array_equal(decoded, payload)
    # The *new* field energy, not fit E, determines actual distortion.
    delta = embedded - host
    np.testing.assert_allclose(np.sum((saved - host_field) ** 2), delta @ eeval @ delta)
