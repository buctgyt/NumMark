import inspect

import numpy as np

from watermark import literature_v22 as a


def test_signed_de_exact_inverse():
    x = np.arange(-100, 101, dtype=np.int64)
    first, second = np.meshgrid(x, x)
    for bit in (0, 1):
        u, v = a.de_forward(first, second, bit)
        xx, yy, decoded = a.de_inverse(u, v)
        np.testing.assert_array_equal(xx, first)
        np.testing.assert_array_equal(yy, second)
        assert np.all(decoded == bit)


def test_ga_roundtrip_and_payload_independent_auxiliary_map():
    q = np.full((24, 80), 2000, dtype=np.int16)
    key = b"ga-development-only"
    bits = a.rng(key, "test-message").integers(0, 2, 16)
    marked, side, diagnostic = a.ga_embed(q, key, bits, 1)
    other, other_side, _ = a.ga_embed(q, key, 1-bits, 1)
    for name in side:
        np.testing.assert_array_equal(side[name], other_side[name])
    np.testing.assert_array_equal(a.ga_restore(marked, side), q)
    np.testing.assert_array_equal(a.ga_restore(other, other_side), q)
    np.testing.assert_array_equal(a.ga_decode(marked, key, side)["bits"], bits)
    assert not np.array_equal(a.ga_decode(q, key, side)["bits"], bits)
    assert not np.array_equal(a.ga_decode(marked, b"wrong", side)["bits"], bits)
    assert np.max(abs(marked.astype(int)-q)) <= 1
    assert diagnostic["final_fitness"] <= diagnostic["fitness_history"][0]


def test_ga_rejects_unrepresentable_both_bit_pairs():
    q = np.full((24, 80), 32766, np.int16)
    marked, side, diag = a.ga_embed(q, b"bounds", np.zeros(16, np.uint8), 1)
    assert diag["embedded_records"] == 0
    np.testing.assert_array_equal(marked, q)
    assert a.ga_decode(marked, b"bounds", side)["undecidable_bits"] == 16


def test_haar_approximation_matches_recursive_transform():
    x = np.random.default_rng(22).normal(size=(3, 32))
    transformed = x.copy()
    for _ in range(4):
        transformed = (transformed[:, ::2]+transformed[:, 1::2])/np.sqrt(2)
    np.testing.assert_allclose(a.haar_approximation(x), transformed, atol=1e-14)
    updated = a.replace_haar_approximation(x, transformed, transformed+1)
    np.testing.assert_allclose(a.haar_approximation(updated), transformed+1)
    np.testing.assert_allclose(updated[:, ::2]-updated[:, 1::2], x[:, ::2]-x[:, 1::2])


def test_signed_svdd_separates_reference_classes():
    random = np.random.default_rng(23)
    x = np.concatenate([random.normal(-1, .08, (32, 2)), random.normal(1, .08, (32, 2))])
    labels = np.r_[np.zeros(32), np.ones(32)]
    model = a.svdd_fit(x, labels)
    assert a.svdd_distance(model, np.array([[1., 1.]]))[0] < model["radius"]
    assert a.svdd_distance(model, np.array([[-1., -1.]]))[0] > model["radius"]
    assert model["dual_residual"] < 1e-7


def test_bio_uses_only_reference_pilots_to_decode():
    random = np.random.default_rng(24)
    original = 20 + random.normal(0, .003, (160, 320))
    payload = random.integers(0, 2, 16)
    marked, _, diag = a.bio_embed(original, b"bio-unit", payload, .04)
    native = np.rint(marked/.01)*.01
    decoded = a.bio_decode(native, b"bio-unit")
    assert set(inspect.signature(a.bio_decode).parameters) == {"x", "key"}
    assert diag["pre_save_relationship_errors"] == 0
    np.testing.assert_array_equal(decoded["bits"], payload)
    assert not np.array_equal(a.bio_decode(original, b"bio-unit")["bits"], payload)


def test_mic_classifier_margin_identity_and_equal_carrier_energy():
    random = np.random.default_rng(25)
    x = random.normal(20, 2, (32, 80))
    model = a.mic_fit(x)
    for variant in ("inverse_sensitivity", "uniform_control", "sensitive_control"):
        marked, _, _ = a.mic_embed(x, b"mic-unit", model, .05, variant)
        assert abs(np.mean((marked-x)**2)-.05**2) < 1e-12
        diag = a.mic_diagnostics(x, marked, model)
        assert diag["fixed_pair_margin_identity_max_error"] < 1e-9
        assert np.isfinite(a.mic_score(marked, b"mic-unit"))
