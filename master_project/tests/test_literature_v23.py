import numpy as np
from watermark import literature_v22 as old
from watermark import literature_v23 as new


def test_frame64_matches_frozen_v22_exactly():
    random = np.random.default_rng(2301)
    x = 20 + random.normal(0, .004, (160, 320))
    bits = random.integers(0, 2, 16)
    before, _, diag = old.bio_embed(x, b"same-layout", bits, .04)
    after, _, adapted = new.bio_embed(x, b"same-layout", bits, .04, length=64)
    np.testing.assert_array_equal(before, after)
    for key, value in diag.items():
        assert value == adapted[key]
    a = old.bio_decode(after, b"same-layout")
    b = new.bio_decode(after, b"same-layout", length=64)
    np.testing.assert_array_equal(a.pop("bits"), b.pop("bits"))
    assert a == b


def test_weekly32_real_frame_tail_and_message_roundtrip():
    random = np.random.default_rng(2302)
    x = 20 + random.normal(0, .003, (800, 52))
    bits = random.integers(0, 2, 16)
    marked, _, diag = new.bio_embed(x, b"weekly-frame", bits, .04)
    np.testing.assert_array_equal(marked[:, 32:], x[:, 32:])
    assert new.layout(x, b"weekly-frame")[0].shape == (800, 32)
    assert old.bio_features(new.layout(x, b"weekly-frame")[0]).shape == (800, 2)
    np.testing.assert_array_equal(new.bio_decode(np.rint(marked/.01)*.01, b"weekly-frame")["bits"], bits)
    assert diag["pre_save_relationship_errors"] == 0


def test_exact_correlation_decomposition_even_with_nonzero_background():
    random = np.random.default_rng(2303)
    x = random.normal(20, 3, (300, 52))
    pn = old.mic_carrier(old.frames(x, 8).shape, b"decomposition")
    marked = old.put_frames(x, old.frames(x, 8)+.05*pn, 8)
    result = new.correlation_terms(x, marked, b"decomposition")
    assert result["identity_error"] < 1e-12
    assert abs(result["background_term"]) > .01
    assert result["watermark_term"] > 0
