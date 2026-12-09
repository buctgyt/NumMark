import numpy as np
from watermark.benchmark.image_payload_v1 import ImageMessage, GORT
from watermark.benchmark.image_payload_v3 import CachedGort


def test_cached_gort_matches_original_with_constraints_and_content_changes():
    rng = np.random.default_rng(24)
    x = rng.integers(-100000, 100000, (150, 30))
    x[:3, :10] = np.array([0, 1, -1, 63, 64, -64, 127, 128, -128, 255])
    ids = np.array([str(i) for i in range(len(x))])
    for options in ({}, dict(gamma=2, attribute_fraction=3, lsb_range=2, msb_range=4)):
        kw = dict(budget=np.ones(30)*3, lower=np.ones(30)*-100000, upper=np.ones(30)*100000, **options)
        reference, cached = ImageMessage(GORT, ids, **kw), CachedGort(ids, **kw)
        for key in (b'k0', b'k1'):
            a, aside, ad = reference.embed(x, key, bytes(range(8)))
            b, bside, bd = cached.embed(x, key, bytes(range(8)))
            np.testing.assert_array_equal(a, b); assert aside == bside and ad == bd
            for values in (x, a, x*2, a):
                np.testing.assert_array_equal(reference.positions(values, key), cached.positions(values, key))
                assert reference.detect(values, key, {}) == cached.detect(values, key, {})
