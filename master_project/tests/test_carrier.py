import numpy as np

from watermark.carrier import balanced_pn, carrier_vector, deterministic_seed, pair_sign


KEY = bytes.fromhex("00112233445566778899aabbccddeeff" * 2)


def test_seed_is_reproducible_and_domain_separated():
    assert deterministic_seed(KEY, 1, 2, 3) == deterministic_seed(KEY, 1, 2, 3)
    assert deterministic_seed(KEY, 1, 2, 3) != deterministic_seed(KEY, 1, 2, 4)
    assert deterministic_seed(KEY, 1, 2, 3) != deterministic_seed(KEY, 2, 2, 3)


def test_partition_is_disjoint_and_complete():
    parts, carriers = carrier_vector(KEY, 4, 7, 44219, 240)
    joined = np.concatenate(parts)
    assert len(joined) == 44219
    assert np.array_equal(np.sort(joined), np.arange(44219))
    assert all(len(a) == len(b) for a, b in zip(parts, carriers))


def test_pn_is_balanced_and_keyed():
    for size in (184, 185):
        values = balanced_pn(KEY, 0, 0, 0, size)
        assert set(values.tolist()) == {-1, 1}
        assert abs(int(values.sum())) <= 1
        assert np.array_equal(values, balanced_pn(KEY, 0, 0, 0, size))
        assert not np.array_equal(values, balanced_pn(KEY, 0, 0, 1, size))
    assert pair_sign(KEY, 0, 0) in (-1, 1)

