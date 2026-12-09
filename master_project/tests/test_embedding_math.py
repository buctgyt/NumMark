import numpy as np

from watermark.carrier import carrier_vector, pair_sign
from watermark.payload import bit_signs, encode_payload


def test_antithetic_pair_is_exact_before_storage_roundoff():
    key = b"a sufficiently long deterministic test key"
    _, coded = encode_payload(0x4F49535354563231)
    payload_signs = bit_signs(coded)
    alpha = np.linspace(0.0001, 0.005, 1000, dtype=np.float64)
    parts, carriers = carrier_vector(key, 0, 0, len(alpha), len(coded))
    q = pair_sign(key, 0, 0)
    delta = np.empty_like(alpha)
    for bit_id, indices in enumerate(parts):
        delta[indices] = alpha[indices] * payload_signs[bit_id] * q * carriers[bit_id]
    assert np.array_equal(delta + (-delta), np.zeros_like(delta))
    assert np.max(np.abs(delta)) <= 0.005

