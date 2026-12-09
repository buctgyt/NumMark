"""Regression checks for differences verified in the two original algorithms."""
from unittest.mock import patch
import numpy as np
import pytest
from watermark.benchmark import image_payload_v2 as m


def test_zhang_group_gate_and_all_eligible_fields():
    a = np.array([[1234, 2000, 999], [4000, -3000, 8000]])
    method = m.ImageMessage(m.ZHANG, ['first', 'second'])
    # First remainder 1 is selected; second remainder 70 is outside first64.
    with patch.object(m, 'hash_parts', side_effect=[1, 70]):
        i, j, b, k = method.positions(a, b'key')
    assert i.tolist() == [0, 0] and j.tolist() == [0, 1]
    assert b.tolist() == [0, 0] and k.tolist() == [1, 1]
    y, _, _ = method.embed(a, b'key', b'\xff'*8)
    np.testing.assert_array_equal(y, [[1235, 2001, 999], [4000, -3000, 8000]])
    # Cached row hashes must not freeze the original value eligibility.
    received = a.copy(); received[0, 0] = 999
    assert method.positions(received, b'key')[1].tolist() == [1]


def test_atbam_uses_full_hash_for_low_bit_and_ordered_inputs():
    method = m.ImageMessage(m.ATBAM, ['row'], gamma=2)
    with patch.object(m, 'hash_parts', side_effect=[2, 65]) as h:
        i, j, b, k = method.positions(np.array([[1200]]), b'key')
    assert [c.args for c in h.call_args_list] == [(b'key', 'row'), ('row', b'key', 8)]
    assert i.tolist() == [0] and j.tolist() == [0]
    assert k.tolist() == [1] and b.tolist() == [2]  # NOT (65 %64) %3 =1.


def test_atbam_native_tie_and_missing_are_not_evidence():
    method = m.ImageMessage(m.ATBAM, ['a', 'b'], arnold_rounds=0)
    with patch.object(m, 'hash_parts', side_effect=[0, 0, 0, 0]):
        result = method.detect(np.array([[1200], [1201]]), b'key', {})
    assert result['paper_bits'] == [1]*64
    assert result['bits'] == [-1]*64
    assert result['tied_observed_bits'] == 1 and result['missing_bits'] == 63


@pytest.mark.parametrize('name', m.NAMES)
def test_blind_roundtrip_and_record_order(name):
    rng = np.random.default_rng(70)
    x = rng.integers(1200, 9000, (4096, 3)) * rng.choice([-1, 1], (4096, 3))
    ids = np.array([f'r{i}' for i in range(len(x))]); payload = bytes(range(8))
    method = m.ImageMessage(name, ids)
    y, side, _ = method.embed(x, b'key', payload)
    expected = np.unpackbits(np.frombuffer(payload, np.uint8)).tolist()
    assert side == {} and method.detect(y, b'key', side)['bits'] == expected
    permutation = rng.permutation(len(x))
    fresh = m.ImageMessage(name, ids[permutation])
    assert fresh.detect(y[permutation], b'key', {})['bits'] == expected
    assert fresh.detect(y[permutation], b'wrong', {})['bits'] != expected
    assert np.max(abs(y-x)) <= (1 if name == m.ZHANG else 4)
    if name == m.ZHANG:
        assert method.detect(y[:, ::-1], b'key', {})['bits'] == expected


def test_arnold_coordinate_and_inverse():
    a = np.arange(64)
    transformed = m.arnold(a, rounds=1).reshape(8, 8)
    # Original (row2,col3) maps to (5,0).
    assert transformed[5, 0] == a.reshape(8, 8)[2, 3]
    np.testing.assert_array_equal(m.arnold(m.arnold(a), inverse=True), a)


def test_serialization_and_invalid_inputs():
    assert m.hash_parts(b'ab', 'c') != m.hash_parts(b'a', 'bc')
    with pytest.raises(ValueError): m.ImageMessage(m.ZHANG, ['a', 'a'])
    method = m.ImageMessage(m.ATBAM, ['a'])
    with pytest.raises(ValueError): method.embed([[1.5]], b'key', bytes(8))
    with pytest.raises(ValueError): method.embed([[1200]], b'key', bytes(9))
