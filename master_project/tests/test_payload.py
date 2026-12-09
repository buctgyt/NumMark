import numpy as np

from watermark.payload import crc16_ccitt_false, decode_scores, encode_payload, make_payload


def test_crc16_ccitt_false_check_value():
    assert crc16_ccitt_false(b"123456789") == 0x29B1


def test_payload_shape_and_roundtrip():
    dataset_id = 0x4F49535354563231
    assert len(make_payload(dataset_id)) == 10
    uncoded, coded = encode_payload(dataset_id)
    assert uncoded.shape == (80,)
    assert coded.shape == (240,)
    scores = np.where(coded == 1, 0.25, -0.25)
    decoded = decode_scores(scores)
    assert decoded["dataset_id"] == dataset_id
    assert decoded["crc_pass"]


def test_repetition_majority_corrects_one_error_per_triplet():
    dataset_id = 0x0123456789ABCDEF
    _, coded = encode_payload(dataset_id)
    scores = np.where(coded == 1, 1.0, -1.0)
    scores[::3] *= -1
    decoded = decode_scores(scores)
    assert decoded["dataset_id"] == dataset_id
    assert decoded["crc_pass"]

