import numpy as np

from watermark.sweep import lambda_label, _decode_score_summary
from watermark.payload import bit_signs, encode_payload


def test_lambda_labels_match_output_contract():
    assert [lambda_label(value) for value in (5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3)] == [
        "5e-5", "1e-4", "2e-4", "5e-4", "1e-3", "2e-3", "5e-3"
    ]


def test_per_block_decoder_recovers_exact_payload_from_signed_scores():
    dataset_id = int("4f49535354563231", 16)
    _, coded = encode_payload(dataset_id)
    result = _decode_score_summary(bit_signs(coded).astype(np.float64), dataset_id)
    assert result["crc_pass"] is True
    assert result["payload_match"] is True
    assert result["coded_ber"] == 0.0
