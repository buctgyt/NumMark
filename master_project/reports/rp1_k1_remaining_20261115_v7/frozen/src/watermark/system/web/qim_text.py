"""Variable-length UTF-8 framing over the existing scalar QIM primitives.

Extraction receives framing metadata, never the reference message. BER is
computed separately after extraction. The locked 64-bit benchmark is untouched.
"""
from __future__ import annotations

import numpy as np

from watermark.benchmark.common import legacy
from watermark.payload import bits_to_bytes, bytes_to_bits, crc16_ccitt_false

PROTOCOL = "qim-utf8-v2"
MAGIC = b"DM\x02"
HEADER_BYTES = 5  # magic/version + uint16 payload byte length
OVERHEAD_BYTES = HEADER_BYTES + 2  # CRC16 covers header and payload
MAX_PAYLOAD_BYTES = 4096
REPETITIONS = (1, 3)


def encode_message(message: str) -> bytes:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("水印消息不能为空或仅含空白")
    try:
        payload = message.encode("utf-8", errors="strict")
    except UnicodeEncodeError as e:
        raise ValueError("水印消息包含无效的 Unicode 字符") from e
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"水印消息超过 {MAX_PAYLOAD_BYTES} 个 UTF-8 字节")
    return payload


def framing(payload_bytes: int, repetition: int = 3) -> dict:
    if type(repetition) is not int or repetition not in REPETITIONS:
        raise ValueError("重复编码次数只能为 1 或 3")
    if type(payload_bytes) is not int or not 1 <= payload_bytes <= MAX_PAYLOAD_BYTES:
        raise ValueError("无效的水印字节长度")
    frame_bits = (payload_bytes + OVERHEAD_BYTES) * 8
    return {"protocol": PROTOCOL, "encoding": "UTF-8", "payload_bytes": payload_bytes,
            "payload_bits": payload_bytes * 8, "frame_bits": frame_bits,
            "repetition": repetition, "coded_bits": frame_bits * repetition,
            "header_bytes": HEADER_BYTES, "crc_bits": 16}


def capacity(carrier_cells: int, repetition: int = 3) -> int:
    framing(1, repetition)
    return max(0, min(MAX_PAYLOAD_BYTES, carrier_cells // (8 * repetition) - OVERHEAD_BYTES))


def frame(payload: bytes, repetition: int = 3):
    framing(len(payload), repetition)
    content = MAGIC + len(payload).to_bytes(2, "big") + payload
    uncoded = bytes_to_bits(content + crc16_ccitt_false(content).to_bytes(2, "big"))
    return uncoded, np.repeat(uncoded, repetition)


class TextQIM:
    def __init__(self):
        self.primitives = legacy("owb.methods")
        self.keys = legacy("owb.keys")

    def _maps(self, n, key, metadata):
        expected = framing(metadata["payload_bytes"], metadata["repetition"])
        if metadata != expected:
            raise ValueError("水印编码协议或长度不一致")
        coded_count = metadata["coded_bits"]
        if n < coded_count:
            raise ValueError(f"水印需要 {coded_count} 个可用数值，实际只有 {n} 个")
        domain = f"DataMark/{PROTOCOL}/{metadata['payload_bytes']}/{metadata['repetition']}".encode()
        order = self.keys.hash_order(self.keys.hash_records(key, domain + b"/perm/", n))
        # A variable-length frame routinely exceeds 255 bits: uint8 would wrap.
        assignment = np.empty(n, dtype=np.int64)
        for bit, group in enumerate(np.array_split(order, coded_count)):
            assignment[group] = bit
        dither = self.keys.uniforms(self.keys.hash_records(key, domain + b"/dither/", n))
        return assignment, dither

    def embed(self, values, payload, key, strength, repetition=3):
        metadata = framing(len(payload), repetition)
        assignment, dither = self._maps(values.size, key, metadata)
        coded = frame(payload, repetition)[1]
        return self.primitives.quantize(values, coded[assignment], strength, 2 * strength * dither)

    def extract(self, values, key, strength, metadata):
        assignment, dither = self._maps(values.size, key, metadata)
        scores = self.primitives.lattice_scores(values, strength, 2 * strength * dither)
        counts = np.bincount(assignment, minlength=metadata["coded_bits"])
        scores = np.bincount(assignment, weights=scores, minlength=len(counts)) / counts
        coded = (scores > 0).astype(np.uint8)
        repetition = metadata["repetition"]
        uncoded = (coded.reshape(-1, repetition).sum(axis=1) > repetition // 2).astype(np.uint8)
        decoded = bits_to_bytes(uncoded)
        # Use the saved length for extraction, not a potentially damaged header.
        payload = decoded[HEADER_BYTES:-2]
        header_valid = decoded[:3] == MAGIC and int.from_bytes(decoded[3:5], "big") == metadata["payload_bytes"]
        crc_pass = crc16_ccitt_false(decoded[:-2]) == int.from_bytes(decoded[-2:], "big")
        return extraction_result(payload, coded, uncoded, crc_pass, header_valid)


def extraction_result(payload, coded, uncoded, crc_pass, header_valid):
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        text = None
    return {"extracted_text": text, "utf8_valid": text is not None,
            "payload_hex": payload.hex(), "payload_bytes": len(payload),
            "payload_bits": len(payload) * 8, "crc_pass": bool(crc_pass),
            "header_valid": None if header_valid is None else bool(header_valid), "coded_bits": np.asarray(coded).tolist(),
            "decoded_frame_bits": np.asarray(uncoded).tolist()}


def evaluate_extraction(extracted: dict, reference: bytes, repetition: int = 3, *, legacy_frame=False) -> dict:
    """Compare fixed-length byte/bit arrays; never infer text from the reference."""
    if legacy_frame:
        expected_frame, expected_coded = legacy("owb.payload").frame(reference)
    else:
        expected_frame, expected_coded = frame(reference, repetition)
    actual = bytes_to_bits(bytes.fromhex(extracted["payload_hex"]))
    expected = bytes_to_bits(reference)
    if actual.shape != expected.shape:
        raise ValueError("提取消息与参考消息长度不一致，不能按当前协议计算 BER")
    errors = int(np.count_nonzero(actual != expected))
    coded_errors = int(np.count_nonzero(np.asarray(extracted["coded_bits"]) != expected_coded))
    frame_errors = int(np.count_nonzero(np.asarray(extracted["decoded_frame_bits"]) != expected_frame))
    return {**extracted, "reference_message": reference.decode("utf-8"),
            "payload_bit_errors": errors, "payload_ber": errors / len(expected),
            "coded_bit_errors": coded_errors, "coded_bit_count": len(expected_coded),
            "coded_ber": coded_errors / len(expected_coded),
            "frame_bit_errors": frame_errors, "frame_bit_count": len(expected_frame),
            "frame_ber": frame_errors / len(expected_frame), "message_matches": errors == 0,
            "ber_reference": "saved_run_message; compared after extraction"}
