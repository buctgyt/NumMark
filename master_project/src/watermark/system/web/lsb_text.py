"""Keyed integer LSB replacement baseline, with shared UTF-8 framing.

This is not a reproduction of the Agrawal–Kiernan ownership detector.
Extraction needs row order, frame length and key, never the reference message.
"""
import hashlib
import numpy as np

from watermark.payload import bits_to_bytes, crc16_ccitt_false
from . import qim_text as text


class IntegerLSB:
    def __init__(self):
        self.mapping = text.TextQIM()

    def assignment(self, n, key, metadata):
        return self.mapping._maps(n, hashlib.sha256(b"DataMark/LSB/v1/" + key).digest(), metadata)[0]

    @staticmethod
    def integers(values):
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e12 or not np.equal(values, np.rint(values)).all():
            raise ValueError("LSB 需要有限整数载体（绝对值不超过 1e12）")
        return np.asarray(values, dtype=np.int64)

    def embed(self, values, payload, key, strength, repetition=3):
        if strength != 1:
            raise ValueError("LSB 最低位替换固定使用步长 1")
        metadata = text.framing(len(payload), repetition)
        assignment = self.assignment(len(values), key, metadata)
        bits = text.frame(payload, repetition)[1][assignment].astype(np.int64)
        return ((self.integers(values) & ~np.int64(1)) | bits).astype(np.float64)

    def extract(self, values, key, strength, metadata):
        if strength != 1:
            raise ValueError("LSB 最低位替换固定使用步长 1")
        assignment = self.assignment(len(values), key, metadata)
        votes = np.bincount(assignment, weights=self.integers(values) & 1, minlength=metadata["coded_bits"])
        counts = np.bincount(assignment, minlength=metadata["coded_bits"])
        coded = (2 * votes > counts).astype(np.uint8)
        repetition = metadata["repetition"]
        uncoded = (coded.reshape(-1, repetition).sum(1) > repetition // 2).astype(np.uint8)
        decoded = bits_to_bytes(uncoded)
        valid = decoded[:3] == text.MAGIC and int.from_bytes(decoded[3:5], "big") == metadata["payload_bytes"]
        crc = crc16_ccitt_false(decoded[:-2]) == int.from_bytes(decoded[-2:], "big")
        return text.extraction_result(decoded[text.HEADER_BYTES:-2], coded, uncoded, crc, valid)
