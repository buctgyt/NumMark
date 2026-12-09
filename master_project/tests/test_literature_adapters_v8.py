import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from watermark.benchmark.literature_adapters_v8 import (
    SelfIdentifying, MomentCorrelation, SensorStreams, ECGMetadata,
    bits, hamming_encode, hamming_decode, generator,
)
from watermark.benchmark import zero_numeric_v8 as zero


class LiteratureContracts(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.payload = b"abcd"
        self.rng = np.random.default_rng(8123)

    def test_selfid_value_based_recovery_and_reorder(self):
        x = self.rng.integers(-100000, 100000, (4096, 2)).astype(float)
        method = SelfIdentifying()
        y, side, _ = method.embed(x, self.key, self.payload)
        self.assertLessEqual(abs(y-x).max(), 7)
        for a in [y, y[::-1], y[::2]]:
            d = method.detect(a, b"", self.payload, side)
            self.assertEqual(d["score"], 1)
            self.assertTrue(d["payload_match"])
        self.assertLess(method.detect(x, b"", self.payload, side)["score"], .6)
        self.assertLess(method.detect(y, b"", b"wxyz", side)["score"], .6)

    def test_moment_constraints_and_incremental_objective(self):
        x = self.rng.normal(size=(400, 3))*1000
        method = MomentCorrelation(np.zeros(3), np.ones(3)*1000)
        y, side, diag = method.embed(x, self.key, b"")
        score = method.detect(y, self.key, b"", side)
        corr = np.array(score["correlations"])
        self.assertTrue(np.all(corr >= .005-1e-12))
        self.assertTrue(np.all(corr <= .0055+1e-12))
        self.assertLessEqual(diag["final_objective"], diag["initial_objective"])
        self.assertAlmostEqual(diag["final_objective"], method.objective(x/1000, y/1000), places=12)

    def test_stream_multihash_and_no_fabricated_capacity(self):
        x = (2000*np.sin(np.arange(2048)/8)).round()[:, None]
        method = SensorStreams([(0, len(x))], trials=512)
        y, side, diag = method.embed(x, self.key, self.payload[:2])
        self.assertGreater(diag["eligible_extrema"], 0)
        self.assertGreater(diag["encoded_extrema"], 0)
        self.assertTrue(np.array_equal(x//64, y//64))
        self.assertLessEqual(abs(y-x).max(), 7)
        z = np.zeros_like(x)
        _, _, d0 = method.embed(z, self.key, self.payload[:2])
        self.assertEqual(d0["eligible_extrema"], 0)
        self.assertEqual(method.detect(z, self.key, self.payload[:2], side)["erased_bits"], 16)

    def test_hamming_every_single_bit_error(self):
        b = bits(self.payload)
        c = hamming_encode(b)
        for j in range(len(c)):
            damaged = c.copy()
            damaged[j] ^= 1
            np.testing.assert_array_equal(hamming_decode(damaged), b)

    def test_ecg_original_statistics_and_message(self):
        x = self.rng.normal(size=(4000, 2))*100
        method = ECGMetadata()
        y, side, _ = method.embed(x, self.key, self.payload)
        self.assertTrue(np.isrealobj(y))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(method.detect(y, self.key, self.payload, side)["payload_match"])
        self.assertAlmostEqual(method.detect(x, self.key, self.payload, side)["score"], 0.)
        wrong = method.detect(y, self.key, b"wxyz", side)
        self.assertFalse(wrong["payload_match"])
        self.assertNotIn("payload", side)

    def test_zero_no_mutation_reordering_and_collision(self):
        x = self.rng.normal(size=(12, 4))
        original = x.copy()
        ids = np.arange(len(x)).astype(str)
        for name in ["Camara2014-adapted", "CanonicalHash"]:
            cert = zero.register(name, x, ids, self.key, "test", "2026-10-23T00:00:00Z")
            h = cert["certificate_sha256"]
            self.assertTrue(zero.verify(x[::-1], ids[::-1], self.key, cert, h)["accepted"])
            changed = x.copy()
            changed[0, 0] += .1
            self.assertFalse(zero.verify(changed, ids, self.key, cert, h)["accepted"])
            collision = zero.transpose_collision(x, ids, self.key)
            self.assertFalse(np.array_equal(collision, x))
            self.assertEqual(zero.verify(collision, ids, self.key, cert, h)["accepted"], name.startswith("Camara"))
            forged = dict(cert, owner="other")
            self.assertFalse(zero.verify(x, ids, self.key, forged, h)["certificate_valid"])
        np.testing.assert_array_equal(x, original)


if __name__ == "__main__":
    unittest.main()
