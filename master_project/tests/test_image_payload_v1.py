import unittest
import numpy as np
from watermark.benchmark.image_payload_v1 import ImageMessage, NAMES, GORT, ATBAM, arnold, compensate


class ImagePayloadTests(unittest.TestCase):
    def test_arnold_coordinates_and_inverse(self):
        a = np.arange(64); b = arnold(a, rounds=1).reshape(8, 8)
        self.assertEqual(b[3, 5], a.reshape(8, 8)[1, 2])
        np.testing.assert_array_equal(arnold(arnold(a), inverse=True), a)
        a[7] = -1
        np.testing.assert_array_equal(arnold(arnold(a), inverse=True), a)

    def test_published_compensation_examples(self):
        # Author thesis Table 4.2: 74 -> 71, 66 -> 72 at fourth LSB.
        self.assertEqual(compensate(74, 3, 0), 71)
        self.assertEqual(compensate(66, 3, 1), 72)
        self.assertEqual(compensate(74, 3, 1), 74)
        for value in range(128, 160):
            for bit in range(3):
                for mark in (0, 1):
                    z = compensate(value, bit, mark)
                    naive = (value & ~(1 << bit)) | mark << bit
                    self.assertLessEqual(abs(z-value), abs(naive-value))
                    self.assertEqual((z >> bit) & 1, mark)

    def test_blind_roundtrip_negatives_and_reorder(self):
        rng = np.random.default_rng(13)
        x = rng.integers(128, 10000, (2048, 5)).astype(float)
        x[::3] *= -1
        ids = np.arange(len(x)).astype(str); payload = bytes.fromhex('a536fa26ab432e19')
        expected = np.unpackbits(np.frombuffer(payload, np.uint8)); key = b'test-key'
        for name in NAMES:
            with self.subTest(name=name):
                method = ImageMessage(name, ids)
                y, side, _ = method.embed(x, key, payload)
                self.assertEqual(side, {})
                np.testing.assert_array_equal(method.detect(y, key, {})['bits'], expected)
                self.assertLess(np.mean(np.array(method.detect(x, key, {})['bits']) == expected), .8)
                self.assertLess(np.mean(np.array(method.detect(y, b'wrong-key', {})['bits']) == expected), .8)
                order = rng.permutation(len(x))
                np.testing.assert_array_equal(ImageMessage(name, ids[order]).detect(y[order], key, {})['bits'], expected)
                self.assertLessEqual(abs(y-x).max(), 4)

    def test_empty_votes_are_erasures_not_zero(self):
        m = ImageMessage(GORT, ['a', 'b'])
        result = m.detect(np.zeros((2, 2)), b'key', {})
        self.assertEqual(result['bits'], [-1]*64)

    def test_constraints_and_fixed_field(self):
        x = np.full((1024, 3), 131., dtype=float); ids = np.arange(len(x)).astype(str)
        m = ImageMessage(GORT, ids, budget=np.zeros(3))
        y, _, d = m.embed(x, b'key', bytes(8))
        np.testing.assert_array_equal(y, x)
        self.assertGreater(d['rejected_by_constraints'], 0)
        y, _, _ = ImageMessage(ATBAM, ids, fixed_column=1).embed(x, b'key', bytes(8))
        np.testing.assert_array_equal(y[:, [0, 2]], x[:, [0, 2]])

    def test_noninteger_input_and_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            ImageMessage(GORT, ['a', 'a'])
        with self.assertRaises(ValueError):
            ImageMessage(GORT, ['a']).detect(np.array([[1.5]]), b'key', {})


if __name__ == '__main__':
    unittest.main()
