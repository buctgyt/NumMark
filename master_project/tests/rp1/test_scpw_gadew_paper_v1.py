"""Paper equations, worked examples, receiver independence and boundary cases.

Synthetic correctness tests only; no classification fits or dataset repetitions.
"""
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.watermark.benchmark import scpw_paper_v1 as scpw
from src.watermark.benchmark import gadew_paper_v1 as gadew
from src.watermark.benchmark import paper_side_transport_v1 as transport
from src.watermark.benchmark.paper_ga_v1 import minimize


class SCPW(unittest.TestCase):
    def test_paper_binary_example_and_unhandled_point(self):
        self.assertEqual(scpw.binary_string(19.1875), '10011.0011')
        self.assertEqual(len(scpw.binary_string(19.1875)), 10)
        self.assertEqual(scpw.binary_string(19.1875)[8], '1')
        # A fixed hash key whose selected index is the decimal point (position 5).
        key = b'radix-example'
        pk = next(i for i in range(1, 1000) if int.from_bytes(hashlib.sha256(key+str(i).encode()).digest(), 'big') % 10 == 5)
        with self.assertRaises(scpw.UndefinedBinarySymbol):
            scpw.potential(19.1875, key, pk, 1)
        self.assertEqual(len(scpw.binary_string(19.1875, 'digits_only')), 9)
        with self.assertRaises(ValueError):scpw.binary_string(-1)
        with self.assertRaises(ValueError):scpw.binary_string(Fraction(1, 3))

    def test_hash_formula_pk_fraction_and_grouping(self):
        key, pk = b'key', 7
        representation = '101101'
        expected = []
        for token in (b'7', b'7/2', b'7/3'):
            index = int.from_bytes(hashlib.sha256(key+token).digest(), 'big') % len(representation)
            expected.append(int(representation[index]))
        self.assertEqual(scpw.potential(45, key, pk, 3).tolist(), expected)
        config = scpw.Config(selection_divisor=3)
        actual = scpw.grouping(range(1, 20), key, 8, config)
        for i, g in enumerate(actual, 1):
            h = int.from_bytes(hashlib.sha256(key+hashlib.sha256(key+str(i).encode()).digest()).digest(), 'big')
            self.assertEqual(g, h % 3 if h % 3 == 0 else -1)

    def test_equation21_moment_identities(self):
        x = np.array([3, 4, 7, 13, 8, 16.])
        y = np.array([7, 5, 9, 10, 5, 11.])
        sigma = .8
        c = scpw.coefficients(x, y, sigma)
        self.assertAlmostEqual(c['kx']*x.mean()+c['ky']*y.mean()+c['k2'], 0)
        covariance_rx = c['kx']*c['var_x']+c['ky']*c['cov_xy']
        covariance_ry = c['kx']*c['cov_xy']+c['ky']*c['var_y']
        variance_r = c['kx']**2*c['var_x']+c['ky']**2*c['var_y']+2*c['kx']*c['ky']*c['cov_xy']+c['k1']**2
        self.assertAlmostEqual(variance_r, sigma**2)
        self.assertAlmostEqual(covariance_rx, -sigma**2/2)
        self.assertAlmostEqual(covariance_ry, 0)
        with self.assertRaises(ValueError):scpw.coefficients(x, x, .1)
        with self.assertRaises(ValueError):scpw.coefficients(x, y, 100)
        with self.assertRaises(ValueError):scpw.coefficients(x, np.ones(len(x)), .1)

    def test_native_ties_are_bits_and_order_independent(self):
        cfg = scpw.Config(bits_per_group=3)
        side = dict(config=cfg.__dict__, message_length=7, key_hex=b'key'.hex())
        native = scpw.extract([], [], side)
        self.assertEqual(native['tied_positions'], list(range(7)))
        self.assertTrue(set(native['bits']) <= {0, 1})
        self.assertEqual(native, scpw.extract([], [], side))
        x, pks = np.arange(31, 51), np.arange(1, 21)
        a, b = scpw.extract(x, pks, side), scpw.extract(x[::-1], pks[::-1], side)
        self.assertEqual(a, b)
        self.assertEqual(len(a['bits']), 7)
        self.assertEqual(list(inspect.signature(scpw.extract).parameters), ['x', 'primary_keys', 'side'])

    def test_good_numbers_unchanged_and_precision_guard(self):
        key, pks = b'fixed-synthetic-key', np.arange(1, 9)
        # Supply the actual one-bit potential as each tuple's target via one tuple
        # per group would be artificial; use a constant matching message and
        # count independently the already-good tuples in the genuine grouping.
        x = np.arange(100, 108, dtype=float)
        y = np.array([4, 8, 3, 9, 5, 11, 7, 6.])
        cfg = scpw.Config(bits_per_group=1, sigma_r=.1, decimal_places=0, sampling_limit=2)
        out, side, diag = scpw.embed(x, y, pks, [1], cfg, key=key)
        good = [i for i in range(len(x)) if scpw.potential(x[i], key, pks[i], 1)[0] == 1]
        np.testing.assert_array_equal(out[good], x[good])
        self.assertEqual(diag['unchanged_good'], len(good))
        self.assertFalse(any(name in side for name in ['message', 'original_x', 'bits']))
        self.assertTrue(all(c <= 2 for c in diag['proposal_counts'].values()))
        with self.assertRaises(ValueError):scpw.embed(x+.1, y, pks, [1], cfg, key=key)
        with self.assertRaises(ValueError):scpw.embed(x, y, [1]*8, [1], cfg, key=key)

    def test_group_equal_fitness(self):
        x, pks, key = np.arange(20, 40), np.arange(1, 21), b'fitness-key'
        cfg = scpw.Config(bits_per_group=1)
        message = [0, 1, 1]
        groups = scpw.grouping(pks, key, 3, cfg)
        ratios = []
        for g in range(3):
            rows = np.flatnonzero(groups == g)
            ratios.append(sum(scpw.potential(x[i], key, pks[i], 1)[0] == message[g] for i in rows)/len(rows) if len(rows) else 0)
        self.assertAlmostEqual(scpw.fitness(x, pks, message, key, cfg), np.mean(ratios))


class GADEW(unittest.TestCase):
    def test_original_worked_example(self):
        self.assertEqual(gadew.de_embed(106, 100, 1), (110, 97))
        self.assertEqual(gadew.de_extract(110, 97), (1, 106, 100))

    def test_signed_floor_algebra_exhaustive(self):
        for x in range(-20, 21):
            for y in range(-20, 21):
                for bit in (0, 1):
                    self.assertEqual(gadew.de_extract(*gadew.de_embed(x, y, bit)), (bit, x, y))

    def test_paper_figure3_using_equations(self):
        data = np.array([[48,69,59,54,63], [46,69,57,53,60], [49,64,55,53,60],
                         [42,69,56,54,62], [48,69,60,55,63]])
        bounds = np.array([[42,53], [59,72], [54,62], [50,61], [58,64]])
        results = [gadew.evaluate_pairs(data, [2], [[0,j]], [0], bounds, gadew.Config())[1] for j in range(1,5)]
        # Printed figure's first pair calls 41 valid despite lower bound 42.
        # Follow its explicit bounds + equations; do not reproduce arithmetic error.
        self.assertEqual([r['CrC'] for r in results], [1, 0, 0, 1])
        self.assertEqual([r['TwD'] for r in results], [0, 6, 4, 0])
        self.assertEqual([r['AwD'] for r in results], [0, -6, -2, 0])
        self.assertEqual(np.argmin([r['TC'] for r in results]), 1)

    def test_full_native_pipeline_reordering_and_missing_tuple(self):
        rng = np.random.default_rng(101)
        data = rng.integers(100, 110, (24, 5), dtype=np.int64)
        pks = np.arange(1,25)
        names = ['C','A','E','B','D']
        bounds = {name: [0,300] for name in names}
        key = b'GADEW-native-synthetic-key'
        marked, side, diag = gadew.embed(data, pks, names, bounds, key, mutable_columns=['C','A','B'])
        found = gadew.extract(marked, pks, names, side)
        np.testing.assert_array_equal(found['bits'], gadew.expected_bits(side['primary_keys'], key))
        np.testing.assert_array_equal(found['restored'], data)
        np.testing.assert_array_equal(marked[:, [2,4]], data[:, [2,4]])
        self.assertEqual(len(diag['ga']['history']), 11)
        self.assertTrue(all(diag['inserted']))
        again = gadew.extract(marked[::-1, ::-1], pks[::-1], names[::-1], side)
        self.assertEqual(again['bits'], found['bits'])
        np.testing.assert_array_equal(again['restored'], data[::-1, ::-1])
        missing = gadew.extract(marked[1:], pks[1:], names, side)
        self.assertEqual(missing['bits'][0], -1)
        self.assertEqual(len(missing['bits']), len(side['primary_keys']))
        self.assertNotIn('inserted', side)
        self.assertNotIn('bits', side)
        self.assertEqual(list(inspect.signature(gadew.extract).parameters), ['data', 'primary_keys', 'columns', 'side'])
        with self.assertRaises(ValueError):gadew.embed(data.astype(float), pks, names, bounds, key)

    def test_native_unmarked_tuple_ambiguity_is_exposed(self):
        # Both possible embed proposals exceed the [0,20] domain for y.
        # Nevertheless inverse-DE on the untouched tuple passes original bounds.
        data = np.array([[10,20], [10,20]], dtype=np.int64)
        marked, side, diag = gadew.embed(data, [1,2], ['A','B'], {'A':[0,20], 'B':[0,20]}, b'key')
        self.assertFalse(any(diag['inserted']))
        np.testing.assert_array_equal(marked, data)
        found = gadew.extract(marked, [1,2], ['A','B'], side)
        self.assertTrue(all(found['accepted']))
        self.assertFalse(np.array_equal(found['restored'], data))

    def test_mac_formula(self):
        key = b'owner-key'
        digest = hashlib.sha256(key+hashlib.sha256(b'17'+key).digest()).digest()
        self.assertEqual(gadew.mac(key, 17), digest)
        self.assertEqual(gadew.expected_bits([17], key)[0], digest[-1] & 1)


class Transport(unittest.TestCase):
    def test_huffman_all_symbols_and_single_symbol(self):
        for raw in [b'A'*100, bytes(range(256))*3, b'{"chromosome":[[1,2],[3,1]]}']:
            self.assertEqual(transport.huffman_decode(transport.huffman_encode(raw)), raw)
        with self.assertRaises(ValueError):transport.huffman_decode(b'x')
        with self.assertRaises(ValueError):transport.huffman_decode(transport.huffman_encode(b'ABCD')[:-1])

    def test_huffman_rsa_transport(self):
        self.assertIsNotNone(shutil.which('openssl'))
        side = {'primary_keys': list(range(24)), 'chromosome': [[0,1]]*24, 'columns':['A','B']}
        with tempfile.TemporaryDirectory() as directory:
            private = Path(directory)/'private.pem';public = Path(directory)/'public.pem'
            subprocess.run(['openssl','genpkey','-algorithm','RSA','-pkeyopt','rsa_keygen_bits:2048','-out',str(private)], check=True, capture_output=True)
            private.chmod(0o600)
            subprocess.run(['openssl','pkey','-in',str(private),'-pubout','-out',str(public)],check=True,capture_output=True)
            protected = transport.protect(side, public)
            self.assertEqual(transport.unprotect(protected, private), side)
            tampered = bytearray(protected);tampered[-1] ^= 1
            with self.assertRaises(ValueError):transport.unprotect(bytes(tampered), private)

    def test_ga_elitism_fixed_generation_count(self):
        rng = np.random.default_rng(3)
        initial = rng.integers(0, 2, (10,8), dtype=np.uint8)
        _, diag = minimize(initial, lambda x: x.sum(), rng, 5, lambda x: x)
        self.assertEqual(len(diag['history']), 6)
        self.assertTrue(all(a>=b for a,b in zip(diag['history'],diag['history'][1:])))

if __name__ == '__main__':unittest.main()
