"""Synthetic interface tests; no experiment condition is repeated."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
import k1_watermark_adapter as w
from k1_data_adapter import write_carrier,read_carrier


class WatermarkContracts(unittest.TestCase):
    def test_qim_raw64_and_independent_parity_decoder(self):
        x=np.arange(1800,dtype=float).reshape(600,3)/13-80
        ids=np.array([str(i) for i in range(len(x))]);cols=['a','b','c']
        key=b'test-key';payload=bytes.fromhex('f0c35aa569960f3c');q=np.array([.001,.01,.1])
        y=w.qim_embed(x,ids,cols,key,payload,q,'synthetic')
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'carrier.csv';write_carrier(p,cols,y)
            saved=read_carrier(p,cols)
        self.assertTrue(np.array_equal(saved,y))
        bits=w.qim_extract(saved,ids,cols,key,q,'synthetic')
        self.assertEqual(w.ber(bits,payload)['errors'],0)
        expected=np.unpackbits(np.frombuffer(payload,np.uint8))
        schedule=w.qim_schedule(ids,cols,key,'synthetic')
        independent=[int(np.rint((saved[i,j]-2*q[j]*u)/q[j]))%2 for i,j,u in schedule]
        np.testing.assert_array_equal(independent,expected)
        self.assertEqual(len({(i,j) for i,j,u in schedule}),64)
        self.assertLessEqual(np.count_nonzero(y-x),64)
        self.assertTrue(np.all(abs(y-x)<=q+1e-12))
        permutation=np.arange(len(x))[::-1]
        np.testing.assert_array_equal(w.qim_extract(saved[permutation],ids[permutation],cols,key,q,'synthetic'),expected)

    def test_li_signed_lattice_and_representation_control(self):
        x=np.arange(12000,dtype=float).reshape(4000,3)/17-400
        ids=np.array([f'synthetic/{i}' for i in range(len(x))]);q=np.array([.003,.03,.3])
        payload=b'rawbits!';key=b'li-test'
        y,control,diag=w.li_embed(x,ids,key,payload,q)
        self.assertEqual(w.ber(w.li_extract(y,ids,key,q),payload)['errors'],0)
        self.assertEqual(diag['uncovered_bits'],0)
        self.assertTrue(np.all(abs(y-x)<=1.5*q+1e-12))
        self.assertTrue(np.all(abs(control-x)<=.5*q+1e-12))
        self.assertLessEqual(np.count_nonzero(y-control),len(x))

    def test_erasures_count_in_original_denominator(self):
        payload=bytes(8);bits=[0]*64;bits[1]=-1;bits[3]=1
        score=w.ber(bits,payload)
        self.assertEqual(score['errors'],2)
        self.assertEqual(score['information_bits'],64)
        self.assertEqual(score['ber'],2/64)
        self.assertEqual(score['erasures_counted_as_errors'],1)
        with self.assertRaises(ValueError):w.ber(bits[:-1],payload)


if __name__=='__main__':unittest.main()
