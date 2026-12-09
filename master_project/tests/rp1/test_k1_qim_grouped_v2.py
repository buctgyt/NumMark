"""Synthetic tests of grouped QIM, including aggregation and missing evidence."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
import k1_qim_grouped_v2 as w


class GroupedQIM(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(1800,dtype=float).reshape(600,3)/13-80
        self.ids=np.array([str(i)for i in range(600)]);self.cols=['a','b','c']
        self.key=b'group-test';self.payload=bytes.fromhex('f0c35aa569960f3c');self.q=np.array([.001,.01,.1])
    def embed(self):return w.qim_embed(self.x,self.ids,self.cols,self.key,self.payload,self.q,'synthetic')
    def test_all_support_and_bounds(self):
        y=self.embed();i,j,u,g=w.schedule(self.ids,self.cols,self.key,'synthetic')
        self.assertEqual(len(set(zip(i,j))),self.x.size)
        counts=np.bincount(g,minlength=64)
        self.assertEqual(counts.max()-counts.min(),1)
        self.assertGreater(counts.min(),1)
        self.assertTrue(np.all(abs(y-self.x)<=self.q+1e-12))
        self.assertGreater(np.count_nonzero(y-self.x),64)
        self.assertEqual(w.ber(w.qim_extract(y,self.ids,self.cols,self.key,self.q,'synthetic'),self.payload)['errors'],0)
    def test_group_evidence_not_single_cell(self):
        y=self.embed();i,j,u,g=w.schedule(self.ids,self.cols,self.key,'synthetic')
        expected=np.unpackbits(np.frombuffer(self.payload,np.uint8))
        # One wrong symbol in every group must be outweighed by correct evidence.
        for k in range(64):
            at=np.flatnonzero(g==k)[0];a,b=i[at],j[at]
            y[a,b]=w.quantize(y[a,b],1-int(expected[k]),self.q[b],2*self.q[b]*u[at])
        np.testing.assert_array_equal(w.qim_extract(y,self.ids,self.cols,self.key,self.q,'synthetic'),expected)
    def test_missing_group_is_ber_error(self):
        y=self.embed();i,j,u,g=w.schedule(self.ids,self.cols,self.key,'synthetic')
        mask=g==5;y[i[mask],j[mask]]=np.nan
        recovered=w.qim_extract(y,self.ids,self.cols,self.key,self.q,'synthetic')
        self.assertEqual(recovered[5],-1)
        self.assertEqual(w.ber(recovered,self.payload)['ber'],1/64)
    def test_row_order_and_schema(self):
        y=self.embed();p=np.arange(len(y))[::-1]
        self.assertEqual(w.ber(w.qim_extract(y[p],self.ids[p],self.cols,self.key,self.q,'synthetic'),self.payload)['ber'],0)
        with self.assertRaises(ValueError):w.schedule(['same']*600,self.cols,self.key,'synthetic')


if __name__=='__main__':unittest.main()
