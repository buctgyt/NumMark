import hashlib
import hmac
import tempfile
import unittest
from pathlib import Path
import numpy as np
from owb.wgtd_synthetic import (Field,FILL,fractional_parts,green_list,stratum_ids,
    memberships,embed,detect,synthetic_host,block_summaries,bootstrap_scores,save_field,load_field)


class WGTDSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.key=bytes(range(32))
        self.host=synthetic_host(18001)

    def test_cent_mapping_all_valid_int16(self):
        q=np.arange(-32767,32768,dtype=np.int64)
        i,r=fractional_parts(q)
        np.testing.assert_array_equal(100*i+r,q)
        self.assertTrue(np.all((r>=0)&(r<100)))
        np.testing.assert_array_equal(np.rint((q*.01)/.01).astype(int),q)

    def test_negative_zero_mapping(self):
        i,r=fractional_parts([-101,-100,-99,-1,0,1,99,100])
        np.testing.assert_array_equal(r,[99,0,1,99,0,1,99,0])
        np.testing.assert_array_equal(i,[-2,-1,-1,-1,0,0,0,1])

    def test_fill_rejected(self):
        with self.assertRaises(ValueError): fractional_parts([FILL])

    def test_green_list_definition(self):
        g=green_list(self.key)
        self.assertEqual(g.shape,(50,))
        for j in range(50):
            digest=hmac.new(self.key,b'OWB-WGTD-synthetic-v1.8/green/'+j.to_bytes(4,'big'),hashlib.sha256).digest()
            self.assertEqual(g[j],digest[0]%2)
        np.testing.assert_array_equal(g,green_list(self.key))
        self.assertFalse(np.array_equal(g,green_list(bytes(reversed(self.key)))))

    def test_all_cent_carriers(self):
        q=np.arange(-200,200,dtype=np.int16).reshape(1,1,400)
        f=Field(q,np.array(['2000-01-02'],dtype='datetime64[D]'),np.array([0.]),np.arange(400.),np.ones((1,400),bool))
        w=embed(f,self.key)
        self.assertEqual(detect(w,self.key)['score'],1.)
        self.assertEqual(np.count_nonzero(w.sst!=q),200)
        self.assertEqual(np.max(np.abs(w.sst.astype(int)-q)),1)
        np.testing.assert_array_equal(w.sst//100,q//100)

    def test_only_sst_changed_no_inplace(self):
        copy=self.host.sst.copy()
        w=embed(self.host,self.key)
        np.testing.assert_array_equal(self.host.sst,copy)
        for name in ('time','lat','lon','mask'):
            np.testing.assert_array_equal(getattr(w,name),getattr(self.host,name))
        np.testing.assert_array_equal(w.sst[:,~w.mask],self.host.sst[:,~w.mask])

    def test_determinism_and_idempotence(self):
        w=embed(self.host,self.key)
        np.testing.assert_array_equal(w.sst,embed(self.host,self.key).sst)
        np.testing.assert_array_equal(w.sst,embed(w,self.key).sst)
        np.testing.assert_array_equal(self.host.sst,synthetic_host(18001).sst)

    def test_strata_coverage_and_boundaries(self):
        self.assertEqual(len(np.unique(stratum_ids(self.host))),36)
        f=Field(np.zeros((1,4,1),np.int16),np.array(['2000-12-03'],dtype='datetime64[D]'),
                np.array([-30.01,-30,30,30.01]),np.array([0.]),np.ones((4,1),bool))
        np.testing.assert_array_equal(stratum_ids(f).ravel(),[33,34,34,35])

    def test_score_manual_count_and_tie(self):
        d=detect(self.host,self.key)
        self.assertEqual(d['score'],memberships(self.host,self.key).sum()/self.host.sst[:,self.host.mask].size)
        self.assertFalse(detect(self.host,self.key,d['score'])['accept'])
        self.assertTrue(detect(self.host,self.key,d['score']-.001)['accept'])

    def test_block_conservation_and_month_crossing(self):
        h,n,meta=block_summaries(self.host,self.key)
        d=detect(self.host,self.key)
        np.testing.assert_array_equal(h.sum(axis=0),d['stratum_hits'])
        np.testing.assert_array_equal(n.sum(axis=0),d['stratum_counts'])
        self.assertTrue(any(len(np.flatnonzero(row))>1 for row in n))
        self.assertTrue(all(end-start==8 for start,end,_,_ in meta))

    def test_bootstrap_whole_block_equivalence(self):
        h,n,_=block_summaries(self.host,self.key)
        scores,_=bootstrap_scores(h,n,19,3)
        rng=np.random.Generator(np.random.PCG64(19))
        selected=rng.integers(0,len(h),size=len(h))
        self.assertEqual(scores[0],h[selected].sum()/n[selected].sum())
        np.testing.assert_array_equal(scores,bootstrap_scores(h,n,19,3)[0])

    def test_serialization(self):
        w=embed(self.host,self.key)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'host.npz';save_field(p,w);r=load_field(p)
            for name in ('sst','time','lat','lon','mask'):
                np.testing.assert_array_equal(getattr(w,name),getattr(r,name))
            self.assertEqual(detect(w,self.key),detect(r,self.key))

    def test_host_is_quantized_duplicated_and_correlated(self):
        q=self.host.sst[:,self.host.mask]
        self.assertEqual(q.dtype,np.int16)
        self.assertLess(len(np.unique(q))/q.size,.1)
        self.assertGreater(np.corrcoef(q[:-1].ravel(),q[1:].ravel())[0,1],.9)
        # Adjacent cells in each synthetic spatial tile are exactly duplicated.
        np.testing.assert_array_equal(self.host.sst[:,:,::2],self.host.sst[:,:,1::2])

    def test_missing_and_dtype_fail_closed(self):
        bad=synthetic_host(1);bad.sst=bad.sst.astype(float)
        with self.assertRaises(ValueError): detect(bad,self.key)
        bad=synthetic_host(1);bad.sst[:,bad.mask]=FILL
        with self.assertRaises(ValueError): embed(bad,self.key)


if __name__=='__main__': unittest.main()
