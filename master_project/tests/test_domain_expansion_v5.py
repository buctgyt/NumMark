"""Mechanism regressions for new numerical adapters, independent of task scores."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from watermark.benchmark import domain_methods_v5 as dm
from watermark.hgw_adapter import core
from watermark.literature_v12 import classification_potential

class Mechanisms(unittest.TestCase):
    def test_sparse_histogram_matches_dense(self):
        gen=np.random.default_rng(391);m=dm.hgw_module()
        for _ in range(200):
            x=gen.integers(-50,50,200);pred=int(gen.integers(-20,20));self.assertEqual(m.parameters(x,pred),core.parameters(x,pred))
    def test_generic_hgw_reversible_outside_sst(self):
        x=np.random.default_rng(33).integers(40000,41000,(512,4)).astype(float);m=dm.HGW(x,'independent-test');key=b'x'*32
        y,side,d=m.embed(x,key,b'abcdefgh');restored=m.core.restore(y.ravel()[m.ix].astype(np.int64),m.pk,side,key)
        np.testing.assert_array_equal(restored,x.ravel()[m.ix])
        np.testing.assert_array_equal(m.detect(y,key,side)['bits'],np.unpackbits(np.frombuffer(b'abcdefgh',np.uint8)))
    def test_multiclass_ig_same_formula(self):
        gen=np.random.default_rng(56);x=gen.normal(size=(400,9));y=gen.integers(0,5,400);edges=[np.unique(np.quantile(x[:,j],np.arange(1,16)/16)) for j in range(9)]
        g=dm.raw_gains(x,y,edges);np.testing.assert_allclose(g/g.sum()*100,classification_potential(x,y,edges),atol=1e-11)
    def test_signed_message_coefficients(self):
        bb=dm.bits(b'\x00\xff',16);self.assertEqual(set((2*bb-1).tolist()),{-1,1})
    def test_temporal_windows_do_not_cross_missing_times(self):
        from watermark.benchmark.domain_neural_v5 import temporal_layout
        a=dict(values=np.ones((90,2)),split=np.zeros(90),sample_index=np.r_[np.arange(45),100+np.arange(45)],entity=np.zeros(90))
        maps=temporal_layout(a,{},np.arange(90));times=a['sample_index'][maps//2];self.assertTrue(np.all(np.diff(times,axis=1)==1))
    def test_unordered_table_is_not_time(self):
        from watermark.benchmark.domain_neural_v5 import temporal_layout
        from watermark.benchmark.common import Incompatible
        with self.assertRaises(Incompatible):temporal_layout(dict(values=np.ones((90,2)),split=np.zeros(90)),{},np.arange(90))
if __name__=='__main__':unittest.main()
