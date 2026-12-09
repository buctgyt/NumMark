import ast,hashlib,math,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lombscargle
import expanded_methods_v5 as e


class Methods(unittest.TestCase):
    def test_b2_author_detector_agreement(self):
        source=Path(__file__).resolve().parents[2]/'results/rp1_research_expansion_v4/sources/b2mark/experiments/detectability/watermarking_schemes/B2Mark_synthetic.py'
        tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='B2MarkWatermarkDetection')
        scope=dict(np=np,pd=pd,hashlib=hashlib,math=math)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
        key=b'test';coords=np.array([[-5.,190.5],[0.,150.5],[25.5,250.5]])
        x=np.linspace(-2.,34.,36).reshape(3,12);y=e.b2_embed(x,coords,key,100,1,[-3.,45.])
        detector=scope['B2MarkWatermarkDetection']('sst',key.hex(),k=100,g=1,seed=e.seed(key,'B2/domains'),columns_of_interest=['lat','lon'],watermarked_column='sst')
        np.random.seed(detector.seed);detector.generate_segments(-3.,45.)
        frame=pd.DataFrame(dict(lat=np.repeat(coords[:,0],12),lon=np.repeat(coords[:,1],12),sst=y.ravel()))
        hit,n=detector.detect_watermark(frame)
        self.assertEqual(hit/n,e.b2_score(y,coords,key,100,1,[-3.,45.])['score'])
        self.assertEqual(hit,n)
        self.assertTrue(np.array_equal(x,np.linspace(-2.,34.,36).reshape(3,12)))

    def test_pkf_author_embedding_formula_and_projection(self):
        x=np.random.default_rng(5).normal(20,3,(100,12));key=b'test';p=e.pkf_parameters(key,.05)
        ref=x.reshape(-1,2);signal=.1*np.sin(2*np.pi*p['theta']*np.floor(ref@p['px']/.05)/1000)
        expected=(ref+signal[:,None]*p['py']).reshape(x.shape)
        y,log=e.pkf_embed(x,key,.1,.05)
        np.testing.assert_array_equal(y,expected);self.assertEqual(log['projection_bin_changes'],0)
        np.testing.assert_allclose(y.reshape(-1,2)@p['px'],ref@p['px'],atol=1e-13,rtol=0)
        shuffled=y.reshape(-1,2)[::-1].reshape(y.shape)
        self.assertAlmostEqual(e.pkf_score(y,key,.05)['score'],e.pkf_score(shuffled,key,.05)['score'],places=12)
        bins,inv=np.unique(np.floor((y.reshape(-1,2)@p['px'])/.05),return_inverse=True)
        values=np.bincount(inv,weights=y.reshape(-1,2)@p['py'])/np.bincount(inv)
        t=(bins-bins.min())/1000
        independent=float(np.asarray(lombscargle(t,values,np.array([2*np.pi*p['theta']]),floating_mean=True)).ravel()[0])
        self.assertAlmostEqual(independent,e.pkf_score(y,key,.05)['score'],places=11)


if __name__=='__main__':unittest.main()
