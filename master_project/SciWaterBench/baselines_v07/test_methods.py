import unittest,hashlib,hmac,tempfile
from pathlib import Path
import numpy as np
from .methods import AK,TemporalDWT,haar,inverse,dw_hash,mapping,coset,matched_noise
from owb.payload import frame

class AKTests(unittest.TestCase):
    def setUp(self):
        self.key=bytes(range(32));self.x=np.random.default_rng(17).integers(-180,3500,(200,200),dtype=np.int16)
        self.cfg={'lat_index':list(range(200)),'lon_index':[3]*200,'time_start':0,'gamma':5,'xi':1,'alpha':1e-6};self.a=AK()
    def test_01_hash_exact_python(self):
        d,m=self.a.prepare(self.x,self.key,self.cfg)
        for p,t in [(0,0),(0,199),(5,29),(199,199)]:
            pk=t.to_bytes(4,'big')+p.to_bytes(4,'big')+(3).to_bytes(4,'big');h=hashlib.sha256(self.key+pk).digest()
            self.assertEqual(d[p*200+t].tobytes(),hashlib.sha256(self.key+h).digest());self.assertEqual(m[p*200+t],h[-1]&1)
    def test_02_single_attribute_and_bit_change(self):
        y=self.a.embed(self.x,None,self.key,self.cfg);self.assertLessEqual(np.max(np.abs(y.astype(int)-self.x)),1)
    def test_03_original_negative(self):self.assertFalse(self.a.detect(self.x,self.key,self.cfg)['native_accept'])
    def test_04_positive(self):
        d=self.a.detect(self.a.embed(self.x,None,self.key,self.cfg),self.key,self.cfg);self.assertTrue(d['native_accept']);self.assertEqual(d['n'],d['m'])
    def test_05_wrong_key(self):self.assertFalse(self.a.detect(self.a.embed(self.x,None,self.key,self.cfg),bytes(range(1,33)),self.cfg)['native_accept'])
    def test_06_deterministic(self):np.testing.assert_array_equal(self.a.embed(self.x,None,self.key,self.cfg),self.a.embed(self.x,None,self.key,self.cfg))
    def test_07_no_inplace(self):
        saved=self.x.copy();self.a.embed(self.x,None,self.key,self.cfg);np.testing.assert_array_equal(self.x,saved)
    def test_08_sign_and_missing(self):
        y=self.a.embed(self.x,None,self.key,self.cfg);np.testing.assert_array_equal(y<0,self.x<0)
        self.x[0,0]=32767
        with self.assertRaises(ValueError):self.a.embed(self.x,None,self.key,self.cfg)
    def test_09_sign_bit_forbidden(self):
        with self.assertRaises(ValueError):self.a.embed(self.x,None,self.key,{**self.cfg,'xi':16})
    def test_10_payload_forbidden(self):
        with self.assertRaises(ValueError):self.a.embed(self.x,b'12345678',self.key,self.cfg)
    def test_11_serialization(self):
        y=self.a.embed(self.x,None,self.key,self.cfg)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'packed.npy';np.save(p,y);r=np.load(p);np.testing.assert_array_equal(r,y)
            self.assertEqual(self.a.detect(r,self.key,self.cfg),self.a.detect(y,self.key,self.cfg))
    def test_12_tuple_selection_exact(self):
        dig,mark=self.a.prepare(self.x,self.key,self.cfg);y=self.a.embed_prepared(self.x,(dig,mark),self.cfg)[0]
        for i in range(400):
            v=int(self.x.ravel()[i]);f=int.from_bytes(dig[i].tobytes(),'big');expect=(v&~1)|int(mark[i]) if f%5==0 else v
            self.assertEqual(y.ravel()[i],expect)
    def test_13_illegal_input(self):
        self.x[0,0]=-501
        with self.assertRaises(ValueError):self.a.embed(self.x,None,self.key,self.cfg)

class DWTTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(4).normal(size=(500,67));self.key=bytes(range(32));self.payload=b'OWBv0701';self.cfg={'delta':.0035};self.m=TemporalDWT()
    def test_forward_inverse_energy(self):
        p=haar(self.x);np.testing.assert_allclose(inverse(p),self.x,atol=2e-15)
        self.assertAlmostEqual(sum(np.sum(a*a) for a in p),np.sum(self.x*self.x),places=9)
    def test_known_bits_crc(self):
        y=self.m.embed(self.x,self.payload,self.key,self.cfg);d=self.m.detect(y,self.key,self.cfg);_,b=frame(self.payload)
        np.testing.assert_array_equal(d['coded_bits'],b);self.assertTrue(d['crc_pass']);self.assertEqual(d['payload_hex'],self.payload.hex())
    def test_wrong_key_negative(self):
        y=self.m.embed(self.x,self.payload,self.key,self.cfg);d=self.m.detect(y,bytes(range(1,33)),self.cfg);self.assertFalse(d['native_accept'])
    def test_determinism_no_inplace(self):
        orig=self.x.copy();a=self.m.embed(self.x,self.payload,self.key,self.cfg);b=self.m.embed(self.x,self.payload,self.key,self.cfg)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(self.x,orig)
    def test_boundary(self):
        y=self.m.embed(self.x,self.payload,self.key,self.cfg);np.testing.assert_array_equal(y[:,-3:],self.x[:,-3:])
    def test_ordering_and_hash(self):
        for domain in [b'OWB-TDWTQIM-v0.7/perm/',b'OWB-TDWTQIM-v0.7/dither/']:
            a=dw_hash(self.key,domain,300)
            for i in range(300):self.assertEqual(a[i].tobytes(),hmac.new(self.key,domain+i.to_bytes(8,'big'),hashlib.sha256).digest())
        slot,u=mapping(self.key,300);order=sorted(range(300),key=lambda i:hmac.new(self.key,b'OWB-TDWTQIM-v0.7/perm/'+i.to_bytes(8,'big'),hashlib.sha256).digest())
        np.testing.assert_array_equal(slot[order],np.arange(300)%240)
    def test_qim_tie_negative(self):
        np.testing.assert_array_equal(coset(np.array([-1.,1.]),np.zeros(2),1.,0),[0.,2.])
    def test_serialization(self):
        y=self.m.embed(self.x,self.payload,self.key,self.cfg)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npy';np.save(p,y);np.testing.assert_array_equal(np.load(p),y);self.assertTrue(self.m.detect(np.load(p),self.key,self.cfg)['crc_pass'])

class NoiseTests(unittest.TestCase):
    def setUp(self):self.x=np.ones((300,500))
    def test_seed_reproducible(self):np.testing.assert_array_equal(matched_noise(self.x,123)[0],matched_noise(self.x,123)[0])
    def test_mean_budget_max_no_inplace(self):
        y,m=matched_noise(self.x,123);d=y-self.x
        self.assertLess(abs(d.mean()),1e-5);self.assertAlmostEqual(np.sqrt(np.mean(d*d)),.001,places=13)
        self.assertLess(np.max(np.abs(d)),.01);np.testing.assert_array_equal(self.x,np.ones_like(self.x))
    def test_independent_streams(self):
        seeds=np.random.SeedSequence(2026092706).spawn(5);ys=[matched_noise(self.x,s)[0] for s in seeds]
        self.assertTrue(all(not np.array_equal(ys[0],y) for y in ys[1:]))
    def test_mask_scatter(self):
        mask=np.array([[True,False],[False,True]]);grid=np.full((2,2,4),32767.)
        grid[mask]=1.;values=grid[mask].copy();y,_=matched_noise(values,3);grid[mask]=y
        self.assertTrue(np.all(grid[~mask]==32767.))

if __name__=='__main__':unittest.main()
