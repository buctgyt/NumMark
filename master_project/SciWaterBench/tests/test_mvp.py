import unittest,tempfile,hashlib,hmac,json
from pathlib import Path
import numpy as np
import scipy.linalg
from owb.common import ROOT,PROJECT
from owb.data import OISSTDatasetAdapter,save_legacy_nc,canonical_grid
from owb.payload import frame,result,evaluate,crc16_ccitt_false
from owb.keys import hash_records,hash_order,derived_key
from owb.methods import PODRef,ScalarMethod,Legacy,dct,quantize
from owb.metrics import distortion,level1,area_weights,subspace,pod_fit,diagnostics
from owb.isolation import isolated_detect
from watermark.embed import embed_file
from watermark.detect import detect_file

class MVPTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(912);self.key=bytes(range(32));self.payload=bytes.fromhex('4f57423200000001')
    def test_crc_known_vector(self):self.assertEqual(crc16_ccitt_false(b'123456789'),0x29B1)
    def test_payload_ecc(self):
        u,c=frame(self.payload);self.assertEqual((len(u),len(c)),(80,240))
        corrupted=c.copy();corrupted[::3]^=1
        d=result(2*corrupted.astype(float)-1);self.assertTrue(d['crc_pass']);self.assertEqual(d['payload_hex'],self.payload.hex())
        self.assertEqual(evaluate(d,self.payload)['payload_BER'],0)
        with self.assertRaises(ValueError):frame(b'bad')
    def test_hash_exact_and_key_derivation(self):
        for domain in [b'OWB-PODREF-v1/perm/',b'OWB-SS-v1/pn/']:
            a=hash_records(self.key,domain,257)
            for i in range(257):self.assertEqual(a[i].tobytes(),hmac.new(self.key,domain+i.to_bytes(4,'big'),hashlib.sha256).digest())
            self.assertEqual(hash_order(a).tolist(),sorted(range(257),key=lambda i:(a[i].tobytes(),i)))
        self.assertEqual(derived_key(self.key,'wrong'),derived_key(self.key,'wrong'))
        self.assertNotEqual(derived_key(self.key,'wrong'),self.key)
    def test_hash_order_equal_prefix_and_duplicate(self):
        a=self.rng.integers(0,256,(1000,32),dtype=np.uint8)
        a[:40,:8]=7;a[40]=a[1];a[41]=a[1]
        expected=sorted(range(len(a)),key=lambda i:(a[i].tobytes(),i))
        self.assertEqual(hash_order(a).tolist(),expected)
    def test_canonicalization_order(self):
        adapter=OISSTDatasetAdapter();x=np.arange(24).reshape(2,3,4);lat=np.array([1,0,-1]);lon=np.array([0,90,180,270]);mask=np.ones((3,4),bool)
        a=adapter.canonicalize(x,lat,lon,mask,['2020-01-01','2020-01-08'])
        b=adapter.canonicalize(x[:,::-1,::-1],lat[::-1],lon[::-1],mask[::-1,::-1],['2020-01-01','2020-01-08'])
        np.testing.assert_array_equal(a.values,b.values)
        from sdeim.data import matlab_vectorize
        np.testing.assert_array_equal(a.values[:,0],matlab_vectorize(x[0]))
    def test_real_mask_and_order(self):
        from sdeim.data import load_ocean_layout
        import netCDF4
        _,idx,lat,lon=load_ocean_layout(ROOT/'data/lsmask.nc')
        with netCDF4.Dataset(ROOT/'data/lsmask.nc') as nc:mask=np.asarray(nc.variables['mask'][0])==1
        self.assertEqual(int(mask.sum()),44219);np.testing.assert_array_equal(idx,np.flatnonzero(mask.ravel()))
        self.assertEqual(mask.shape,(180,360))
    def test_distortion_and_area(self):
        x=np.zeros((3,4));y=np.ones((3,4))*.002
        a=distortion(x,y);self.assertAlmostEqual(a['RMSE'],.002);self.assertAlmostEqual(a['max_abs'],.002)
        w=area_weights(np.array([60,0,-60]),np.arange(3),1)
        np.testing.assert_allclose(w,[.25,.5,.25],atol=1e-12)
        r=level1(x,y,w);self.assertAlmostEqual(r['area_weighted_global_mean_difference'],.002)
    def test_pod_rotation_sign_angles(self):
        u,_=np.linalg.qr(self.rng.normal(size=(50,8)));r,_=np.linalg.qr(self.rng.normal(size=(8,8)))
        for v in [u*np.array([1,-1]*4),u@r]:
            d=subspace(u,v);self.assertLess(d['projection_distance'],1e-14);self.assertLess(d['max_principal_angle_degrees'],3e-6)
        a=np.eye(4)[:,:2];b=np.eye(4)[:,2:];d=subspace(a,b)
        np.testing.assert_allclose(d['principal_angles_degrees'],[90,90]);self.assertAlmostEqual(d['projection_distance'],1)
    def test_cpqr_and_deterministic_diagnostics(self):
        x=self.rng.normal(size=(45,40));test=self.rng.normal(size=(45,57));fit=pod_fit(x,12)
        a,state=diagnostics(fit,test,fit['mean'],count=5)
        from sdeim.sensors import cpqr_sensors
        np.testing.assert_array_equal(a['sensors'],cpqr_sensors(fit['u'],5))
        b,_=diagnostics(fit,test,fit['mean'],count=5)
        self.assertEqual(a,b);self.assertEqual(a['test_weeks'],57);self.assertEqual(a['CPQR_overlap'],5)
        self.assertLess(a['BZ_norm'],1e-12)
    def test_serialization_and_no_inplace_scalar_rerun(self):
        x=self.rng.normal(size=(24,30));original=x.copy()
        for name in ['SS','QIM']:
            m=ScalarMethod(name);cfg={'strength':.001};a=m.embed(x,self.payload,self.key,cfg);b=m.embed(x,self.payload,self.key,cfg)
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(x,original)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'c.npy';np.save(p,a);np.testing.assert_array_equal(np.load(p),a)
            d=m.detect(a,self.key,cfg);self.assertEqual(len(d['coded_bits']),240)
    def test_pod_ref_locked_math(self):
        x=self.rng.normal(size=(40,35));fit=pod_fit(x,16);u=fit['u'];orig=x.copy();cfg={'basis':u,'strength':.02}
        y=PODRef().embed(x,self.payload,self.key,cfg);h=dct(35)
        np.testing.assert_allclose(h.T@h,np.eye(15),atol=3e-15);np.testing.assert_allclose(h.sum(axis=0),0,atol=1e-14)
        np.testing.assert_array_equal(x,orig)
        np.testing.assert_allclose(np.linalg.norm(y-x),np.linalg.norm(u.T@(y-x)@h),atol=1e-13)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'u.npy';np.save(path,u)
            d=PODRef().detect(y,self.key,{'basis_path':str(path),'strength':.02})
            self.assertTrue(d['crc_pass']);self.assertEqual(evaluate(d,self.payload)['payload_BER'],0)
    def test_v1_adapter_regression_and_truth_independence(self):
        x=self.rng.normal(size=(480,52));idx=np.arange(480)
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'src.nc';dst=Path(td)/'out.nc';save_legacy_nc(src,x,idx,20,24)
            embed_file(src,dst,self.key,idx,int.from_bytes(self.payload,'big'),.001,.01)
            import netCDF4
            with netCDF4.Dataset(dst) as nc:reference=np.asarray(nc.variables['sst'][:]).reshape(52,-1).T
            out=Legacy('V1').embed(x,self.payload,self.key,{'strength':.001,'cap':.01})
            np.testing.assert_array_equal(out,reference)
            a=detect_file(dst,self.key,idx,0);b=detect_file(dst,self.key,idx,12345)
            self.assertEqual(a['per_bit_score'],b['per_bit_score'])
    def test_search_selection_uses_only_distortion(self):
        from owb.runner import choose
        records=[{'strength':1,'RMSE':.0009,'max_abs':.009,'detector_score':1e9},
                 {'strength':2,'RMSE':.001,'max_abs':.011},
                 {'strength':3,'RMSE':.00102,'max_abs':.009,'detector_score':0}]
        selected,status=choose(records);self.assertEqual(selected['strength'],3);self.assertEqual(status,'matched')
        self.assertEqual(choose(records[:1])[1],'unmatched')
        self.assertEqual(choose(records[1:2])[1],'infeasible')
    def test_v2_projection_and_no_inplace(self):
        x=self.rng.normal(size=(480,52));orig=x.copy();fit=pod_fit(x,12)
        cfg={'basis':fit['u'],'singular':fit['s'],'indices':np.arange(480),'lat':np.linspace(80,-80,20),'nlon':24,'strength':.001,'cap':.01}
        m=Legacy('SRP-WM');y=m.embed(x,self.payload,self.key,cfg)
        np.testing.assert_array_equal(x,orig)
        d=y-x;self.assertAlmostEqual(np.sqrt(np.mean(d*d)),.001,places=13)
        self.assertLess(np.linalg.norm(fit['u'].T@d),1e-12)
        self.assertLess(np.linalg.norm(d[:,0::2]+d[:,1::2]),1e-12)
        np.testing.assert_array_equal(y,m.embed(x,self.payload,self.key,cfg))
    def test_decode64_versus_frame80(self):
        uncoded,coded=frame(self.payload);bad=coded.copy();bad[64*3:65*3]^=1
        d=result(2*bad.astype(float)-1);e=evaluate(d,self.payload)
        self.assertEqual(e['payload_BER'],0);self.assertEqual(e['frame_BER'],1/80);self.assertFalse(d['crc_pass'])
    def test_native_and_python_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);candidate=td/'candidate.npy';np.save(candidate,np.zeros((20,20)))
            forbidden=td/'secret.npy';np.save(forbidden,np.ones(4))
            for kind in ['python','native']:
                # Use valid NetCDF: without the guard this open MUST succeed,
                # so a format error cannot masquerade as denied access.
                probe_file=forbidden
                if kind=='native':
                    import netCDF4
                    probe_file=td/'forbidden.nc'
                    with netCDF4.Dataset(probe_file,'w') as nc:
                        nc.createDimension('x',1);nc.createVariable('x','f8',('x',))[:]=[1.]
                d=isolated_detect('SS',candidate,self.key,{},td/'audit',kind,
                    {'audit_probe':kind,'forbidden_path':str(probe_file)})
                self.assertTrue(d['blocked'])
    def test_semi_blind_allowlisted_sidecar(self):
        x=self.rng.normal(size=(40,35));u=pod_fit(x,16)['u'];y=PODRef().embed(x,self.payload,self.key,{'basis':u,'strength':.02})
        with tempfile.TemporaryDirectory() as td:
            td=Path(td);p=td/'candidate.npy';basis=td/'u.npy';np.save(p,y);np.save(basis,u)
            d=isolated_detect('POD-REF',p,self.key,{'basis_path':str(basis),'strength':.02},td/'audit','pod')
            self.assertTrue(d['crc_pass']);self.assertEqual(evaluate(d,self.payload)['coded_BER'],0)

if __name__=='__main__':unittest.main()
