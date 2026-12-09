import unittest, hashlib, json, tempfile
from pathlib import Path
import numpy as np
from .method import partitions, tail, smooth, optimize, threshold, detect, verify

P={'mesh_initial':.5,'mesh_expand':2.,'mesh_contract':.5,'mesh_cap':1.,'max_sweeps':30,
   'mesh_tolerance':1e-4,'improvement_tolerance':1e-12,'alpha_f':8.}

class Tests(unittest.TestCase):
    def test_partition_source_formula(self):
        pk=np.array([[0,1,2],[3,4,5]]);key=b'key'
        expected=[int.from_bytes(hashlib.sha256(key+hashlib.sha256(r.astype('>u4').tobytes()+key).digest()).digest(),'big')%7 for r in pk]
        self.assertEqual(partitions(pk,key,7).tolist(),expected)
    def test_unique_pk(self):
        with self.assertRaises(ValueError):partitions(np.zeros((2,3)),b'key',2)
    def test_dynamic_tail(self):
        x=np.array([-2.,0.,1.,3.]);self.assertEqual(tail(x,.75),.25)
        self.assertEqual(tail(x+100,.75),tail(x,.75))
    def test_sigmoid_stability(self):
        self.assertTrue(np.isfinite(smooth(np.array([-1e6,0.,1e6]),.75,8)))
    def test_solver_box_and_determinism(self):
        x=np.array([-2.,-1.,0.,.1,1.,3.]);keep=x.copy()
        a,l=optimize(x,np.full(6,-.4),np.full(6,.4),1,P,.75)
        b,_=optimize(x,np.full(6,-.4),np.full(6,.4),1,P,.75)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(x,keep)
        self.assertLessEqual(float(np.max(abs(a-x))),.4+1e-12)
        self.assertGreaterEqual(l['objective_final_signed'],l['objective_initial_signed'])
    def test_threshold_gaussian(self):
        t,f=threshold([.1,.2,.3],[.7,.8,.9]);self.assertAlmostEqual(t,.5)
        self.assertLess(f['risk'],.001)
    def test_threshold_degenerate_and_empty(self):
        t,_=threshold([.2,.2],[.8,.8]);self.assertTrue(0<=t<=1)
        with self.assertRaises(ValueError):threshold([], [.8])
    def test_recovery_no_fitting_and_order(self):
        pk=np.array([[i,0,0] for i in range(40)]);x=np.linspace(-2,3,40)
        side={'m':4,'minimum':1,'c':.75,'T_star':.25,'payload_length':2}
        import unittest.mock as mock
        with mock.patch('shehab_v081.method.threshold',side_effect=AssertionError('must not fit')):
            a=detect(pk,x,b'key',side);b=detect(pk[::-1],x[::-1],b'key',side)
        self.assertEqual(a,b)
    def test_erasure_reject(self):
        self.assertFalse(verify({'bits':[1,None]},[1,0])['accept'])
    def test_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'table.npz';x=np.array([-1.,0.,.1,10.])
            np.savez(p,values=x);np.testing.assert_array_equal(np.load(p)['values'],x)
            side={'T_star':.2345};self.assertEqual(json.loads(json.dumps(side)),side)

if __name__=='__main__':unittest.main()
