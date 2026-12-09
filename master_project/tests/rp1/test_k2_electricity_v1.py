import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
from k2_electricity_adapter_v1 import training_windows,recursive_forecast,reference_forecasts
from run_k2_baselines_v1 import fit_pooled
class ProtocolChecks(unittest.TestCase):
 def test_window_alignment_and_no_future(self):
  a=np.array([[1.,2,4,8,16],[3,6,12,24,48]])
  x,y,s=training_windows(a,2)
  np.testing.assert_allclose(x[:3],np.array([[2,1],[4,2],[8,4]])/6.2)
  np.testing.assert_allclose(y[:3],np.array([4,8,16])/6.2)
  np.testing.assert_allclose(x[3:],x[:3]);np.testing.assert_allclose(y[3:],y[:3])
 def test_zero_scale_and_labels(self):
  x,y,s=training_windows(np.zeros((2,8)),3)
  np.testing.assert_array_equal(s,[1,1]);self.assertFalse(np.any(x));self.assertFalse(np.any(y))
 def test_recursive_feedback(self):
  context=np.array([[1.,2,3],[2.,4,6]])
  pred,trace=recursive_forecast(lambda x:2*x[:,0],context,np.array([1.,2.]),4)
  np.testing.assert_allclose(pred,[[6,12,24,48],[12,24,48,96]])
  np.testing.assert_allclose(trace[1,:,0],pred[:,0]/[1,2]);np.testing.assert_allclose(trace[1,:,1:],trace[0,:,:-1])
 def test_reference_multistep(self):
  train=np.arange(2*200,dtype=float).reshape(2,200)
  p=reference_forecasts(train,168)
  np.testing.assert_array_equal(p['persistence'][:,20],train[:,-1])
  np.testing.assert_array_equal(p['seasonal_24'][:,:24],train[:,-24:])
  np.testing.assert_array_equal(p['seasonal_24'][:,24:48],train[:,-24:])
  np.testing.assert_array_equal(p['seasonal_168'],train[:,-168:])
 def test_qr_matches_direct_least_squares(self):
  rng=np.random.default_rng(11);train=rng.uniform(0.2,4,(4,120))
  x,y,_=training_windows(train,6)
  beta,_,meta=fit_pooled(train,6)
  direct=np.linalg.lstsq(x,y,rcond=1e-12)[0]
  np.testing.assert_allclose(beta,direct,atol=1e-12,rtol=1e-12);self.assertEqual(meta['training_windows'],len(y))
if __name__=='__main__':unittest.main()
