"""Synthetic attack invariants and receiver contract checks (no dataset runs)."""
import unittest
from robustness_single_config_v1 import *
class Protocol(unittest.TestCase):
 def setUp(self):
  self.x=np.arange(40,dtype=float).reshape(10,4)+0.37
  self.d=dict(shape=(10,4),sd=np.array([1.,2.,3.,4.]),mask=np.tile([True,False,True,False],(10,1)),random_axis=0,temporal_axis=0,spatial=False)
  self.plans=attack_plan(self.d,'synthetic');self.noise=noise_field((10,4),'synthetic')
 def test_deletion_nested_and_actual(self):
  p=[v for v in self.plans if v['kind']=='delete_random'];previous=set(range(10))
  for v in p:
   current=set(v['rows']);self.assertTrue(current<=previous);previous=current
   y=apply_attack(self.x,self.d,v,self.noise);np.testing.assert_array_equal(y,self.x[v['rows']]);self.assertEqual(v['actual_retained_fraction'],len(current)/10)
 def test_noise_common_and_immutable(self):
  p=[v for v in self.plans if v['kind']=='noise'];mask=self.d['mask'];scale=np.broadcast_to(self.d['sd'],self.x.shape)
  for v in p:
   y=apply_attack(self.x,self.d,v,self.noise);np.testing.assert_array_equal(y[~mask],self.x[~mask]);np.testing.assert_allclose((y-self.x)[mask],v['level']*scale[mask]*self.noise[mask],atol=1e-14)
  np.testing.assert_array_equal(self.noise,noise_field((10,4),'synthetic'))
 def test_rounding_and_centered_crop(self):
  p=next(v for v in self.plans if v['kind']=='quantization' and v['level']==.1);y=apply_attack(self.x,self.d,p,self.noise)
  np.testing.assert_allclose(y[:,0],np.round(self.x[:,0],1));np.testing.assert_array_equal(y[:,1],self.x[:,1])
  p=next(v for v in self.plans if v['kind']=='crop_time' and v['level']==.5);self.assertEqual(p['rows'],[2,3,4,5,6])
 def test_erasures_fixed_denominator(self):
  from benchmark_contract_v1 import score_information_bits
  bits=np.unpackbits(np.frombuffer(payload(32),np.uint8)).astype(int);bits[0]=-1;bits[1]^=1
  r=score_information_bits(bits,payload(32));self.assertEqual(r['errors'],2);self.assertEqual(r['ber'],2/32)
 def test_spatial_uses_coordinates_not_sensor_index(self):
  d=dict(shape=(2,4),sd=np.ones(4),mask=np.ones((2,4),bool),random_axis=1,temporal_axis=0,spatial=True,grid_rows=np.array([0,4,5,9]),grid_cols=np.array([0,4,5,9]),spatial_height=10,spatial_width=10)
  p=next(v for v in attack_plan(d,'spatial') if v['kind']=='crop_space' and v['level']==.1)
  self.assertEqual(p['cols'],[1,2]);self.assertEqual(p['actual_retained_fraction'],.5)
 def test_native_decoder_receives_no_truth(self):
  import inspect
  self.assertEqual(list(inspect.signature(receiver).parameters),['row','data','y','plan','side'])
  source=inspect.getsource(receiver);self.assertNotIn('payload(',source);self.assertNotIn('saved_carrier(',source)
  self.assertNotIn("load(",source)
 def test_native_qim_synthetic_attack(self):
  from k1_qim_grouped_v2 import qim_embed,qim_extract
  ids=np.array([f'synthetic/{i}' for i in range(256)]);x=np.linspace(0,10,256)[:,None];q=np.array([.05])
  original=np.unpackbits(np.frombuffer(payload(64),np.uint8))
  y=qim_embed(x,ids,['x'],key(),payload(64),q,'synthetic')
  np.testing.assert_array_equal(qim_extract(y,ids,['x'],key(),q,'synthetic'),original)
  attacked=y+1e-6*noise_field(y.shape,'synthetic_native')
  np.testing.assert_array_equal(qim_extract(attacked,ids,['x'],key(),q,'synthetic'),original)
if __name__=='__main__':unittest.main()
