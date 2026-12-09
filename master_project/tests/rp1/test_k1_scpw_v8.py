import hashlib,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/rp1'))
from k1_scpw_adapter_v8 import Objective,matches,embed,extract,native,optimize
class SCPWAdapter(unittest.TestCase):
 def test_exact_accelerated_binary_and_hash_positions(self):
  rng=np.random.default_rng(89);key=hashlib.sha256(b'test').digest();pk=17
  values=np.r_[0.,.5,.125,19.1875,1.,2.,512.,2**52,np.nextafter(0.,1.),rng.uniform(.01,2000,1000)]
  for k in [1,3]:
   hs=np.frombuffer(b''.join(hashlib.sha256(key+native._pk_token(pk,j+1)).digest() for j in range(k)),np.uint8)
   for v in range(2**k):
    target=np.array([(v>>j)&1 for j in range(k)],np.uint8)
    want=[np.array_equal(native.potential(x,key,pk,k,'digits_only'),target) for x in values]
    np.testing.assert_array_equal(matches(values,hs,target),want)
 def test_fitness_and_GA_match_reference_objective(self):
  x=np.round(np.random.default_rng(1).uniform(20,40,40),4);ids=np.arange(1,41);msg=np.array([0,1,0,1,1,0,0],np.uint8)
  for divisor in [1,3]:
   cfg=native.Config(bits_per_group=3,selection_divisor=divisor,population=6,generations=2,binary_mode='digits_only')
   obj=Objective(x,ids,msg,cfg)
   for text in [b'a',b'b',b'c']:
    key=hashlib.sha256(text).digest();self.assertAlmostEqual(obj.score(key),native.fitness(x,ids,msg,key,cfg),places=15)
   key,diag=optimize(x,ids,msg,cfg,hashlib.sha256(b'root').digest())
   self.assertAlmostEqual(-diag['best_objective'],native.fitness(x,ids,msg,key,cfg),places=15)
 def test_saved_carrier_native_extraction_and_incomplete_record(self):
  rng=np.random.default_rng(2);x=np.round(rng.uniform(60,70,50),4);y=rng.uniform(20,40,50);ids=np.arange(1,51)
  key=hashlib.sha256(b'test').digest();msg=np.array([0,1,0,1,1,0,0],np.uint8)
  cfg=native.Config(bits_per_group=3,sigma_r=.01,binary_mode='digits_only',sampling_limit=256)
  out,side,diag=embed(x,y,ids,msg,cfg,key)
  self.assertEqual(extract(out,ids,side),native.extract(out,ids,side))
  groups=native.grouping(ids,key,len(msg),cfg)
  for i in range(len(x)):
   if int(ids[i]) not in diag['failed_primary_keys']:
    np.testing.assert_array_equal(native.potential(out[i],key,int(ids[i]),len(msg[groups[i]*3:(groups[i]+1)*3]),'digits_only'),msg[groups[i]*3:(groups[i]+1)*3])
  self.assertNotIn('message',side);self.assertNotIn('original',side)
if __name__=='__main__':unittest.main()
