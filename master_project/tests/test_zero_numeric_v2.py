import unittest
import numpy as np
from src.watermark.benchmark import zero_numeric_v2 as z
class Tests(unittest.TestCase):
 def setUp(self):
  self.x=np.random.default_rng(31).normal(size=(128,4));self.ids=np.array([str(i) for i in range(128)]);self.cols=list('abcd');self.key=b'test-key';self.msg=np.unpackbits(np.frombuffer(b'ID01',np.uint8))
 def test_paper_voting_example(self):
  g=[[(1,15.),(2,2.),(3,2.),(4,.05)],[(1,.01),(2,68.7),(3,.15)],[(1,4.5),(2,2.5),(3,4.)]]
  b,a=z.vote(g);self.assertEqual(a,3);self.assertEqual(b.tolist(),[0,0,1]);self.assertEqual((b^np.array([1,1,0])).tolist(),[1,1,1])
 def test_kh_counts_and_collision(self):
  f=z.kh_features(np.array([[12.,21.],[-3.,0.]]));self.assertEqual(f['digit_total'],6);self.assertEqual(f['digits'],{'0':1,'1':2,'2':2,'3':1})
  self.assertEqual(f,z.kh_features(np.array([[21.,12.],[-3.,0.]])))
 def test_register_reorder_roundtrip_no_mutation(self):
  before=self.x.copy()
  for n in [z.KH,z.CX]:
   c=z.register(n,self.x,self.ids,self.key,'owner','time',self.cols,self.msg)
   r=z.verify(self.x[::-1],self.ids[::-1],self.key,c,c['certificate_sha256'],self.cols,self.msg)
   self.assertTrue(r['accepted']);np.testing.assert_array_equal(before,self.x)
 def test_cert_binding(self):
  for n in [z.KH,z.CX]:
   c=z.register(n,self.x,self.ids,self.key,'owner','time',self.cols,self.msg);h=c['certificate_sha256'];c['owner']='forged';c['certificate_sha256']=z.hash_json({k:v for k,v in c.items() if k!='certificate_sha256'})
   self.assertFalse(z.verify(self.x,self.ids,self.key,c,h,self.cols,self.msg)['accepted'])
 def test_empty_group_not_synthetic_success(self):
  b,d=z.cx_features(self.x[:2],self.ids[:2],self.cols,self.key,32);self.assertGreater(d['empty_groups'],0);self.assertEqual(len(b),32)
if __name__=='__main__':unittest.main()
