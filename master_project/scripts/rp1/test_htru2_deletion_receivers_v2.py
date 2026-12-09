"""Synthetic full-input equivalence, erasure and persistent-ID tests."""
import unittest
import numpy as np
from robustness_single_config_v1 import key,payload
from htru2_deletion_receivers_v2 import extract,METHODS
from k1_remaining_adapters_v7 import embed,extract as old_extract

class Receivers(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  n=256;p=6;ids=np.array([f'synthetic/{i:05d}' for i in range(n)])
  x=np.random.default_rng(4001).integers(-100,101,(n,p)).astype(float);sd=np.ones(p);q=np.ones(p)
  cls.items={}
  for m in METHODS:
   y,_,side,_=embed(m,x,ids,key(),payload(64),q,sd,.01,{})
   cls.items[m]=(y,ids,side,dict(canonical_public_ids=ids.tolist(),columns=[str(j) for j in range(p)]),q,sd)
 def test_full_input_equals_frozen_native(self):
  for m,(y,ids,side,ident,q,sd) in self.items.items():
   with self.subTest(method=m):
    expected=old_extract(m,y,ids,key(),q,sd,.01,side)['bits'];got=extract(m,y,ids,key(),q,side,ident)
    np.testing.assert_array_equal(got['bits'],expected)
 def test_numeric_changes_equal_frozen_native(self):
  for m,(y,ids,side,ident,q,sd) in self.items.items():
   with self.subTest(method=m):
    changed=y.copy();changed[::7,0]+=2
    np.testing.assert_array_equal(extract(m,changed,ids,key(),q,side,ident)['bits'],old_extract(m,changed,ids,key(),q,sd,.01,side)['bits'])
 def test_survivor_order_invariant(self):
  for m,(y,ids,side,ident,q,sd) in self.items.items():
   with self.subTest(method=m):
    keep=np.arange(1,len(ids),3)
    a=extract(m,y[keep],ids[keep],key(),q,side,ident);b=extract(m,y[keep[::-1]],ids[keep[::-1]],key(),q,side,ident)
    np.testing.assert_array_equal(a['votes'],b['votes'])
 def test_empty_is_64_erasures(self):
  for m,(y,ids,side,ident,q,sd) in self.items.items():
   with self.subTest(method=m):np.testing.assert_array_equal(extract(m,y[:0],ids[:0],key(),q,side,ident)['bits'],[-1]*64)
 def test_missing_square_does_not_use_new_neighbour(self):
  from watermark.literature_v9 import logistic_order
  m=METHODS[-1];y,ids,side,ident,q,sd=self.items[m];order=logistic_order(side['rows'],key());keep=order[::2]
  got=extract(m,y[keep],ids[keep],key(),q,side,ident)
  self.assertEqual(got['diagnostics']['complete_row_pairs'],0);self.assertEqual(got['bits'],[-1]*64)
 def test_reject_unknown_or_duplicate_ids(self):
  for m,(y,ids,side,ident,q,sd) in self.items.items():
   with self.subTest(method=m):
    with self.assertRaises(ValueError):extract(m,y[:2],['unknown','another'],key(),q,side,ident)
    with self.assertRaises(ValueError):extract(m,y[:2],[ids[0],ids[0]],key(),q,side,ident)
 def test_receiver_has_no_message_argument(self):
  import inspect
  args=inspect.signature(extract).parameters;self.assertEqual(list(args),['method','received','received_ids','key','quantum','side','identity'])
if __name__=='__main__':unittest.main()
