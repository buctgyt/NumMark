import inspect,unittest
import numpy as np
from farfoura_rowwise_v2 import layout,embed,extract,encode_tick,decode_tick
class Tests(unittest.TestCase):
 def setUp(self):
  self.ids=[f'synthetic/{i}' for i in range(4096)];self.cols=['a','b','c','d','e','f'];self.key=b'synthetic-key'
  self.payload=bytes.fromhex('0755701c4408ac04');self.q=np.ones(6)
  self.x=np.full((4096,6),201.,float)
  for i,j,g,p in layout(self.ids,self.cols,self.key):self.x[i,j]=(-400 if i%2 else 300)+max(1,min(p,98))
 def test_roundtrip_and_one_column(self):
  y,s,d=embed(self.x,self.ids,self.cols,self.key,self.payload,self.q)
  n=extract(y,self.ids,self.cols,self.key,self.q,s)
  self.assertEqual(n['bits'],np.unpackbits(np.frombuffer(self.payload,np.uint8)).tolist())
  self.assertTrue(np.all((y!=self.x).sum(1)<=1));self.assertLessEqual(d['eligible_records'],4096)
  self.assertTrue(np.all(abs(y-self.x)<=10))
 def test_literal_modulo_selection(self):
  for gamma in [1,3,5]:
   pos=layout(self.ids,self.cols,self.key,gamma)
   import hashlib
   for i,j,g,p in pos:
    h=int.from_bytes(hashlib.sha256(self.key+self.ids[i].encode()).digest(),'big')
    self.assertEqual(h%gamma,0);self.assertEqual((j,g,p),(h%6,h%64,h%100))
  with self.assertRaises(ValueError):layout(self.ids,self.cols,self.key,6)
 def test_algebra(self):
  for value in range(-400,400):
   for p in [0,1,25,50,75,99]:
    for bit in [0,1]:
     new=encode_tick(value,p,bit)
     if value//100==new//100:self.assertEqual(decode_tick(new,p),(bit,value))
 def test_deletion_reorder_empty(self):
  y,s,d=embed(self.x,self.ids,self.cols,self.key,self.payload,self.q)
  keep=np.arange(0,len(y),3)[::-1];n=extract(y[keep],[self.ids[i] for i in keep],self.cols,self.key,self.q,s)
  truth=np.unpackbits(np.frombuffer(self.payload,np.uint8))
  self.assertTrue(all(b==-1 or b==truth[i] for i,b in enumerate(n['bits'])))
  empty=extract(np.empty((0,6)),[],self.cols,self.key,self.q,s);self.assertEqual(empty['bits'],[-1]*64)
 def test_truth_independence_and_eligibility(self):
  y,s,d=embed(self.x,self.ids,self.cols,self.key,self.payload,self.q)
  _,ss,_=embed(self.x,self.ids,self.cols,self.key,bytes(8),self.q)
  self.assertEqual(s,ss);self.assertNotIn('payload',inspect.signature(extract).parameters)
  self.assertNotIn('original',inspect.signature(extract).parameters)
 def test_no_vote_and_paper_tie(self):
  pos=layout(self.ids,self.cols,self.key);pairs={}
  for r in pos:pairs.setdefault(int(r[2]),[]).append(r)
  g,rs=next((g,rs[:2]) for g,rs in pairs.items() if len(rs)>=2)
  ids=[self.ids[r[0]] for r in rs];x=np.full((2,6),201.)
  for k,(_,j,_,p) in enumerate(rs):x[k,j]=300+max(1,min(p,98))
  y,s,_=embed(x,ids,self.cols,self.key,bytes(8),self.q)
  j,p=int(rs[1][1]),int(rs[1][3]);y[1,j]=encode_tick(x[1,j],p,1)
  n=extract(y,ids,self.cols,self.key,self.q,s);self.assertEqual(n['bits'][g],0);self.assertEqual(n['observed_ties'],1);self.assertEqual(n['missing_bits'],63)
 def test_invalid_ids(self):
  with self.assertRaises(ValueError):layout(['a','a'],self.cols,self.key)
if __name__=='__main__':unittest.main()
