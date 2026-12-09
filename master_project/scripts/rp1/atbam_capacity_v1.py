"""ATBaM square binary-message extension of the frozen numerical adaptation.
Paper pp. 265–267: Nw enters the hash; length=Nw*Nw; native ties return one.
The SHA256 encoding, signed lattice, selected attribute and five rounds stay fixed.
"""
import math
import numpy as np
from watermark.benchmark.image_payload_v2 import ImageMessage,ATBAM,hash_parts

def arnold(values,inverse=False,rounds=5):
 values=np.asarray(values);n=math.isqrt(values.size)
 if n*n!=values.size or n<3:raise ValueError('ATBaM requires a square message, order >=3')
 a=values.reshape(n,n).copy();r,c=np.indices((n,n))
 rr,cc=((2*r-c)%n,(-r+c)%n) if inverse else ((r+c)%n,(r+2*c)%n)
 for _ in range(rounds):
  b=np.empty_like(a);b[rr,cc]=a;a=b
 return a.ravel()

class ATBaMCapacity(ImageMessage):
 def __init__(self,ids,length):
  n=math.isqrt(length)
  if length not in [16,64,256,1024] or n*n!=length:raise ValueError('Unregistered square length')
  super().__init__(ATBAM,ids,fixed_column=0,gamma=1,epsilon=3,arnold_rounds=5)
  self.information_bits=length;self.order=n;self.p.update(message_shape=[n,n],information_bits=length)
 def positions(self,x,key):
  a=self._array(x)
  if a.shape[1]!=1:raise ValueError('One predeclared candidate attribute required')
  selected=[(i,hash_parts(rid,key,self.order)) for i,rid in enumerate(self.ids) if hash_parts(key,rid)%self.p['gamma']==0]
  ii=np.array([i for i,h in selected],int);hh=[h for i,h in selected]
  return ii,np.zeros(len(ii),int),np.array([h%self.p['epsilon'] for h in hh],int),np.array([h%self.information_bits for h in hh],int)
 def embed(self,x,key,payload):
  a=self._array(x);bits=np.unpackbits(np.frombuffer(payload,np.uint8))
  if len(bits)!=self.information_bits:raise ValueError('Registered message length mismatch')
  bits=arnold(bits,rounds=self.p['arnold_rounds']);ii,jj,bb,kk=self.positions(a,key);y=a.copy()
  y[ii,jj]=(a[ii,jj]&~(1<<bb))|(bits[kk].astype(np.int64)<<bb);counts=np.bincount(kk,minlength=self.information_bits)
  return y.astype(float),{},dict(selected_cells=len(ii),votes_per_message_position=counts.tolist(),uncovered_message_positions=int((counts==0).sum()),parameters=self.p,original_information_bits=self.information_bits)
 def detect(self,x,key,side):
  if side:raise ValueError('ATBaM requires no value side information')
  a=self._array(x);ii,jj,bb,kk=self.positions(a,key);votes=np.zeros((self.information_bits,2),np.int64)
  np.add.at(votes,(kk,(a[ii,jj]>>bb)&1),1)
  evidence=np.where(votes[:,0]>votes[:,1],0,np.where(votes[:,1]>votes[:,0],1,-1));native=(votes[:,1]>=votes[:,0]).astype(int)
  vv=np.stack([arnold(votes[:,j],inverse=True,rounds=self.p['arnold_rounds']) for j in [0,1]],1)
  return dict(bits=arnold(evidence,inverse=True,rounds=self.p['arnold_rounds']).tolist(),paper_bits=arnold(native,inverse=True,rounds=self.p['arnold_rounds']).tolist(),votes_zero_one=vv.tolist(),votes_per_bit=vv.sum(1).tolist(),paper_tie_policy='one')
