"""Variable-length panel adapters; 64-bit equivalence to frozen v1 required.
All arrays are entity x time. No extractor accepts message truth or original values.
"""
from pathlib import Path
import sys,hashlib
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'src'))
from watermark import literature_v11 as wave
from watermark.literature_v12 import nshgw_embed,nshgw_decode
METHODS=('WATERMILL','NSHGW','Dataset-DWT')
def subkey(key,context):return hashlib.sha256(key+context.encode()).digest()
def layout(mask):
 mask=np.asarray(mask,bool);ne,nt=mask.shape;starts=np.arange(0,nt-7,8);ix=(np.arange(ne)[:,None,None]*nt+starts[None,:,None]+np.arange(8)[None,None,:]).reshape(-1,8)
 return ix[mask.ravel()[ix].all(1)]
def params(x,sd,mask,alpha,length=64):
 if length not in [8,16,32,64,128,256,512,1024]:raise ValueError("Unregistered information length")
 v=x/np.asarray(sd)[:,None];M=max(1.,float(np.max(np.abs(v[mask]))))
 return {'alpha':alpha,'quantum':alpha/4,'window_length':8,'coefficient_frame':2,'reference_base':alpha/16,'ratio':1+alpha/(8*M),'calibration_max_abs_normalized':M,'information_bits':length,'max_cells':int(len(layout(mask)))}
def group_map(indices,key,length=64):
 # Groups fixed over registered ORIGINAL eligible IDs; never derive from received length.
 return wave.rng(key,'coverage2/NSHGW/groups').permutation(np.arange(len(indices))%length)
def encode(method,x,sd,mask,key,payload,p):
 assert method in METHODS;x=np.asarray(x,float);sd=np.asarray(sd,float);mask=np.asarray(mask,bool)
 assert x.shape==mask.shape and sd.shape==(len(x),) and np.isfinite(x).all() and (sd>0).all()
 length=int(p["information_bits"]);bits=np.unpackbits(np.frombuffer(payload,np.uint8));assert len(bits)==length
 v=x/sd[:,None];indices=np.flatnonzero(mask);side={'method':method,'shape':list(x.shape),'information_bits':length};z=v.copy();conv=x.copy()
 if method=='Dataset-DWT':
  ix=layout(mask);windows=v.ravel()[ix];assert len(ix)>0
  marked,_,_,diag=wave.dwt_embed(windows,key,bits,p);z.ravel()[ix]=marked
  # Only marked windows are reconstructed, so tails/ineligible values stay bitwise unchanged.
  y=x.copy();y.ravel()[ix]=(marked*sd[(ix[:,0]//x.shape[1])][:,None]);side['window_count']=len(ix)
  diag.update(omitted_synchronization='Barker synchronization absent in existing fixed-boundary numeric adaptation',all_eligible_windows_used=True,tail_unchanged=True)
 elif method=='NSHGW':
  q=np.rint(v.ravel()[indices]/p['quantum']).astype(np.int64);g=group_map(indices,key,length)
  marked,ss,diag=nshgw_embed(q,g,bits);side['native']=ss
  z.ravel()[indices]=marked*p['quantum'];y=x.copy();y.ravel()[indices]=z.ravel()[indices]*np.repeat(sd,x.shape[1])[indices]
  conv.ravel()[indices]=q*p['quantum']*np.repeat(sd,x.shape[1])[indices]
 else:
  q=np.rint(v/p['quantum']).astype(np.int64);marked=q.copy();pairs=[]
  for i in range(len(x)):
   js=np.flatnonzero(mask[i]);order=wave.rng(key,'WATERMILL/entity/'+str(i)).permutation(js);a,b=order[:len(order)//2*2].reshape(-1,2).T
   good=(q[i,a]&1)!=(q[i,b]&1);pairs.extend(np.column_stack([i*x.shape[1]+a[good],i*x.shape[1]+b[good]]).tolist())
  pairs=np.asarray(pairs,dtype=np.int64).reshape(-1,2);n=len(pairs)
  bids=wave.rng(key,'coverage2/WATERMILL/balanced-map').permutation(np.arange(n)%length);masks=wave.rng(key,'WATERMILL/payload-mask').integers(0,2,n)
  flip=(q.ravel()[pairs[:,0]]&1)!=(bits[bids]^masks)
  marked.ravel()[pairs[flip].ravel()]^=1
  assert np.all(((marked-q)*mask).sum(axis=1)==0)
  y=x.copy();y[mask]=(marked*p['quantum']*sd[:,None])[mask];conv[mask]=(q*p['quantum']*sd[:,None])[mask]
  side['pairs']=pairs.tolist();diag={'pairs':n,'max_pairs_cap':None,'sum_ticks_per_entity_preserved':True,'mapping':'all eligible candidates per entity; disjoint opposite-LSB pairs, balanced original 64 message groups','native_mechanism':'WATERMILL pairing bit swap; not full ILP/SQL or collusion coding'}
 return y,conv,side,diag

def extract(method,received,sd,mask,key,p,side):
 length=int(p['information_bits']);assert side['information_bits']==length
 x=np.asarray(received,float);assert side['method']==method and list(x.shape)==side['shape'];v=x/np.asarray(sd)[:,None];indices=np.flatnonzero(mask)
 if method=='Dataset-DWT':
  ix=layout(mask);assert len(ix)==side['window_count'];return np.asarray(wave.dwt_decode(v.ravel()[ix],key,p)['bits'],int)
 if method=='NSHGW':
  q=np.rint(v.ravel()[indices]/p['quantum']).astype(np.int64);return np.asarray(nshgw_decode(q,group_map(indices,key,length),side['native'],length)['bits'],int)
 q=np.rint(v/p['quantum']).astype(np.int64).ravel();pairs=np.asarray(side['pairs'],np.int64).reshape(-1,2);n=len(pairs);votes=np.zeros((length,2),int)
 bids=wave.rng(key,'coverage2/WATERMILL/balanced-map').permutation(np.arange(n)%length);masks=wave.rng(key,'WATERMILL/payload-mask').integers(0,2,n)
 a=q[pairs[:,0]]&1;b=q[pairs[:,1]]&1;valid=a!=b
 np.add.at(votes,(bids[valid],(a^masks)[valid]),1)
 return np.asarray(wave.votes_to_bits(votes),int)
