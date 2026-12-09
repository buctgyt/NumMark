"""Five fixed numerical profiles on entity/time carriers; receivers never read truth."""
from pathlib import Path
import sys,hashlib
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'src'))
from watermark import literature_v11 as w11,literature_v12 as w12,literature_v9 as w9
from watermark.benchmark.domain_methods_v5 import HGW
from watermark.benchmark.recovery_foundations_v1 import ConfigurableShehab
import farfoura_rowwise_v2 as far
METHODS=('Farfoura','Sion','Shehab','HGW','SDHSW')
def parameters(method,alpha,offsets):
 return dict(method=method,alpha=alpha,quantum=None if method=='Shehab' else alpha/{'Farfoura':10.5,'Sion':10.5,'HGW':1.5,'SDHSW':2.5}[method],information_bits=64,offsets=list(map(int,offsets)),sion=dict(group_length=16,max_groups=512,information_bits=64,confidence=.9,vfalse=.2,vtrue=.3,search_iterations=16,bound_C=10,valid_min_C=-2**40,valid_max_C=2**40),shehab=dict(max_rows=8192,partitions=128,max_sweeps=64,sigmoid_alpha=8),sdhsw=dict(groups=4,frequency=2,window=2),farfoura=dict(gamma=1,budget_ticks=10),hgw_profile='A')
def ids(ix,nt,p):
 return [str(int(i)//nt)+':t'+str(p['offsets'][int(i)//nt]+int(i)%nt) for i in ix]
def windows(mask,n):
 ne,nt=mask.shape;starts=np.arange(0,nt-n+1,n);ix=(np.arange(ne)[:,None,None]*nt+starts[None,:,None]+np.arange(n)[None,None,:]).reshape(-1,n)
 return ix[mask.ravel()[ix].all(1)]
def shehab_selection(mask,key,p):
 ix=np.flatnonzero(mask);select=w11.rng(key,'Shehab/public-carrier-budget').choice(len(ix),min(len(ix),p['shehab']['max_rows']),replace=False);return np.sort(ix[select])
def shehab_object(names,p):
 return ConfigurableShehab(names,np.ones(1),np.zeros(1),np.full(1,np.inf),fraction=p['alpha'],alpha=p['shehab']['sigmoid_alpha'],partitions=p['shehab']['partitions'],max_sweeps=p['shehab']['max_sweeps'],max_rows=len(names))
def hgw_object(v,ix,nt,p):
 obj=HGW(v,'forecast-five-v1');obj.ix=np.arange(v.size)
 obj.pk=np.array([int.from_bytes(hashlib.sha256((s+'/value').encode()).digest()[:8],'big') for s in ids(ix,nt,p)],np.uint64)
 assert len(np.unique(obj.pk))==len(ix);obj.p['support_scalars']=len(ix);return obj

def encode(method,x,sd,mask,key,payload,p):
 assert method==p['method'] and method in METHODS
 x=np.asarray(x,float);sd=np.asarray(sd,float);mask=np.asarray(mask,bool);assert x.shape==mask.shape and (sd>0).all()
 v=x/sd[:,None];y=x.copy();conv=x.copy();side={'method':method,'shape':list(x.shape)};ix=np.flatnonzero(mask);nt=x.shape[1]
 if method=='Shehab':
  chosen=shehab_selection(mask,key,p);a=v.ravel()[chosen,None];obj=shehab_object(ids(chosen,nt,p),p);changed,ss,diag=obj.embed(a,key,payload)
  y.ravel()[chosen]=changed[:,0]*sd[chosen//nt];side['native']=ss
  diag.update(candidate_cells=len(ix),selected_cells=len(chosen),selection='fixed keyed selection, at most8192, before observing BER or utility',conversion='none')
 else:
  q=np.rint(v/p['quantum']).astype(np.int64);conv[mask]=(q*p['quantum']*sd[:,None])[mask];y=conv.copy()
  if method=='Farfoura':
   names=ids(ix,nt,p);changed,ss,diag=far.embed(q.ravel()[ix,None].astype(float),names,['value'],key,payload,np.ones(1),**p['farfoura']);side['native']=ss
   y.ravel()[ix]=changed[:,0]*p['quantum']*sd[ix//nt]
  elif method=='HGW':
   a=q.ravel()[ix,None].astype(float);obj=hgw_object(a,ix,nt,p);changed,ss,diag=obj.embed(a,key,payload);side['native']=ss;y.ravel()[ix]=changed[:,0]*p['quantum']*sd[ix//nt]
  elif method=='Sion':
   win=windows(mask,16);assert len(win)>0
   changed,_,_,diag=w12.sion_developed_embed(q.ravel()[win],key,np.unpackbits(np.frombuffer(payload,np.uint8)),p['sion'],1.)
   y.ravel()[win]=changed*p['quantum']*sd[win//nt];side['window_count']=len(win)
   diag.update(candidate_windows=len(win),window_length=16,max_groups=512,window_rule='same entity, consecutive real observations, all16 eligible; no gap concatenation')
  else:
   win=windows(mask,2);assert len(win)>=16
   changed,ss,diag=w9.sdhsw_embed(q.ravel()[win],key,np.unpackbits(np.frombuffer(payload,np.uint8)),groups=4,frequency=2);side['native']=ss;side['window_count']=len(win)
   y.ravel()[win]=changed*p['quantum']*sd[win//nt]
   diag.update(window_rule='each record is2 consecutive real observations of same entity; native keyed record permutation, square neighbors are algorithmic not geographical',candidate_windows=len(win))
  diag.update(quantum=p['quantum'],converted_cells=int(mask.sum()))
 return y,conv,side,diag

def extract(method,x,sd,mask,key,p,side):
 assert method==side['method']==p['method'] and list(x.shape)==side['shape'];v=x/sd[:,None];ix=np.flatnonzero(mask);nt=x.shape[1]
 if method=='Shehab':
  chosen=shehab_selection(mask,key,p);obj=shehab_object(ids(chosen,nt,p),p);bits=obj.detect(v.ravel()[chosen,None],key,side['native'])['bits']
 else:
  q=np.rint(v/p['quantum']).astype(np.int64)
  if method=='Farfoura':bits=far.extract(q.ravel()[ix,None].astype(float),ids(ix,nt,p),['value'],key,np.ones(1),side['native'])['bits']
  elif method=='HGW':bits=hgw_object(q.ravel()[ix,None].astype(float),ix,nt,p).detect(q.ravel()[ix,None].astype(float),key,side['native'])['bits']
  elif method=='Sion':
   win=windows(mask,16);assert len(win)==side['window_count'];bits=w12.sion_developed_decode(q.ravel()[win],key,p['sion'])['bits']
  else:
   win=windows(mask,2);assert len(win)==side['window_count'];bits=w9.sdhsw_decode_restore(q.ravel()[win],key,side['native'])[0]
 return np.asarray(bits,int)
