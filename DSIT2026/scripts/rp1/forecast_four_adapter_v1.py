"""Existing native message mechanisms on fixed entity/time scalar records."""
from pathlib import Path
import sys
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'src'))
import k1_remaining_adapters_v7 as native
METHODS=('Hu2009','Zhou2007','Sardroudi2010','SelfID')
def parameters(method,alpha,offsets):
 assert method in METHODS
 return dict(method=method,alpha=alpha,quantum=alpha/(7.5 if method=='SelfID' else 4.5),information_bits=32 if method=='SelfID' else 64,native_field='bits' if method=='SelfID' else 'paper_bits',offsets=list(map(int,offsets)),carrier='all eligible scalar records; stable entity and absolute-time ID',parent=method+'-k1-v7',gamma=1,epsilon=3)
def message_for(method,payload):return payload[:4] if method=='SelfID' else payload

def records(x,sd,mask,p):
 x=np.asarray(x,float);sd=np.asarray(sd,float);mask=np.asarray(mask,bool)
 assert x.shape==mask.shape and sd.shape==(len(x),) and (sd>0).all() and np.isfinite(x).all()
 ix=np.flatnonzero(mask);nt=x.shape[1]
 names=np.array([str(int(i)//nt)+':t'+str(p['offsets'][int(i)//nt]+int(i)%nt) for i in ix])
 a=(x/sd[:,None]).ravel()[ix,None]
 return ix,names,a

def encode(method,x,sd,mask,key,payload,p):
 assert method==p['method'] and len(payload)*8==p['information_bits']
 ix,names,a=records(x,sd,mask,p);q=np.array([p['quantum']]);marked,conversion,side,diag=native.embed(p['parent'],a,names,key,payload,q,np.ones(1),p['alpha'])
 assert marked.shape==conversion.shape==a.shape
 y=x.copy();c=x.copy();scale=sd[ix//x.shape[1]];y.ravel()[ix]=marked[:,0]*scale;c.ravel()[ix]=conversion[:,0]*scale
 side={'method':method,'shape':list(x.shape),'native':side,'information_bits':p['information_bits']}
 diag.update(physical_carrier='numeric observations; image-shaped watermark is message encoding only',candidate_cells=int(mask.sum()),selected_scalar_records=len(ix),information_bits=p['information_bits'],native_field=p['native_field'],quantum=p['quantum'],project_ecc_crc=False)
 return y,c,side,diag

def extract(method,x,sd,mask,key,p,side):
 assert method==side['method']==p['method'] and list(x.shape)==side['shape'] and side['information_bits']==p['information_bits']
 ix,names,a=records(x,sd,mask,p)
 result=native.extract(p['parent'],a,names,key,np.array([p['quantum']]),np.ones(1),p['alpha'],side['native'])
 bits=np.asarray(result[p['native_field']]);assert bits.shape==(p['information_bits'],) and np.isin(bits,[-1,0,1]).all()
 return result
