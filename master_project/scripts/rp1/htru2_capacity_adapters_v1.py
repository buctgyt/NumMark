"""Length-only capacity profiles over frozen mechanisms; no extra coding or projection."""
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from k1_qim_grouped_v2 import schedule, validate
from k1_watermark_adapter import quantize
from k1_message_extensions_v1 import ticks
from k1_remaining_adapters_v7 import instance as old_instance
from watermark.benchmark.classic_numeric_v1 import LiFingerprint
from watermark.benchmark.li2005_numeric_v1 import Li2005
from watermark.benchmark.coverage_methods import CoverageMethod
from watermark.benchmark.coverage2_methods import BalancedWATERMILL,NewMethod
from watermark.benchmark.common import json_value
import farfoura_capacity_v1 as far

def qim_embed(x,ids,columns,key,payload,q,context):
    x,q=validate(x,ids,columns,q)
    bits=np.unpackbits(np.frombuffer(payload,np.uint8));length=len(bits)
    i,j,u,groups=schedule(ids,columns,key,context,length)
    y=x.copy();y[i,j]=quantize(x[i,j],bits[groups],q[j],2*q[j]*u)
    return y,{},dict(group_sizes=np.bincount(groups,minlength=length).tolist(),
                    selected_scalar_cells=len(groups),original_information_bits=length)

def qim_extract(x,ids,columns,key,q,length,context):
    x,q=validate(x,ids,columns,q)
    i,j,u,groups=schedule(ids,columns,key,context,length)
    values=x[i,j];period=q[j];d=2*period*u;valid=np.isfinite(values)
    v=values[valid];a=period[valid];shift=d[valid]
    evidence=((v-quantize(v,0,a,shift))/a)**2-((v-quantize(v,1,a,shift))/a)**2
    counts=np.bincount(groups[valid],minlength=length)
    total=np.bincount(groups[valid],weights=evidence,minlength=length)
    means=np.divide(total,counts,out=np.zeros(length),where=counts>0)
    bits=np.where((counts==0)|(means==0),-1,(means>0).astype(int))
    return dict(bits=bits.tolist(),support_per_bit=counts.tolist(),group_scores=means.tolist())

def instance(method,a,ids,sd,alpha,length):
    if method in ['Li-T-lattice64','Li2005-lattice64-v1']:
        obj=(LiFingerprint(ids,variant='T',gamma=1,xi=1) if method.startswith('Li-T') else Li2005(ids,gamma=1,xi=1))
        obj.information_bits=length;obj.p['information_bits']=length
        return obj
    b=method.split('-k1-')[0]
    if b in ['Sion','WATERMILL','NSHGW','SDHSW']:
        ds=SimpleNamespace(values=a,config={'id':'K1/public-ID-order','kind':'csv'},
                           metadata={'row_ids':np.asarray(ids),'column_ids':np.array([f'candidate_{j}' for j in range(a.shape[1])])})
        p={'quantum':1.,'budget_ticks':10,'bounds_ticks':[[-2**40,2**40]]*a.shape[1],
           'groups':4,'information_bits':length}
        if b=='Sion':return CoverageMethod(b,p,ds,length//8)
        if b=='WATERMILL':return BalancedWATERMILL(p,ds,length//8)
        return NewMethod(b,p,ds,length//8)
    if b in ['HGW','Shehab']:
        obj=old_instance(method,a,ids,sd,alpha)
        obj.information_bits=length
        obj.p['message_bits' if b=='Shehab' else 'information_bits']=length
        return obj
    raise ValueError('No variable-length profile registered: '+method)

def embed(method,x,ids,columns,key,payload,q,sd,alpha):
    length=len(payload)*8
    if method=='QIM-grouped64-v2':return qim_embed(x,ids,columns,key,payload,q,'htru2/S1')
    if method=='Farfoura-rowwise64-v2':return far.embed(x,ids,columns,key,payload,q)
    ordered=method.endswith('-k1-v7')
    order=np.argsort(ids,kind='stable') if ordered else np.arange(len(ids)); inverse=np.argsort(order)
    xx=np.asarray(x)[order];ii=np.asarray(ids)[order]
    a=xx if method.startswith('Shehab') else ticks(xx,q)
    obj=instance(method,a,ii,sd,alpha,length)
    changed,side,diag=obj.embed(a,key,payload)
    y=changed if method.startswith('Shehab') else changed*q
    diag.update(original_information_bits=length,parameters=obj.p,extra_ecc_crc=False)
    return y[inverse],json_value(side),json_value(diag)

def extract(method,x,ids,columns,key,q,sd,alpha,length,side):
    if method=='QIM-grouped64-v2':return qim_extract(x,ids,columns,key,q,length,'htru2/S1')
    if method=='Farfoura-rowwise64-v2':return far.extract(x,ids,columns,key,q,side)
    order=np.argsort(ids,kind='stable') if method.endswith('-k1-v7') else np.arange(len(ids))
    xx=np.asarray(x)[order];ii=np.asarray(ids)[order]
    a=xx if method.startswith('Shehab') else ticks(xx,q)
    return json_value(instance(method,a,ii,sd,alpha,length).detect(a,key,side))

def scpw_embed(x,y,pks,payload,sd,alpha):
    from k1_scpw_adapter_v8 import native,optimize,embed as original_embed
    import hashlib
    cfg=native.Config(bits_per_group=3,selection_divisor=1,sigma_r=alpha*sd/6,
                      decimal_places=7,population=80,generations=200,seed=20261114,
                      sampling_limit=10000,binary_mode='digits_only')
    message=np.unpackbits(np.frombuffer(payload,np.uint8));root_key=hashlib.sha256(b'K1-utility-20261114/key').digest()
    t=time.perf_counter();key,ga=optimize(x,pks,message,cfg,root_key);ga_seconds=time.perf_counter()-t
    changed,side,diag=original_embed(x,y,pks,message,cfg,key)
    diag.update(native_key_search=ga,ga_seconds=ga_seconds,root_key_hex=root_key.hex())
    return changed,json_value(side),json_value(diag)

def scpw_extract(x,pks,side):
    from k1_scpw_adapter_v8 import extract as original_extract
    return json_value(original_extract(x,pks,side))
