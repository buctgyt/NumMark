"""Additive adapters: exact HGW hash acceleration and explicit GAHSW message.

Legacy source files stay untouched. GAHSW's sole algorithm change is replacing
the module-global constant claim with an explicit 64-bit embedding argument.
Detectors and inverse functions are the legacy functions and receive no claim.
"""
import ctypes
import importlib.util
from pathlib import Path
import numpy as np
import three_adapted_methods_v4 as ga

ROOT=Path(__file__).resolve().parents[2]
LIB=ctypes.CDLL(str(ROOT/'results/rp1_reconstruction_validation_v5/runtime/hgw_hash.so'))
LIB.hgw_groups_v5.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint32,ctypes.c_void_p]

def groups(pk,key,ng):
    assert len(key)==32 and ng>0
    pk=np.ascontiguousarray(pk,dtype=np.uint64);out=np.empty(len(pk),np.uint32)
    LIB.hgw_groups_v5(key,pk.ctypes.data,len(pk),ng,out.ctypes.data)
    return out.astype(np.int64)

spec=importlib.util.spec_from_file_location('v5_private_hgw',ROOT/'src/watermark/hgw_adapter/core.py')
hgw=importlib.util.module_from_spec(spec);spec.loader.exec_module(hgw)
hgw.group_ids=groups

def gahsw_embed(x,key,payload,scale,context):
    claim=np.unpackbits(np.frombuffer(payload,np.uint8))
    if len(claim)!=64:raise ValueError('64 independent information bits required')
    n=x.shape[1]//2;q=np.rint(x[:,:2*n]/scale).astype(np.int64).reshape(-1,2)
    minimum=q.min(axis=0);maximum=q.max(axis=0);predictor=(minimum+maximum)//2
    ids=np.arange(len(q),dtype=np.uint64);sample=np.linspace(0,len(ids)-1,min(8192,len(ids))).astype(int)
    def fitness(salt):
        hh,col,skip=ga.ga_layout(q[sample],key,salt,context,ids[sample],minimum,maximum)
        _,_,carrier,move,_=ga.ga_histogram(q[sample],col,skip,hh,len(claim),predictor,claim)
        return .6*(len(sample)-carrier.sum())+.4*move.sum()
    salt,search=ga.ga_search(fitness,key,context+'/GAHSW')
    hh,col,skip=ga.ga_layout(q,key,salt,context,ids,minimum,maximum)
    g,peak,carrier,move,sign=ga.ga_histogram(q,col,skip,hh,len(claim),predictor,claim)
    z=q.copy();rows=np.flatnonzero(move);z[rows,col[rows]]+=sign[rows]
    out=x.copy();out[:,:2*n]=z.reshape(x.shape[0],2*n)*scale
    aux=dict(column=col.astype(np.uint8),skip=skip.astype(np.uint8))
    side=dict(salt=salt,payload_bits=len(claim),predictor=predictor.tolist(),peak=peak.tolist(),minimum=minimum.tolist(),maximum=maximum.tolist(),scale=scale,context=context,method='GAHSW-OISST-adapted')
    diag=dict(ga=search,integer_reversible=True,changed_values=len(rows),peak_carriers=int(carrier.sum()),skipped_extreme_records=int(skip.sum()),selected_real_attributes=2,unmarked_tail=x.shape[1]%2)
    return out,side,aux,diag
