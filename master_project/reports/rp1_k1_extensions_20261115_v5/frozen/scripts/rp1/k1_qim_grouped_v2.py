"""Grouped scalar QIM with raw 64-bit messages and native distance aggregation.

All registered mutable cells participate. The old 240-bit CRC/repetition frame
is replaced by 64 information-bit groups; quantization and score aggregation
remain the scalar QIM mechanisms used by the project. No task labels or truth
payload enter extraction.
"""
import hashlib
import hmac
import numpy as np
from k1_watermark_adapter import quantize,ber


def schedule(ids,columns,key,context,length=64):
    if len(set(map(str,ids)))!=len(ids) or len(set(columns))!=len(columns):
        raise ValueError('Unique public record IDs and feature names required')
    cells=[]
    for i,rid in enumerate(ids):
        for j,col in enumerate(columns):
            identity=f'{context}|{rid}|{col}'.encode()
            tag=hmac.new(key,b'K1-QIM/position/'+identity,hashlib.sha256).digest()
            d=hmac.new(key,b'K1-QIM/dither/'+identity,hashlib.sha256).digest()
            cells.append((tag,str(rid),col,i,j,int.from_bytes(d[:8],'big')/2**64))
    if len(cells)<length:
        raise ValueError('Every information-bit group requires carrier support')
    ordered=sorted(cells)
    ii=np.array([v[3] for v in ordered]);jj=np.array([v[4] for v in ordered])
    u=np.array([v[5] for v in ordered]);groups=np.empty(len(cells),np.int64)
    for k,indices in enumerate(np.array_split(np.arange(len(cells)),length)):
        groups[indices]=k
    return ii,jj,u,groups


def validate(x,ids,columns,quantum):
    x=np.asarray(x,float);q=np.asarray(quantum,float)
    if x.shape!=(len(ids),len(columns)) or q.shape!=(len(columns),):
        raise ValueError('Carrier schema mismatch')
    if not np.isfinite(q).all() or (q<=0).any():
        raise ValueError('Finite positive per-field half-periods required')
    return x,q


def qim_embed(x,ids,columns,key,payload,quantum,context):
    x,q=validate(x,ids,columns,quantum)
    if not np.isfinite(x).all():raise ValueError('Nonfinite source carrier')
    bits=np.unpackbits(np.frombuffer(payload,np.uint8))
    if len(bits)!=64:raise ValueError('64 raw information bits required')
    i,j,u,groups=schedule(ids,columns,key,context)
    y=x.copy();y[i,j]=quantize(x[i,j],bits[groups],q[j],2*q[j]*u)
    return y


def decode_details(y,ids,columns,key,quantum,context):
    y,q=validate(y,ids,columns,quantum)
    i,j,u,groups=schedule(ids,columns,key,context)
    values=y[i,j];period=q[j];d=2*period*u;valid=np.isfinite(values)
    v=values[valid];a=period[valid];shift=d[valid]
    # Difference of squared distances normalized by each field's q squared.
    evidence=((v-quantize(v,0,a,shift))/a)**2-((v-quantize(v,1,a,shift))/a)**2
    counts=np.bincount(groups[valid],minlength=64)
    total=np.bincount(groups[valid],weights=evidence,minlength=64)
    means=np.divide(total,counts,out=np.zeros(64),where=counts>0)
    bits=np.where((counts==0)|(means==0),-1,(means>0).astype(int))
    return {'bits':bits.tolist(),'group_sizes':np.bincount(groups,minlength=64).tolist(),
            'finite_evidence_per_group':counts.tolist(),'group_scores':means.tolist(),
            'selected_scalar_cells':len(groups),'aggregation':'mean normalized squared-distance difference'}


def qim_extract(y,ids,columns,key,quantum,context):
    return decode_details(y,ids,columns,key,quantum,context)['bits']
