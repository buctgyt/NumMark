"""Simple coordinate-stable repeated controls. No task/Original input in decoding."""
import hashlib
import numpy as np
from subset_detection_core import decode_batch


def coordinate_maps(pk, key):
    groups=np.empty(len(pk),np.int16); aux=np.empty(len(pk))
    for i,p in enumerate(pk):
        raw=int(p).to_bytes(8,'big',signed=False)
        digest=hashlib.sha256(key+hashlib.sha256(key+raw).digest()).digest()
        groups[i]=int.from_bytes(digest,'big')%240
        d=hashlib.sha256(key+b'/RP2-block-QIM-dither-v1/'+raw).digest()
        aux[i]=(int.from_bytes(d[:8],'big')>>11)/2**53
    return groups,aux


def quantize(x,b,q,d):
    return d+q*(2*np.rint(((x-d)/q-b)/2)+b)


def lattice(x,q,d):
    return ((x-quantize(x,0,q,d))**2-(x-quantize(x,1,q,d))**2)/q**2


def minimum_qim(x,g,aux,allowed,target,q,scale,margin):
    """Exact minimum NUMBER of edits for independent additive per-bit target.

    Each position can change once by +/-1; different groups are disjoint.
    Infeasible groups retain their maximal-gain partial proposal and are reported.
    """
    signs=2*target.astype(float)-1;d=2*q*aux
    base=lattice(x*scale,q,d)
    gains=np.array([(lattice((x.astype(float)+v)*scale,q,d)-base)*signs[g] for v in (-1,1)])
    gains=np.where(allowed,gains,-np.inf)
    direction=np.argmax(gains,axis=0);gain=np.maximum(gains.max(axis=0),0)
    total=np.bincount(g,weights=base*signs[g],minlength=240)
    needed=margin*np.bincount(g,minlength=240)-total
    out=x.copy();failed=[]
    for bit in range(240):
        ids=np.flatnonzero((g==bit)&(gain>0))
        ids=ids[np.argsort(-gain[ids],kind='stable')]
        if needed[bit]<=0:continue
        prefix=gain[ids].cumsum();k=int(np.searchsorted(prefix,needed[bit]+1e-12))+1
        if k>len(ids):failed.append(bit)
        chosen=ids[:k];out[chosen]+=np.where(direction[chosen]==0,-1,1).astype(out.dtype)
    return out,failed


def block_scores(x,g,aux,block,method,scale,meta=None):
    """Input can be a standalone crop; absent blocks contribute no observation."""
    code=block*240+g;size=48*240
    if method['kind']=='parity':
        count=np.bincount(code,minlength=size)
        sums=np.bincount(code,weights=x.astype(np.int64)&1,minlength=size).astype(np.int64)&1
        score=np.where(count>0,2*sums-1,0)
    elif method['kind']=='QIM':
        count=np.bincount(code,minlength=size)
        evidence=lattice(x*scale,method['step'],2*method['step']*aux)
        sums=np.bincount(code,weights=evidence,minlength=size)
        score=np.divide(sums,count,out=np.zeros(size),where=count>0)
    else:
        peak=np.full((48,240),-100000,dtype=np.int64);direction=np.ones((48,240),int);pred=np.zeros(48,int)
        for bid,mm in meta.items():
            j=int(bid);pred[j]=mm['predictor']
            for gg,p in mm['params'].items():
                k=int(gg);peak[j,k]=p['peak'];direction[j,k]=1 if p['direction']=='right' else -1
        dist=abs(x.astype(np.int64)-pred[block]);v0=dist==peak[block,g];v1=dist==peak[block,g]+direction[block,g]
        count=np.bincount(code,weights=v0.astype(int)+v1,minlength=size)
        sums=np.bincount(code,weights=v1.astype(int)-v0,minlength=size)
        score=np.divide(sums,count,out=np.zeros(size),where=count>0)
    return score.reshape(48,240),count.reshape(48,240)


def query_decode(scores,counts,membership):
    observed=counts>0
    number=membership@observed.astype(float)
    score=np.divide(membership@scores,number,out=np.zeros((len(membership),240)),where=number>0)
    dec=decode_batch(score,votes=number)
    triples=dec['bits'].reshape(-1,80,3)
    coherent=(triples==triples[:,:,:1]).all(axis=2)&(score.reshape(-1,80,3)!=0).all(axis=2)
    dec['agreement']=coherent.mean(axis=1)
    dec['eligible']=(number>0).all(axis=1)
    dec['empty_groups']=(number==0).sum(axis=1)
    return dec


def calibration_floor(records):
    valid=[float(v['agreement']) for v in records if v['crc'] and v['eligible']]
    return max(valid)+1e-12 if valid else 0.


def accepts(dec,floor):
    return dec['crc']&dec['eligible']&(dec['agreement']>=floor)
