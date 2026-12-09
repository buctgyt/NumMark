"""Value-preserving subset diagnostics; no truth is used by decoding."""
import numpy as np


def decode_batch(scores, floor=0., votes=None):
    scores=np.asarray(scores,float)
    if scores.ndim!=2 or scores.shape[1]!=240 or not np.isfinite(scores).all():
        raise ValueError('Expected finite N x 240 scores')
    bits=scores>0
    frame=(bits.reshape(-1,80,3).sum(axis=2)>=2).astype(np.uint8)
    raw=np.packbits(frame,axis=1)
    crc=np.full(len(raw),0xffff,np.uint32)
    for j in range(8):
        crc^=raw[:,j].astype(np.uint32)<<8
        for _ in range(8):crc=np.where(crc&0x8000,(crc<<1)^0x1021,crc<<1)&0xffff
    ok=crc==((raw[:,8].astype(np.uint32)<<8)|raw[:,9])
    strength=abs(scores).mean(axis=1)
    accept=ok&(strength>=floor)
    if votes is not None:accept&=(votes>0).all(axis=1)
    return dict(bits=bits,frame=frame,raw=raw,crc=ok,score=strength,accept=accept)


def subset_scores(values, groups, kind, aux=None, qim_step=None, scale=None,
                  lattice=None, meta=None):
    x=np.asarray(values,dtype=np.int64).ravel()
    g=np.asarray(groups,dtype=int).ravel()
    if x.shape!=g.shape:raise ValueError('Misaligned coordinates')
    counts=np.bincount(g,minlength=240)
    if kind=='parity':
        bits=np.bincount(g,weights=x&1,minlength=240).astype(np.int64)&1
        return 2*bits.astype(float)-1,counts
    if kind=='QIM':
        evidence=lattice(x*scale,qim_step,2*qim_step*aux)
        total=np.bincount(g,weights=evidence,minlength=240)
        return np.divide(total,counts,out=np.zeros(240),where=counts>0),counts
    if kind=='HGW':
        peak=np.full(240,-100000,dtype=np.int64);direction=np.ones(240,dtype=np.int64)
        for name,p in meta['params'].items():
            peak[int(name)]=p['peak'];direction[int(name)]=1 if p['direction']=='right' else -1
        distance=abs(x-meta['predictor'])
        v0=np.bincount(g,weights=distance==peak[g],minlength=240)
        v1=np.bincount(g,weights=distance==peak[g]+direction[g],minlength=240)
        return np.divide(v1-v0,v0+v1,out=np.zeros(240),where=v0+v1>0),(v0+v1).astype(int)
    raise ValueError(kind)
