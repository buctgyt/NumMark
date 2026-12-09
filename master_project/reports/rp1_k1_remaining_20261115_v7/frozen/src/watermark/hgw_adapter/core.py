"""HGW-OISST-adapted (restricted reversible), not exact HGW reproduction.

ADAPTATION_DEFINED: packed domain, explicit range metadata, group rejection,
collision PK/sign map and full-message exact-match ownership endpoint.
Decoder and inverse never receive Original or the expected payload.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np

FILL, VMIN, VMAX = 32767, -500, 4000
KEY = b'hgw-v1.18'


def serialize(meta):
    return json.dumps(meta, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def group_ids(pk, key, ng):
    # Fixed-width nonnegative integer PK; inner digest is raw bytes.
    return np.array([int.from_bytes(hashlib.sha256(key + hashlib.sha256(
        key + int(p).to_bytes(8, 'big')).digest()).digest(), 'big') % ng for p in pk])


def _inputs(values, pk):
    x, pk = np.asarray(values), np.asarray(pk)
    if x.ndim != 1 or x.shape != pk.shape or x.dtype.kind not in 'iu' or pk.dtype.kind not in 'iu':
        raise ValueError('aligned integer vectors required')
    if len(np.unique(pk)) != len(pk) or np.any(pk < 0):
        raise ValueError('unique nonnegative PK required')
    x = x.astype(np.int64)
    if np.any((x != FILL) & ((x < VMIN) | (x > VMAX))):
        raise ValueError('non-fill values outside valid range')
    return x, pk


def parameters(values, predictor):
    h = np.abs(values-predictor)
    counts = np.bincount(h)
    p = int(np.argmax(counts))  # lowest peak on ties
    left = p-1
    while left >= 0 and counts[left] != 0:
        left -= 1
    right = p+1
    while right < len(counts) and counts[right] != 0:
        right += 1
    lc = int(counts[left+1:p].sum()) if left >= 0 else None
    rc = int(counts[p+1:right].sum())
    # Source p=0/1 right special case; height-sum tie also right.
    direction = 'left' if p >= 2 and lc is not None and lc < rc else 'right'
    return {'peak':p, 'direction':direction, 'gap':left if direction=='left' else right,
            'left_cost':lc, 'right_cost':rc}


def shift(values, predictor, param, bit):
    e = values-predictor; h = np.abs(e); nh = h.copy()
    p, z, direction = param['peak'], param['gap'], param['direction']
    step = 1 if direction == 'right' else -1
    middle = (h > p) & (h < z) if step == 1 else (h > z) & (h < p)
    nh[middle] += step  # move intermediates for BOTH payload bits
    nh[h == p] += step*bit
    sign = np.where(e < 0, -1, 1)  # source zero-peak positive branch
    return predictor + sign*nh


def embed(values, pk, payload, key=KEY, ng=None, profile='A'):
    x, pk = _inputs(values, pk)
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    if profile not in ('A','B') or not len(bits):
        raise ValueError('profile A/B and nonempty payload required')
    if ng is not None and ng != len(bits):
        raise ValueError('one group per payload bit required')
    ng = len(bits); valid = x != FILL
    if not np.any(valid): raise ValueError('no valid SST')
    lo, hi = int(x[valid].min()), int(x[valid].max()); pred = (lo+hi)//2
    groups = group_ids(pk,key,ng); out = x.copy()
    meta = {'version':'1.18','profile':profile,'ng':ng,'scale_celsius':0.01,
            'original_range':[lo,hi], 'predictor':pred, 'params':{}, 'collision_signs':[]}
    diagnostics = {'valid_count':int(valid.sum()),'potential_collision_count':0,
                   'actual_collision_count':0,'eligible_rows':0,'rejected_groups':{}}
    for g in range(ng):
        idx = np.flatnonzero(valid & (groups == g))
        if not len(idx):
            diagnostics['rejected_groups'][str(g)] = 'empty'; continue
        param = parameters(x[idx],pred)
        collision = (np.abs(x[idx]-pred)==1) & (param['direction']=='left') & (param['gap']==0)
        diagnostics['potential_collision_count'] += int(collision.sum())
        reason = None
        if profile == 'A' and np.any(collision): reason = 'zero_collision'
        # Reject WHOLE group if either bit would violate native storage range.
        proposals = [shift(x[idx],pred,param,b) for b in (0,1)]
        if any(np.any((p<VMIN)|(p>VMAX)) for p in proposals): reason = 'range'
        if reason:
            diagnostics['rejected_groups'][str(g)] = reason; continue
        meta['params'][str(g)] = param
        out[idx] = proposals[int(bits[g])]
        diagnostics['eligible_rows'] += len(idx)
        diagnostics['actual_collision_count'] += int(collision.sum())
        for i in idx[collision]:
            meta['collision_signs'].append([int(pk[i]),int(np.sign(x[i]-pred))])
    meta['collision_signs'].sort()
    return out, meta, diagnostics


def extract(values, pk, meta, key=KEY):
    x, pk = _inputs(values, pk); groups=group_ids(pk,key,meta['ng'])
    recovered=[None]*meta['ng']; votes={}
    for gs, param in meta['params'].items():
        g=int(gs); h=np.abs(x[(groups==g)&(x!=FILL)]-meta['predictor'])
        p=param['peak']; step=1 if param['direction']=='right' else -1
        n0,n1=int(np.sum(h==p)),int(np.sum(h==p+step))
        votes[gs]=[n0,n1]
        if n0 != n1: recovered[g]=int(n1>n0)
    return {'bits':recovered, 'votes':votes}


def verify(decoded, expected):
    bits=np.unpackbits(np.frombuffer(expected,dtype=np.uint8)).tolist()
    rec=decoded['bits']; n=sum(b is not None for b in rec)
    correct=sum(a==b for a,b in zip(rec,bits)) if len(rec)==len(bits) else 0
    return {'accepted':rec==bits,'recovered_count':n,'total_bits':len(bits),
            'correct_count':correct,'full_payload_accuracy':correct/len(bits),
            'eligible_accuracy':correct/n if n else None}


def restore(values, pk, meta, key=KEY):
    """Inverse on intact candidate; no Original, payload or stored target bits."""
    x,pk=_inputs(values,pk); out=x.copy(); groups=group_ids(pk,key,meta['ng'])
    signs=dict(meta['collision_signs']); pred=meta['predictor']
    for gs,param in meta['params'].items():
        idx=np.flatnonzero((groups==int(gs))&(x!=FILL)); e=x[idx]-pred; h=np.abs(e); nh=h.copy()
        p,z=param['peak'],param['gap']; right=param['direction']=='right'
        if right:
            nh[h==p+1]=p
            mid=(h>p+1)&(h<=z); nh[mid]-=1
        else:
            nh[h==p-1]=p
            mid=(h>=z)&(h<p-1); nh[mid]+=1
        sign=np.where(e<0,-1,1)
        for j,i in enumerate(idx):
            if int(pk[i]) in signs: sign[j]=signs[int(pk[i])]
        out[idx]=pred+sign*nh
    return out


def synthetic_host(seed=118):
    rng=np.random.default_rng(seed); t,h,w=24,12,16
    lat=np.linspace(-1,1,h)[None,:,None]; lon=np.linspace(-1,1,w)[None,None,:]
    tt=np.arange(t)[:,None,None]
    noise=rng.normal(0,8,(t,h,w))
    for k in range(1,t): noise[k]=.9*noise[k-1]+.1*noise[k]
    x=np.rint(1300+900*lat+200*lon+80*np.sin(tt/5)+noise).astype(np.int64)
    # Structured stress patches. All indices remain unique; duplicates are values.
    x[:3,:2,:2]=-120; x[:2,2:4,:2]=VMIN; x[:2,4:6,:2]=VMAX
    x[0,6,0]=VMIN+1; x[0,6,1]=VMAX-1
    mask=np.zeros_like(x,dtype=bool); mask[:,0,-2:]=True; x[mask]=FILL
    return x, mask
