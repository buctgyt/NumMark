"""Source-derived OISST adaptations: geometric DWT, WATERMILL pairing, Sion.

No detector receives Original or the expected message. Coordinates and complete
frame boundaries are public; keyed selection is an OISST interface adaptation.
See docs/RP1_Expanded_Baseline_Panel_v11.0.md for source/implementation boundaries.
"""
from __future__ import annotations
import hashlib
import numpy as np


def rng(key, domain):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key+domain.encode()).digest()[:8], 'little'))


def votes_to_bits(votes):
    return np.where(votes[:, 0] == votes[:, 1], -1, (votes[:, 1] > votes[:, 0]).astype(int)).tolist()


def selected_frames(shape, key, length, count, domain):
    nr, nt = shape
    blocks = nt // length
    if blocks == 0:
        return np.empty(0, int), np.empty(0, int)
    ix = np.sort(rng(key, domain).choice(nr*blocks, min(count, nr*blocks), replace=False))
    return ix//blocks, (ix % blocks)*length


def geometric_index(c, ratio, base):
    """Nearest *value* of a geometric progression, not rounded log distance."""
    if ratio <= 1 or base <= 0:
        raise ValueError('ratio > 1 and base > 0 required')
    mag = np.abs(c)
    low = np.maximum(0, np.floor(np.log(np.maximum(mag, base)/base)/np.log(ratio))).astype(np.int64)
    a, b = base*ratio**low, base*ratio**(low+1)
    return low+(np.abs(mag-b) < np.abs(mag-a))


def dwt_maps(shape, key, p):
    cells = np.sort(rng(key, 'DatasetDWT/cells').choice(shape[0], min(shape[0], p['max_cells']), replace=False))
    ncoef = shape[1]//2
    ncoef = ncoef//p['coefficient_frame']*p['coefficient_frame']
    nframes = ncoef//p['coefficient_frame']
    bit_ids = rng(key, 'DatasetDWT/message-map').integers(0,p['information_bits'],(len(cells), nframes))
    return cells, ncoef, bit_ids


def dwt_embed(x, key, bits, p):
    cells,ncoef,bids=dwt_maps(x.shape,key,p)
    y=x.copy()
    if ncoef==0:
        return y,{}, {},dict(embedded_coefficients=0,reason='insufficient frame')
    a=x[cells,:2*ncoef:2]; b=x[cells,1:2*ncoef:2]
    ca=(a+b)/np.sqrt(2); cd=(a-b)/np.sqrt(2)
    indices=geometric_index(ca,p['ratio'],p['reference_base'])
    wanted=np.repeat(bits[bids],p['coefficient_frame'],axis=1)
    # Algorithm 1 uses the next reference level if nearest parity mismatches.
    target=indices+(indices%2 != wanted)
    marked=np.where(ca<0,-1.,1.)*p['reference_base']*p['ratio']**target
    y[cells, :2*ncoef:2]=(marked+cd)/np.sqrt(2)
    y[cells, 1:2*ncoef:2]=(marked-cd)/np.sqrt(2)
    return y,{}, {},dict(wavelet='orthonormal Haar level 1',coefficient_frame=p['coefficient_frame'],
        embedded_coefficients=int(ca.size),selected_cells=len(cells),
        untouched_tail_steps=x.shape[1]-2*ncoef,reference='base * ratio**k, k >= 0',
        adaptation='Known frame boundaries; complex Barker synchronization omitted; coefficient sign retained')


def dwt_decode(x,key,p):
    cells,ncoef,bids=dwt_maps(x.shape,key,p)
    votes=np.zeros((p['information_bits'],2),int)
    if not ncoef:return dict(bits=votes_to_bits(votes))
    ca=(x[cells,:2*ncoef:2]+x[cells,1:2*ncoef:2])/np.sqrt(2)
    parity=geometric_index(ca,p['ratio'],p['reference_base'])%2
    local=parity.reshape(len(cells),-1,p['coefficient_frame']).sum(-1)>p['coefficient_frame']//2
    np.add.at(votes,(bids.ravel(),local.ravel().astype(int)),1)
    return dict(bits=votes_to_bits(votes),votes=votes.tolist())


def watermill_embed(x,key,bits,p,c,scale):
    q=np.rint(x/scale).astype(np.int64); z=q.copy(); pairs=[]; bit_positions=[]
    # Equal constraint-incidence rows: each region/date has its own exact sum.
    # Keyed random pairing within each class follows the paper's §5 construction.
    for region in np.unique(c['region_id']):
        cells=np.flatnonzero(c['region_id']==region)
        for t in range(q.shape[1]):
            order=rng(key,f'WATERMILL/pairs/{int(region)}/{int(c["time_ids"][t])}').permutation(cells)
            order=order[:min(len(order)//2*2,p['max_pairs_per_group']*2)].reshape(-1,2)
            gen=rng(key,f'WATERMILL/bit-position/{int(region)}/{int(c["time_ids"][t])}')
            positions=gen.integers(0,p['max_bit']+1,len(order))
            for (a,b),j in zip(order,positions):
                va,vb=int(q[a,t]),int(q[b,t]); step=1<<int(j)
                if (va & step)==(vb & step):continue
                # Swapping opposite bits preserves sum exactly, including signed ints.
                if min(va ^ step,vb ^ step)*scale < p['valid_min_C'] or max(va ^ step,vb ^ step)*scale > p['valid_max_C']:continue
                pairs.append([int(a*q.shape[1]+t),int(b*q.shape[1]+t)])
                bit_positions.append(int(j))
    pairs=np.asarray(pairs,np.int64).reshape(-1,2); pos=np.array(bit_positions,np.int8)
    masks=rng(key,'WATERMILL/payload-mask').integers(0,2,len(pairs))
    bids=rng(key,'WATERMILL/message-map').integers(0,len(bits),len(pairs))
    flat=z.ravel()
    if len(pairs):
        want=bits[bids]^masks
        flip=((flat[pairs[:,0]]>>pos)&1)!=want
        for col in (0,1):flat[pairs[flip,col]]^=1<<pos[flip].astype(np.int64)
    deltas=z-q
    errors=[int(abs(deltas[c['region_id']==region].sum(axis=0)).max()) for region in np.unique(c['region_id'])]
    if any(errors):raise AssertionError('WATERMILL region/date sum invariant violated')
    side=dict(constraints='exact unweighted SST sum per region and date; local bit-swap bound',shape=list(q.shape))
    aux=dict(pairs=pairs,bit_positions=pos)
    diag=dict(pairs=len(pairs),max_sum_error_ticks=max(errors),max_local_ticks=int(abs(deltas).max()),
              max_allowed_local_ticks=1<<p['max_bit'],algorithm='WATERMILL §5 Pairing, not complete ILP/GreedyMark/SQL or collusion coding')
    return z*scale,side,aux,diag


def watermill_decode(x,key,p,aux,scale):
    q=np.rint(x/scale).astype(np.int64).ravel(); pairs=aux['pairs'];pos=aux['bit_positions']
    votes=np.zeros((p['information_bits'],2),int)
    if not len(pairs):return dict(bits=votes_to_bits(votes))
    masks=rng(key,'WATERMILL/payload-mask').integers(0,2,len(pairs))
    bids=rng(key,'WATERMILL/message-map').integers(0,p['information_bits'],len(pairs))
    a=(q[pairs[:,0]]>>pos)&1;b=(q[pairs[:,1]]>>pos)&1
    valid=a!=b
    np.add.at(votes,(bids[valid],(a^masks)[valid]),1)
    return dict(bits=votes_to_bits(votes),votes=votes.tolist(),usable_pairs=int(valid.sum()))


def sion_mark(values,p):
    threshold=values.mean(axis=-1)+p['confidence']*values.std(axis=-1)
    frac=(values>np.expand_dims(threshold,-1)).mean(axis=-1)
    return np.where(frac>p['vtrue'],1,np.where(frac<p['vfalse'],0,-1))


def sion_group(group,bit,p,scale):
    original=np.rint(group/scale).astype(np.int64); cur=original.copy()
    budget=int(np.floor(p['bound_C']/scale+1e-9))
    lower=np.maximum(original-budget,int(np.ceil(p['valid_min_C']/scale)))
    upper=np.minimum(original+budget,int(np.floor(p['valid_max_C']/scale)))
    for _ in range(p['group_length']):
        if int(sion_mark(cur,p))==bit:return cur*scale,True
        threshold=cur.mean()+p['confidence']*cur.std()
        eligible=np.flatnonzero(cur<=threshold if bit else cur>threshold)
        proposals=[]
        for j in eligible:
            stop=upper[j] if bit else lower[j]
            for v in range(int(cur[j])+(1 if bit else -1),int(stop)+(1 if bit else -1),1 if bit else -1):
                a=cur.copy();a[j]=v;proposals.append(a)
        if not proposals:break
        candidates=np.array(proposals)
        thresholds=candidates.mean(-1)+p['confidence']*candidates.std(-1)
        counts=(candidates>thresholds[:,None]).sum(-1)
        oldcount=int((cur>threshold).sum())
        improving=counts>oldcount if bit else counts<oldcount
        if not improving.any():break
        distances=np.sum((candidates-original)**2,axis=1).astype(float)
        distances[~improving]=np.inf
        cur=candidates[np.argmin(distances)]
    # Source mechanism skips subsets that cannot carry the requested bit under bounds.
    return (cur*scale,True) if int(sion_mark(cur,p))==bit else (group.copy(),False)


def sion_embed(x,key,bits,p,scale):
    rr,tt=selected_frames(x.shape,key,p['group_length'],p['max_groups'],'Sion/subsets')
    bids=rng(key,'Sion/message-map').integers(0,len(bits),len(rr));y=x.copy();success=0
    for row,t,bid in zip(rr,tt,bids):
        y[row,t:t+p['group_length']],ok=sion_group(x[row,t:t+p['group_length']],int(bits[bid]),p,scale)
        success+=ok
    return y,{}, {},dict(subsets=len(rr),successful_subsets=success,skipped_subsets=len(rr)-success,
        selection='Keyed selection of disjoint contiguous temporal subsets; public coordinates retained',
        constraints='per-value absolute Celsius bound and valid range; no task-label protection')


def sion_decode(x,key,p):
    rr,tt=selected_frames(x.shape,key,p['group_length'],p['max_groups'],'Sion/subsets')
    bids=rng(key,'Sion/message-map').integers(0,p['information_bits'],len(rr))
    votes=np.zeros((p['information_bits'],2),int)
    values=x[rr[:,None],tt[:,None]+np.arange(p['group_length'])]
    bits=sion_mark(values,p);valid=bits>=0
    np.add.at(votes,(bids[valid],bits[valid]),1)
    return dict(bits=votes_to_bits(votes),votes=votes.tolist(),invalid_subsets=int((~valid).sum()))
