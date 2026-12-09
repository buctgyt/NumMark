"""Internal elementary syndrome control, NOT a reproduction of WPC/STC.

Parity-check matrix has one 1 per column (disjoint parity groups). The decoder
does not need the task-dependent set of changeable coordinates. No robustness
or novelty is claimed. Exact clean-file parity replaces QIM analogue margins.
"""
import numpy as np


def parities(codes, groups, nbits):
    return (np.bincount(groups, weights=(np.asarray(codes,dtype=np.int64)&1), minlength=nbits).astype(np.int64)&1).astype(np.uint8)


def embed(codes, groups, order, allowed, target):
    codes=np.asarray(codes)
    if codes.dtype.kind not in 'iu' or allowed.shape!=(2,len(codes)):
        raise ValueError('Expected integer codes and two directional feasibility masks')
    if sorted(np.asarray(order).tolist())!=list(range(len(codes))):
        raise ValueError('Order must be a permutation')
    needs=parities(codes,groups,len(target))!=target
    mismatch=int(needs.sum())
    out=codes.astype(np.int64).copy();selected=[]
    for i in order:
        bit=int(groups[i])
        if not needs[bit]:continue
        for d,step in enumerate((-1,1)):
            if allowed[d,i]:
                out[i]+=step;needs[bit]=False;selected.append((int(i),int(step),bit));break
    if np.any((out<-32768)|(out>32767)):raise ValueError('Integer overflow')
    cover=np.bincount(groups[np.any(allowed,axis=0)],minlength=len(target))
    return out.astype(np.int16),dict(initial_mismatch_groups=mismatch,changed=len(selected),
        infeasible_groups=np.flatnonzero(needs).tolist(),safe_positions_per_group=cover.tolist(),
        independent_dry_matrix_rank=int(np.count_nonzero(cover)),selected_edits=selected)
