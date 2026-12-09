"""ATBaM and Li2005 numerical K1 profiles. No truth message enters extraction."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.image_payload_v2 import ImageMessage, ATBAM
from watermark.benchmark.li2005_numeric_v1 import Li2005

AT='ATBaM-lattice64-v1'
LI='Li2005-lattice64-v1'


def instance(method,ids):
    if len(set(map(str,ids)))!=len(ids):
        raise ValueError('Unique stable row IDs required')
    if method==AT:
        return ImageMessage(ATBAM,ids,fixed_column=0,gamma=1,epsilon=3,arnold_rounds=5)
    if method==LI:
        return Li2005(ids,gamma=1,xi=1)
    raise ValueError('Unknown numerical extension')


def ticks(x,quantum):
    x=np.asarray(x);q=np.asarray(quantum)
    if x.ndim!=2 or q.shape!=(x.shape[1],) or not np.isfinite(q).all() or np.any(q<=0):
        raise ValueError('Positive registered per-field lattice required')
    a=np.rint(x/q)
    if not np.isfinite(a).all() or np.max(abs(a),initial=0)>=2**45:
        raise ValueError('Unsafe signed lattice')
    return a


def embed(method,x,ids,key,payload,quantum):
    a=ticks(x,quantum)
    if method==AT and a.shape[1]!=1:
        raise ValueError('ATBaM profile uses one predeclared field')
    model=instance(method,ids)
    changed,side,diag=model.embed(a,key,payload)
    if side:
        raise ValueError('Unexpected extraction side information')
    diag.update(selected_scalar_cells=len(x),candidate_scalar_cells=x.size,
                changed_tick_cells=int(np.count_nonzero(changed!=a)),
                extra_ecc_crc=False,original_information_bits=64,
                aggregation='native >= tie-to-one, inverse Arnold' if method==AT else 'native strict majority tau=0.5; ties erase',
                numeric_mapping='signed float64 integer lattice; public stable IDs',
                parameters=model.p)
    return changed*quantum,a*quantum,diag


def extract(method,received,ids,key,quantum):
    a=ticks(received,quantum)
    if method==AT and a.shape[1]!=1:
        raise ValueError('ATBaM profile uses one predeclared field')
    return instance(method,ids).detect(a,key,{})
