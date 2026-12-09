"""Physical-channel mappings; reuse the frozen v2 numerical algorithms."""
import numpy as np
from .numerical_adapters_v2 import Representation, make_method as make_v2, NAMES
from .coverage4_methods import contiguous_windows
from .common import Incompatible

def fit_representation(train,names,integers,nonnegative,metadata):
    rep=Representation.fit(train,names,integers,nonnegative)
    native=metadata.get('native_quantum')
    if native is not None:
        if isinstance(native,dict):native=[native[n] for n in names]
        native=np.broadcast_to(np.asarray(native,float),(len(names),)).copy()
        if not np.isfinite(native).all() or (native<=0).any():raise ValueError('Invalid native quantum')
        rep.quantum=native
    return rep

def make_method(name,values,ids,names,context,fit_ticks,metadata,budget_ticks=10,sequence_length=None,sample_index=None):
    result=make_v2(name,values,ids,names,context,fit_ticks,budget_ticks=budget_ticks,sequence_length=sequence_length,sample_index=sample_index)
    if name=='RCV' and metadata.get('rcv_reference_field'):
        names=list(map(str,names));ref=names.index(metadata['rcv_reference_field']);target=names.index(metadata['rcv_target_field'])
        if ref==target:raise Incompatible('Reference and target must differ')
        meta=result.ds.metadata;grid=np.arange(values.size).reshape(values.shape);windows=[]
        for entity in np.unique(meta['entity']):
            w=contiguous_windows(np.flatnonzero(meta['entity']==entity),meta['sample_index'],8)
            if len(w):windows.append(w)
        if not windows:raise Incompatible('No physical time windows')
        w=np.concatenate(windows)
        result.method.blocks=[(f'reference-{names[ref]}-target-{names[target]}',np.stack([grid[w,ref],grid[w,target]],axis=1))]
    return result
