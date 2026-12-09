"""Bounded engineering lattices and explicit entity/time mapping for legacy data."""
import numpy as np
from . import numerical_adapters_v2 as v2
from .scientific_adapters_v3 import fit_representation as fit_v3
from .coverage4_methods import contiguous_windows
from .common import Incompatible
NAMES=v2.NAMES

class BoundedRepresentation(v2.Representation):
    def set_bounds(self,lower,upper):
        self.lower=np.asarray(lower,float);self.upper=np.asarray(upper,float)
        if np.any(self.lower>self.upper):raise ValueError('Reversed field bounds')
        self.tick_lower=np.ceil(self.lower/self.quantum)
        self.tick_upper=np.floor(self.upper/self.quantum)
        # Rounding of a lattice multiplication itself must not cross a bound.
        self.tick_lower=np.where(self.tick_lower*self.quantum<self.lower,self.tick_lower+1,self.tick_lower)
        self.tick_upper=np.where(self.tick_upper*self.quantum>self.upper,self.tick_upper-1,self.tick_upper)
        if np.any(self.tick_lower>self.tick_upper):raise ValueError('No lattice value within declared bounds')
        return self
    def encode(self,x):
        return np.clip(super().encode(x),self.tick_lower,self.tick_upper)
    def project(self,proposal,original,budget_ticks=None):
        return np.clip(super().project(proposal,original,budget_ticks),self.tick_lower,self.tick_upper)
    def to_dict(self):
        r=super().to_dict();r.update(boundary_policy='clamp to feasible integer ticks, before clean control and after embedding',lower_ticks=[None if not np.isfinite(x) else float(x) for x in self.tick_lower],upper_ticks=[None if not np.isfinite(x) else float(x) for x in self.tick_upper]);return r

def fit_representation(train,names,integers,nonnegative,metadata):
    rep=fit_v3(train,names,integers,nonnegative,metadata)
    rep.__class__=BoundedRepresentation
    bounds=metadata['_field_bounds']
    return rep.set_bounds(bounds[0],bounds[1])

from types import SimpleNamespace
from . import coverage2_methods as c2, coverage3_methods as c3, coverage4_methods as c4
NumericalMethod=v2.NumericalMethod
def selected(values,row_ids,column_ids,context,sequence_length=None,sample_index=None,entity=None):
    values=np.asarray(values,float); n,p=values.shape
    meta=dict(row_ids=np.asarray(row_ids).astype(str),column_ids=np.asarray(column_ids).astype(str))
    if len(meta['row_ids'])!=n: raise ValueError('One public row identity per flattened row required')
    if sequence_length is not None:
        if n%sequence_length: raise ValueError('Sequence support must contain complete windows')
        meta['entity']=np.arange(n)//sequence_length
        meta['sample_index']=np.arange(n)%sequence_length
    elif sample_index is not None:
        meta['entity']=np.zeros(n,int) if entity is None else np.asarray(entity);meta['sample_index']=np.asarray(sample_index,int)
        if len(meta['sample_index'])!=n: raise ValueError('Timestamp/support mismatch')
    return SimpleNamespace(values=values,metadata=meta,config=dict(id=context,kind='csv',domain='numerical'))

def pair_blocks(ds,name):
    n,p=ds.values.shape;grid=np.arange(n*p).reshape(n,p);meta=ds.metadata
    entities=meta.get('entity',np.zeros(n,int)); times=meta.get('sample_index'); all_pairs=[]
    for e in np.unique(entities):
        pairs=c3.real_pairs(np.flatnonzero(entities==e),times)
        if len(pairs): all_pairs.append(pairs)
    if not all_pairs: raise Incompatible('No complete same-entity adjacent observation pairs')
    ids=grid[np.concatenate(all_pairs).ravel()].T
    # Pair methods have no operation between pairs; aggregation prevents tiny
    # per-window optimizers while every pair still belongs to one real entity.
    return [('numeric-fields',ids)] if name=='SCPW' else [
        (str(col),ids[j:j+1]) for j,col in enumerate(meta['column_ids'])]

def temporal_blocks(ds,name,length=8):
    meta=ds.metadata
    if 'sample_index' not in meta: raise Incompatible('Unordered table is not a raw numeric time sequence')
    n,p=ds.values.shape; grid=np.arange(n*p).reshape(n,p); windows=[]
    for e in np.unique(meta['entity']):
        w=c4.contiguous_windows(np.flatnonzero(meta['entity']==e),meta['sample_index'],length)
        if len(w): windows.append(w)
    if not windows: raise Incompatible('No complete contiguous same-entity eight-sample windows')
    windows=np.concatenate(windows)
    if name=='Dataset-DWT': return [(str(c),grid[windows,j]) for j,c in enumerate(meta['column_ids'])]
    # Fixed physical pair, selected without inspecting detection outcomes.
    # D14: acceleration x/y; D15: temperatures TS1/TS2; D16: indoor T1/T2.
    ref,target=(4,2) if ds.config['id'].split('/')[0]=='D16' else (1,0)
    return [(f'reference-{meta["column_ids"][ref]}-target-{meta["column_ids"][target]}',
        np.stack([grid[windows,ref],grid[windows,target]],axis=1))]

def make_method(name,values2D,row_ids,column_ids,context,fit_ticks,
                budget_ticks=10,sequence_length=None,sample_index=None,payload_bytes=8,metadata=None):
    if name not in NAMES: raise Incompatible('Method outside registered numerical batch')
    metadata=metadata or {}
    if name=='RCV' and len(column_ids)<2:raise Incompatible('RCV needs two distinct physical fields; single-field data cannot supply reference/target')
    ds=selected(values2D,row_ids,column_ids,context,sequence_length,sample_index,metadata.get('_entity'))
    fit=np.asarray(fit_ticks).reshape(-1,len(column_ids)); b=int(budget_ticks)
    bounds=[[-2**40,2**40] for _ in column_ids]
    p=dict(quantum=1.,budget_ticks=b,bounds_ticks=bounds)
    if name in c3.NAMES:
        p.update(residual_fraction=.1,amplitude_ticks=max(1,b//2),width_ticks=32.)
        method=c3.Method(name,p,ds,payload_bytes)
        if name!='Farfoura-PEE':method.blocks=pair_blocks(ds,name)
    elif name in ('RCV','Dataset-DWT','Ontology-guided'):
        p.update(window_length=8,information_bits=64,coefficient_frame=4,ratio=1.001,reference_base=1.,max_cells=2**31)
        # Build legacy constructor with a temporary eight-sample layout, then
        # replace it by explicitly indexed real sample windows; no hours claimed.
        if name in ('RCV','Dataset-DWT'):
            blocks=temporal_blocks(ds,name)
            ds.metadata['time_hours']=ds.metadata['sample_index']
        method=c4.Method(name,p,ds,payload_bytes)
        if name in ('RCV','Dataset-DWT'):
            method.blocks=blocks;ds.metadata.pop('time_hours',None)
    else:
        if name=='AK': p=dict(quantum=1.,gamma=1,xi=1)
        elif name=='QIM':p=dict(strength=float(b))
        elif name=='TabularMark':p=dict(p=float(b),nw=min(1000,ds.values.size),k=500)
        elif name=='TAB-DRW':p=dict(base_method='TAB-DRW-stable')
        elif name=='WATERMILL':p.update(base_method='WATERMILL-balanced')
        elif name=='Sion':p.update(base_method='Sion-control',search_iterations=16)
        elif name=='Shehab':p.update(base_method='Shehab-control',max_sweeps=2,normalize=True)
        elif name=='SDHSW':p.update(groups=4)
        elif name=='B2Mark':
            lo=fit.min(0);hi=fit.max(0);pad=np.maximum((hi-lo)*.05,32.)
            p.update(domains_ticks=np.stack([lo-pad,hi+pad],axis=1).tolist())
        method=c2.make_method(name,p,ds,payload_bytes)
    method.capability=dict(method.capability,representation='bounded-training-fixed-point-v4')
    return NumericalMethod(method,ds)

make_core=make_method
def make_method(name,values,ids,names,context,fit_ticks,metadata,budget_ticks=10,sequence_length=None,sample_index=None):
    result=make_core(name,values,ids,names,context,fit_ticks,budget_ticks=budget_ticks,sequence_length=sequence_length,sample_index=sample_index,metadata=metadata)
    if name=='RCV' and metadata.get('rcv_reference_field'):
        names=list(map(str,names));ref=names.index(metadata['rcv_reference_field']);target=names.index(metadata['rcv_target_field'])
        if ref==target:raise Incompatible('Reference and target must differ')
        meta=result.ds.metadata;grid=np.arange(values.size).reshape(values.shape);ww=[]
        for e in np.unique(meta['entity']):
            w=contiguous_windows(np.flatnonzero(meta['entity']==e),meta['sample_index'],8)
            if len(w):ww.append(w)
        if not ww:raise Incompatible('No complete same-entity physical time windows')
        w=np.concatenate(ww);result.method.blocks=[(f'reference-{names[ref]}-target-{names[target]}',np.stack([grid[w,ref],grid[w,target]],axis=1))]
    return result
