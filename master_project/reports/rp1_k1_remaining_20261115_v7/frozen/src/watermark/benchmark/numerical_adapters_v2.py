"""Numerical-only batch adapters on a shared, explicitly engineered fixed-point input.

The precision is an experimental representation, never a measurement resolution.
Training-only scales and domains are frozen before calibration. All methods see
the same represented clean input. Projection precedes saving and detection.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from .common import Incompatible
from . import coverage2_methods as c2, coverage3_methods as c3, coverage4_methods as c4

NAMES = ('AK','QIM','TabularMark','TAB-DRW','Sion','WATERMILL','Shehab',
         'NSHGW','SDHSW','B2Mark','WGTD','Farfoura-PEE','GAHSW','SCPW','PKF',
         'RCV','Dataset-DWT','Ontology-guided')

class NumericalMethod:
    """Preserve the detector API while making the actual coordinate mapping explicit."""
    def __init__(self,method,ds): self.method,self.ds=method,ds
    def __getattr__(self,key): return getattr(self.method,key)
    def embed(self,x,key,payload):
        y,side,diag=self.method.embed(x,key,payload)
        diag=dict(diag)
        if 'mapping' in diag:
            diag['mapping']='same-field observation pairs; real adjacent sample indices within entities for sequences; public record order for tables'
        if self.method.name=='Ontology-guided':
            diag['relations']='negative/zero/positive engineering scalar states; not domain utility thresholds'
        diag['input_representation']='training-fitted engineering fixed-point values, not measurement resolution'
        diag['time_coordinate']='sample_index' if 'sample_index' in self.ds.metadata else 'none; unordered numerical records'
        if self.method.name=='RCV':diag['reference_target_pair']=self.method.blocks[0][0]
        return y,side,diag

@dataclass
class Representation:
    columns: list
    quantum: np.ndarray
    std: np.ndarray
    integer: np.ndarray
    nonnegative: np.ndarray

    @classmethod
    def fit(cls, train, columns, integer_fields=(), nonnegative_fields=()):
        columns = list(map(str, columns)); x = np.asarray(train,float).reshape(-1,len(columns))
        if not np.isfinite(x).all(): raise ValueError('Nonfinite training values')
        def mask(fields):
            return np.array([j in fields or col in fields for j,col in enumerate(columns)])
        integer=mask(integer_fields); nonnegative=mask(nonnegative_fields)
        std=x.std(0); quantum=np.where(std>0,std/1000.,1.)
        quantum[integer]=1.
        return cls(columns,quantum,std,integer,nonnegative)

    def encode(self,x):
        z=np.asarray(x,float)/self.quantum
        if not np.isfinite(z).all() or np.max(abs(z))>=2**45: raise ValueError('Unsafe fixed-point range')
        return np.rint(z).astype(np.float64)

    def decode(self,x): return np.asarray(x,float)*self.quantum

    def project(self,proposal,original,budget_ticks=None):
        # Physical per-field budget is 1% training SD, not 10 native integer units.
        b=np.floor(.01*self.std/self.quantum+1e-10)
        if budget_ticks is not None: b=np.minimum(b,budget_ticks)
        x=np.asarray(original,float); y=np.asarray(proposal,float)
        if not np.isfinite(y).all(): raise ValueError('Nonfinite proposal')
        y=np.maximum(x-b,np.minimum(x+b,np.rint(y)))
        y=np.where(self.nonnegative,np.maximum(y,0),y)
        return y

    def to_dict(self):
        return dict(columns=self.columns,quantum=self.quantum.tolist(),training_std=self.std.tolist(),
            integer_fields=self.integer.tolist(),nonnegative_fields=self.nonnegative.tolist(),
            physical_budget=(.01*self.std).tolist(),budget_ticks=np.floor(.01*self.std/self.quantum+1e-10).tolist(),
            precision_role='engineering fixed-point; training SD/1000, declared integer fields retain unit grid',
            fit_source='training numeric inputs only')

def selected(values,row_ids,column_ids,context,sequence_length=None,sample_index=None):
    values=np.asarray(values,float); n,p=values.shape
    meta=dict(row_ids=np.asarray(row_ids).astype(str),column_ids=np.asarray(column_ids).astype(str))
    if len(meta['row_ids'])!=n: raise ValueError('One public row identity per flattened row required')
    if sequence_length is not None:
        if n%sequence_length: raise ValueError('Sequence support must contain complete windows')
        meta['entity']=np.arange(n)//sequence_length
        meta['sample_index']=np.arange(n)%sequence_length
    elif sample_index is not None:
        meta['entity']=np.zeros(n,int);meta['sample_index']=np.asarray(sample_index,int)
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
                budget_ticks=10,sequence_length=None,sample_index=None,payload_bytes=8):
    if name not in NAMES: raise Incompatible('Method outside registered numerical batch')
    ds=selected(values2D,row_ids,column_ids,context,sequence_length,sample_index)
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
    method.capability=dict(method.capability,representation='shared-training-fixed-point-v2')
    return NumericalMethod(method,ds)
