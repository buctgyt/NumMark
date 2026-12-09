"""Predeclared 2048-row capacity profile for Shehab's 64-bit configuration."""
from pathlib import Path
from functools import lru_cache
import sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as run
from scripts.rp1.covertype_expansion_v1_execute import normalize
NAME='Shehab-capacity2048'
original_context=run.context;original_instance=run.instance;original_write=run.write
CFG=run.CFG/'capacity2048.json'

@lru_cache(None)
def context(did,phase):
    c=dict(original_context(did,phase));a=c['a'];rep=c['rep']
    order=np.random.default_rng(int.from_bytes(run.seed(did,phase,'support')[:8],'big')).permutation(np.flatnonzero(a['split']==run.PHASES[phase]))
    idx=np.sort(order[:2048]);neg=np.sort(order[2048:4096]);x=rep.encode(a['values'][idx])
    c.update(idx=idx,neg=neg,x=x,raw=a['values'][idx],represented=rep.decode(x),ids=a['row_ids'][idx].astype(str))
    return c

def instance(name,did,phase,x=None,ids=None):
    assert name==NAME
    return original_instance('Shehab',did,phase,x,ids)

@lru_cache(None)
def control(did,phase):
    p=run.OUT/'capacity_controls'/did/phase
    return run.read(p/'record.json'),dict(np.load(p/'arrays.npz',allow_pickle=False))

def write(path,value):
    value=normalize(value)
    if path.name=='record.json' and value.get('method'):
        value=dict(value,capacity_profile_sha256=run.sha(CFG),base_method='Shehab',comparison_group='capacity2048-separate-support')
    original_write(path,value)

if __name__=='__main__':
    run.check_frozen();run.context=context;run.instance=instance;run.control=control;run.write=write
    for phase in run.PHASES:
        p=run.OUT/'capacity_controls/D24'/phase
        if (p/'record.json').exists():continue
        c=context('D24',phase);original=run.evaluate('D24',phase,c['raw']);represented=run.evaluate('D24',phase,c['represented'])
        processed=c['rep'].decode(run.precision2(c,c['x']));pt=run.evaluate('D24',phase,processed)
        p.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(p/'arrays.npz',indices=c['idx'],negative_indices=c['neg'],represented=c['represented'],
                            original_prediction=original.pop('prediction'),represented_prediction=represented.pop('prediction'),
                            processed_clean=processed,processed_prediction=pt.pop('prediction'))
        original_write(p/'record.json',dict(original_task=original,represented_task=represented,processed_task=pt,arrays_sha256=run.sha(p/'arrays.npz')))
    frozen=dict(parent_protocol_sha256=run.sha(run.CFG/'protocol.json'),reason='512-row preflight failed before embedding; existing64-bit Shehab minimum1280 selected values',
                information_bits=64,support_rows=2048,other_rows=2048,repeats=run.REPEATS,threshold='same calibration-null protocol; separate larger support',
                code_file=str(Path(__file__).relative_to(ROOT)),code_sha256=run.sha(Path(__file__)),
                serializer_sha256=run.sha(ROOT/'scripts/rp1/covertype_expansion_v1_execute.py'),
                controls={str(p.relative_to(ROOT)):run.sha(p) for p in (run.OUT/'capacity_controls').rglob('*') if p.is_file()})
    if CFG.exists():assert run.read(CFG)==frozen
    else:original_write(CFG,frozen)
    print(run.run_combo(('D24',NAME)),flush=True)
