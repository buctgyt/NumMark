#!/usr/bin/env python3
"""Preserved initial attempts; explicit serialization/native-scale repair batch.

No trained weights, message parameters, data constraints or evaluator changed.
The ontology relation interface now evaluates native ticks using the exact
product scale and the same strict/computed HotSpot comparators as the evaluator.
"""
import argparse
import os
from pathlib import Path
import traceback
import numpy as np
import run_expanded_panel_v12 as first

base=first.base;ROOT=first.ROOT
OUT=first.OUT/'runtime_repair'
CFG=ROOT/'configs/rp1/expanded_panel_v12/runtime_repair.json'
REPAIRED={'physics_half','physics_full','ontology_b5','ontology_b10'}
original_adapter=first.adapter


def plain(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    return value


def exact_first_high(initial,predicate):
    """Locate the first accepted integer using the actual floating comparator."""
    result=np.asarray(initial,dtype=np.int64).copy()
    for _ in range(3):
        too_low=~predicate(result)
        too_high=predicate(result-1)
        if not (too_low.any() or too_high.any()):return result
        result+=too_low.astype(np.int64)-too_high.astype(np.int64)
    raise ValueError('Native threshold conversion did not converge')


class Adapter:
    PRESENCE=first.adapter.PRESENCE
    PHYSICS=first.adapter.PHYSICS
    MEDICAL=first.adapter.MEDICAL
    ONTOLOGY=first.adapter.ONTOLOGY
    neural=first.adapter.neural
    Detector=first.adapter.Detector
    restoration=staticmethod(first.adapter.restoration)

    @staticmethod
    def embed(x,key,payload,p,c,scale):
        if p['method']!=original_adapter.ONTOLOGY:
            y,side,aux,diag=original_adapter.embed(x,key,payload,p,c,scale)
            return y,side,aux,plain(diag)
        q=np.rint(x/scale).astype(np.int64)
        bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:p['information_bits']]
        if c['resolution']==.25:
            dates=np.datetime64('1982-01-01')+c['time_ids'].astype('timedelta64[D]')
            _,_,doy=base.science.calendar(dates)
            cl=np.load(base.core.REF/'mhw_climatology.npz');mmm=np.load(base.core.REF/'dhw_climatology.npz')['mmm'][:,None]
            threshold=cl['threshold'][doy].T
            first_heat=exact_first_high(np.floor(threshold/scale)+1,lambda tick:tick*scale>threshold)
            first_hot=exact_first_high(np.ceil((mmm+1)/scale),lambda tick:tick*scale-mmm>=1.)
            refs=[(first_heat,True),(first_hot,True)]
            states=[lambda tick:tick*scale>threshold,lambda tick:tick*scale-mmm>=1.]
            names=['strict SST>fixed p90 using exact native scale','computed (SST-MMM)>=1 using exact native scale']
        else:
            prior,names=original_adapter.references(c,x.shape[1]);threshold=prior[0][0]*.01
            cut=exact_first_high(np.floor(threshold/scale)+1,lambda tick:tick*scale>threshold)
            refs=[(cut,True)];states=[lambda tick:tick*scale>threshold]
        lo,hi=original_adapter.classical.relation_bounds(q,refs,int(np.floor(p['bound_C']/scale+1e-9)))
        z,side,diag=original_adapter.classical.ontology_embed(q,original_adapter.groups(c,key,len(bits)),bits,lo,hi,p)
        actual_changes=[int(np.count_nonzero(f(q)!=f(z))) for f in states]
        assert not any(actual_changes),'semantic constraint bug; candidate must not be reported as a successful implementation'
        diag.update(relation_definitions=names,relation_state_changes=actual_changes,native_scale=scale,
            repair='exact integer cutpoints checked with evaluator-equivalent floating comparators; no science-based parameter retuning',
            access='Original states at embed; center phase only at detection')
        return z*scale,side,{},plain(diag)


def configure():
    base.OUT=OUT;base.CFG=CFG;base.adapter=Adapter;base.one_configuration=one_configuration


def one_configuration(p):
    saved=(first.OUT,first.adapter,first.dump)
    try:
        first.OUT=OUT;first.adapter=Adapter
        first.dump=lambda path,value:base.core.dump(path,plain(value))
        return first.one_configuration(p)
    finally:
        first.OUT,first.adapter,first.dump=saved


def initialize():
    if CFG.exists():raise FileExistsError(CFG)
    initial=ROOT/'results/rp1_expanded_panel_v12'
    first.check_reuse();cfg=base.read(first.CFG)
    provenance={str(f.relative_to(ROOT)):base.sha(f) for branch in ('daily','weekly') for point in REPAIRED
        for f in (initial/branch/point).rglob('*') if f.is_file()}
    cfg.update(id='rp1_expanded_panel_v12_runtime_repair',created_utc=base.now(),
        points=[p for p in cfg['points'] if p['id'] in REPAIRED],methods=2,
        repair_reason='JSON numpy scalar metadata failure; ontology native-scale/comparator mismatch, not a scientific method failure',
        original_attempts_sha256=provenance,
        source_sha256={**cfg['source_sha256'],str(Path(__file__).relative_to(ROOT)):base.sha(Path(__file__))})
    base.dump(CFG,cfg);base.dump(OUT/'protocol.json',cfg)
    base.dump(OUT/'repair_record.json',dict(reason=cfg['repair_reason'],superseded_points=sorted(REPAIRED),
        original_attempts=24,physics_metadata_failures=12,ontology_scale_corrections=12,
        unchanged='all weights, parameter settings, keys/messages, science definitions, data constraints and evaluation code',
        scope='technical repair after initial outputs, not a blind evaluation claim'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','embed-daily','embed-weekly']);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    os.environ['RP1_WM_DEVICE']=a.device
    if a.stage=='initialize':return initialize()
    configure();base.check_sources()
    path=OUT/'execution'/f'{a.stage}.json';base.dump(path,dict(status='RUNNING',pid=os.getpid(),started_utc=base.now()))
    try:
        base.run_embeddings(a.stage.split('-')[1],2);base.check_sources()
        base.dump(path,dict(status='COMPLETE',finished_utc=base.now()))
    except Exception:
        base.dump(path,dict(status='FAILED',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
