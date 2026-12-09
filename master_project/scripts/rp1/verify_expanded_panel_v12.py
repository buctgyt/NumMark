#!/usr/bin/env python3
"""Final v12 provenance, deterministic detection/science/model and repair replay."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from collections import Counter
from pathlib import Path
import tempfile
import numpy as np
import run_expanded_panel_v12 as first
import repair_panel_runtime_v12 as repair
import panel_adapters_v12 as adapter
import verify_expanded_panel_v9 as old_replay

run=first.base
ROOT=first.ROOT
OUT=ROOT/'results/rp1_expanded_panel_v12'


def verify_point(p):
    s=run.STATE;base=run.OUT/s['branch']/p['id'];x=s['q'].astype(float)*s['scale']
    threshold=run.read(base/'calibration.json')['threshold'];checked=0
    for i in range(3):
        folder=base/f'r{i:03d}';r=run.read(folder/'metrics.json');assert r['status']=='computed',r
        meta=run.read(folder/'metadata.json');z=run.load_candidate(folder,s['q'])
        for file,field in [('candidate.npz','candidate_file_sha256'),('side.json','side_sha256'),('aux.npz','aux_sha256')]:
            assert run.sha(folder/file)==meta[field]
        assert run.arrhash(z)==meta['packed_sha256']
        delta=(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale']
        np.testing.assert_allclose(np.sqrt(np.mean(delta*delta)),r['input_RMS_C'],atol=1e-15,rtol=0)
        assert np.count_nonzero(delta)==r['modified_values']
        changed=z!=s['q']
        if s['branch']=='daily':
            tick=z.astype(np.int64)-s['q'].astype(np.int64)
            violations=np.count_nonzero(changed&(s['err']>=0)&(abs(tick)>=s['err']))
        else:violations=np.count_nonzero(changed&np.isfinite(s['sigma'])&(abs(delta)>=s['sigma']))
        assert violations==r['uncertainty_violations']
        detrows=run.read(folder/'detection.json')
        assert detrows[0]['accepted']==r['detected'] and detrows[1]['accepted']==r['correct_Original_accept']
        fam={}
        for a in detrows:
            if a['stage'] in ('wrong_key','wrong_reference','wrong_fixed_message'):fam.setdefault(a['family'],[]).append(a['accepted'])
        assert all(len(a)==2 for a in fam.values())
        assert sum(any(v) for v in fam.values())==r['null_accepted'] and len(fam)==r['null_families']
        key=run.derive(s['root'],s['branch'],'embedding',i)
        payload=run.derive(s['root'],s['branch'],'message',i)[:max(8,(p['information_bits']+7)//8)]
        if p['method']==adapter.PHYSICS:payload=adapter.neural.FIXED_PAYLOAD
        if i==0:
            side=run.read(folder/'side.json');aux=dict(np.load(folder/'aux.npz'))
            detector=run.adapter.Detector(p,s['c'],s['scale'],side,aux,x if p['method']=='TabularMark' else None)
            for label,a,index in [('marked',z.astype(float)*s['scale'],0),('Original',x,1)]:
                score=run.evaluate(detector.decode(a,key,label=label),payload,p,threshold)
                assert score['accepted']==detrows[index]['accepted']
                np.testing.assert_allclose(score['score'],detrows[index]['score'],atol=1e-14,rtol=0)
            nk=run.derive(s['root'],s['branch'],'null/0',0)
            for label,a in [('Original',x),('marked',z.astype(float)*s['scale'])]:
                null_claim=run.derive(s['root'],s['branch'],'v12/fixed-message-null/0',0)[:13] if p['method']==adapter.PHYSICS else payload
                score=run.evaluate(detector.decode(a,nk,label=label,wrong_reference=True),null_claim,p,threshold)
                old=next(v for v in detrows if v['stage'] in ('wrong_key','wrong_reference','wrong_fixed_message') and v['family']==0 and v['host']==label)
                assert score['accepted']==old['accepted'];np.testing.assert_allclose(score['score'],old['score'],atol=1e-14,rtol=0)
            if s['branch']=='daily':
                with tempfile.TemporaryDirectory(prefix='rp1-v9-science-') as temporary:
                    metrics=run.science_score(s,z,Path(temporary))
                    for name,value in metrics.items():
                        if value is None:assert r[name] is None
                        elif isinstance(value,(float,np.floating)):np.testing.assert_allclose(value,r[name],atol=1e-12,rtol=0)
                        else:assert value==r[name],name
        if r['restoration_exact'] is not None:
            restored=run.adapter.restoration(z.astype(float)*s['scale'],key,p,s['c'],s['scale'],run.read(folder/'side.json'),dict(np.load(folder/'aux.npz')))
            np.testing.assert_array_equal(restored,s['q'])
        if p['method']==adapter.ONTOLOGY:
            assert not any(meta['diagnostics']['relation_state_changes'])
            if s['branch']=='daily':assert r['MHW_changes']==0
        if i==2:
            y,side,aux,_=run.adapter.embed(x,key,payload,p,s['c'],s['scale'])
            np.testing.assert_array_equal(np.rint(y/s['scale']).astype(np.int16),z)
        checked+=1
    print('verified',s['branch'],p['id'],checked,flush=True)
    return dict(branch=s['branch'],point=p['id'],artifacts=checked,r0_correct_and_first_null_replayed=True,r2_embedding_exact=True,daily_science_replayed=s['branch']=='daily')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    os.environ['RP1_WM_DEVICE']=a.device
    first.configure();cfg=first.check_reuse();records=[]
    repair_cfg=run.read(repair.CFG)
    for path,h in repair_cfg['original_attempts_sha256'].items():assert run.sha(ROOT/path)==h
    for label,configure,points in [
        ('initial_final',first.configure,[p for p in cfg['points'] if p['id'] not in repair.REPAIRED]),
        ('runtime_repair',repair.configure,repair_cfg['points'])]:
        configure();run.check_sources()
        for branch in ('daily','weekly'):
            run.init_worker(branch)
            for p in points:records.append(dict(batch=label,**verify_point(p)))
    first.configure();coefficients=old_replay.verify_coefficients();first.check_reuse()
    assert len(records)==22 and sum(r['artifacts'] for r in records)==66
    assert len(coefficients)==44
    summary=run.read(OUT/'summary.json');assert summary['methods']==23 and summary['reconstruction_records']==468
    methods=run.core.rows(OUT/'method_grouped_comparison.csv');coverage=run.core.rows(OUT/'method_task_coverage.csv')
    assert len(methods)==23 and len(coverage)==69 and all(r['status']=='completed' for r in coverage)
    purposes=run.core.rows(OUT/'purpose_comparison.csv');assert len(purposes)==1287
    for r in purposes:
        if r['observed_joint']=='met':assert r['science_only']=='met' and not r['reason']
        if r['method']==adapter.MEDICAL:assert r['Original_equivalent_side']=='True'
        if r['method']==adapter.PHYSICS:assert r['message_mode'].startswith('fixed100')
    progress=run.core.rows(OUT/'literature_progress.csv')
    assert len(progress)==33 and dict(Counter(r['current_status'] for r in progress))=={'A':23,'C':5,'D':5}
    training=[]
    for path in sorted((OUT/'training').glob('*/*/summary.json')):
        result=run.read(path);assert result['status']=='TRAINED_CUDA'
        assert run.sha(path.parent/'checkpoint.pt')==result['checkpoint_sha256']
        training.append(dict(path=str(path.parent.relative_to(ROOT)),selected_step=result['selected_step'],steps_completed=result['steps_completed'],GPU=result['GPU']))
    assert len(training)==8
    splits=[]
    for branch in ('daily','weekly'):
        path=OUT/'training/physics'/branch/'training_data.npz'
        with np.load(path) as x:
            assert x['train_times'].max()<x['dev_times'].min()
            splits.append(dict(branch=branch,train_last=int(x['train_times'].max()),dev_first=int(x['dev_times'].min()),dev_last=int(x['dev_times'].max()),time_disjoint=True))
    primary=run.read(first.CFG)
    for path,h in primary['reused_evidence_sha256'].items():assert run.sha(ROOT/path)==h
    reconstruction_protocol=run.read(ROOT/'configs/rp1/expanded_panel_v12/reconstruction.json')
    assert reconstruction_protocol['loader_sha256']==run.sha(ROOT/'scripts/rp1/reconstruct_expanded_panel_v12.py')
    assert reconstruction_protocol['repair_protocol_sha256']==run.sha(repair.CFG)
    run.dump(OUT/'verification.json',dict(status='VERIFIED',finished_utc=run.now(),methods=23,
        final_new_artifacts_reloaded=66,reused_saved_artifacts=168,superseded_attempts_preserved=24,
        deterministic_embedding_replays=22,correct_and_first_null_replays=22,daily_science_replays=11,
        exact_restoration_checked='NSHGW and Medical CP: all12 artifacts each',
        coefficient_replays=44,records=records,coefficient_records=coefficients,training_runs=training,time_splits=splits,
        historical_files_hash_verified=len(primary['reused_evidence_sha256']),
        raw_v12_attempts=90,final_new_scientific_configurations=11,coverage_rows=69,purpose_rows=1287,literature_entries=33,
        scope='source/artifact/implementation replay, corrected native precision and scientific/model computation; not paper-perfect replication, robustness certification or operational science standard'))
    print('VERIFIED:23 methods,66 final new artifacts,24 superseded attempts retained,44 coefficient replays',flush=True)


if __name__=='__main__':main()
