#!/usr/bin/env python3
"""Replay all 60 new saved artifacts; keep old 108 immutable and source-bound."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import run_expanded_panel_v11 as first
import refine_energy_v11 as refined
import verify_expanded_panel_v9 as replay

base=first.base


def main():
    first.configure();first.check_reuse()
    records=[];coefficients=[]
    for label,configure in [('initial',first.configure),('energy_refinement',refined.configure)]:
        configure();cfg=base.check_sources()
        for branch in ['daily','weekly']:
            base.init_worker(branch)
            for p in cfg['points']:
                rec=replay.verify_point(p);records.append(dict(batch=label,**rec))
        coefficients += [dict(batch=label,**r) for r in replay.verify_coefficients()]
        base.check_sources()
    first.configure();cfg=first.check_reuse()
    assert len(records)==20 and sum(r['artifacts'] for r in records)==60
    assert len(coefficients)==40
    out=first.OUT
    coverage=base.core.rows(out/'method_task_coverage.csv')
    methods=base.core.rows(out/'method_grouped_comparison.csv')
    purposes=base.core.rows(out/'purpose_comparison.csv')
    summary=base.read(out/'summary.json')
    assert len(methods)==19 and len({r['method'] for r in methods})==19
    assert len(coverage)==57 and all(r['status']=='completed' for r in coverage)
    assert len(purposes)==924 and summary['reconstruction_records']==336
    for r in purposes:
        if r['observed_joint']=='met':assert r['science_only']=='met' and not r['reason']
    progress=base.core.rows(out/'literature_progress.csv')
    assert len(progress)==len({r['id'] for r in progress})==33
    assert dict(Counter(r['current_status'] for r in progress))=={'A':19,'B':4,'C':5,'D':5}
    training=[]
    for folder in [out/'training',out/'energy_refinement/training']:
        for branch in ['daily','weekly']:
            f=folder/branch;s=base.read(f/'summary.json');assert s['status']=='TRAINED_CUDA' and s['steps_completed']==4000
            assert base.sha(f/'checkpoint.pt')==s['checkpoint_sha256']
            training.append(dict(path=str(f.relative_to(first.ROOT)),selected_step=s['selected_step'],checkpoint_sha256=s['checkpoint_sha256'],steps=4000,GPU=s['GPU']))
    # Training/development windows cannot overlap in time or touch the 2020 host.
    splits=[]
    for branch in ['daily','weekly']:
        p=out/'training'/branch
        with np.load(p/'training_windows.npz') as a:
            assert a['train_starts'].max()+30<=a['dev_starts'].min()
            plan=base.read(p/'plan.json')
            assert a['dev_starts'].max()+30<=plan['time_periods'][1][1]
            splits.append(dict(branch=branch,train_last_exclusive=int(a['train_starts'].max()+30),dev_first=int(a['dev_starts'].min()),dev_last_exclusive=int(a['dev_starts'].max()+30),time_disjoint=True))
    base.dump(out/'verification.json',dict(status='VERIFIED',finished_utc=base.now(),new_artifacts_reloaded=60,
        existing_artifacts_hash_verified=108,existing_files_hash_verified=len(cfg['reused_v9_sha256']),
        deterministic_embedding_replays=20,correct_and_first_null_replays=20,daily_science_replays=10,
        coefficient_replays=40,records=records,coefficient_records=coefficients,training=training,time_splits=splits,
        coverage_rows=57,methods=19,purpose_rows=924,literature_entries=33,
        scope='Artifact, source, detection and scientific/model replay; not exact original-paper replication, adversarial robustness or general scientific usability certification'))
    print('VERIFIED: 19 methods; 60 new and 108 reused artifacts; 57 task coverage rows',flush=True)


if __name__=='__main__':main()
