"""Read-only exact replay of every new record, failure and task array."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import dataset_expansion as panel
from watermark.benchmark.common import dump,sha256,json_value,quality
from watermark.benchmark.runner import detect_case,root_key,error_record
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation
from watermark.benchmark.input_checks import check_constraints,field_quality
from watermark.benchmark.expansion_tasks import ExpansionTask

OUT=ROOT/'results/rp1_dataset_expansion_v1'
CFG=ROOT/'configs/rp1/dataset_expansion_v1/protocol.json'


def check_case(path):
    path=Path(path);r=panel.read(path);cfg=panel.locked(CFG,OUT)
    e=next(e for e in cfg['datasets'] if e['id']==r['dataset'])
    p=next(p for p in e['methods'] if p['name']==r['method'])
    stage='method_initialization';calls=0
    try:
        data,mask,sel,m,label,key,payload=panel.context(cfg,e,p,r['phase'],r['repeat'])
        stage='embedding';proposal,side,diag=m.embed(sel.values,key,payload)
        stage='projection_serialization';y,projection=panel.project(sel.values,proposal,e)
        candidate=path.parent/'candidate.npz'
        assert sha256(candidate)==r['candidate_sha256']
        saved=data.read_candidate(candidate)
        assert np.array_equal(saved[mask],y) and np.array_equal(saved[~mask],data.values[~mask])
        assert json_value(side)==panel.read(path.parent/'side.json')
        assert json_value(diag)==r['embedding'] and json_value(projection)==r['projection']
        assert quality(sel.values,saved[mask])==r['quality']
        assert panel.physical_quality(e,sel.values,saved[mask],data.values[data.metadata['split']=='train'])==r['physical_quality']
        assert check_constraints(saved[mask],sel.metadata['column_ids'],e['value_constraints'])==r['input_validity']
        assert json_value(field_quality(sel.values,saved[mask],sel.metadata['column_ids']))==panel.read(path.parent/'field_quality.json')
        assert np.max(abs(saved[mask]-sel.values))<=1 and np.array_equal(saved,np.rint(saved))
        if r['phase']=='validation':
            stage='task_evaluation';task=ExpansionTask(e,data);metrics,arrays=task.evaluate(saved)
            assert json_value(metrics)==r['task']==panel.read(path.parent/'task.json')
            with np.load(path.parent/'task_arrays.npz',allow_pickle=False) as old:
                assert set(old.files)==set(arrays)
                for k,v in arrays.items():assert np.array_equal(old[k],v),k
        stage='correct_key_detection'
        pos=detect_case(m,sel.values,saved[mask],side,key,payload)
        un=detect_case(m,sel.values,sel.values,side,key,payload)
        assert json_value(pos)==r['positive'] and json_value(un)==r['unmarked_control']
        if r['phase']!='development':
            stage='negative_key_detection'
            trials=key_trials(m,sel.values,saved[mask],side,payload,root_key(cfg),label+'/null',cfg[r['phase']+'_families'])
            calls=len(trials);assert json_value(trials)==panel.read(path.parent/'null_trials.json')
            if r['phase']=='validation':
                thresholds=panel.read(OUT/'thresholds.json');ident=r['dataset']+'/'+r['method']
                expected=summarize_validation(pos,un,trials,thresholds[ident]['threshold'],cfg['target'],cfg['confidence']) if ident in thresholds else dict(assessment='unavailable_complete_calibration')
                assert expected==r['detection']
        assert r['status']=='evaluated'
        return dict(folder=r['folder'],exact_replay=True,null_calls=calls,task_replayed=r['phase']=='validation')
    except Exception as exc:
        if isinstance(exc,AssertionError) or r['status']=='evaluated':raise
        assert stage==r['failed_stage'] and type(exc).__name__==r['error_type'] and str(exc)==r['reason']
        assert error_record(exc,stage)['status']==r['status']
        return dict(folder=r['folder'],failure_reproduced=True,status=r['status'],null_calls=calls,task_replayed='task' in r)


def verify(workers):
    cfg=panel.locked(CFG,OUT);thresholds={}
    rows=panel.read(OUT/'calibration/summary.json')
    for e in cfg['datasets']:
        for p in e['methods']:
            rs=[r for r in rows if r['dataset']==e['id'] and r['method']==p['name']]
            if len(rs)!=3 or any(r['status']!='evaluated' for r in rs):continue
            full=[dict(r,null_trials=panel.read(OUT/r['folder']/'null_trials.json')) for r in rs]
            thresholds[e['id']+'/'+p['name']]=dict(threshold=freeze_threshold(full),calibration_instances=3,
                negative_key_families=297,positive_scores_not_used=True,source_folders=[r['folder'] for r in rs])
    assert thresholds==panel.read(OUT/'thresholds.json')
    assert sha256(OUT/'thresholds.json')==panel.read(OUT/'threshold_lock.json')['sha256']
    assert sha256(OUT/'calibration/summary.json')==panel.read(OUT/'threshold_lock.json')['calibration_summary_sha256']
    jobs=[p for ph in panel.PHASES for p in sorted((OUT/ph).glob('*/*/record.json'))]
    assert len(jobs)==252
    verified=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(check_case,p) for p in jobs]):
            verified.append(f.result());print(json.dumps(verified[-1]),flush=True)
    dump(OUT/'verification.json',dict(verified=True,cases=len(verified),exact_replay=True,
        task_arrays_recomputed=sum(r.get('task_replayed',False) for r in verified),
        null_calls_replayed=sum(r['null_calls'] for r in verified),all_three_calibration_instances_recomputed=True,
        code_and_input_locks_verified=True,records=verified))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    assert 1<=a.workers<=8
    verify(a.workers)
