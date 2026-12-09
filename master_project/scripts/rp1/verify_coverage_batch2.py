"""Explicit phase enumeration: development records use a different schema."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/rp1'),str(ROOT/'src')]
import run_coverage_batch2 as runner
import coverage2_development as dev
from watermark.benchmark.common import dump,sha256,json_value,quality
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.coverage2_methods import make_method
from watermark.benchmark.runner import derive,root_key,detect_case,error_record
from watermark.benchmark.detection_protocol import freeze_threshold
from run_coverage_batch1 import project
OUT=runner.OUT
def read(p):return json.loads(Path(p).read_text())
def replay_dev(args):
    path,paired=args;r=read(path);cfg=dev.locked();e=next(e for e in cfg['datasets'] if e['id']==r['dataset']);p=next(p for p in e['controls'] if p['name']==r['name'])
    if paired:cfg=dict(cfg,seed=2026102402)
    family=p['name'].split('_')[0] if paired else p['name']
    key=derive(root_key(cfg),f"coverage2/development/{e['id']}/{family}/{r['repeat']}")
    try:
        d=dev.dev_data(e);payload=bytes.fromhex(p['message_hex']);m=make_method(p['name'],p['parameters'],d,len(payload))
        proposal,side,diag=m.embed(d.values,key,payload);y,projection=project(d.values,proposal,dict(e,budget_ticks=p['budget_ticks']))
    except Exception as exc:
        assert r['status']!='evaluated' and error_record(exc,'development')['status']==r['status']
        assert str(exc)==r['reason']
        return dict(folder=str(path.relative_to(OUT)),paired=paired,failure_reproduced=True)
    assert r['status']=='evaluated'
    full=load_dataset(e);saved=full.read_candidate(path.parent/('candidate'+full.suffix))
    mask=np.arange(len(full.values))<4 if e['id']=='D04' else full.metadata['split']=='development'
    assert np.array_equal(saved[mask],y) and np.array_equal(saved[~mask],full.values[~mask])
    assert json_value(side)==r['side'] and json_value(diag)==r['embedding'] and json_value(projection)==r['projection']
    assert quality(d.values,saved[mask])==r['quality']
    assert json_value(detect_case(m,d.values,saved[mask],side,key,payload))==r['positive']
    assert json_value(detect_case(m,d.values,d.values,side,key,payload))==r['unmarked']
    return dict(folder=str(path.relative_to(OUT)),paired=paired,exact_replay=True,key_sha256=__import__('hashlib').sha256(key).hexdigest())
def main(workers,phase):
    cfg=runner.locked()
    if phase=='main':
        thresholds={}
        for r in read(OUT/'calibration/summary.json'):
            if r['status']=='evaluated':thresholds[r['dataset']+'/'+r['method']]=freeze_threshold([dict(r,null_trials=read(OUT/r['folder']/'null_trials.json'))])
        assert thresholds==read(OUT/'thresholds.json')
        assert sha256(OUT/'thresholds.json')==read(OUT/'threshold_lock.json')['sha256']
        jobs=[p for ph in ['calibration','validation'] for p in sorted((OUT/ph).glob('*/*/record.json'))];fn=runner.replay
    else:
        assert (OUT/'paired_development/summary.json').exists()
        jobs=[(p,paired) for base,paired in [(OUT/'development',False),(OUT/'paired_development/development',True)] for p in sorted(base.glob('*/*/record.json'))];fn=replay_dev
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(fn,j) for j in jobs]):
            rows.append(f.result());print(json.dumps(rows[-1]),flush=True)
    result=dict(verified=True,cases=len(rows),exact_replay=True,records=rows)
    if phase=='main':
        result.update(null_calls=sum(r.get('null_calls',0) for r in rows),tasks=sum(r.get('task_replayed',False) for r in rows))
        assert result['cases']==96 and result['tasks']==72
    else:
        assert len(rows)==144
        # Same paired family/repeat has exactly one key across all its variants.
        grouped={}
        for row in rows:
            if not row['paired'] or 'key_sha256' not in row:continue
            parts=Path(row['folder']).parts;name=parts[-2];did=parts[-3]
            family=name.split('_')[0];repeat=name.rsplit('_r',1)[1]
            grouped.setdefault((did,family,repeat),set()).add(row['key_sha256'])
        assert all(len(keys)==1 for keys in grouped.values())
        result['paired_families_verified']=len(grouped)
    dump(OUT/('verification.json' if phase=='main' else 'development_verification.json'),result)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['main','development']);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();main(a.workers,a.phase)
