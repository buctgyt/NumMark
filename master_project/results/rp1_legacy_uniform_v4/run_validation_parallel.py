"""Finish checkpoints, then use an audited AK-only execution implementation."""
from pathlib import Path
import sys,os,json,signal,time
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import legacy_uniform_v4 as run
from scripts.rp1 import parallel_key_trials_v4 as parallel
PROV=run.OUT/'provenance/parallel_validation_execution'

def worker(cfg,method,i):
    run.key_trials=parallel.key_trials
    r=run.one(cfg,method,'validation',i)
    p=run.OUT/'execution'/cfg['dataset']/method/'validation'/f'r{i}'/'record.json'
    meta=parallel.last_execution()
    if r['status']=='validation_complete_including_failures':
        assert meta and meta['family_count']==199 and meta['returned_rows']==398
        run.write(PROV/cfg['dataset']/method/f'r{i}.json',dict(record_path=str(p.relative_to(ROOT)),record_sha256=run.sha(p),execution=meta,
            config_path=str((run.CONFIG/f'{cfg["dataset"]}.json').relative_to(ROOT)),configuration_sha256=run.sha(run.CONFIG/f'{cfg["dataset"]}.json'),
            equivalence_summary='results/rp1_legacy_uniform_v4/provenance/parallel_key_trials_ak_only_equivalence.summary.json'))
    return {k:r[k] for k in ('dataset','method','phase','repeat','status','seconds','reason') if k in r}

def main():
    cfgs={d:run.read(run.CONFIG/f'{d}.json') for d in run.IDS}
    active=[]
    for d,cfg in cfgs.items():
        run.lock(cfg)
        for m in cfg['methods']:
            rr=[run.read(p) for p in (run.OUT/'execution'/d/m).glob('*/r*/record.json')]
            if not any(r['status'] in ('incompatible','execution_error') for r in rr):active.append((d,m))
    while True:
        missing=[];proofs={}
        for d,m in active:
            for i in range(3):
                p=run.OUT/'execution'/d/m/'calibration'/f'r{i}'/'record.json'
                try:r=run.read(p)
                except (FileNotFoundError,json.JSONDecodeError):missing.append((d,m,i));continue
                assert r['status']=='completed' and len(r['null_trials'])==198
                proofs[str(p.relative_to(ROOT))]=run.sha(p)
        if not missing:break
        print(json.dumps(dict(waiting_calibration=missing)),flush=True);time.sleep(15)
    ledger=run.read(run.OUT/'provenance/parallel_repeat_reschedule/interruption.json')
    for p,h in ledger['completed_record_sha256'].items():assert run.sha(ROOT/p)==h
    parent=82396
    if Path(f'/proc/{parent}').exists():
        command=Path(f'/proc/{parent}/cmdline').read_bytes().replace(b'\0',b' ').decode();assert 'run_remaining_parallel.py' in command
        children=list(map(int,Path(f'/proc/{parent}/task/{parent}/children').read_text().split()))
        for pid in children:
            try:os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:pass
        try:os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
        except ProcessLookupError:pass
    for p,h in proofs.items():assert run.sha(ROOT/p)==h
    qa=run.read(run.OUT/'provenance/parallel_key_trials_ak_only_equivalence.summary.json')
    assert qa['all_fields_and_order_exactly_equal'] and parallel.sha(ROOT/qa['source'])==qa['source_sha256']
    PROV.mkdir(parents=True,exist_ok=True)
    run.write(PROV/'switch.json',dict(calibration_checkpoints_sha256=proofs,prior799_completed_records_unchanged=True,
        no_incomplete_calibration_lost=True,terminated_parent_after_calibration_checkpoints=parent,
        orchestration_sha256=run.sha(__file__),AK_execution=parallel.implementation_metadata(199,12),outer_workers=8,
        maximum_parallel_AK_family_processes=96,scope='only execution scheduling differs; original detector, key generation, data, side information, scoring and frozen calibration unchanged'))
    os.environ['RP1_PARALLEL_KEY_TRIALS_LOG']=str(PROV/'calls.jsonl')
    jobs=[(cfgs[d],m,i) for d,m in active for i in range(3) if not (run.OUT/'execution'/d/m/'validation'/f'r{i}'/'record.json').exists()]
    print(json.dumps(dict(validation_jobs=len(jobs))),flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(worker,*args) for args in jobs]):print(json.dumps(f.result()),flush=True)
if __name__=='__main__':main()
