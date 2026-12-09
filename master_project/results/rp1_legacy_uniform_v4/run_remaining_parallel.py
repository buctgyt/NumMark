"""Resume identical frozen jobs with independent repeats in parallel."""
from pathlib import Path
import sys,json,hashlib,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import legacy_uniform_v4 as run

def main():
    prov=run.OUT/'provenance/parallel_repeat_reschedule';p=prov/'interruption.json';info=run.read(p)
    for rel,h in info['completed_record_sha256'].items():assert run.sha(ROOT/rel)==h,rel
    moved=[]
    for folder in (run.OUT/'execution').glob('*/*/*/r*'):
        if folder.is_dir() and not (folder/'record.json').exists():
            dest=prov/'incomplete_artifacts'/folder.relative_to(run.OUT/'execution');dest.parent.mkdir(parents=True,exist_ok=True)
            assert not dest.exists();moved.append(str(folder.relative_to(ROOT)));shutil.move(str(folder),str(dest))
    run.write(prov/'resume.json',dict(completed_records_unchanged=len(info['completed_record_sha256']),incomplete_stages_archived=moved,scope='same frozen functions, config, parameters and seeds; only scheduling differs; incomplete wall time not a method result'))
    cfgs={d:run.read(run.CONFIG/f'{d}.json') for d in run.IDS}
    for c in cfgs.values():run.lock(c)
    for phase in ('development','calibration','validation'):
        jobs=[]
        for d,c in cfgs.items():
            for m in c['methods']:
                rr=[run.read(p) for p in (run.OUT/'execution'/d/m).glob('*/r*/record.json')]
                if any(r['status'] in ('execution_error','incompatible') for r in rr):continue
                jobs += [(c,m,phase,i) for i in range(c['repeats'][phase]) if not (run.OUT/'execution'/d/m/phase/f'r{i}'/'record.json').exists()]
        print(json.dumps(dict(phase=phase,pending_jobs=len(jobs))),flush=True)
        with ProcessPoolExecutor(max_workers=24) as pool:
            futures=[pool.submit(run.one,*args) for args in jobs]
            for f in as_completed(futures):
                r=f.result();print(json.dumps({k:r[k] for k in ('dataset','method','phase','repeat','status','seconds','reason') if k in r}),flush=True)
if __name__=='__main__':main()
