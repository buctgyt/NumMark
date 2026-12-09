"""Parallelize independent repeats without changing the frozen experiment."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import scientific_expansion_v3 as run

def main():
    cfg=run.read(run.CONFIG/'D20.json');run.lock(cfg);active=list(cfg['methods'])
    for phase in ('development','calibration','validation'):
        failed=set()
        with ProcessPoolExecutor(max_workers=36) as pool:
            fs=[pool.submit(run.one,cfg,method,phase,r) for method in active for r in range(cfg['repeats'][phase])]
            for f in as_completed(fs):
                r=f.result()
                print(json.dumps({k:r[k] for k in ('dataset','method','phase','repeat','status','reason','seconds') if k in r},ensure_ascii=False),flush=True)
                if r['status'] in ('execution_error','incompatible'):failed.add(r['method'])
        active=[m for m in active if m not in failed]
        print(json.dumps(dict(phase_complete=phase,remaining_methods=active)),flush=True)
if __name__=='__main__':main()
