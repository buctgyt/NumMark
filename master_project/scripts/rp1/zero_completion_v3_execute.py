"""Resume frozen zero jobs without Python worker-recycling queue stalls."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import traceback
from scripts.rp1 import zero_completion_v3 as run

def main():
    run.lock()
    cfg=run.ROOT/'configs/rp1/zero_completion_v3/execution_addendum.json'
    data=dict(protocol_sha256=run.sha(run.CFG),code_path=run.rel(Path(__file__)),code_sha256=run.sha(Path(__file__)),
        change='ProcessPoolExecutor without max_tasks_per_child; explicit pair context cache clearing retained',
        reason='Original worker recycling stalled after twelve completed pairs; saved results reused',
        method_changed=False,protocol_changed=False)
    if cfg.exists():assert run.read(cfg)==data
    else:run.write(cfg,data)
    errors=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        fs={pool.submit(run.pair,d,n):(d,n) for d in run.DATASETS for n in run.METHODS}
        for f in as_completed(fs):
            try:print('PAIR_COMPLETE',f.result(),flush=True)
            except Exception:errors.append(dict(pair=fs[f],traceback=traceback.format_exc()));print(errors[-1],flush=True)
    if errors:run.write(run.OUT/'resume_errors.json',errors);raise RuntimeError('Unresolved zero execution errors')
    print('ZERO_COMPLETED',flush=True)

if __name__=='__main__':main()
