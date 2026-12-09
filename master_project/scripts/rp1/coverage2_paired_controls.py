"""Paired development-only diagnostics; no reselection or held-out retuning."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,re,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rp1'))
import coverage2_development as dev
from watermark.benchmark.common import dump,sha256
BASE=dev.OUT
cfg=dev.locked()
cfg=dict(cfg,seed=2026102402)
OUT=BASE/'paired_development'
original_derive=dev.derive
def paired_derive(root,label):
    for e in cfg['datasets']:
        for p in e['controls']:
            token='/'+p['name']+'/'
            if token in label:
                family=p['name'].split('_')[0]
                label=label.replace(token,'/'+family+'/')
                return original_derive(root,label)
    raise ValueError('unregistered pair label')
def run(workers):
    OUT.mkdir(exist_ok=False)
    dump(OUT/'protocol.json',dict(seed=cfg['seed'],configuration_sha256=sha256(ROOT/'configs/rp1/coverage_batch2/development.json'),
        method_module_sha256=sha256(ROOT/'src/watermark/benchmark/coverage2_methods.py'),
        key_rule='same dataset/family/repeat -> same embedding key across variants',
        selection='none; diagnostic development-only, original selected validation configurations already frozen',
        cases=72))
    dev.OUT=OUT;dev.locked=lambda:cfg;dev.derive=paired_derive
    rows=[]
    jobs=[(e['id'],p['name'],r) for e in cfg['datasets'] for p in e['controls'] for r in range(2)]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        for f in as_completed([pool.submit(dev.job,j) for j in jobs]):
            r=f.result();rows.append(r)
            print(json.dumps({k:r[k] for k in ['dataset','name','repeat','status']}),flush=True)
    dump(OUT/'summary.json',rows)
if __name__=='__main__':run(4)
