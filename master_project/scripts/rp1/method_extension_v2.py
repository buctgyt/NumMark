"""Freeze, preflight and execute four new methods on the existing six datasets."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import method_extension2 as panel
from watermark.benchmark.coverage4_methods import NAMES,CAPABILITIES
from watermark.benchmark.common import dump,sha256

OUT=ROOT/'results/rp1_method_extension_v2'
CFG=ROOT/'configs/rp1/method_extension_v2/protocol.json'


def build_config():
    cfg=dict(version='method-extension-v2',repeats=dict(development=1,calibration=3,validation=3),
        calibration_families=99,validation_families=199,target=.05,confidence=.95,
        parameter_policy='fixed before any development/calibration/validation embedding; no retuning',
        comparison='reuse exact parent inputs, supports, keys/messages, null draws, budget, precision and task definitions',
        old_methods=16,new_methods=4,total_methods=20,registered_methods=33,datasets=[])
    for kind,path,result in [('common','configs/rp1/common_panel_v1/protocol.json','results/rp1_common_panel_v1'),
                             ('expanded','configs/rp1/dataset_expansion_v1/protocol.json','results/rp1_dataset_expansion_v1')]:
        parent=panel.read(ROOT/path)
        for prior in parent['datasets']:
            e={k:v for k,v in prior.items() if k!='methods'}
            e.update(parent_kind=kind,parent_protocol=path,parent_results=result)
            base=dict(quantum=e['coverage_quantum'],budget_ticks=e['budget_ticks'],bounds_ticks=e['bounds_ticks'])
            e['methods']=[]
            for name in NAMES:
                p=dict(base)
                if name in ('RCV','Dataset-DWT'):p['window_length']=8
                if name=='Dataset-DWT':p.update(information_bits=64,coefficient_frame=4,ratio=1.001,reference_base=1.,max_cells=2**31)
                if name=='Medical-CP':p['fit_path']='results/rp1_method_extension_v2/preflight/medical_cp_fit.json'
                e['methods'].append(dict(name=name,parameters=p,literature_id=CAPABILITIES[name]['literature_id'],
                    function=CAPABILITIES[name]['function'],implementation=CAPABILITIES[name]['identity'],
                    comparison_group=CAPABILITIES[name]['comparison_group']))
            cfg['datasets'].append(e)
    return panel.validate_config(cfg)


def freeze():
    cfg=build_config();OUT.mkdir(exist_ok=False);CFG.parent.mkdir(exist_ok=False);dump(CFG,cfg)
    parent=panel.read(ROOT/'results/rp1_method_extension_v1/execution_lock.json')
    files=set(parent['code'])
    files.update(['src/watermark/benchmark/coverage4_methods.py','src/watermark/benchmark/method_extension2.py',
        'scripts/rp1/method_extension_v2.py','scripts/rp1/verify_method_extension_v2.py',
        'scripts/rp1/three_adapted_methods_v4.py','scripts/rp1/expanded_methods_v5.py',
        'tests/test_method_extension_v2.py'])
    files.update(['src/watermark/literature_v11.py','src/watermark/literature_v12.py','scripts/rp1/expanded_methods_v4.py'])
    inputs=dict(parent['inputs'])
    for p in ['configs/rp1/common_panel_v1/protocol.json','configs/rp1/dataset_expansion_v1/protocol.json',
              'results/rp1_method_extension_v1/main_table_16methods_6datasets.json',
              'results/rp1_three_adapted_v4/adapted_hash_v4.so']:
        inputs[p]=sha256(ROOT/p)
    for e in cfg['datasets']:
        inputs[e['path']]=sha256(ROOT/e['path'])
        p=e['task'].get('reference_path')
        if p:inputs[p]=sha256(ROOT/p)
        for ph in panel.PHASES:
            p=e['parent_results']+'/'+ph+'/summary.json';inputs[p]=sha256(ROOT/p)
        p=e['parent_results']+'/preflight/'+e['id']+'_baseline.json';inputs[p]=sha256(ROOT/p)
    dump(OUT/'execution_lock.json',dict(configuration_sha256=sha256(CFG),
        code={p:sha256(ROOT/p) for p in sorted(files)},inputs=inputs,
        frozen_before_any_embedding=True,parameter_selection=False))
    dump(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),threads_per_worker=1))
    print(json.dumps(dict(frozen=True,new_combinations=24,planned_records=168)),flush=True)


def run(phase,workers):
    cfg=panel.locked(CFG,OUT)
    if phase=='development':assert (OUT/'preflight/interfaces.json').exists()
    if phase=='calibration':assert (OUT/'development/summary.json').exists()
    if phase=='validation':
        lock=panel.read(OUT/'threshold_lock.json')
        assert sha256(OUT/'thresholds.json')==lock['sha256']
        assert sha256(OUT/'calibration/summary.json')==lock['calibration_summary_sha256']
    (OUT/phase).mkdir(exist_ok=False)
    jobs=[(str(CFG),str(OUT),phase,e['id'],p['name'],r) for e in cfg['datasets'] for p in e['methods'] for r in range(cfg['repeats'][phase])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(panel.run_case,j) for j in jobs]):print(json.dumps(f.result()),flush=True)
    rows=[panel.read(p) for p in sorted((OUT/phase).glob('*/*/record.json'))]
    assert len(rows)==len(jobs);dump(OUT/phase/'summary.json',rows)
    if phase=='calibration':print(json.dumps(panel.freeze_calibration(cfg,OUT)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','preflight','development','calibration','validation'])
    ap.add_argument('--workers',type=int,default=6);a=ap.parse_args();assert 1<=a.workers<=8
    if a.action=='freeze':freeze()
    elif a.action=='preflight':print(json.dumps(panel.preflight(CFG,OUT)),flush=True)
    else:run(a.action,a.workers)
