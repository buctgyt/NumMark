"""Frozen 12-method expansion on three newly prepared real datasets."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import dataset_expansion as panel
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.runner import derive,root_key

OUT=ROOT/'results/rp1_dataset_expansion_v1'
CFG=ROOT/'configs/rp1/dataset_expansion_v1/protocol.json'


def build_config():
    old=panel.read(ROOT/'configs/rp1/common_panel_v1/protocol.json')
    template=old['datasets'][0]['methods']
    cfg=dict(version='dataset-expansion-v1',seed=2026102601,
        repeats=dict(development=1,calibration=3,validation=3),
        calibration_families=99,validation_families=199,target=.05,confidence=.95,
        parameter_policy='fixed engineering configurations, no selection or validation retuning',
        comparison='same per-dataset raw supports, per-field grid, max one tick, payload and null protocol',
        limitations=['one fixed parameter point','three key/message repeats, not independent datasets',
            'field grids are analysis precision, not instrument uncertainty or usability tolerances',
            'one household with exact hourly sampling','Beijing calendar2015 subset, all12 stations',
            'existing three datasets reused unchanged, scenarios differ and remain stratified',
            'no attacks or universal scientific usability judgment'],datasets=[])
    cfg['messages_hex']={ph:[derive(root_key(cfg),f'dataset-expansion-v1/messages/{ph}/{r}')[:8].hex()
        for r in range(cfg['repeats'][ph])] for ph in panel.PHASES}
    for prior in panel.read(OUT/'prepared_datasets.json'):
        e=dict(prior);data=load_dataset(e);e['column_names']=data.metadata['column_ids'].astype(str).tolist()
        e['columns']=e['column_names']
        # Normalize the prepared domain declaration into executable tick checks.
        e['value_constraints']={c:dict(integer=True,**({'min':0} if lo==0 else {})) for c,(lo,hi) in zip(e['column_names'],e['bounds_ticks'])}
        dev=data.values[data.metadata['split']=='development']
        domains=[[float(dev[:,j].min()-1),float(dev[:,j].max()+2)] for j in range(dev.shape[1])]
        e['methods']=json.loads(json.dumps(template))
        for p in e['methods']:
            params=p['parameters']
            if 'bounds_ticks' in params:params['bounds_ticks']=e['bounds_ticks']
            if 'domains_ticks' in params:params['domains_ticks']=domains
            p['identity_note']+='; field-specific ticks, public row/field table view'
        cfg['datasets'].append(e)
    return panel.validate_config(cfg)


def freeze():
    cfg=build_config();CFG.parent.mkdir(exist_ok=False);dump(CFG,cfg)
    old=panel.read(ROOT/'results/rp1_common_panel_v1/execution_lock.json')
    files=set(old['code'])
    files.update(['src/watermark/benchmark/dataset_expansion.py','src/watermark/benchmark/expansion_tasks.py',
        'scripts/rp1/fetch_dataset_expansion_v1.py','scripts/rp1/prepare_dataset_expansion_v1.py',
        'scripts/rp1/dataset_expansion_v1.py','scripts/rp1/verify_dataset_expansion_v1.py',
        'tests/test_dataset_expansion_v1.py'])
    inputs={}
    for e in cfg['datasets']:
        for p in [e['path'],e['task']['reference_path'],*e['source_files']]:inputs[p]=sha256(ROOT/p)
    inputs['results/rp1_common_panel_v1/main_table.json']=sha256(ROOT/'results/rp1_common_panel_v1/main_table.json')
    inputs['configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json']=sha256(ROOT/'configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json')
    dump(OUT/'execution_lock.json',dict(configuration_sha256=sha256(CFG),code={p:sha256(ROOT/p) for p in sorted(files)},
        inputs=inputs,frozen_before_any_embedding=True,parameter_selection=False,
        old_protocol='configs/rp1/common_panel_v1/protocol.json'))
    dump(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),threads_per_worker=1))
    print(json.dumps(dict(frozen=True,methods=12,new_datasets=3,planned_records=252)),flush=True)


def run(phase,workers):
    cfg=panel.locked(CFG,OUT)
    if phase=='development':assert (OUT/'preflight/data_audit.json').exists()
    if phase=='calibration':assert (OUT/'development/summary.json').exists()
    if phase=='validation':
        lock=panel.read(OUT/'threshold_lock.json')
        assert lock['sha256']==sha256(OUT/'thresholds.json')
        assert lock['calibration_summary_sha256']==sha256(OUT/'calibration/summary.json')
    (OUT/phase).mkdir(exist_ok=False)
    jobs=[(str(CFG),str(OUT),phase,e['id'],p['name'],r) for e in cfg['datasets'] for p in e['methods'] for r in range(cfg['repeats'][phase])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(panel.run_case,j) for j in jobs]):print(json.dumps(f.result()),flush=True)
    rows=[panel.read(p) for p in sorted((OUT/phase).glob('*/*/record.json'))]
    assert len(rows)==len(jobs)
    dump(OUT/phase/'summary.json',rows)
    if phase=='calibration':print(json.dumps(panel.freeze_calibration(cfg,OUT)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','preflight','development','calibration','validation'])
    ap.add_argument('--workers',type=int,default=6);a=ap.parse_args();assert 1<=a.workers<=8
    if a.action=='freeze':freeze()
    elif a.action=='preflight':print(json.dumps(panel.preflight(CFG,OUT)),flush=True)
    else:run(a.action,a.workers)
