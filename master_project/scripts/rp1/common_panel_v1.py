"""Single CLI for frozen common-panel preparation, execution and inspection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.runner import root_key,derive
from watermark.benchmark import common_panel as panel
from watermark.benchmark.datasets import load_dataset

OUT=ROOT/'results/rp1_common_panel_v1'
CFG=ROOT/'configs/rp1/common_panel_v1/protocol.json'
IDS={'AK':'N01','QIM':'N02','HGW':'N09','TabularMark':'N15','TAB-DRW':'N18','Sion':'N03',
     'WATERMILL':'N05','Shehab':'N04','NSHGW':'N10','SDHSW':'N11','B2Mark':'N16','WGTD':'G01'}

def build_config():
    old=panel.read(ROOT/'configs/rp1/coverage_batch1/protocol.json')
    cfg=dict(version='common-panel-v1',mode='fixed_engineering_comparison',seed=2026102501,
        repeats=dict(development=1,calibration=3,validation=3),calibration_families=99,validation_families=199,
        target=.05,confidence=.95,parameter_policy='fixed before development, no selection or validation retuning',
        key_policy='same dataset/phase/repeat shares embedding and negative-key family draws across methods',
        message_policy='independent 64-bit message per phase/repeat, common across methods and datasets',
        comparison='one shared max modification cap per dataset, native serialization and common task scoring support',
        limitations=['historically exposed existing inputs','three key/message instances, not independent datasets',
                     'conditional wrong-key intervals, not population FPR','no attack trials','no universal utility tolerance',
                     'D03 materialized lag-feature table, not consistent raw-series release'],
        candidate_decision='configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json',datasets=[])
    cfg['messages_hex']={phase:[derive(root_key(cfg),f'common-panel-v1/messages/{phase}/{i}')[:8].hex()
                         for i in range(cfg['repeats'][phase])] for phase in panel.PHASES}
    for phase in panel.PHASES:
        for msg in cfg['messages_hex'][phase]:
            assert set(np.unpackbits(np.frombuffer(bytes.fromhex(msg),np.uint8)))=={0,1}
    for prior in old['datasets']:
        e={k:v for k,v in prior.items() if k not in ['methods','calibration_selection','validation_selection','projection']}
        e['panel_rows']=dict(development=[0,4],calibration=[4,8],validation=[8,32]) if e['id']=='D04' else {}
        e['panel_splits']=dict(development='development',calibration='calibration',validation='train')
        data=load_dataset(e)
        dev=data.values[panel.row_mask(data,'development')]
        ticks=np.rint(dev/e['coverage_quantum']).astype(np.int64)
        domains=[[float(ticks[:,j].min()-1),float(ticks[:,j].max()+2)] for j in range(ticks.shape[1])]
        quantum=e['coverage_quantum'];s=.02 if e['id']=='D04' else 1.
        base=dict(quantum=quantum,budget_ticks=e['budget_ticks'],bounds_ticks=e['bounds_ticks'])
        definitions={
          'AK':('AK',dict(gamma=1,xi=1,quantum=quantum),'fixed keyed LSB presence'),
          'QIM':('QIM',dict(strength=s),'64 information bits + CRC16, tripled frame 240 bits'),
          'HGW':('HGW',dict(quantum=quantum,profile='B'),'existing SST-only range restriction; keep table incompatibility'),
          'TabularMark':('TabularMark',dict(p=s,nw=256 if e['id']=='D04' else 1024,k=20),'aligned Original required'),
          'TAB-DRW':('TAB-DRW-stable',dict(fraction=.1,attenuation=.1),'affine-preconditioned numerical variant from batch2'),
          'Sion':('Sion-control',dict(base,search_iterations=16),'64-bit main configuration; no 16-bit/large-budget substitution'),
          'WATERMILL':('WATERMILL-balanced',base,'balanced message assignment from batch2; pairing only'),
          'Shehab':('Shehab-control',dict(base,normalize=True,max_sweeps=8),'fixed normalization and 8 sweeps on every dataset; no tuning'),
          'NSHGW':('NSHGW',dict(quantum=quantum),'balanced 64 value groups; recovery side information'),
          'SDHSW':('SDHSW',dict(quantum=quantum,groups=4),'two-layer adaptation, four groups, frequency2'),
          'B2Mark':('B2Mark',dict(quantum=quantum,domains_ticks=domains),'presence-only development-fitted per-field domains'),
          'WGTD':('WGTD',dict(quantum=quantum),'numeric post-edit,32 tick period,8 green pairs')}
        e['methods']=[]
        for name in panel.METHOD_NAMES:
            adapter,p,note=definitions[name]
            e['methods'].append(dict(name=name,adapter=adapter,parameters=p,literature_id=IDS[name],
                function='presence' if name in ('AK','TabularMark','TAB-DRW','B2Mark','WGTD') else 'message',identity_note=note))
        cfg['datasets'].append(e)
    return panel.validate_config(cfg)

def prepare():
    cfg=build_config()
    OUT.mkdir(exist_ok=False);CFG.parent.mkdir(parents=True,exist_ok=False);dump(CFG,cfg)
    files=[*sorted((ROOT/'src/watermark/benchmark').glob('*.py')),
        *sorted((ROOT/'src/watermark/hgw_adapter').glob('*.py')),
        *sorted((ROOT/'SciWaterBench/owb').glob('*.py')),
        *[ROOT/p for p in ('src/watermark/literature_v9.py','src/watermark/literature_v11.py',
           'src/watermark/literature_v12.py','SciWaterBench/shehab_v083/method.py',
           'scripts/rp1/tabularmark_v3.py','scripts/rp1/expanded_methods_v4.py','scripts/rp1/expanded_methods_v5.py',
           'scripts/rp1/daily_mhw_dhw_v1.py','scripts/rp1/common_panel_v1.py',
           'scripts/rp1/verify_common_panel_v1.py','tests/test_common_panel_v1.py')]]
    inputs={e['path']:sha256(ROOT/e['path']) for e in cfg['datasets']}
    for e in cfg['datasets']:
        if 'reference_path' in e['task']:
            p=e['task']['reference_path'];inputs[p]=sha256(ROOT/p)
    receipt=ROOT/cfg['candidate_decision'];inputs[str(receipt.relative_to(ROOT))]=sha256(receipt)
    dump(OUT/'execution_lock.json',dict(configuration_sha256=sha256(CFG),
        code={str(p.relative_to(ROOT)):sha256(p) for p in files},inputs=inputs,
        frozen_before_any_common_panel_embedding=True,
        parameter_selection=False,historical_source='configs/rp1/coverage_batch1/protocol.json'))
    dump(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,numpy=np.__version__,
        scipy=scipy.__version__,platform=platform.platform(),threads_per_worker=1))
    print(json.dumps(dict(prepared=True,methods=12,datasets=3,planned_cases=252)),flush=True)

def run(phase,workers):
    cfg=panel.locked(CFG,OUT)
    if phase=='development' and not (OUT/'preflight/data_audit.json').exists():
        raise ValueError('Preflight required before development')
    if phase=='calibration' and not (OUT/'development/summary.json').exists():
        raise ValueError('Development records required before calibration')
    if phase=='validation':
        if not (OUT/'threshold_lock.json').exists():raise ValueError('Frozen calibration required before validation')
        if sha256(OUT/'thresholds.json')!=panel.read(OUT/'threshold_lock.json')['sha256']:
            raise ValueError('Threshold lock changed')
    (OUT/phase).mkdir(exist_ok=False)
    jobs=[(str(CFG),str(OUT),phase,e['id'],p['name'],r) for e in cfg['datasets'] for p in e['methods'] for r in range(cfg['repeats'][phase])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(panel.run_case,j) for j in jobs]):print(json.dumps(f.result()),flush=True)
    records=[panel.read(p) for p in sorted((OUT/phase).glob('*/*/record.json'))]
    assert len(records)==len(jobs)
    dump(OUT/phase/'summary.json',records)
    if phase=='calibration':print(json.dumps(panel.freeze_calibration(cfg,OUT)),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','preflight','development','calibration','validation'])
    ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    if not 1<=a.workers<=8:raise ValueError('Use 1..8 workers')
    if a.action=='prepare':prepare()
    elif a.action=='preflight':print(json.dumps(panel.preflight(CFG,OUT)),flush=True)
    else:run(a.action,a.workers)
