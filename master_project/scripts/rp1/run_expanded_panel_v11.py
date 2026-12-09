#!/usr/bin/env python3
"""Four new methods; reuse the frozen v9 evaluator, never mutate its artifacts."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import run_expanded_panel_v9 as base
import panel_adapters_v11 as adapter

ROOT=base.ROOT
OUT=ROOT/'results/rp1_expanded_panel_v11'
CFG=ROOT/'configs/rp1/expanded_panel_v11/protocol.json'
OLD_OUT=ROOT/'results/rp1_expanded_panel_v9'
OLD_CFG=ROOT/'configs/rp1/expanded_panel_v9/protocol.json'


def points():
    result=[]
    for tag,ratio in [('low',1.0005),('high',1.002)]:
        result.append(dict(id='dataset_dwt_'+tag,method='DatasetDWT-aligned-real-OISST-adapted',information_bits=16,
            ratio=ratio,reference_base=.001,coefficient_frame=3,max_cells=2048))
    for tag,maxbit in [('lsb',0),('bit1',1)]:
        result.append(dict(id='watermill_'+tag,method='WATERMILL-pairing-OISST-adapted',information_bits=16,
            max_bit=maxbit,max_pairs_per_group=32,valid_min_C=-3.,valid_max_C=40.))
    for tag,bound in [('low',.05),('high',.1)]:
        result.append(dict(id='sion_'+tag,method='Sion-statistical-OISST-adapted',information_bits=16,
            group_length=16,max_groups=512,confidence=.9,vfalse=.2,vtrue=.3,bound_C=bound,valid_min_C=-3.,valid_max_C=40.))
    for tag,scale in [('quarter',.25),('full',1.)]:
        result.append(dict(id='energy_'+tag,method='Energy-frequency-NN-OISST-adapted',information_bits=16,
            residual_scale=scale,max_frames=1024))
    return result


def configure():
    base.OUT=OUT;base.CFG=CFG;base.adapter=adapter
    # Keep v9 primary identities and paired randomization. New methods do not
    # turn these previously explored hosts or shared keys into independent data.


configure()


def design():
    path=OUT/'design.json'
    data=dict(date_local='2026-10-19',timezone='Asia/Shanghai',created_utc=base.now(),points=points(),
        design='First implementation wave; two prespecified settings per method. No scientific evaluation used for selection.',
        reuse='Existing 15 methods remain immutable. Import exact v9 results only after source/host/model verification.',
        watermill_change='Use source §5 Pairing algorithm instead of the initially planned §4 ILP subset; exact sum and local constraints, no full SQL or collusion claim.',
        neural_training='Separate source-bound per-product CUDA checkpoints, temporal train/development splits, no 2020 evaluation or science selection.',
        scale_limits='Original product precision and registered uncertainty constraints remain evaluation requirements; never repair candidate in evaluator.')
    if path.exists():raise FileExistsError(path)
    base.dump(path,data)
    print('Registered 4 methods / 8 settings before evaluation',flush=True)


def initialize():
    if CFG.exists() or (OUT/'protocol.json').exists():raise FileExistsError('Frozen batch exists')
    plan=base.read(OUT/'design.json');assert plan['points']==points()
    old=base.read(OLD_CFG)
    for path,h in old['source_sha256'].items():
        if base.sha(ROOT/path)!=h:raise ValueError('Changed v9 frozen input '+path)
    files=[Path(__file__),Path(adapter.__file__),ROOT/'src/watermark/literature_v11.py',
        ROOT/'src/watermark/energy_frequency_v11.py',ROOT/'scripts/rp1/train_energy_watermark_v11.py',OUT/'design.json']
    for branch in ['daily','weekly']:
        train=OUT/'training'/branch
        result=base.read(train/'summary.json')
        assert result['status']=='TRAINED_CUDA'
        assert base.sha(train/'checkpoint.pt')==result['checkpoint_sha256']
        assert base.sha(ROOT/'src/watermark/energy_frequency_v11.py')==result['model_code_sha256']
        files += [train/n for n in ['checkpoint.pt','plan.json','summary.json','learning_curve.csv','training_windows.npz']]
    # Record all existing results used in comparison, including actual old saved
    # artifacts, without copying the sizable scientific event catalogs.
    reuse_files=[OLD_CFG]+sorted(p for p in OLD_OUT.rglob('*') if p.is_file())
    reuse={str(p.relative_to(ROOT)):base.sha(p) for p in reuse_files}
    files += sorted(p for p in (OUT/'sources').glob('*') if p.is_file())
    cfg=dict(old)
    cfg.update(id='rp1_expanded_panel_v11',created_utc=base.now(),date_local='2026-10-19',timezone='Asia/Shanghai',
        points=points(),methods=4,combined_methods=19,new_configurations=8,reused_configurations=18,
        design=plan['design'],parameters='Two prespecified settings for each new method; v9 old method settings unchanged; no matched-distortion optimum claim.',
        comparison='Same v9 host/support/model/science definitions and paired key/message domains. Functional, payload, Original, side information and trained-model groups remain separate.',
        neural='Actual CUDA-trained Energy model per product, one training seed. Model shared cost reported separately from per-candidate side bytes.',
        sources_read='sources plus docs/RP1_Expanded_Baseline_Panel_v11.0.md; reasonable source-derived adaptations, not exact paper replications',
        source_sha256={**old['source_sha256'],**{str(p.relative_to(ROOT)):base.sha(p) for p in files}},
        reused_v9_sha256=reuse,old_protocol_sha256=base.sha(OLD_CFG),old_results='results/rp1_expanded_panel_v9')
    base.dump(CFG,cfg);base.dump(OUT/'protocol.json',cfg)
    base.dump(OUT/'reuse_verification.json',dict(status='HASH_VERIFIED',files=len(reuse),
        host_and_science_and_model_sources_match=True,
        paired_key_message_domain='RP1-expanded-panel-v9 unchanged by design',
        existing_verification_sha256=base.sha(OLD_OUT/'verification.json'),
        scope='Existing computed results imported with immutable artifact hashes; not rerun or new independent repeats'))
    print('Initialized 4 new methods, 8 configurations; 15 old methods source-bound for reuse',flush=True)


def check_reuse():
    cfg=base.check_sources()
    for path,h in cfg['reused_v9_sha256'].items():
        if base.sha(ROOT/path)!=h:raise ValueError('Changed reused evidence: '+path)
    return cfg


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['design','initialize','embed-daily','embed-weekly','reconstruct']);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    os.environ['RP1_WM_DEVICE']=a.device
    if a.stage=='design':return design()
    if a.stage=='initialize':return initialize()
    check_reuse();rec=OUT/'execution'/f'{a.stage}.json'
    base.dump(rec,dict(status='RUNNING',started_utc=base.now(),pid=os.getpid()))
    try:
        if a.stage.startswith('embed-'):base.run_embeddings(a.stage.split('-')[1],a.workers)
        else:base.reconstruct(a.device)
        check_reuse();base.dump(rec,dict(status='COMPLETE',finished_utc=base.now()))
    except Exception:
        base.dump(rec,dict(status='FAILED',finished_utc=base.now(),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
