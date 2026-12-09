"""Five original-paper adaptations on all existing numeric datasets."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import image_payload_v3 as previous
from watermark.benchmark import image_payload_v4 as methods
base=previous.base
OUT=ROOT/'results/rp1_image_payload_v4';CFG=ROOT/'configs/rp1/image_payload_v4';REPORT=ROOT/'reports/rp1_image_payload_v4'
NAMES=methods.NAMES;DATASETS=previous.ALL_DATASETS
read,write,sha,context,seed=previous.read,previous.write,previous.sha,previous.context,previous.seed
detect_case,evaluate=previous.detect_case,previous.evaluate


def instance(name,c,ids=None):
    rep=c['rep']
    return methods.NumericalImageAdaptation(name,c['ids'] if ids is None else ids,
        budget=c['budget'],lower=getattr(rep,'tick_lower',np.ceil(c['lo']/rep.quantum)),
        upper=getattr(rep,'tick_upper',np.floor(c['hi']/rep.quantum)),tick_scales=rep.std/rep.quantum)


def location(did,name,phase,repeat):
    return OUT/'execution'/did/name/phase/f'r{repeat}'


def lock():
    p=read(CFG/'protocol.json')
    for f,h in p['frozen_files'].items(): assert sha(ROOT/f)==h,f
    return p


def install():
    base.OUT,base.CFG,base.REPORT=OUT,CFG,REPORT
    base.instance,base.detect_case,base.evaluate=instance,detect_case,evaluate
    base.location=location


def prepare():
    if (CFG/'protocol.json').exists(): return lock()
    old=previous.lock();files={ROOT/f for f in old['frozen_files']}
    files.update([ROOT/'configs/rp1/image_payload_v3/protocol.json',Path(__file__),Path(methods.__file__),
        ROOT/'tests/test_image_payload_v4.py',REPORT/'mechanism_crosswalk.md'])
    mapping={}
    for did in DATASETS:
        mapping[did]={}
        for phase in base.PHASES:
            c=context(did,phase);base.control(did,phase)
            mapping[did][phase]=dict(indices=c['idx'].tolist(),negative_indices=c['neg'].tolist(),
                input_shape=list(c['raw'].shape),numerical_shape=list(c['x'].shape),
                field_budget_ticks=c['budget'].tolist(),representation=c['rep'].to_dict())
            files.update(base.control_directory(did,phase)/n for n in ('arrays.npz','record.json'))
    for p in (REPORT/'sources').glob('*_preflight.json'):
        files.add(p);d=read(p)
        # Store all five user-supplied paper bytes independently of sidecar schema.
    for title in ('A Cluster-Based Watermarking Technique for Relational Database',
                  'An Image Based Algorithm for Watermarking Relational Databases',
                  'An additive-attack-proof watermarking mechanism for databases’ copyrights protection using image',
                  'A new approach for relational database watermarking using image',
                  'DCT Transform Based Relational Database Robust Watermarking Algorithm'):
        files.add(ROOT/'baselines_paper'/(title+'.pdf'))
    write(CFG/'mapping.json',mapping);files.add(CFG/'mapping.json')
    write(CFG/'protocol.json',dict(version='image-payload-v4-five-originals',date='2026-10-25',
        methods=NAMES,datasets=DATASETS,repeats=base.REPEATS,null_families=base.NULLS,
        information_bits=64,Zhou_coded_bits=112,comparison='current frozen numerical supports and fixed models',
        parameter_selection='source-grounded defaults and documented completions; no validation tuning',
        scoring='64information bits; native image prior/tie view separately calibrated; coded/auxiliary costs retained',
        adaptation_crosswalk='reports/rp1_image_payload_v4/mechanism_crosswalk.md',
        ownership='Zhou BCH embedding/extraction core only; no TTP or additive-attack ownership claim',
        negative='max of wrong-key clean/marked and wrong-message;39cal/59validation; conditional on same input and auxiliary',
        scope='descriptive task effects and conditional detection; not full-source reproduction or universal usability',
        robustness_scope='if extended, Hydraulic only; no attacks added to zero-watermark methods',
        frozen_files={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}))
    print('FROZEN',len(files),'files;',len(DATASETS)*len(NAMES),'configurations',flush=True)


def run_pair(did,name,development=False):
    install()
    for phase in (('development',) if development else ('calibration','validation')):
        for repeat in range(base.REPEATS[phase]): base.run_one(did,name,phase,repeat)
    return did,name


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','development','run'])
    p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(run_pair,d,n,args.action=='development') for d in DATASETS for n in NAMES]
            for f in as_completed(futures): print('DONE',f.result(),flush=True)
