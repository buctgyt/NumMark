"""Saved presence detectors: frozen thresholds, attacks, explicit null families."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,csv,hashlib,argparse,time,importlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import protection_extension_v1 as common
from scripts.rp1 import covertype_expansion_v1 as cover,domain_expansion_v5 as domain
from watermark.benchmark.runner import detect_case
OUT=ROOT/'results/rp1_presence_attack_extension_v1';CFG=ROOT/'configs/rp1/presence_attack_extension_v1/protocol.json'
DATASETS=['D01','D04','D08','D14','D18','D19','D20','D21','D24']
def read(p):return common.read(p)
def write(p,v):common.write(p,v)
def build(job,path):
    r=read(path);did=job['dataset'];name=job['method'];phase='validation';repeat=r['repeat']
    family=Path(path).parts[1].replace('rp1_','')
    module=importlib.import_module('scripts.rp1.'+family)
    if family=='covertype_expansion_v1':
        c=module.context(did,phase);o=module.instance(name,did,phase);key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
    elif family in ('literature_comparison_v9','literature_adaptation_v8'):
        a,meta,rep,idx,neg,raw,ticks,represented,x,*_=module.context(did,phase)
        _,_,ints,lo,hi=cover.training(did)
        c=dict(a=a,m=meta,rep=rep,idx=idx,raw=raw,x=x,ints=ints,lo=lo,hi=hi)
        o=module.instance(name,did,phase);key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
    else:
        a,meta,rep,fit,idx,raw,ticks,represented,x,seq,ids,times,ints,lo,hi=module.context(did,phase)
        c=dict(a=a,m=meta,rep=rep,idx=idx,raw=raw,x=x,ints=ints,lo=lo,hi=hi)
        cfg=module.read(module.CONFIG/f'{did}.json')
        if family=='domain_expansion_v5':o=module.make(name,did,phase)
        else:
            version='v4' if family=='legacy_uniform_v4' else 'v3'
            o=module.make_method(name,x,ids,a['field_names'],did+'/'+version+'/'+phase,fit,meta,budget_ticks=cfg['budget_ticks'],sequence_length=seq,sample_index=times)
        root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{phase}/r{repeat}'
        key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
    w=common.u.load(ROOT/str(Path(path).parent/'candidate.npz'))['values'];side=read(str(Path(path).parent/'side.json'))
    return c,o,r,w,side,key,payload
def detect(name,c,o,w,side,key,payload):
    y=c['rep'].encode(w).reshape(c['x'].shape)
    if name=='MomentCorr':return o.detect(y,key,payload,side)
    return detect_case(o,c['x'],y,side,key,payload)
def evaluate(name,c,o,w,side,key,payload,threshold):
    try:
        d=detect(name,c,o,w,side,key,payload);score=float(d['score'])
        return dict(status='evaluated',score=score,accepted=bool(np.isfinite(score) and score>=threshold and d.get('claim_valid',True)))
    except Exception as e:return dict(status='detector_failure',score=None,accepted=None,error=repr(e))
def prepare():
    assert not CFG.exists()
    rows=list(csv.DictReader(open(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv',encoding='utf-8-sig')))
    jobs=[];sources={}
    for row in rows:
        if row['function']!='存在性检测' or row['dataset'] not in DATASETS:continue
        paths=[p for p in row['sources'].split(';') if p]
        jobs.append(dict(config_id=row['config_id'],dataset=row['dataset'],method=row['method'],records=paths))
        for path in paths:
            r=read(path)
            for p in [path,str(Path(path).parent/'candidate.npz'),str(Path(path).parent/'side.json')]:sources[p]=common.sha(p)
            # Freeze calibration records and published threshold provenance as well.
            for p in r.get('calibration_records',{}):
                if (ROOT/p).exists():sources[p]=common.sha(p)
    for p in [Path(__file__),ROOT/'src/watermark/benchmark/runner.py',ROOT/'src/watermark/benchmark/legacy_adapters_v4.py',ROOT/'src/watermark/benchmark/scientific_adapters_v3.py',ROOT/'src/watermark/benchmark/literature_adapters_v8.py']:
        sources[common.rel(p)]=common.sha(common.rel(p))
    write(CFG,dict(status='frozen_before_new_attacks',jobs=jobs,sources=sources,levels=[1,5,10],amplitude_sd=.01,positive_masks=10,wrong_key_families=59,
        metrics='TPR and FPR at each native calibration-frozen threshold; conditional ROC-AUC for attacked correct-key versus attacked wrong-key scores, per fixed input/credential; clean/unmarked controls separate.',
        threshold='Existing frozen calibration threshold. Compare against common example empirical FPR ceiling5%; report per-product one-sided95% upper bound, never infer population FPR.',
        attack='Paired random finite scalar positions and +/-0.01 training SD; integer amplitudes rounded to at least1; clip to declared field bounds; native detector encoding unchanged.',
        nulls='59 fresh wrong keys per saved product and level; family index cycles through10 attack masks independently of scores. Input array shared with positive trial. Record all failures.',
        scope='9 datasets x5 implementations; original access, input hash/shape and utility scope must match for method comparison; no shared BER or overall ranking.',
        new_embeddings=0,new_training=0,expected_positive_attacks=len(jobs)*3*3*10,expected_wrong_key_attacks=len(jobs)*3*3*59))
    print('FROZEN',len(jobs),'configurations',flush=True)
def work(job):
    dest=OUT/job['config_id'];dest.mkdir(parents=True,exist_ok=True);final=dest/'complete.json'
    if final.exists():v=common.A.read(final);assert v['protocol_sha256']==common.A.sha(CFG);return v
    rr=[];start=time.monotonic()
    for path in job['records']:
        r=read(path);repeat=r['repeat'];checkpoint=dest/f'repeat{repeat}.json'
        if checkpoint.exists():v=common.A.read(checkpoint);assert v['protocol_sha256']==common.A.sha(CFG);rr.append(v);continue
        c,o,r,w,side,key,payload=build(job,path);name=job['method'];threshold=r.get('validation',r.get('detection_validation'))['threshold']
        clean=evaluate(name,c,o,w,side,key,payload,threshold)
        assert clean['status']=='evaluated' and np.isclose(clean['score'],r['positive']['score'],rtol=1e-10,atol=1e-10),(path,clean,r['positive'])
        raw=evaluate(name,c,o,c['raw'],side,key,payload,threshold)
        ih=common.A.fingerprint(c['raw']);valid=np.flatnonzero(np.isfinite(w).ravel());fields=w.shape[-1];attacks=[];nulls=[]
        for level in [1,5,10]:
            arrays=[]
            for seed in range(10):
                label=f'presence-attack-v1/{ih}/{repeat}/{seed}';rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
                pos=rng.permutation(valid)[:len(valid)*level//100];cols=pos%fields;signs=rng.choice([-1,1],len(pos))
                amp=.01*np.asarray(c['rep'].std)[cols];integer=np.isin(cols,c['ints']);amp[integer]=np.maximum(1,np.rint(amp[integer]))
                y=w.copy();before=y.ravel()[pos].copy();proposal=before+signs*amp
                limited=np.clip(proposal,np.asarray(c['lo'])[cols],np.asarray(c['hi'])[cols]);y.ravel()[pos]=limited;arrays.append(y)
                got=evaluate(name,c,o,y,side,key,payload,threshold)
                attacks.append(dict(level_percent=level,seed=seed,selected_cells=len(pos),changed_cells=int(np.count_nonzero(y.ravel()[pos]!=before)),clipped_cells=int(np.count_nonzero(proposal!=limited)),attacked_hash=common.A.fingerprint(y),**got))
            for family in range(59):
                wrong=hashlib.sha256(f'presence-attack-v1/null/{path}/{level}/{family}'.encode()).digest()
                got=evaluate(name,c,o,arrays[family%10],side,wrong,payload,threshold)
                nulls.append(dict(level_percent=level,family=family,attack_seed=family%10,**got))
        v=dict(repeat=repeat,source=path,input_sha256=ih,indices_sha256=common.A.fingerprint(c['idx']),shape=list(w.shape),threshold=threshold,
            original_required=r.get('original_required',r.get('capability',{}).get('original_access')),clean=clean,unmarked=raw,
            attacks=attacks,nulls=nulls,protocol_sha256=common.A.sha(CFG))
        write(checkpoint,v);rr.append(v);print('PROGRESS',job['config_id'],repeat,flush=True)
    result=dict(status='complete',config_id=job['config_id'],dataset=job['dataset'],method=job['method'],records=rr,protocol_sha256=common.A.sha(CFG),seconds=time.monotonic()-start)
    write(final,result);return result
def run(workers):
    p=common.A.read(CFG);assert all(common.sha(f)==h for f,h in p['sources'].items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(work,j) for j in p['jobs']]):
            r=f.result();print('DONE',r['config_id'],r['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    prepare() if args.action=='prepare' else run(args.workers)
