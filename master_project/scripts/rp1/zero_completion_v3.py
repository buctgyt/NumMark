"""Remaining numerical zero-watermark pairs; no robustness operations."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, hashlib, json, sys, time, traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import coverage_scale_v1 as base
from watermark.benchmark import zero_numeric_v8 as z1, zero_numeric_v2 as z2
read,write,sha=base.read,base.write,base.sha
OUT=ROOT/'results/rp1_zero_completion_v3'
CFG=ROOT/'configs/rp1/zero_completion_v3/protocol.json'
METHODS=('Camara2014-adapted',z2.KH,z2.CX)
DATASETS=('D01','D03','D04','D07','D09','D11','D12','D13','D14','D15','D16','D18','D20','D21','D22','D23')

def rel(p):return str(p.relative_to(ROOT))
def seed(*parts):return hashlib.sha256(('/'.join(map(str,('zero-completion-v3',)+parts))).encode()).digest()

@lru_cache(None)
def context(did,phase,name):
    c=base.context(did,phase);limit=512 if name==z2.CX else 64
    # Explicit numerical-record registration, not a claim of full-source coverage.
    raw=c['raw'].reshape(c['x'].shape);n=min(limit,len(raw))
    x=raw[:n].copy();other=c['a']['values'][c['neg']].reshape(c['x'].shape)[:n].copy()
    ids=c['ids'][:n].copy()
    assert np.isfinite(x).all() and len(set(ids))==len(ids)
    return c,x,other,ids

def verify(name,x,ids,key,cert,payload,columns):
    if name==METHODS[0]:
        r=z1.verify(x,ids,key,cert,cert['certificate_sha256'])
        return dict(r,score=float(r['accepted']))
    return z2.verify(x,ids,key,cert,cert['certificate_sha256'],columns,payload)

def prepare():
    if CFG.exists():return lock()
    files={rel(Path(__file__)):sha(Path(__file__))}
    for p in [Path(z1.__file__),Path(z2.__file__),Path(base.__file__),Path(base.v9.__file__)]:files[rel(p)]=sha(p)
    for did in DATASETS:
        for p in base.v9.old.directory(did).iterdir():
            if p.suffix in ('.npz','.json'):files[rel(p)]=sha(p)
        for phase in ('calibration','validation'):
            for p in (base.control_path(did,phase,0)/'record.json',base.control_path(did,phase,0)/'arrays.npz'):
                files[rel(p)]=sha(p)
            for name in METHODS:context(did,phase,name)
    write(CFG,dict(version='zero-completion-v3',datasets=DATASETS,methods=METHODS,source_files=files,
        registration='Original physical values; first min(64,n) flattened numeric records for Camara/Khan; min(512,n) for Cui, all existing selected fields. Stable public sample ID plus original coordinates. No whole-dataset registration claim.',
        repeats=3,calibration='Only Cui uses three disjoint calibration registrations; fixed nextafter(max other-content, wrong-key, wrong-message scores). Camara/Khan use exact verification, no redundant calibration.',
        negatives='Camara/Khan nine diagnostic wrong keys per registration, no low-FPR claim; Cui 39 calibration/59 validation paired key/message families. Other content retains claimed IDs; one changed scalar at [0,0].',
        integrity='One-cell increment by original quantum, at least one representable step. Certificate tampering checked against external original seal.',
        tasks='Input hash unchanged; original frozen task predictions reused. Protected labels/schema outside numerical payload.',
        zero_robustness=False,phases_separate=True,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print('ZERO_PROTOCOL_FROZEN',len(files),flush=True)

def lock():
    cfg=read(CFG)
    for p,h in cfg['source_files'].items():assert sha(ROOT/p)==h,p
    return cfg

def folder(did,name,phase,r):return OUT/'execution'/did/name/phase/f'r{r}'

def one(did,name,phase,r):
    p=folder(did,name,phase,r);dest=p/'record.json'
    if dest.exists():
        rec=read(dest);assert rec['protocol_sha256']==sha(CFG)
        for f,h in rec['artifacts'].items():assert sha(p/f)==h
        return rec
    started=time.monotonic();c,x,other,ids=context(did,phase,name);columns=c['names']
    before=z1.content_hash(x,ids);key=seed(did,phase,r,'key');payload=np.unpackbits(np.frombuffer(seed(did,phase,r,'payload')[:4],np.uint8))
    t=time.monotonic()
    if name==METHODS[0]:cert=z1.register(name,x,ids,key,'rp1-evaluation-owner','2026-10-23T00:00:00Z')
    else:cert=z2.register(name,x,ids,key,'rp1-evaluation-owner','2026-10-23T00:00:00Z',columns,payload)
    registration_seconds=time.monotonic()-t;p.mkdir(parents=True,exist_ok=True);write(p/'certificate.json',cert)
    cert=read(p/'certificate.json');t=time.monotonic()
    same=verify(name,x,ids,key,cert,payload,columns);different=verify(name,other,ids,key,cert,payload,columns)
    modified=x.copy();modified[0,0]=max(float(x[0,0])+float(c['rep'].quantum[0]),np.nextafter(float(x[0,0]),np.inf))
    assert modified[0,0]!=x[0,0]
    changed=verify(name,modified,ids,key,cert,payload,columns)
    forged=dict(cert,owner='forged-owner');body={k:v for k,v in forged.items() if k!='certificate_sha256'};forged['certificate_sha256']=z1.hash_json(body)
    if name==METHODS[0]:tampered=z1.verify(x,ids,key,forged,cert['certificate_sha256'])
    else:tampered=z2.verify(x,ids,key,forged,cert['certificate_sha256'],columns,payload)
    trials=[];count=(39 if phase=='calibration' else 59) if name==z2.CX else 9
    for k in range(count):
        wk=verify(name,x,ids,seed(did,phase,r,'wrong-key',k),cert,payload,columns)
        row=dict(family=k,wrong_key_score=wk['score'],wrong_key_accepted=wk['accepted'])
        if name==z2.CX:
            wrong=np.unpackbits(np.frombuffer(seed(did,phase,r,'wrong-message',k)[:4],np.uint8))
            # Exact evaluator-only message comparison: decoded bits do not depend on target message.
            wm=float(np.mean(np.asarray(same['decoded_bits'])==wrong));row['wrong_message_score']=wm
        row['score']=max(row.get('wrong_message_score',-1),row['wrong_key_score']);trials.append(row)
    assert before==z1.content_hash(x,ids)
    control=base.control_path(did,phase,0);original=read(control/'record.json')
    rec=dict(dataset=did,method=name,phase=phase,repeat=r,status='evaluated_including_failures',key_hex=key.hex(),payload_bits=payload.tolist(),
        protocol_sha256=sha(CFG),source_control=rel(control/'record.json'),source_control_sha256=sha(control/'record.json'),
        original_task_metrics=original['original_metrics'],task_evaluation='unchanged original input; frozen original predictions reused',
        data_hash=before,modified_cells=0,numeric_rows=len(x),fields=x.shape[1],source_support_shape=list(c['raw'].shape),
        registered_cells=x.size,registration_scope='bounded numerical records; all selected numerical fields',ids=ids.tolist(),
        column_names=columns,same_data=same,different_values_same_ids=different,one_cell_change=changed,
        changed_cell=dict(row=0,column=0,before=float(x[0,0]),after=float(modified[0,0])),tampered_certificate=tampered,
        null_trials=trials,registration_seconds=registration_seconds,verification_seconds=time.monotonic()-t,
        certificate_bytes=(p/'certificate.json').stat().st_size,zero_robustness=False)
    if phase=='validation':
        threshold=1.
        if name==z2.CX:
            cps=[folder(did,name,'calibration',k)/'record.json' for k in range(3)];cal=[read(f) for f in cps]
            threshold=float(np.nextafter(max([q['different_values_same_ids']['score'] for q in cal]+[n['score'] for q in cal for n in q['null_trials']]),np.inf))
            rec['calibration_records']={rel(f):sha(f) for f in cps}
        rec['validation']=dict(threshold=threshold,same_accepted=same['score']>=threshold,other_accepted=different['score']>=threshold,
            changed_cell_accepted=changed['score']>=threshold,wrong_family_false_count=sum(n['score']>=threshold for n in trials),wrong_family_count=len(trials),
            scope='conditional diagnostics; no population FPR or universal integrity guarantee')
    rec.update(seconds=time.monotonic()-started,artifacts={'certificate.json':sha(p/'certificate.json')});write(dest,rec)
    print('ZERO',did,name,phase,r,rec.get('validation',{}),flush=True);return rec

def pair(did,name):
    phases=('calibration','validation') if name==z2.CX else ('validation',)
    for phase in phases:
        for r in range(3):one(did,name,phase,r)
    context.cache_clear();base.context.cache_clear();base.v9.context.cache_clear()
    return did,name

def run(workers):
    lock();errors=[]
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=2) as pool:
        fs={pool.submit(pair,d,n):(d,n) for d in DATASETS for n in METHODS}
        for f in as_completed(fs):
            try:f.result()
            except Exception:errors.append(dict(pair=fs[f],traceback=traceback.format_exc()));print(errors[-1],flush=True)
    if errors:write(OUT/'errors.json',errors);raise RuntimeError(f'{len(errors)} zero pairs failed')
    print('ZERO_COMPLETED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    prepare() if a.action=='prepare' else run(a.workers)
