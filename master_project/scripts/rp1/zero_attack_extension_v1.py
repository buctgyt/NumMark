"""Weak attacks on immutable zero-watermark registrations across data types."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,csv,hashlib,argparse,time,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import zero_cluster_v1 as z,coverage_scale_v1 as base,covertype_expansion_v1 as cover,zero_expansion_v2 as expansion
from scripts.rp1 import protection_extension_v1 as common
OUT=ROOT/'results/rp1_zero_attack_extension_v1';CFG=ROOT/'configs/rp1/zero_attack_extension_v1/protocol.json'
DATASETS=['D01','D04','D08','D14','D18','D19','D20','D21','D24']
def read(p):return common.read(p)
def write(p,v):common.write(p,v)
def fp(x):return common.A.fingerprint(x)
def context(did,method,path):
    r=read(path);c=cover.context(did,'validation') if did=='D24' else base.context(did,'validation')
    if 'zero_scope_v1' in path:
        a=common.u.load(ROOT/r['input_record'].replace('record.json','arrays.npz'))
        return c,a['values'],a['other'],a['row_ids'],a['column_names'],r
    if 'zero_expansion_v2' in path:
        a=common.u.load(expansion.inputdir(did,'validation',r['repeat'],r['size'])/'arrays.npz')
        return c,a['values'],a['other'],a['row_ids'],np.array(expansion.columns(a['values'])),r
    x=c['raw'].reshape(c['x'].shape);other=c['a']['values'][c['neg']].reshape(x.shape)
    n=r.get('numeric_rows',r.get('records',len(x)));x=x[:n].copy();ids=c['ids'][:n].copy()
    assert z.za.content_hash(x,ids)==r['data_hash'],path
    return c,x,other[:n].copy(),ids,np.array(c['names']),r
def threshold(r):return r.get('validation',{}).get('threshold',r.get('calibrated_threshold',r.get('threshold',1.)))
def verify(name,x,ids,cols,r,cert,t):
    try:
        v=z.zero_verify(name,x,ids,cols,r,cert,t)
        # All learned-score decisions use the frozen calibration threshold.
        if name in (z.zb.CX,z.zr.NAME):v['accepted']=bool(v['score']>=t and v.get('certificate_valid',True))
        return dict(status='evaluated',**v)
    except Exception as e:return dict(status='verification_failure',accepted=None,score=None,error=repr(e))
def prepare():
    assert not CFG.exists()
    rows=list(csv.DictReader(open(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv',encoding='utf-8-sig')))
    jobs=[];unavailable=[];sources={}
    for row in rows:
        if row['function']!='零水印' or row['dataset'] not in DATASETS:continue
        paths=[p for p in row['sources'].split(';') if p]
        if not paths:unavailable.append(dict(config_id=row['config_id'],dataset=row['dataset'],method=row['method'],reason=row['limitations']));continue
        for path in paths:
            c,x,y,ids,cols,r=context(row['dataset'],row['method'],path)
            certpath=str(Path(path).parent/'certificate.json');cert=read(certpath)
            for p in [path,certpath]:sources[p]=common.sha(p)
            identity=hashlib.sha256((fp(x)+fp(y)+fp(ids)+fp(cols)).encode()).hexdigest()
            dest=OUT/'inputs'/identity[:24]/f"r{r['repeat']}"
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/'arrays.npz',values=x,other=y,ids=ids,columns=cols)
            ip=common.rel(dest/'arrays.npz');sources[ip]=common.sha(ip)
            jobs.append(dict(config_id=row['config_id'],dataset=row['dataset'],method=row['method'],repeat=r['repeat'],record=path,certificate=certpath,input=ip,
                threshold=threshold(r),shape=list(x.shape),input_sha256=fp(x),ids_sha256=fp(ids),sd=c['rep'].std,integers=c['ints'],lo=c['lo'],hi=c['hi'],
                purpose='source_verification' if row['method'] in (z.zb.CX,z.zr.NAME) else 'fragile_integrity'))
    for p in [Path(__file__),Path(z.za.__file__),Path(z.zb.__file__),Path(z.zc.__file__),Path(z.zr.__file__),ROOT/'src/watermark/benchmark/classic_execution_v2.py']:
        sources[common.rel(p)]=common.sha(common.rel(p))
    write(CFG,dict(status='frozen_before_attacks',jobs=jobs,unavailable=unavailable,sources=sources,attacks=['delete','update_one_field'],levels=[1,5,10],seeds=list(range(10)),
        unit='Registered flattened numeric record; not a whole HAR window or original time slice. Retain original public IDs for surviving records.',
        amount='Update one randomly selected field per chosen record by +/-0.01 training SD; integer magnitude rounded, at least1; clip to declared field bounds; report effective changes.',
        metrics='Source: correct-credential acceptance and wrong-key false acceptance. Fragile integrity: rejection on effective tampering, clean false alarms and wrong-key false acceptance. Exceptions distinct from rejection.',
        thresholds='Reuse existing calibration thresholds; do not tune on attacked results. Report original discrimination failures and registration sizes.',
        negatives='59 new wrong keys per clean certificate and one new wrong key per attacked trial; report sample sizes and uncertainty, no population FPR claim.',
        new_registrations=0,expected_attack_verifications=len(jobs)*60))
    print('FROZEN',len(jobs),'certificates',len(jobs)*60,'attacks',len(unavailable),'unavailable',flush=True)
def work(job):
    dest=OUT/'execution'/job['config_id']/hashlib.sha256(job['record'].encode()).hexdigest()[:10];dest.mkdir(parents=True,exist_ok=True)
    p=dest/'complete.json'
    if p.exists():r=common.A.read(p);assert r['protocol_sha256']==common.A.sha(CFG);return r
    a=common.u.load(ROOT/job['input']);x,other,ids,cols=[a[k] for k in ('values','other','ids','columns')]
    assert fp(x)==job['input_sha256'] and fp(ids)==job['ids_sha256']
    r=read(job['record']);cert=read(job['certificate']);t=job['threshold'];name=job['method'];start=time.monotonic()
    same=verify(name,x,ids,cols,r,cert,t);different=verify(name,other,ids,cols,r,cert,t)
    nulls=[]
    def wrong(label):
        rr=dict(r);rr['key_hex']=hashlib.sha256(('zero-attack-v1/'+job['record']+'/'+label).encode()).hexdigest();return rr
    for i in range(59):nulls.append(dict(family=i,**verify(name,x,ids,cols,wrong('clean/'+str(i)),cert,t)))
    attacks=[];n,fields=x.shape
    for seed in range(10):
        label=f"zero-attack-v1/{job['input_sha256']}/{job['ids_sha256']}/{job['repeat']}/{seed}"
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
        order=rng.permutation(n);columns=rng.integers(0,fields,n);signs=rng.choice([-1,1],n)
        for level in [1,5,10]:
            count=n*level//100;chosen=order[:count]
            for attack in ['delete','update_one_field']:
                if attack=='delete':
                    keep=np.ones(n,bool);keep[chosen]=False;y=x[keep].copy();ii=ids[keep];effective=count;clipped=0
                else:
                    y=x.copy();ii=ids;cc=columns[:count];amp=.01*np.asarray(job['sd'])[cc]
                    integer=np.isin(cc,job['integers']);amp[integer]=np.maximum(1,np.rint(amp[integer]))
                    proposal=y[chosen,cc]+signs[:count]*amp
                    lo=np.array([(-np.inf if q is None else q) for q in job['lo']]);hi=np.array([(np.inf if q is None else q) for q in job['hi']])
                    limited=np.clip(proposal,lo[cc],hi[cc]);before=y[chosen,cc].copy();y[chosen,cc]=limited
                    effective=int(np.count_nonzero(y[chosen,cc]!=before));clipped=int(np.count_nonzero(proposal!=limited))
                positive=verify(name,y,ii,cols,r,cert,t);negative=verify(name,y,ii,cols,wrong(f'{seed}/{level}/{attack}'),cert,t)
                attacks.append(dict(attack=attack,level_percent=level,seed=seed,selected_records=count,effective_records=effective,actual_fraction=effective/n,
                    clipped_count=clipped,remaining_records=len(y),input_sha256=fp(y),positive=positive,wrong_key=negative))
    assert fp(x)==job['input_sha256']
    result=dict(job=job,status='complete',protocol_sha256=common.A.sha(CFG),same=same,different=different,clean_wrong_keys=nulls,attacks=attacks,seconds=time.monotonic()-start)
    write(p,result);return result
def run(workers):
    cfg=common.A.read(CFG);assert all(common.sha(p)==h for p,h in cfg['sources'].items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(work,j) for j in cfg['jobs']]):
            r=f.result();print('DONE',r['job']['dataset'],r['job']['method'],r['job']['repeat'],r['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    prepare() if args.action=='prepare' else run(args.workers)
