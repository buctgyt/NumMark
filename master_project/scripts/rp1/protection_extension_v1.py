"""Prespecified paired scalar attacks on saved products across data types."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,csv,hashlib,argparse,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import oisst_joint_utility_robustness_v1 as old
from scripts.rp1.recovery_robustness_v1 import clone_receiver
u,m,A=old.u,old.m,old.A
OUT=ROOT/'results/rp1_protection_extension_v1'
CFG=ROOT/'configs/rp1/protection_extension_v1/protocol.json'
DATASETS=['D01','D08','D14','D18','D19','D20','D21','D24']
CONDITIONS=[dict(fraction=f,amplitude_sd=a) for a in [.01,.1] for f in [.1,.5,1.]]
def read(p):return A.read(ROOT/p)
def rel(p):return str(Path(p).relative_to(ROOT))
def sha(p):return A.sha(ROOT/p)
def write(p,v):u.write(p,v)
def build(job):
    if job['dataset']=='D04':
        c,o,policy=old.build_job(job);return c,o,policy,old.records(job)
    row=next(r for r in m.b.rows() if r['dataset']==job['dataset'] and r['method']==job['method'])
    reg,base,c,o,policy=u.selected(row)
    if job['origin']=='既有参数上界':
        c,o=m.build(row,base);return c,o,policy,base['checks']
    return c,o,policy,reg['configurations']
def prepare():
    assert not CFG.exists(),'Frozen protocol exists'
    rows=list(csv.DictReader(open(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv',encoding='utf-8-sig')))
    jobs=[]
    for j in read('configs/rp1/oisst_joint_v1/protocol.json')['jobs']:
        jobs.append(dict(j,dataset='D04',origin=next(r['origin'] for r in rows if r['config_id']==j['config_id'])))
    for r in rows:
        if r['dataset'] in DATASETS and r['method'] in old.METHODS and (r['origin']=='当前选定' or r['method']=='QIM' and r['origin']=='既有参数上界'):
            jobs.append(dict(config_id=r['config_id'],dataset=r['dataset'],method=r['method'],origin=r['origin'],parameter=r['parameter'],parameter_value=r['parameter_value'],input_sha256=r['input_sha256']))
    sources={}
    for j in jobs:
        c,o,policy,rr=build(j)
        assert A.fingerprint(c['raw'])==j['input_sha256'] and len(rr)==3
        j.update(shape=list(c['raw'].shape),indices_sha256=A.fingerprint(c['idx']),parameters=m.parameters(o),policy=policy,
            sd=c['rep'].std,integer_fields=c['ints'],products=[])
        for r in rr:
            for p in [r['saved_product'],r['side_file']]:sources[p]=sha(p)
            j['products'].append(dict(path=r['saved_product'],sha256=sha(r['saved_product']),side=r['side_file'],side_sha256=sha(r['side_file']),credentials_sha256=old.digest([r['key_hex'],r['payload_hex']])))
        print('FROZEN_INPUT',j['dataset'],j['method'],j.get('parameter_value',j.get('strength')),flush=True)
    for p in [rel(Path(__file__)),'scripts/rp1/oisst_joint_utility_robustness_v1.py','scripts/rp1/minimum_budget_v1.py','scripts/rp1/recovery_use_update_v1.py','src/watermark/benchmark/methods.py','src/watermark/benchmark/numerical_adapters_v2.py','SciWaterBench/owb/methods.py']:
        sources[p]=sha(p)
    write(CFG,dict(version='protection-extension-v1',status='frozen_before_new_attacks',jobs=jobs,conditions=CONDITIONS,attack_seeds=list(range(10)),sources=sources,
        selection='Nine datasets selected by data structure/domain and existing coverage before new attacks; retain unequal inputs as separate comparison groups.',
        attack='Choose finite scalar cells; add +/- amplitude times training field SD; integer fields use rounded amplitude at least one unit; clip to declared bounds; report actual changed fraction. No extra quantization for continuous fields.',
        pairing='same input hash, repeat and seed imply identical full position permutation and signs; masks nested across fractions and shared across amplitudes',
        metrics='Mean/max BER plus decoder errors; original-to-saved-product total utility, measured before attack. No aggregate score.',
        scope='Posthoc stress testing on existing validation products, not independent holdout datasets or a population success probability.',
        expected_observations=len(jobs)*3*10*len(CONDITIONS),new_embeddings=0,new_models=0))
    print('PROTOCOL',len(jobs),'configs',len(jobs)*180,'attacks',flush=True)
def work(job):
    dest=OUT/job['config_id'];dest.mkdir(parents=True,exist_ok=True)
    final=dest/'complete.json'
    if final.exists():
        r=A.read(final);assert r['protocol_sha256']==A.sha(CFG);return r
    start=time.monotonic();protocol=A.read(CFG);c,o,policy,recs=build(job);assert A.fingerprint(c['raw'])==job['input_sha256']
    rows=[];utility=[]
    for repeat,rec in enumerate(recs):
        checkpoint=dest/f'repeat{repeat}.json'
        if checkpoint.exists():
            saved=A.read(checkpoint);assert saved['protocol_sha256']==A.sha(CFG)
            rows.extend(saved['attacks']);utility.append(saved['utility']);continue
        product=job['products'][repeat];assert sha(product['path'])==product['sha256'] and sha(product['side'])==product['side_sha256']
        assert old.digest([rec['key_hex'],rec['payload_hex']])==product['credentials_sha256']
        w=u.load(ROOT/product['path'])['values'];side=read(product['side']);key=bytes.fromhex(rec['key_hex']);msg=bytes.fromhex(rec['payload_hex'])
        clean=m.decode(clone_receiver(o),c,m.restored(c,w),side,key,msg);assert clean['ber']==0
        uu=dict(repeat=repeat,product=product['path'],clean=clean,total_nrmse=m.b.distortion(c['_metric_context'],w,reference=c['raw']).get('total_nrmse'))
        if job['origin']=='既有参数上界' and job['dataset'] in u.SCI and job['dataset']!='D04':
            ids,xs=u.views(c,m.export(c,c['x'],policy),w)
            # Only total original-to-product science is retained and reported.
            uu['science_total']=u.science(job['dataset'],c,ids,xs).get('total',{})
        utility.append(uu);rr=[];valid=np.flatnonzero(np.isfinite(w).ravel());fields=w.shape[-1]
        for seed in protocol['attack_seeds']:
            label=f'protection-extension-v1/{job["input_sha256"]}/{repeat}/{seed}'
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
            positions=rng.permutation(valid);signs=rng.choice(np.array([-1,1],np.int8),size=len(valid))
            for condition in protocol['conditions']:
                n=int(len(valid)*condition['fraction']);pos=positions[:n];cols=pos%fields
                amplitude=condition['amplitude_sd']*np.asarray(c['rep'].std)[cols]
                integer=np.isin(cols,c['ints']);amplitude[integer]=np.maximum(1,np.rint(amplitude[integer]))
                y=w.copy();flat=y.ravel();before=flat[pos].copy();proposal=before+signs[:n]*amplitude
                limited=np.clip(proposal,np.asarray(c['lo'])[cols],np.asarray(c['hi'])[cols]);flat[pos]=limited
                row=dict(config_id=job['config_id'],dataset=job['dataset'],method=job['method'],repeat=repeat,seed=seed,**condition,
                    selected_count=n,changed_count=int(np.count_nonzero(flat[pos]!=before)),clipped_count=int(np.count_nonzero(limited!=proposal)),
                    actual_fraction=float(np.count_nonzero(flat[pos]!=before)/len(valid)),position_hash=A.fingerprint(pos),attacked_hash=A.fingerprint(y))
                try:
                    dec=m.decode(clone_receiver(o),c,m.restored(c,y),side,key,msg)
                    assert 0<=dec['ber']<=1
                    row.update(status='evaluated',ber=dec['ber'],message_bits=dec['message_bits'],crc=dec.get('crc'))
                except Exception as e:row.update(status='decoder_failure',ber=None,error=repr(e))
                rr.append(row)
        rows.extend(rr);write(checkpoint,dict(protocol_sha256=A.sha(CFG),utility=uu,attacks=rr))
        print('PROGRESS',job['config_id'],repeat,len(rows),flush=True)
    result=dict(status='complete',config_id=job['config_id'],dataset=job['dataset'],method=job['method'],protocol_sha256=A.sha(CFG),utilities=utility,attacks=rows,seconds=time.monotonic()-start)
    assert len(rows)==180
    write(final,result);return result
def run(workers):
    p=A.read(CFG);assert all(sha(f)==h for f,h in p['sources'].items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(work,j) for j in p['jobs']]):
            r=f.result();print('DONE',r['config_id'],r['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    prepare() if args.action=='prepare' else run(args.workers)
