"""Single-execution Dry Bean capacity batch; no attacks, downstream fitting or predictions."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
import numpy as np
from k1_data_adapter import write_carrier,read_carrier,check_input
from benchmark_contract_v1 import require_admission,native_information_bits,score_information_bits,budget_metrics
import drybean_capacity_adapters_v1 as adapter
from watermark.benchmark.common import json_value

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'configs/rp1/drybean_capacity_v1.json'
REG=ROOT/'configs/rp1/benchmark_registry_v1.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(json_value(d),ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def rel(p):return str(Path(p).relative_to(ROOT))
def payload(L):
    stream=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]+hashlib.shake_256(b'K1-capacity-20261115/message-extension').digest(120)
    if L not in [8,16,32,64,128,256,512,1024]:raise ValueError('Unregistered length')
    return stream[:L//8]
KEY=hashlib.sha256(b'K1-utility-20261114/key').digest()

def settings():
    c=read(CFG);return c,ROOT/c['output']
def data(c):
    with np.load(ROOT/c['data']/'train.npz',allow_pickle=False) as z:sd=z['x'].std(0,ddof=0)
    with np.load(ROOT/c['data']/'test.npz',allow_pickle=False) as z:x=z['x'].copy();ids=z['row_id'].copy()
    features=read(ROOT/c['task'])['data']['features']
    return x,ids,features,sd

def policy(c):
    assert c['repeats']==1 and not c['automatic_retry'] and not c['extra_ecc_crc']
    assert c['dataset']=='dry_bean' and c['stage']=='S1' and c['alpha']==c['nrmse_budget']==.01
    registration=read(REG)['task_execution']['drybean_capacity_v1']
    assert registration['status']=='admitted' and registration['config_sha256']==sha(CFG)
    for p,h in registration['approved_source_sha256'].items():assert sha(ROOT/p)==h,p
    assert registration['lengths_by_method']=={s['method']:s['lengths'] for s in c['methods']}
    assert len(c['methods'])==9
    for s in c['methods']:
        require_admission(s['method'],'dry_bean','S1')
        assert s['lengths']==sorted(set(s['lengths']))
        assert s['reuse_lengths']==[s['original_length']]
        for p,h in s['source_hashes'].items():assert sha(ROOT/p)==h,p
    return registration

def freeze():
    c,out=settings();policy(c)
    assert read(out/'synthetic_tests.json')['passed']
    if (out/'run_manifest.json').exists():raise RuntimeError('Already frozen; use validate')
    paths=[CFG,REG,Path(__file__),ROOT/'scripts/rp1/drybean_capacity_adapters_v1.py',ROOT/'scripts/rp1/farfoura_capacity_v1.py',ROOT/'scripts/rp1/test_drybean_capacity_v1.py',out/'synthetic_tests.json',ROOT/c['task'],ROOT/c['data']/'train.npz',ROOT/c['data']/'test.npz',ROOT/c['data']/'preparation.json',ROOT/'scripts/rp1/scpw_fast_v8.so']
    paths+=list((ROOT/'src/watermark').rglob('*.py'))+list((ROOT/'SciWaterBench/shehab_v083').glob('*.py'))
    paths+=[ROOT/'scripts/rp1'/p for p in ['k1_data_adapter.py','benchmark_contract_v1.py','k1_qim_grouped_v2.py','k1_watermark_adapter.py','k1_remaining_adapters_v7.py','k1_message_extensions_v1.py','k1_scpw_adapter_v8.py']]
    for s in c['methods']:paths.extend(ROOT/p for p in s['source_hashes'])
    write(out/'credentials.json',dict(key_hex=KEY.hex(),payload_hex_by_length={str(L):payload(L).hex() for L in c['length_grid']},seed=c['seed']))
    paths.extend([ROOT/'scripts/rp1/atbam_capacity_v1.py',ROOT/'scripts/rp1/htru2_capacity_adapters_v1.py',ROOT/'scripts/rp1/farfoura_rowwise_v2.py'])
    paths.append(out/'credentials.json')
    m=dict(frozen_at=now(),protocol=rel(CFG),files={rel(p):sha(p) for p in sorted(set(paths))},python=platform.python_version(),numpy=np.__version__,new_conditions=59,reused_conditions=9,new_attacks=0,new_training=0,new_predictions=0)
    write(out/'run_manifest.json',m);print('FROZEN',len(m['files']),flush=True)

def validate():
    c,out=settings();policy(c)
    m=read(out/'run_manifest.json')
    for p,h in m['files'].items():assert sha(ROOT/p)==h,p
    return c,out

def metrics(c,s,x,y,sd):
    b=budget_metrics(x,y,sd,s['mutable'],c['alpha'],c['nrmse_budget'])
    try:check_input('dry_bean',y);valid=True;reason='passed'
    except Exception as e:valid=False;reason=str(e)
    return dict(budget=b,field_constraints_pass=valid,field_constraints_detail=reason,
                modified_cells=int((x!=y).sum()),total_cells=x.size,modified_fraction=float(np.mean(x!=y)))

def reuse(c,out,s,x,ids,features,sd):
    src=read(ROOT/s['source_result']);p=ROOT/s['source_carrier']
    y=np.load(p,allow_pickle=False) if p.suffix=='.npy' else read_carrier(p,features)
    recovery=src['recovery'];L=s['original_length']
    assert recovery==score_information_bits(recovery['extracted_bits'],payload(L))
    checks=metrics(c,s,x,y,sd)
    complete=bool(src.get('embedding',{}).get('complete',True))
    eligible=recovery['ber']==0 and checks['budget']['budget_pass'] and checks['field_constraints_pass'] and complete
    r=dict(method=s['method'],information_bits=L,status='reused',source_result=s['source_result'],source_carrier=s['source_carrier'],recovery=recovery,
           **checks,native_embedding_complete=complete,eligible=bool(eligible),
           auxiliary_file_bytes=(ROOT/s['source_side']).stat().st_size if s['source_side'] else 0,
           auxiliary_source=s['source_side'],embed_seconds=src.get('embed_seconds'),extract_seconds=src.get('extract_seconds'),
           timing_origin='saved original timing; missing values not remeasured',new_executions=0,
           budget_application='本轮事前登记B=0.01，对已保存载体核验；不追改历史协议。')
    dest=out/'conditions'/s['method']/f'L{L}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():raise RuntimeError('Reuse summary already exists')
    write(dest/'result.json',r)
    return r

def worker(method,L):
    c,out=validate();s=next(v for v in c['methods'] if v['method']==method)
    assert L in s['lengths'] and L not in s['reuse_lengths']
    dest=out/'conditions'/method/f'L{L}';dest.mkdir(parents=True,exist_ok=True)
    identity=dict(dataset='dry_bean',stage='S1',method=method,length=L,alpha=.01,credentials='K1-prefix-capacity-v1',profile='drybean-capacity-v1',protocol_sha256=sha(CFG))
    claims=ROOT/'reports/rp1_execution_claims_v1';claims.mkdir(exist_ok=True)
    canonical=dict(dataset='dry_bean',stage='S1',method=method,length=L,alpha=.01,data_sha256=sha(ROOT/c['data']/'test.npz'),message_sha256=hashlib.sha256(payload(L)).hexdigest(),key_sha256=hashlib.sha256(KEY).hexdigest())
    digest=hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest()
    with (claims/(digest+'.json')).open('x') as f:json.dump(identity,f)
    with (dest/'started.json').open('x') as f:json.dump(dict(identity,started_at=now()),f)
    r=dict(method=method,information_bits=L,status='started',new_executions=1)
    try:
        x,ids,features,sd=data(c);mutable=s['mutable'];columns=[features[j] for j in mutable]
        public=np.array(['dry_bean/'+str(v) for v in ids]);q=None if s['divisor'] is None else .01*sd[mutable]/s['divisor']
        msg=payload(L);t=time.perf_counter()
        if method=='SCPW-k1-v8':
            pks=np.array([int(v) for v in ids],np.int64)
            changed,side,diag=adapter.scpw_embed(np.round(x[:,0],7),x[:,4],pks,msg,sd[0],.01)
            y=x.copy();y[:,0]=changed
        else:
            changed,side,diag=adapter.embed(method,x[:,mutable],public,columns,KEY,msg,q,sd[mutable],.01)
            y=x.copy();y[:,mutable]=changed
        r['embed_seconds']=time.perf_counter()-t
        write(dest/'extraction_side.json',side);write(dest/'embedding.json',diag)
        write(dest/'receiver_schema.json',dict(method=method,information_bits=L,columns=columns,quantum=None if q is None else q.tolist(),training_sd=sd[mutable].tolist(),alpha=.01,public_id='dry_bean/'+ '<original ID>',context='dry_bean/S1'))
        np.save(dest/'row_ids.npy',ids,allow_pickle=False)
        if method=='Farfoura-rowwise64-k1-completion-v1':
            carrier=dest/'watermarked.npy';np.save(carrier,y,allow_pickle=False);saved=np.load(carrier,allow_pickle=False)
        else:
            carrier=dest/'carrier.csv';write_carrier(carrier,features,y);saved=read_carrier(carrier,features)
        assert np.array_equal(y,saved),'Save/reload changed float64 proposal'
        checks=metrics(c,s,x,saved,sd)
        t=time.perf_counter()
        if method=='SCPW-k1-v8':n=adapter.scpw_extract(saved[:,0],pks,read(dest/'extraction_side.json'))
        else:n=adapter.extract(method,saved[:,mutable],public,columns,KEY,q,sd[mutable],.01,L,read(dest/'extraction_side.json'))
        r['extract_seconds']=time.perf_counter()-t
        write(dest/'native_extraction.json',n)
        bits=native_information_bits(method,n,L)
        recovery=score_information_bits(bits,msg);complete=bool(diag.get('complete',True))
        r.update(status='completed',recovery=recovery,**checks,native_embedding_complete=complete,
                 eligible=bool(recovery['ber']==0 and checks['budget']['budget_pass'] and checks['field_constraints_pass'] and complete),
                 auxiliary_file_bytes=(dest/'extraction_side.json').stat().st_size,
                 receiver_schema_bytes=(dest/'receiver_schema.json').stat().st_size,
                 auxiliary_source=rel(dest/'extraction_side.json'),source_carrier=rel(carrier),carrier_sha256=sha(carrier),
                 native_sha256=sha(dest/'native_extraction.json'),source_result=rel(dest/'result.json'),
                 ga_seconds=diag.get('ga_seconds',0),finished_at=now())
    except Exception:
        r.update(status='error',error=traceback.format_exc(),eligible=False,automatic_retry=False,finished_at=now())
    write(dest/'result.json',r)
    print(json.dumps(dict(method=method,L=L,status=r['status'],ber=r.get('recovery',{}).get('ber'),eligible=r['eligible'])),flush=True)

def run():
    c,out=validate()
    with (out/'batch_started.json').open('x') as f:json.dump({'time':now(),'new_conditions':59},f)
    x,ids,features,sd=data(c)
    for s in c['methods']:reuse(c,out,s,x,ids,features,sd)
    work=[(s['method'],L) for s in c['methods'] for L in s['lengths'] if L not in s['reuse_lengths']]
    assert len(work)==59
    def launch(item):
        method,L=item;folder=out/'conditions'/method/f'L{L}';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.log').open('x') as log:
            try:
                p=subprocess.run([sys.executable,__file__,'worker','--method',method,'--length',str(L)],stdout=log,stderr=subprocess.STDOUT,timeout=c['timeout_seconds'])
                if p.returncode:write(folder/'process_error.json',{'exit_code':p.returncode,'automatic_retry':False})
            except Exception as e:write(folder/'process_error.json',{'error':str(e),'automatic_retry':False})
        return item
    completed=0
    with ThreadPoolExecutor(max_workers=c['workers']) as pool:
        for f in as_completed([pool.submit(launch,item) for item in work]):
            item=f.result();completed+=1
            write(out/'progress.json',dict(new_finished=completed,new_total=59,reused=9,last=list(item),time=now()))
            print('finished',completed,'/59',*item,flush=True)
    records=[]
    for s in c['methods']:
        for L in s['lengths']:
            p=out/'conditions'/s['method']/f'L{L}'/'result.json'
            records.append(read(p) if p.exists() else dict(method=s['method'],information_bits=L,status='process_error',eligible=False))
    validate()
    write(out/'results.json',records)
    write(out/'completion.json',dict(status='completed' if all(r['status'] in ['completed','reused'] for r in records) else 'completed_with_errors',conditions=len(records),new_completed=sum(r['status']=='completed' for r in records),reused=9,errors=sum(r['status'] not in ['completed','reused'] for r in records),new_training=0,new_predictions=0,new_attacks=0,finished_at=now()))
    print(json.dumps(read(out/'completion.json')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['validate','freeze','run','worker'],nargs='?',default='validate');p.add_argument('--method');p.add_argument('--length',type=int);a=p.parse_args()
    if a.action=='worker':worker(a.method,a.length)
    else:globals()[a.action]()
