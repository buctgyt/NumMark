"""Explicitly authorized one-time extraction of ten immutable saved attacks."""
import argparse, hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from qns_deletion_receivers_v4 import extract, METHODS, identity_manifest
from benchmark_contract_v1 import score_information_bits
CFILE=ROOT/'configs/rp1/qns_deletion_reextraction_v5.json'
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def now():return datetime.now(timezone.utc).isoformat()
def claim(p):
    with Path(p).open('x') as f:json.dump({'started_utc':now(),'automatic_retry':False},f)
def setup():
    c=read(CFILE);out=ROOT/c['output'];conditions=read(ROOT/c['conditions'])
    assert c['authorized'] is True and c['automatic_retry'] is False
    assert len(conditions)==10
    assert {(r['method'],r['deleted_fraction']) for r in conditions}=={(m,l) for m in METHODS for l in [.1,.3,.5,.7,.9]}
    return c,out,conditions

def preflight():
    c,out,conditions=setup();pm=read(ROOT/c['preparation_manifest'])
    files={**pm['protected_files'],**pm['prepared_files']}
    files[c['preparation_manifest']]=sha(ROOT/c['preparation_manifest'])
    for r in conditions:
        for p,h in [('saved_attacked_array','saved_attacked_sha256'),('original_ids','original_ids_sha256'),('original_result','original_result_sha256')]:
            assert sha(ROOT/r[p])==r[h],r[p]
            files[r[p]]=r[h]
        pars=read(ROOT/r['receiver_parameters']);ident=read(ROOT/pars['identity'])
        ids=np.load(ROOT/r['original_ids'],allow_pickle=False)
        public=['htru2/'+str(i) for i in ids]
        assert ident==identity_manifest(r['method'],public,ident['columns'],'htru2/S1')
        rows=np.asarray(r['retained_original_rows']);a=np.load(ROOT/r['saved_attacked_array'],mmap_mode='r')
        assert len(ids)==3580 and len(set(rows))==len(rows)==r['remaining_records']
        assert rows.min()>=0 and rows.max()<len(ids) and a.shape==(len(rows),8)
        assert pars['information_bits']==64 and pars['alpha']==.01
    for p,h in files.items():assert sha(ROOT/p)==h,p
    return files

def freeze():
    c,out,conditions=setup();files=preflight()
    if (out/'run_manifest.json').exists():raise RuntimeError('Already frozen')
    out.mkdir(parents=True,exist_ok=True)
    for base in ['scripts/rp1','src/watermark']:
        for p in (ROOT/base).rglob('*.py'):files[rel(p)]=sha(p)
    for p in [CFILE,ROOT/'configs/rp1/benchmark_registry_v1.json',ROOT/'reports/rp1_robustness_20261115_v1/datasets/htru2/metadata.json']:
        files[rel(p)]=sha(p)
    before=out/'before';before.mkdir(exist_ok=True)
    for name in ['robustness_current_execution','research_tables_current','robustness_focus_v1']:
        p=ROOT/f'configs/rp1/{name}.json';(before/p.name).write_bytes(p.read_bytes())
    dump(out/'run_manifest.json',dict(created_utc=now(),files=files,authorization=c['user_authorization'],conditions=10))
    print(json.dumps({'status':'FROZEN','protected_files':len(files)}))

def validate():
    c,out,conditions=setup();m=read(out/'run_manifest.json')
    for p,h in m['files'].items():assert sha(ROOT/p)==h,p
    return len(m['files'])

def run():
    c,out,conditions=setup();validate();preflight();claim(out/'batch_started.json')
    meta=read(ROOT/'reports/rp1_robustness_20261115_v1/datasets/htru2/metadata.json')
    key=hashlib.sha256(b'K1-utility-20261114/key').digest()
    completed=[]
    for r in conditions:
        dest=out/'conditions'/r['method']/f"delete_random_{r['deleted_fraction']}";dest.mkdir(parents=True,exist_ok=True)
        claim(dest/'started.json')
        try:
            pars=read(ROOT/r['receiver_parameters']);ident=read(ROOT/pars['identity'])
            ids=np.load(ROOT/r['original_ids'],allow_pickle=False)
            received_ids=np.array(['htru2/'+str(ids[i]) for i in r['retained_original_rows']])
            a=np.load(ROOT/r['saved_attacked_array'],allow_pickle=False)
            columns=[meta['features'].index(name) for name in ident['columns']]
            side=read(ROOT/pars['side_reference']) if pars['side_reference'] else None
            start=time.perf_counter()
            native=extract(r['method'],a[:,columns],received_ids,ident['columns'],key,pars['quantum'],side,ident)
            seconds=time.perf_counter()-start
            # Truth is created only after the receiver has returned.
            payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
            recovery=score_information_bits(native['bits'],payload)
            dump(dest/'native.json',native);np.save(dest/'received_ids.npy',received_ids,allow_pickle=False)
            result=dict(method=r['method'],attack='delete_random',level=r['deleted_fraction'],status='completed',
                remaining_records=r['remaining_records'],actual_retained_fraction=r['remaining_records']/3580,
                recovery=recovery,previous_ber=r['previous_ber'],original_result=r['original_result'],
                saved_attacked_array=r['saved_attacked_array'],saved_attacked_sha256=r['saved_attacked_sha256'],
                receiver_revision=native['receiver_revision'],parameters=r['receiver_parameters'],
                extraction_seconds=seconds,finished_utc=now(),authorized_extraction_count=1)
            dump(dest/'result.json',result);completed.append(dict(result,source=rel(dest/'result.json')))
            print(json.dumps({k:result[k] for k in ['method','level','recovery']},ensure_ascii=False),flush=True)
        except Exception as exc:
            dump(dest/'exception.json',dict(type=type(exc).__name__,message=str(exc),automatic_retry=False));raise
    dump(out/'corrections.json',completed)
    dump(out/'batch_completed.json',dict(completed_utc=now(),completed=10,new_embedding=0,new_attacks=0,new_training=0,new_predictions=0))
    verify()

def verify():
    c,out,conditions=setup();nfiles=validate();checks=0
    rows=read(out/'corrections.json');assert len(rows)==10
    expected=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:8],dtype=np.uint8))
    result_files={}
    for r,p in zip(rows,conditions):
        assert (r['method'],r['level'])==(p['method'],p['deleted_fraction']);checks+=1
        d=ROOT/r['source'];native=read(d.parent/'native.json');bits=np.asarray(native['bits']);support=np.asarray(native['support_per_bit'])
        if r['method']==METHODS[0]:
            scores=np.asarray(native['group_scores']);derived=np.where((support==0)|(scores==0),-1,(scores>0).astype(int))
        else:
            votes=np.asarray(native['votes']);assert np.array_equal(votes.sum(1),support);checks+=64
            derived=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
        assert np.array_equal(bits,derived);checks+=64
        assert r['recovery']==dict(errors=int((bits!=expected).sum()),information_bits=64,ber=float((bits!=expected).sum()/64),erasures_counted_as_errors=int((bits<0).sum()),extracted_bits=bits.tolist());checks+=64
        assert native['missing_bits']==int((support==0).sum()) and native['erasures']==int((bits<0).sum());checks+=2
        ids=np.load(ROOT/p['original_ids']);received=np.load(d.parent/'received_ids.npy')
        assert received.tolist()==['htru2/'+str(ids[i]) for i in p['retained_original_rows']];checks+=len(received)
        for f in d.parent.iterdir():result_files[rel(f)]=sha(f)
    for name in ['corrections.json','batch_started.json','batch_completed.json']:result_files[rel(out/name)]=sha(out/name)
    dump(out/'result_manifest.json',dict(files=result_files))
    dump(out/'verification.json',dict(status='PASS',checks=checks+nfiles,protected_files=nfiles,corrected_extractions=10,
        verification_extractions=0,new_embedding=0,new_attacks=0,new_training=0,new_predictions=0,all_old_files_unchanged=True))
    print(json.dumps(read(out/'verification.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['freeze','validate','run','verify'],nargs='?',default='validate');a=p.parse_args()
    globals()[a.operation]()
