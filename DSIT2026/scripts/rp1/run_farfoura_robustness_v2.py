"""One frozen Farfoura rowwise profile, gated baseline then19 fixed attacks."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from farfoura_rowwise_v2 import METHOD,embed,extract
from benchmark_contract_v1 import require_admission,native_information_bits,score_information_bits,budget_metrics
CFG=ROOT/'configs/rp1/farfoura_robustness_v2.json'
def load(p):return json.loads(Path(p).read_text())
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def now():return datetime.now(timezone.utc).isoformat()
def claim(p):
 with Path(p).open('x') as f:json.dump({'started_utc':now(),'automatic_retry':False},f)
def data():
 c=load(CFG);out=ROOT/c['output'];base=ROOT/c['original_dataset']
 with np.load(base/'test.npz') as z:x=z['x'].copy();ids=np.array(['htru2/'+str(i) for i in z['row_id']])
 meta=load(ROOT/c['attack_metadata']);sd=np.asarray(meta['sd']);cols=c['mutable_indices'];q=c['alpha']*sd[cols]/10.5
 plans=[p for p in load(ROOT/c['attack_plans']) if (p['kind']=='delete_random' and p['level'] in c['deleted_fractions']) or p['kind'] in ['noise','quantization']]
 assert len(plans)==19 and len(x)==3580 and x.shape[1]==8
 return c,out,x,ids,meta,sd,cols,q,plans

def freeze():
 c,out,x,ids,meta,sd,cols,q,plans=data()
 if (out/'run_manifest.json').exists():raise RuntimeError('Already frozen')
 require_admission(METHOD,'htru2','S1')
 assert load(out/'synthetic_tests.json')['passed']
 protected={}
 audit=ROOT/'reports/rp1_htru2_parameter_audit_20261115_v1'
 m=load(audit/'source_manifest.json');protected.update(m['protected_files']);protected.update(m['files']);protected.update(load(audit/'delivery_manifest.json')['files'])
 mutable={'configs/rp1/benchmark_registry_v1.json','configs/rp1/rp1_current_baseline_scope.json','configs/rp1/k1_algorithm_admission_v2.json'}
 historical={}
 for p,h in protected.items():
  if p in mutable:
   snapshot=out/'before'/Path(p).name;assert sha(snapshot)==h,p;historical[p]={'prior_sha256':h,'snapshot':rel(snapshot)}
  else:assert sha(ROOT/p)==h,p
 files={p:h for p,h in protected.items() if p not in mutable}
 paths=[CFG,Path(__file__),ROOT/'scripts/rp1/farfoura_rowwise_v2.py',ROOT/'scripts/rp1/test_farfoura_rowwise_v2.py',ROOT/'scripts/rp1/benchmark_contract_v1.py',out/'synthetic_tests.json',ROOT/'configs/rp1/benchmark_registry_v1.json']
 paths += [ROOT/c[k] for k in ['attack_plans','attack_metadata','noise','attack_mask']]
 paths += [ROOT/c['original_dataset']/'test.npz',ROOT/c['original_dataset']/'train.npz']
 for p in paths:files[rel(p)]=sha(p)
 dump(out/'attack_plans.json',plans);files[rel(out/'attack_plans.json')]=sha(out/'attack_plans.json')
 dump(out/'run_manifest.json',dict(files=files,historical_mutable_files=historical,protocol=c,quantum=q.tolist(),frozen_utc=now()))
 print(json.dumps({'status':'FROZEN','files':len(files),'attacks':19}))

def validate():
 c=load(CFG);out=ROOT/c['output'];m=load(out/'run_manifest.json')
 for p,h in m['files'].items():assert sha(ROOT/p)==h,p
 for p,d in m['historical_mutable_files'].items():assert sha(ROOT/d['snapshot'])==d['prior_sha256'],p
 require_admission(METHOD,'htru2','S1')
 return len(m['files'])

def score(native):
 bits=native_information_bits(METHOD,native,64)
 return score_information_bits(bits,hashlib.sha256(b'K1-utility-20261114/message').digest()[:8])

def run():
 validate();c,out,x,ids,meta,sd,cols,q,plans=data();claim(out/'batch_started.json')
 key=hashlib.sha256(b'K1-utility-20261114/key').digest();columns=[meta['features'][j] for j in cols]
 baseline=out/'baseline';baseline.mkdir(exist_ok=True);claim(baseline/'started.json')
 try:
  start=time.perf_counter();payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
  changed,side,diag=embed(x[:,cols],ids,columns,key,payload,q,c['gamma'],c['budget_ticks'])
  y=x.copy();y[:,cols]=changed;np.save(baseline/'watermarked.npy',y);np.save(baseline/'received_ids.npy',ids);dump(baseline/'receiver.json',side)
  saved=np.load(baseline/'watermarked.npy');native=extract(saved[:,cols],ids,columns,key,q,load(baseline/'receiver.json'))
  dump(baseline/'native.json',native);recovery=score(native);budget=budget_metrics(x,saved,sd,cols,c['alpha'],c['alpha'])
  passed=recovery['ber']==0 and budget['budget_pass']
  br=dict(method=METHOD,dataset='htru2',stage='S1',alpha=c['alpha'],gamma=c['gamma'],quantum=q.tolist(),mutable_columns=columns,embedding=diag,
   recovery=recovery,budget=budget,modified_cells=int((saved!=x).sum()),total_cells=x.size,
   side_bytes=(baseline/'receiver.json').stat().st_size,watermarked_sha256=sha(baseline/'watermarked.npy'),gate_passed=passed,status='completed',seconds=time.perf_counter()-start)
  dump(baseline/'result.json',br)
  print(json.dumps({'baseline_BER':recovery['ber'],'budget_pass':budget['budget_pass'],'effective_carriers':diag['eligible_records'],'uncovered_bits':diag['uncovered_bits']},ensure_ascii=False),flush=True)
  if not passed:
   dump(out/'completion.json',dict(status='baseline_gate_not_passed',baseline=1,attacks_completed=0,attacks_skipped=19,reason='No-attack BER or carrier budget did not pass; no retuning or rerun',new_training=0));verify();return
  noise=np.load(ROOT/c['noise']);mask=np.load(ROOT/c['attack_mask']);scale=np.broadcast_to(sd,x.shape)
  for plan in plans:
   dest=out/'conditions'/plan['id'];dest.mkdir(parents=True,exist_ok=True);claim(dest/'started.json');t=time.perf_counter()
   try:
    rows=np.array(plan['rows']);cc=np.array(plan['cols']);attacked=saved[np.ix_(rows,cc)].copy()
    if plan['kind']=='noise':attacked[mask]=saved[mask]+plan['level']*scale[mask]*noise[mask]
    elif plan['kind']=='quantization':delta=plan['level']*scale[mask];attacked[mask]=delta*np.rint(saved[mask]/delta)
    received_ids=ids[rows];np.save(dest/'attacked.npy',attacked);np.save(dest/'received_ids.npy',received_ids)
    n=extract(np.load(dest/'attacked.npy')[:,cols],np.load(dest/'received_ids.npy'),columns,key,q,side)
    dump(dest/'native.json',n)
    r=dict(method=METHOD,attack=plan['kind'],level=plan['level'],actual_retained_fraction=plan['actual_retained_fraction'],remaining_records=len(rows),status='completed',recovery=score(n),attacked_sha256=sha(dest/'attacked.npy'),native_sha256=sha(dest/'native.json'),seconds=time.perf_counter()-t)
    dump(dest/'result.json',r);print(json.dumps({'attack':plan['id'],'BER':r['recovery']['ber'],'missing':n['missing_bits']},ensure_ascii=False),flush=True)
   except Exception as exc:dump(dest/'exception.json',dict(message=str(exc),traceback=traceback.format_exc(),automatic_retry=False));raise
  dump(out/'completion.json',dict(status='completed',baseline=1,attacks_completed=19,attacks_skipped=0,new_embedding=1,new_training=0,new_predictions=0))
  verify()
 except Exception as exc:
  dump(out/'exception.json',dict(message=str(exc),traceback=traceback.format_exc(),automatic_retry=False));raise

def verify():
 checks=validate();c,out,x,ids,meta,sd,cols,q,plans=data();br=load(out/'baseline/result.json');saved=np.load(out/'baseline/watermarked.npy');side=load(out/'baseline/receiver.json')
 assert sha(out/'baseline/watermarked.npy')==br['watermarked_sha256'];checks+=1
 assert budget_metrics(x,saved,sd,cols,c['alpha'],c['alpha'])==br['budget'];checks+=1
 assert len(side['eligible_ids'])==br['embedding']['eligible_records']<=3580;checks+=1
 # Independent algebra check for saved eligible cells; never call the decoder.
 import hashlib as hh
 eligible=set(side['eligible_ids']);ticks=np.rint(x[:,cols]/q).astype(np.int64);yt=np.rint(saved[:,cols]/q).astype(np.int64)
 truth=np.unpackbits(np.frombuffer(hh.sha256(b'K1-utility-20261114/message').digest()[:8],np.uint8))
 for i,rid in enumerate(ids):
  h=int.from_bytes(hh.sha256(hh.sha256(b'K1-utility-20261114/key').digest()+str(rid).encode()).digest(),'big');j=h%6;g=h%64;pred=h%100
  changedcols=np.flatnonzero(ticks[i]!=yt[i]);assert len(changedcols)<=1 and (not len(changedcols) or changedcols[0]==j);checks+=1
  if rid in eligible:
   v=int(ticks[i,j]);expected=v//100*100+2*(v%100)-pred+int(truth[g]);assert int(yt[i,j])==expected;checks+=1
   bit=(expected%100-pred)%2;restored=expected//100*100+(expected%100-pred-bit)//2+pred;assert restored==v;checks+=1
  else:assert np.array_equal(yt[i],ticks[i]);checks+=1
 sources=[out/'baseline']
 completion=load(out/'completion.json')
 if completion['attacks_completed']==19:
  noise=np.load(ROOT/c['noise']);mask=np.load(ROOT/c['attack_mask']);scale=np.broadcast_to(sd,x.shape)
  for plan in plans:
   p=out/'conditions'/plan['id'];r=load(p/'result.json');a=np.load(p/'attacked.npy');rows=np.array(plan['rows']);rr=saved[np.ix_(rows,plan['cols'])].copy()
   if plan['kind']=='noise':rr[mask]=saved[mask]+plan['level']*scale[mask]*noise[mask]
   elif plan['kind']=='quantization':delta=plan['level']*scale[mask];rr[mask]=delta*np.rint(saved[mask]/delta)
   assert np.array_equal(a,rr) and sha(p/'attacked.npy')==r['attacked_sha256'];checks+=2
   assert np.array_equal(np.load(p/'received_ids.npy'),ids[rows]);checks+=1;sources.append(p)
 for p in sources:
  n=load(p/'native.json');v=np.array(n['votes']);counts=v.sum(1);bits=np.where(counts==0,-1,(v[:,1]>v[:,0]).astype(int));r=load(p/'result.json')
  assert bits.tolist()==n['bits'];checks+=64
  assert int((bits!=truth).sum())==r['recovery']['errors'] and r['recovery']['ber']==float((bits!=truth).sum()/64);checks+=64
  assert int((counts==0).sum())==n['missing_bits'];checks+=1
 dump(out/'verification.json',dict(status='PASS',checks=checks,baseline_conditions=1,attack_conditions=completion['attacks_completed'],verification_extractions=0,old_outputs_unchanged=True,historical_mutable_files_preserved=True))
 files={rel(p):sha(p) for base in [out/'baseline',out/'conditions'] if base.exists() for p in base.rglob('*') if p.is_file()}
 files[rel(out/'completion.json')]=sha(out/'completion.json');dump(out/'result_manifest.json',dict(files=files))
 print(json.dumps(load(out/'verification.json')),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','validate','run','verify'],nargs='?',default='validate');globals()[parser.parse_args().action]()
