"""SCPW real K1 data, 12 once-only conditions; default is read-only validation."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[n]='1'
from pathlib import Path
import argparse,csv,hashlib,json,shutil,subprocess,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from k1_data_adapter import ROOT,sha,write_json
from run_k1_baselines import now
from k1_scpw_adapter_v8 import METHOD,native,optimize,embed,extract
from run_k1_remaining_v7 import evaluate,carrier,credentials
from benchmark_contract_v1 import validate_plan,require_admission,claim_condition,existing_condition,native_information_bits,score_information_bits,verify_files
from k1_utility_gate_v1 import utility_gate
CFG=ROOT/'configs/rp1/k1_scpw_v8.json'
ADMISSION=ROOT/'configs/rp1/k1_scpw_admission_v8.json'
read=lambda p:json.loads(Path(p).read_text())
rel=lambda p:str(Path(p).relative_to(ROOT))

def config_for(c,d,sd,alpha):
 p=c['scpw']['profiles'][d];s=c['scpw']
 return native.Config(bits_per_group=s['bits_per_group'],selection_divisor=s['selection_divisor'],
     sigma_r=float(alpha*sd[p['x_index']]/6),decimal_places=p['decimal_places'],population=s['population'],
     generations=s['generations'],seed=c['seed'],sampling_limit=s['sampling_limit'],binary_mode=s['binary_mode'])

def freeze():
 c=validate_plan(read(CFG));out=ROOT/c['output'];out.mkdir(parents=True,exist_ok=True);path=out/'run_manifest.json'
 if path.exists():
  old=read(path);verify_files(old);return c,out,old
 assert require_admission(METHOD,'dry_bean','S1')==read(ADMISSION)[METHOD]
 previous=read(ROOT/'reports/rp1_k1_remaining_20261115_v7/run_manifest.json');verify_files(previous)
 files=set(ROOT/p for p in previous['input_sha256'])
 files.update([CFG,ADMISSION,Path(__file__),ROOT/'scripts/rp1/k1_scpw_adapter_v8.py',ROOT/'scripts/rp1/scpw_fast_v8.c',
   ROOT/'scripts/rp1/scpw_fast_v8.so',ROOT/'src/watermark/benchmark/scpw_paper_v1.py',ROOT/'src/watermark/benchmark/paper_ga_v1.py'])
 for d,spec in c['datasets'].items():
  base=ROOT/c['original_results']/d;task=read(ROOT/spec['config']);p=c['scpw']['profiles'][d]
  train=np.load(base/'data/train.npz');x=train['x'];sd=x.std(0)
  assert task['data']['features'][p['x_index']]==p['x_name'] and task['data']['features'][p['y_index']]==p['y_name']
  assert p['x_index'] in spec['mutable_indices'] and np.all(x[:,p['x_index']]>0)
  for alpha in c['budget_sd_fractions']:
   cf=config_for(c,d,sd,alpha);native.coefficients(np.round(x[:,p['x_index']],cf.decimal_places),x[:,p['y_index']],cf.sigma_r)
 key,payload=credentials()
 manifest=dict(started_at=now(),status='frozen_before_GA_and_embedding',input_sha256={rel(p):sha(p) for p in sorted(files)},
  protocol=rel(CFG),root_key_hex=key.hex(),payload_hex=payload.hex(),information_bits=64,
  conditions=[f'{d}/{METHOD}/a{a:g}/{s}' for d in c['datasets'] for a in c['budget_sd_fractions'] for s in c['stages']],
  condition_count=12,repeats_per_condition=1,baseline_model_fits=0,ga_searches=4,
  ga_shared_reason='objective depends on unchanged represented X, PKs and message; independent of alpha',
  environment=previous['packages'],compiler=subprocess.check_output(['gcc','--version'],text=True).splitlines()[0],
  openssl=subprocess.check_output(['openssl','version'],text=True).strip(),threads_per_worker=1,workers=4)
 for p in [CFG,ADMISSION,Path(__file__),ROOT/'scripts/rp1/k1_scpw_adapter_v8.py',ROOT/'scripts/rp1/scpw_fast_v8.c',ROOT/'src/watermark/benchmark/scpw_paper_v1.py',ROOT/'src/watermark/benchmark/paper_ga_v1.py']:
  dst=out/'frozen'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
 write_json(path,manifest);return c,out,manifest


def stage_worker(d,s):
 c=validate_plan(read(CFG));out=ROOT/c['output'];verify_files(read(out/'run_manifest.json'))
 spec=c['datasets'][d];task=read(ROOT/spec['config']);p=c['scpw']['profiles'][d];xi,yi=p['x_index'],p['y_index']
 base=ROOT/c['original_results']/d;train=dict(np.load(base/'data/train.npz'));test=dict(np.load(base/'data/test.npz'))
 host=test if s=='S1' else train;x=host['x'];ids=host['row_id'];pks=np.array([int(v) for v in ids],np.int64)
 sd=train['x'].std(0);features=task['data']['features'];integers=[features.index(v) for v in task['data']['integer_features']]
 control=x.copy();control[:,xi]=np.round(x[:,xi],p['decimal_places'])
 root_key,payload=credentials();message=np.unpackbits(np.frombuffer(payload,np.uint8))
 ga_folder=out/'native_key_search'/d/s;ga_folder.mkdir(parents=True,exist_ok=True)
 if not (ga_folder/'result.json').exists():
  with (ga_folder/'started.json').open('x') as f:json.dump({'started_at':now()},f)
  t=time.perf_counter();cf=config_for(c,d,sd,c['budget_sd_fractions'][0])
  key,ga=optimize(control[:,xi],pks,message,cf,root_key)
  write_json(ga_folder/'result.json',dict(key_hex=key.hex(),diagnostic=ga,seconds=time.perf_counter()-t,
   represented_x_sha256=hashlib.sha256(control[:,xi].tobytes()).hexdigest(),pk_sha256=hashlib.sha256(pks.tobytes()).hexdigest(),
   root_key_hex=root_key.hex(),payload_hex=payload.hex(),shared_alphas=c['budget_sd_fractions']))
  print(d,s,'GA complete',round(time.perf_counter()-t,2),flush=True)
 ga_result=read(ga_folder/'result.json');key=bytes.fromhex(ga_result['key_hex'])
 assert ga_result['represented_x_sha256']==hashlib.sha256(control[:,xi].tobytes()).hexdigest()
 selected=read(base/'selected_models.json')['selected'];rawmetrics={v['family']:v['metrics'] for v in read(base/'raw_quality.json')['results']}
 with (base/'raw_predictions.csv').open() as f:raw=list(csv.DictReader(f))
 assert [r['row_id'] for r in raw]==list(test['row_id'])
 codes={str(v):i for i,v in enumerate(task['data']['classes'])};rawpred={k:np.array([codes[r[k]] for r in raw]) for k in selected}
 assert np.array_equal([codes[r['true']] for r in raw],test['y'])
 for a in c['budget_sd_fractions']:
  require_admission(METHOD,d,s)
  dest=out/d/METHOD/f'a{a:g}'/s;dest.mkdir(parents=True,exist_ok=True)
  if existing_condition(d,METHOD,a,s) is not None or (dest/'started.json').exists():continue
  claim_condition(d,METHOD,a,s)
  write_json(dest/'started.json',dict(started_at=now(),condition=f'{d}/{METHOD}/a{a:g}/{s}'))
  r=dict(dataset=d,method=METHOD,alpha=a,stage=s,condition=f'{d}/{METHOD}/a{a:g}/{s}',watermark_results=[],representation_results=[],
    native_key_reference=rel(ga_folder/'result.json'),native_key_sha256=sha(ga_folder/'result.json'),sigma_r=float(a*sd[xi]/6),
    mutable_columns=[features[xi]],reference_column=features[yi],original_information_bits=64)
  try:
   cf=config_for(c,d,sd,a);t=time.perf_counter()
   changed,side,diag=embed(control[:,xi],x[:,yi],pks,message,cf,key)
   r['embed_seconds']=time.perf_counter()-t;r['embedding']=diag
   proposal=control.copy();proposal[:,xi]=changed;write_json(dest/'extraction_side.json',side)
   saved,checks=carrier(dest/'watermarked',d,proposal,ids,features,[xi],sd,a,integers,x)
   t=time.perf_counter();decoded=extract(saved[:,xi],pks,read(dest/'extraction_side.json'));r['extract_seconds']=time.perf_counter()-t
   write_json(dest/'native_extraction.json',decoded)
   bits=native_information_bits(METHOD,decoded,64)
   r.update(recovery=score_information_bits(bits,payload),input_checks=checks,
    extraction_side_sha256=sha(dest/'extraction_side.json'),native_extraction_sha256=sha(dest/'native_extraction.json'))
   gate=utility_gate(r)
   if not diag['complete']:gate=dict(eligible=False,reason='native_embedding_incomplete',otherwise=gate)
   r.update(utility_gate=gate,formal_comparison_eligible=gate['eligible'])
   write_json(dest/'watermark_condition.json',r)
   if gate['eligible']:
    if np.array_equal(control,x):
     r['representation_identity_preserved']=True;r['representation_reference']=rel(base/'raw_quality.json')
     r['representation_evidence']='Control identical to original; original models/scores reused, no fitting or prediction'
    else:
     ref=out/'shared_representation'/d/s;ref.mkdir(parents=True,exist_ok=True)
     if not (ref/'result.json').exists():
      with (ref/'started.json').open('x') as f:json.dump({'started_at':now(),'trigger_condition':r['condition']},f)
      restored,rc=carrier(ref,d,control,ids,features,[xi],sd,a,integers,x)
      assert rc['status']=='valid'
      evaluated=evaluate(ref,s,restored,train,test,task,selected,base,rawpred,rawmetrics)
      write_json(ref/'result.json',dict(results=evaluated,checks=rc))
     rc=read(ref/'result.json');r['representation_results']=rc['results'];r['representation_reference']=rel(ref/'result.json')
    r['watermark_results']=evaluate(dest/'watermarked',s,saved,train,test,task,selected,base,rawpred,rawmetrics)
    r['status']='completed' if all(v['status']=='completed' for v in r['watermark_results']+r['representation_results']) else 'classification_failed'
   else:r['status']='utility_skipped'
  except Exception:r.update(status='failed',error=traceback.format_exc())
  r['finished_at']=now();write_json(dest/'result.json',r)
  print(r['condition'],r['status'],r.get('recovery',{}).get('ber'),r.get('utility_gate'),flush=True)


def run():
 c,out,manifest=freeze()
 def launch(pair):
  d,s=pair;folder=out/'stage_logs';folder.mkdir(exist_ok=True)
  with (folder/f'{d}_{s}.log').open('a') as f:
   try:subprocess.run([sys.executable,__file__,'worker','--dataset',d,'--stage',s],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=c['timeout_seconds'])
   except Exception as e:write_json(folder/f'{d}_{s}_failure.json',dict(error=str(e),retry=False))
  print(d,s,'stage finished',flush=True)
 with ThreadPoolExecutor(max_workers=c['workers']) as pool:list(pool.map(launch,[(d,s) for d in c['datasets'] for s in c['stages']]))
 records=[]
 for identity in manifest['conditions']:
  p=out/identity/'result.json';records.append(read(p) if p.exists() else dict(condition=identity,status='not_completed'))
 verify_files(manifest)
 write_json(out/'run_summary.json',dict(finished_at=now(),condition_count=12,conditions=records,
  completed=sum(r['status']=='completed' for r in records),utility_skipped=sum(r['status']=='utility_skipped' for r in records),baseline_model_fits=0))
 print('SCPW batch completed',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',nargs='?',default='validate',choices=['validate','freeze','run','worker']);p.add_argument('--dataset');p.add_argument('--stage');a=p.parse_args()
 if a.action=='worker':stage_worker(a.dataset,a.stage)
 elif a.action=='run':run()
 elif a.action=='freeze':print(freeze()[1])
 else:validate_plan(read(CFG));print('SCPW plan validated; no experiments run')
