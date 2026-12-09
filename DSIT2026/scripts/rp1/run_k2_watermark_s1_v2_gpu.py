"""Single-condition protection gates followed by fixed-model DeepAR inference."""
from pathlib import Path
import argparse,concurrent.futures,datetime,hashlib,json,os,shutil,subprocess,sys,time,traceback
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np
from k2_watermark_adapter_v1 import credentials,encode,decode,to_working,restore,checks,identities
from benchmark_contract_v1 import require_admission,score_information_bits,claim_condition
from k1_utility_gate_v1 import utility_gate
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'configs/rp1/k2_watermark_s1_v2_gpu.json'
C=json.loads(CFG.read_text());OUT=ROOT/C['output'];BASE=ROOT/C['baseline_output']
REG=ROOT/'configs/rp1/benchmark_registry_v1.json'

def load(p):return json.loads(Path(p).read_text())
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+'\n')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def conditions():return [(s,a) for s in C['methods'] for a in C['alphas']]
def path(spec,alpha):return OUT/'conditions'/spec['id']/('a'+format(alpha,'g'))
def metadata():
 a=np.load(OUT/'inputs.npz');h=a['history'];sd=a['training_sd'];mask=a['mask'];coords=np.argwhere(mask)
 names=load(OUT/'public_metadata.json')['customer_names'];ids=identities(coords,names,26136-751)
 return h,sd,mask,coords,ids

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'preparation_manifest.json').exists():
  for p,h in load(OUT/'preparation_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
  print('PREPARATION_REUSED');return
 assert load(OUT/'synthetic_interface_tests.json')['status']=='PASS'
 assert load(OUT/'prediction_preflight/verification.json')['status']=='PASS'
 registry=load(REG);parents={x['id']:x for x in registry['methods']}
 dependencies={}
 for s in C['methods']:
  parent=parents[s['parent']];assert parent['status']=='admitted'
  assert parent['native_output']['field']==s['native_field']
  for p,h in parent['approved_source_sha256'].items():assert sha(ROOT/p)==h,p
  dependencies.update(parent['approved_source_sha256'])
 train=np.load(ROOT/'data/rp1_k2_electricity_v1/train.npy');h=train[:,-751:].copy();sd=train.std(axis=1,ddof=0)
 mask=(sd[:,None]>0)&(h>max(C['alphas'])*sd[:,None]);assert mask.sum()>=64
 np.savez_compressed(OUT/'inputs.npz',history=h,training_sd=sd,mask=mask)
 names=load(ROOT/'data/rp1_k2_electricity_v1/series.json')['names']
 np.savez_compressed(OUT/'public_metadata.npz',training_sd=sd,mask_bits=np.packbits(mask),shape=np.array(mask.shape))
 dump(OUT/'public_metadata.json',{'customer_names':names,'start_index':25385,'end_index_exclusive':26136,'history_shape':[321,751],
  'all_history_cells':h.size,'eligible_cells':int(mask.sum()),'candidate_fraction':float(mask.mean()),
  'metadata_file':'public_metadata.npz','metadata_bytes':(OUT/'public_metadata.npz').stat().st_size,'original_loads_stored':False})
 dump(OUT/'parent_admission.json',{s['parent']:parents[s['parent']] for s in C['methods']})
 scripts=['run_k2_watermark_s1_v2_gpu.py','k2_watermark_adapter_v1.py','predict_k2_watermark_v2_gpu.py','test_k2_watermark_s1_v1.py','benchmark_contract_v1.py','k1_utility_gate_v1.py','verify_k2_watermark_s1_v2_gpu.py','build_k2_watermark_s1_v2_gpu.py','sync_k2_watermark_s1_v2_gpu.py']
 files=[CFG,OUT/'inputs.npz',OUT/'public_metadata.npz',OUT/'public_metadata.json',OUT/'parent_admission.json',OUT/'synthetic_interface_tests.json',OUT/'prediction_preflight/verification.json']+[ROOT/'scripts/rp1'/s for s in scripts]
 files+=[ROOT/'data/rp1_k2_electricity_v1'/s for s in ['train.npy','targets.npy','series.json','manifest.json']]
 dependencies.update({str(p.relative_to(ROOT)):sha(p) for p in files})
 dump(OUT/'preparation_manifest.json',{'frozen_at':now(),'files':dependencies,'conditions':24,'new_experiments':0})
 print('PREPARED',int(mask.sum()),'/',h.size,flush=True)

def admit_and_freeze():
 assert load(BASE/'pipeline_completed.json')['status']=='completed'
 assert load(BASE/'independent_verification.json')['status']=='PASS'
 for p,h in load(OUT/'preparation_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
 if (OUT/'run_manifest.json').exists():validate();return
 before=OUT/'before';before.mkdir(exist_ok=True)
 for rel in ['configs/rp1/benchmark_registry_v1.json','configs/rp1/k2_current_execution.json','configs/rp1/research_three_tables_v5.json','configs/rp1/research_tables_current.json']:
  dest=before/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():shutil.copyfile(ROOT/rel,dest)
 registry=load(REG);assert not any(s['id'] in {x['id'] for x in registry['methods']} for s in C['methods'])
 parents=load(OUT/'parent_admission.json');core=load(OUT/'preparation_manifest.json')['files'];approved={p:h for p,h in core.items() if p.startswith('scripts/') or p.startswith('src/') or p.startswith('baselines_paper/') or p==str(CFG.relative_to(ROOT))}
 rows=[]
 for spec in C['methods']:
  parent=parents[spec['parent']]
  row={'id':spec['id'],'aliases':[],'status':'admitted','reason':'已登记真实客户小时载体、共同非负约束、原生输出和预算；合成接口检查通过，实际BER逐条件判定',
   'datasets':[C['dataset']],'stages':['S1'],'information_bits':64,'native_output':parent['native_output'],'source':'scripts/rp1/k2_watermark_adapter_v1.py',
   'approved_source_sha256':approved,'parent_implementation':spec['parent'],'family':spec['label'],'runner':'scripts/rp1/run_k2_watermark_s1_v2_gpu.py','config':str(CFG.relative_to(ROOT))}
  registry['methods'].append(row);rows.append(row)
 registry.setdefault('task_execution',{})['electricity_hourly_v3/S1']={'entrypoint':'scripts/rp1/run_k2_watermark_s1_v2_gpu.py','config':str(CFG.relative_to(ROOT)),'methods':[s['id'] for s in C['methods']]}
 # Preserve the existing K1 route and statistics.
 dump(REG,registry);dump(OUT/'admission_snapshot.json',rows)
 protected=load(BASE/'historical_protected.json')
 protected.update({str((BASE/p).relative_to(ROOT)):h for p,h in load(BASE/'delivery_manifest.json')['files'].items()})
 registry_rel=str(REG.relative_to(ROOT));expected_old=protected.pop(registry_rel,None)
 if expected_old is not None:assert sha(before/registry_rel)==expected_old
 dump(OUT/'historical_protected.json',protected)
 files=dict(core)
 for p in list((BASE/'condition/observed/model').glob('*'))+[BASE/'baseline_quality.json',BASE/'independent_verification.json',BASE/'condition/observed/series.json',OUT/'admission_snapshot.json']:
  if p.is_file():files[str(p.relative_to(ROOT))]=sha(p)
 # Native inference environment is the already locked baseline environment.
 files.update({p:h for p,h in load(BASE/'run_manifest.json')['frozen_inputs'].items() if p.startswith('.env-rp1-k2-deepar-gpu/')})
 dump(OUT/'run_manifest.json',{'frozen_at':now(),'input_sha256':files,'baseline_model_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (BASE/'condition/observed/model').glob('*') if p.is_file()},
  'authorized_mutation':'benchmark_registry_v1.json extended with K2 profiles after baseline finalizer completed; previous copy saved','conditions':24,'model_fits':0})
 validate()

def validate():
 for p,h in load(OUT/'run_manifest.json')['input_sha256'].items():assert sha(ROOT/p)==h,p
 snapshot={r['id']:r for r in load(OUT/'admission_snapshot.json')}
 for spec in C['methods']:assert require_admission(spec['id'],C['dataset'],'S1')==snapshot[spec['id']]
 print('VALIDATE PASS',flush=True)

def worker(method,alpha):
 spec=next(s for s in C['methods'] if s['id']==method);alpha=float(alpha);assert alpha in C['alphas']
 require_admission(method,C['dataset'],'S1')
 p=path(spec,alpha);p.mkdir(parents=True,exist_ok=True)
 claim_condition(C['dataset'],method,alpha,'S1')
 with (p/'started.json').open('x') as f:json.dump({'at':now(),'method':method,'alpha':alpha},f)
 try:
  h,sd,mask,coords,ids=metadata();x=to_working(h,sd,coords);key,payload=credentials()
  start=time.monotonic();y,conv,side,diag=encode(spec,x,ids,alpha,key,payload);embed_seconds=time.monotonic()-start
  delivered=restore(h,sd,coords,y);conversion=restore(h,sd,coords,conv)
  np.save(p/'history.npy',delivered);np.save(p/'conversion.npy',conversion);dump(p/'side.json',side);dump(p/'embedding_diagnostics.json',diag)
  # A fresh native extractor receives reloaded values and public metadata only.
  saved=np.load(p/'history.npy');saved_side=load(p/'side.json')
  start=time.monotonic();bits=decode(spec,to_working(saved,sd,coords),ids,alpha,key,saved_side);extract_seconds=time.monotonic()-start
  rec=score_information_bits(bits,payload);ck=checks(h,saved,sd,mask,alpha)
  result={'method':method,'label':spec['label'],'parent_implementation':spec['parent'],'dataset':C['dataset'],'stage':'S1','alpha':alpha,
   'recovery':rec,'input_checks':ck,'conversion_checks':checks(h,conversion,sd,mask,alpha),'embedding_seconds':embed_seconds,'extraction_seconds':extract_seconds,
   'auxiliary_bytes':(p/'side.json').stat().st_size,'shared_metadata_bytes':(OUT/'public_metadata.npz').stat().st_size+(OUT/'public_metadata.json').stat().st_size,
   'status':'protection_completed','utility':None,'model_fits':0}
  result['utility_gate']=utility_gate(result);dump(p/'result.json',result)
  print(method,alpha,'BER',rec['ber'],'gate',result['utility_gate']['eligible'],flush=True)
 except Exception as e:
  dump(p/'failed.json',{'error':repr(e),'traceback':traceback.format_exc(),'automatic_retry':False});raise

def command_run(command,logfile,cpus,env,timeout):
 logfile.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 with logfile.open('w') as log:
  proc=subprocess.Popen(['taskset','-c',','.join(map(str,cpus))]+command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  dump(logfile.with_suffix('.process.json'),{'pid':proc.pid,'command':command,'cpu_affinity':cpus,'started_at':now()})
  while proc.poll() is None:
   if time.monotonic()-start>timeout:
    proc.terminate()
    try:proc.wait(15)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    break
   time.sleep(2)
  dump(logfile.with_suffix('.exit.json'),{'exit_code':proc.returncode,'elapsed_seconds':time.monotonic()-start,'finished_at':now()})
  return proc.returncode

def prediction(history,folder):
 assert not (folder/'prediction_started.json').exists(),'Prediction previously started; cannot retry'
 for p,h in load(OUT/'run_manifest.json')['baseline_model_sha256'].items():assert sha(ROOT/p)==h,'Frozen model changed: '+p
 cpus=sorted(os.sched_getaffinity(0));chosen=cpus[12:16] if len(cpus)>=16 else cpus[-4:]
 env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',MXNET_CPU_WORKER_NTHREADS_PROCESS='4',PYTHONHASHSEED='20261114',PYTHONUNBUFFERED='1',TZ='UTC')
 env['CUDA_VISIBLE_DEVICES']=C['prediction']['gpu_uuid']
 env['LD_LIBRARY_PATH']=str(ROOT/C['prediction']['environment']/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
 command=[str(ROOT/'.env-rp1-k2-deepar-gpu/bin/python'),str(ROOT/'scripts/rp1/predict_k2_watermark_v2_gpu.py'),str(history),str(folder)]
 code=command_run(command,folder/'run.log',chosen,env,7200)
 assert code==0 and (folder/'prediction_completed.json').exists(),'Prediction failed; no retry: '+str(folder)
 return np.load(folder/'predictions.npy')

def rmse(pred,truth):return np.sqrt(np.square(pred-truth).mean(axis=1))
def history_hash(history):return hashlib.sha256(np.asarray(history,dtype=np.float32).tobytes()).hexdigest()

def run():
 admit_and_freeze()
 with (OUT/'batch_started.json').open('x') as f:json.dump({'at':now(),'conditions':24},f)
 cpus=sorted(os.sched_getaffinity(0));chosen=cpus[8:12] if len(cpus)>=12 else cpus[-4:]
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
 errors=[]
 def launch(item):
  spec,alpha=item;p=path(spec,alpha)
  cmd=[str(ROOT/'.venv-rp1-k1/bin/python'),str(Path(__file__).resolve()),'worker','--method',spec['id'],'--alpha',str(alpha)]
  return spec['id'],alpha,command_run(cmd,p/'run.log',chosen,env,C['resources']['per_condition_timeout_seconds'])
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for future in concurrent.futures.as_completed([pool.submit(launch,item) for item in conditions()]):
   method,alpha,code=future.result();print('PROTECTION',method,alpha,code,flush=True)
   if code:errors.append({'method':method,'alpha':alpha,'exit_code':code})
   dump(OUT/'progress.json',{'stage':'protection','at':now(),'completed':sum(path(s,a).joinpath('result.json').exists() for s,a in conditions()),'errors':errors})
 results=[(s,a,load(path(s,a)/'result.json')) for s,a in conditions() if (path(s,a)/'result.json').exists()]
 eligible=[x for x in results if x[2]['utility_gate']['eligible']]
 clean=None;controls={};h,sd,mask,coords,ids=metadata()
 if eligible:
  clean=prediction('clean',OUT/'clean_control');truth=np.load(ROOT/'data/rp1_k2_electricity_v1/targets.npy');clean_rmse=rmse(clean,truth);clean_mean=float(clean_rmse.mean())
  assert clean_mean>0
  np.save(OUT/'clean_control/rmse_per_series.npy',clean_rmse)
  dump(OUT/'clean_control/scores.json',{'mean_series_rmse':clean_mean,'purpose':'fixed inference RNG comparison anchor','source_baseline_unchanged':True})
  controls[history_hash(h)]={'path':str((OUT/'clean_control').relative_to(ROOT)),'mean_rmse':clean_mean,'reuse_reason':'model input float32 identical to clean input'}
  for spec,alpha,result in eligible:
   p=path(spec,alpha);require_admission(spec['id'],C['dataset'],'S1')
   assert utility_gate(load(p/'result.json'))['eligible']
   try:
    converted=np.load(p/'conversion.npy');digest=history_hash(converted)
    if digest not in controls:
     folder=OUT/'conversion_controls'/digest
     control_pred=prediction(p/'conversion.npy',folder);control_mean=float(rmse(control_pred,truth).mean())
     controls[digest]={'path':str(folder.relative_to(ROOT)),'mean_rmse':control_mean,'reuse_reason':'exact float32 history hash shared across algorithms'}
    saved=np.load(p/'history.npy');wdigest=history_hash(saved)
    if wdigest==history_hash(h):pred=clean;prediction_path=OUT/'clean_control';reused=True
    elif wdigest in controls:prediction_path=ROOT/controls[wdigest]['path'];pred=np.load(prediction_path/'predictions.npy');reused=True
    else:prediction_path=p/'prediction';pred=prediction(p/'history.npy',prediction_path);reused=False
    per_series=rmse(pred,truth);mean=float(per_series.mean());np.save(p/'rmse_per_series.npy',per_series)
    control=controls[digest]
    result['utility']={'mean_series_rmse':mean,'clean_control_mean_rmse':clean_mean,'rmse_relative_increase_percent':100*(mean/clean_mean-1),
     'prediction_output_rmse':float(rmse(pred,clean).mean()),'conversion_mean_rmse':control['mean_rmse'],
     'conversion_relative_increase_percent':100*(control['mean_rmse']/clean_mean-1),
     'embedding_increment_relative_to_clean_percent':100*(mean-control['mean_rmse'])/clean_mean,
     'conversion_prediction':control['path'],'prediction_path':str(prediction_path.relative_to(ROOT)),
     'prediction_reused':reused,'history_float32_sha256':wdigest,'conversion_float32_sha256':digest}
    result['status']='completed';dump(p/'result.json',result);print('UTILITY',spec['label'],alpha,mean,flush=True)
   except Exception as e:
    result['status']='utility_error';result['utility_error']=repr(e);dump(p/'result.json',result);errors.append({'method':spec['id'],'alpha':alpha,'error':repr(e)})
   dump(OUT/'conversion_cache.json',controls)
   dump(OUT/'progress.json',{'stage':'utility','at':now(),'completed':sum(load(path(s,a)/'result.json').get('utility') is not None for s,a,_ in results),'errors':errors})
 final=[load(path(s,a)/'result.json') for s,a in conditions() if (path(s,a)/'result.json').exists()]
 dump(OUT/'run_summary.json',{'status':'completed' if not errors else 'completed_with_errors','conditions':final,'errors':errors,'planned_conditions':24,
  'protection_completed':len(final),'utility_eligible':sum(r['utility_gate']['eligible'] for r in final),'utility_completed':sum(r['utility'] is not None for r in final),'model_fits':0,'attacks':0,'finished_at':now()})
 print('BATCH_FINISHED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','validate','run','worker'],default='validate',nargs='?');p.add_argument('--method');p.add_argument('--alpha',type=float);a=p.parse_args()
 if a.action=='worker':worker(a.method,a.alpha)
 else:globals()[a.action]()
