"""Eight single-run S1 conditions; fixed original predictors and old-input reuse."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,time,hashlib,shutil,subprocess,sys,fcntl,concurrent.futures,traceback
import numpy as np
from forecast_four_adapter_v1 import METHODS,parameters,encode,extract,message_for
from task_supplement_adapter_v1 import subkey
from tourism_s2_runtime_v1 import load,dump,sha,verify_hashes,claim,array_hash
from tourism_s2_watermark_adapter_v1 import checks,credentials
from benchmark_contract_v1 import require_admission,claim_condition,native_information_bits,score_information_bits
from k1_utility_gate_v1 import utility_gate
from forecast_four_gpu_v1 import gpu_slot
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_forecast_four_20261117_v1';CFG=R/'configs/rp1/forecast_four_s1_v1.json';REG=R/'configs/rp1/benchmark_registry_v1.json'
OLD={'electricity':'reports/rp1_k2_watermark_s1_20261115_v2_gpu','tourism':'reports/rp1_tourism_watermark_20261116_v1'}
def inputs(task):
 a=np.load(R/OLD[task]/'inputs.npz');return a['history'],a['training_sd' if task=='electricity' else 'sd'],a['mask']
def validate():
 c=load(CFG);assert c['execution_authorized'];verify_hashes(load(O/'S1_manifest.json')['files'])
 for row in c['conditions']:require_admission(row['id'],row['dataset'],'S1')
def prepare():
 assert not (O/'S1_manifest.json').exists();assert load(O/'preflight_checks.json')['status']=='PASS'
 c={'execution_authorized':True,'alpha':.01,'seed':20261114,'repeats':1,'automatic_retry':False,'conditions':[],'old_input_cache':{}}
 files={}
 for task in OLD:
  x,sd,mask=inputs(task);tc=load(R/('configs/rp1/'+task+'_four_s2_v1.json'));lengths=np.load(R/tc['lengths_file']) if task=='tourism' else np.full(len(x),26136)
  c['old_input_cache'][task]={}
  for rec in load(R/OLD[task]/'run_summary.json')['conditions']:
   if not rec.get('utility'):continue
   folder=R/rec.get('folder',OLD[task]+'/conditions/'+rec['method']+'/a'+format(rec['alpha'],'g'))
   for role,fn,pkey in [('conversion','conversion.npy','conversion_prediction'),('watermark','history.npy','prediction_path')]:
    f=folder/fn;pred=R/rec['utility'][pkey]/'predictions.npy'
    if not f.exists() or not pred.exists():continue
    h=array_hash(np.load(f,mmap_mode='r'));c['old_input_cache'][task][h]={'path':str(pred.relative_to(R)),'source_input':str(f.relative_to(R)),'reuse':'prior_completed_same_input'};files[str(f.relative_to(R))]=sha(f);files[str(pred.relative_to(R))]=sha(pred)
  clean=R/OLD[task]/('clean_control' if task=='electricity' else 'clean_control_v2')/'predictions.npy';c['old_input_cache'][task][array_hash(x)]={'path':str(clean.relative_to(R)),'reuse':'original'};files[str(clean.relative_to(R))]=sha(clean)
  for m in METHODS:
   ident=m+'-'+task+'-S1-four-v1';c['conditions'].append({'id':ident,'task':task,'method':m,'dataset':tc['dataset'],'stage':'S1','gpu_uuid':tc['gpu_uuid'],'context':tc['dataset']+'/S1/forecast-four-v1','params':parameters(m,.01,lengths-x.shape[1]),'output':str((O/'S1'/task/m).relative_to(R))})
  files[str((R/OLD[task]/'inputs.npz').relative_to(R))]=sha(R/OLD[task]/'inputs.npz')
 for folder in ['scripts/rp1','src/watermark','SciWaterBench/shehab_v083']:
  for f in (R/folder).rglob('*.py'):files[str(f.relative_to(R))]=sha(f)
 # Protect the native predictor inputs/models using the established supplement manifest.
 for p,h in load(R/'reports/rp1_task_supplement_20261116_v1/run_manifest.json')['files'].items():
  if not p.startswith(('scripts/','src/','configs/')):files[p]=h
 dump(CFG,c);files[str(CFG.relative_to(R))]=sha(CFG);files[str((O/'preflight_checks.json').relative_to(R))]=sha(O/'preflight_checks.json');verify_hashes(files)
 reg=load(REG);before=O/'before_s1';before.mkdir(exist_ok=True);shutil.copy2(REG,before/REG.name);existing={m['id'] for m in reg['methods']}
 approved={p:h for p,h in files.items() if p.startswith(('scripts/','src/','SciWaterBench/','configs/'))}
 for r in c['conditions']:
  assert r['id'] not in existing
  reg['methods'].append({'id':r['id'],'family':r['method'],'aliases':[],'status':'admitted','datasets':[r['dataset']],'stages':['S1'],'information_bits':r['params']['information_bits'],'native_output':{'field':r['params']['native_field'],'reviewed':True},'approved_source_sha256':approved,'source':'scripts/rp1/forecast_four_adapter_v1.py','runner':'scripts/rp1/run_forecast_four_s1_v1.py','reason':'固定数值任务适配，合成检查通过，真实BER和预算逐条件判定；不代表作者原实验完整复现'})
 reg.setdefault('task_execution',{})['forecast_four_S1_v1']={'config':str(CFG.relative_to(R)),'methods':[r['id'] for r in c['conditions']]};dump(REG,reg);dump(O/'S1_manifest.json',{'files':files,'conditions':8});validate();print('S1_PREPARED')
def predict(c,values,input_file):
 cache=load(CFG)['old_input_cache'][c['task']];digest=array_hash(values)
 if digest in cache:return cache[digest]
 folder=O/'S1_predictions'/c['task']/digest;folder.mkdir(parents=True,exist_ok=True)
 with (folder/'lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (folder/'completed.json').exists():
   done=load(folder/'completed.json');verify_hashes(done['files']);return done
  claim(folder/'started.json',{'input':str(input_file.relative_to(R)),'digest':digest,'automatic_retry':False})
  script='predict_k2_watermark_v2_gpu.py' if c['task']=='electricity' else 'predict_tourism_watermark_v2.py'
  with gpu_slot(c['gpu_uuid']):
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=c['gpu_uuid'],LD_LIBRARY_PATH=str(R/'.env-rp1-k2-deepar-gpu/lib'),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MXNET_CPU_WORKER_NTHREADS='4',PYTHONHASHSEED='20261114',TZ='UTC')
   with (folder/'run.log').open('w') as log:subprocess.run([str(R/'.env-rp1-k2-deepar-gpu/bin/python'),str(R/'scripts/rp1'/script),str(input_file),str(folder)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=28800)
  pred=folder/'predictions.npy';done={'path':str(pred.relative_to(R)),'reuse':'new_inference','files':{str(pred.relative_to(R)):sha(pred)}};dump(folder/'completed.json',done);return done

def worker(c):
 validate();p=R/c['output'];claim_condition(c['dataset'],c['id'],.01,'S1');claim(p/'started.json',{'at':time.time()})
 try:
  x,sd,mask=inputs(c['task']);key,msg=credentials();msg=message_for(c['method'],msg);key=subkey(key,c['context']);t=time.monotonic();y,conv,side,diag=encode(c['method'],x,sd,mask,key,msg,c['params']);es=time.monotonic()-t
  np.save(p/'history.npy',y);np.save(p/'conversion.npy',conv);dump(p/'side.json',side);dump(p/'diagnostics.json',diag);del y,side
  y=np.load(p/'history.npy');t=time.monotonic();native_result=extract(c['method'],y,sd,mask,key,c['params'],load(p/'side.json'));dump(p/'native_extraction.json',native_result);bits=native_information_bits(c['id'],native_result,c['params']['information_bits'])
  rec={'task':c['task'],'stage':'S1','method':c['id'],'label':c['method'],'alpha':.01,'recovery':score_information_bits(bits,msg),'input_checks':checks(x,y,sd,mask,.01),'conversion_checks':checks(x,conv,sd,mask,.01),'embedding_seconds':es,'extraction_seconds':time.monotonic()-t,'utility':None}
  if rec['conversion_checks']['status']!='valid':rec['input_checks']['status']='invalid'
  rec['gate']=utility_gate(rec);rec['protected_files']={str(f.relative_to(R)):sha(f) for f in [p/'history.npy',p/'conversion.npy',p/'side.json',p/'diagnostics.json',p/'native_extraction.json']};dump(p/'protection.json',rec)
  print('S1_PROTECTION',c['task'],c['method'],rec['recovery']['ber'],rec['gate']['eligible'],flush=True)
  if rec['gate']['eligible']:
   ci=predict(c,conv,p/'conversion.npy');wi=predict(c,y,p/'history.npy');tc=load(R/('configs/rp1/'+c['task']+'_four_s2_v1.json'));truth=np.load(R/tc['targets_file']);clean=np.load(R/tc['clean_prediction']);pred=np.load(R/wi['path']);cp=np.load(R/ci['path']);score=lambda a:float(np.sqrt(np.mean((a-truth)**2,axis=1)).mean())
   rec['utility']={'mean_series_rmse':score(pred),'clean_mean_series_rmse':score(clean),'conversion_mean_rmse':score(cp),'rmse_relative_increase_percent':100*(score(pred)/score(clean)-1),'prediction_output_rmse':float(np.sqrt(np.mean((pred-clean)**2,axis=1)).mean()),'watermark':wi,'conversion':ci,'files':{wi['path']:sha(R/wi['path']),ci['path']:sha(R/ci['path'])}}
  dump(p/'result.json',rec);return rec
 except Exception:dump(p/'failed.json',{'error':traceback.format_exc(),'automatic_retry':False});raise

def run():
 validate();claim(O/'S1_started.json',{'conditions':8});errors=[];results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
  for f in concurrent.futures.as_completed([pool.submit(worker,c) for c in load(CFG)['conditions']]):
   try:results.append(f.result())
   except Exception:errors.append(traceback.format_exc())
   dump(O/'S1_progress.json',{'completed':len(results),'errors':errors})
 dump(O/'S1_summary.json',{'status':'completed' if not errors else 'completed_with_errors','conditions':results,'errors':errors,'utility_completed':sum(r['utility'] is not None for r in results)})
 if errors:raise RuntimeError('S1 errors retained, no retry')
if __name__=='__main__':{'prepare':prepare,'run':run,'validate':validate}[sys.argv[1] if len(sys.argv)>1 else 'validate']()
