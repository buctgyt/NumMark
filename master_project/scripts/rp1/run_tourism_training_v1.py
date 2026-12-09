"""Governed Tourism S2 batch. Default validate never embeds or trains."""
from pathlib import Path
import argparse,os,sys,time,subprocess,shutil,fcntl
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from tourism_s2_runtime_v1 import *
from tourism_s2_watermark_adapter_v1 import credentials,encode,decode,to_working,restore,checks,identities
from benchmark_contract_v1 import require_admission,claim_condition,score_information_bits
C=load(CONFIG);O=R/C['output'];REG=R/'configs/rp1/benchmark_registry_v1.json'
PREFLIGHT=R/'reports/rp1_tourism_s2_preflight_20261116_v1'

def authorize():
 if not C['execution_authorized']:raise PermissionError('本轮仅完成执行器准备；真实S2训练未授权')
def condition_dir(spec,alpha):return O/'conditions'/spec['id']/('a'+format(alpha,'g'))
def validate_frozen():
 authorize();verify_hashes(load(O/'run_manifest.json')['files'])
 for s in C['methods']:require_admission(s['id'],C['dataset'],'S2')
def protect_arrays(spec,alpha,original,sd,mask,ids):
 """Same protection contract used by real worker and synthetic pipeline checks."""
 coords=np.argwhere(mask);key,message=credentials()
 begin=time.monotonic();y,conv,side,diag=encode(spec,to_working(original,sd,coords),ids,alpha,key,message)
 return restore(original,sd,coords,y),restore(original,sd,coords,conv),side,diag,time.monotonic()-begin

def prepare():
 if (O/'run_manifest.json').exists():raise ValueError('Already frozen')
 if (O/'preparation.json').exists():verify_hashes(load(O/'preparation.json')['files']);return
 assert load(PREFLIGHT/'verification.json')['status']=='PASS'
 assert sha(R/C['baseline_estimator'])==C['estimator_sha256']
 original=np.load(R/C['train_file']);targets=np.load(R/C['targets_file']);reference=np.load(R/C['clean_prediction'])
 assert original.shape==(366,309) and targets.shape==reference.shape==(366,24)
 source=np.load(R/'reports/rp1_tourism_watermark_20261116_v1/training_inputs.npz');lengths=np.load(R/C['lengths_file']);assert np.array_equal(lengths,np.diff(source['offsets']))
 for i,n in enumerate(lengths):
  assert np.array_equal(original[i,:n],source['values'][source['offsets'][i]:source['offsets'][i+1]]) and np.all(original[i,n:]==0)
 assert np.array_equal(targets,np.load(R/'reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz')['targets'])
 assert np.isfinite(original).all() and np.isfinite(reference).all()
 O.mkdir(parents=True,exist_ok=True)
 lengths=np.load(R/C['lengths_file']);sd=np.array([x[:int(n)].std(ddof=0) for x,n in zip(original,lengths)]);valid=np.arange(original.shape[1])[None,:]<lengths[:,None];mask=valid&(sd[:,None]>0)&(original>.05*sd[:,None])
 np.savez_compressed(O/'public_metadata.npz',sd=sd,mask=mask,lengths=lengths)
 meta=load(R/C['series_file']);assert len(meta)==366
 registry=load(REG);byid={m['id']:m for m in registry['methods']};deps={}
 for spec in C['methods']:
  parent=byid[spec['parent']];assert parent['status']=='admitted' and parent['native_output']['field']==spec['native_field']
  verify_hashes(parent['approved_source_sha256']);deps.update(parent['approved_source_sha256'])
 scripts=['run_tourism_training_v1.py','train_tourism_s2_worker_v1.py','tourism_s2_runtime_v1.py','tourism_s2_watermark_adapter_v1.py','k2_dual_stream_v1.py','benchmark_contract_v1.py','k1_utility_gate_v1.py','test_tourism_training_v1.py','start_tourism_training_v1.sh','run_tourism_training_parallel_v1.py']
 sources=[R/'scripts/rp1'/n for n in scripts]+[R/C[n] for n in ('train_file','lengths_file','targets_file','series_file','clean_prediction','baseline_estimator')]+[O/'public_metadata.npz',PREFLIGHT/'verification.json']
 sources += [R/'reports/rp1_tourism_watermark_20261116_v1/training_inputs.npz', R/'reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz']
 sources+=list((R/'.env-rp1-k2-deepar-gpu/lib/python3.7/site-packages/gluonts').rglob('*.py'))
 deps.update({str(p.relative_to(R)):sha(p) for p in sources})
 dump(O/'preparation.json',{'files':deps,'carrier_shape':list(original.shape),'eligible_cells':int(mask.sum()),'conditions':24,'new_experiments':0,'config':{k:v for k,v in C.items() if k not in ('execution_authorized','status')}})
 print('PREPARED_NO_EXPERIMENTS')

def freeze():
 authorize()
 if (O/'run_manifest.json').exists():validate_frozen();return
 prep=load(O/'preparation.json');verify_hashes(prep['files'])
 assert prep['config']=={k:v for k,v in C.items() if k not in ('execution_authorized','status')},'Configuration changed after preparation'
 registry=load(REG);byid={m['id']:m for m in registry['methods']}
 approved={p:h for p,h in prep['files'].items() if p.startswith(('scripts/','src/','baselines_paper/','configs/'))}
 approved[str(CONFIG.relative_to(R))]=sha(CONFIG)
 before=O/'before';before.mkdir(exist_ok=True);shutil.copy2(REG,before/REG.name)
 for spec in C['methods']:
  assert spec['id'] not in byid
  registry['methods'].append({'id':spec['id'],'aliases':[],'status':'admitted','datasets':[C['dataset']],'stages':['S2'],'information_bits':64,'native_output':byid[spec['parent']]['native_output'],'approved_source_sha256':approved,'parent_implementation':spec['parent'],'source':'scripts/rp1/tourism_s2_watermark_adapter_v1.py','runner':'scripts/rp1/run_tourism_training_v1.py','config':str(CONFIG.relative_to(R)),'reason':'固定完整训练载体与原生接口，合成流程验证；实际BER和预算逐条件检查'})
 registry.setdefault('task_execution',{})['tourism_monthly_v3/S2']={'entrypoint':'scripts/rp1/run_tourism_training_v1.py','config':str(CONFIG.relative_to(R)),'methods':[s['id'] for s in C['methods']]}
 dump(REG,registry)
 files=dict(prep['files']);files[str(CONFIG.relative_to(R))]=sha(CONFIG)
 dump(O/'run_manifest.json',{'files':files,'no_automatic_retry':True})
 validate_frozen()

def protect(spec,alpha):
 validate_frozen();p=condition_dir(spec,alpha)
 if (p/'protection.json').exists():
  record=load(p/'protection.json');verify_hashes(record['protected_files']);return
 if (p/'started.json').exists():raise RuntimeError('Protection was started but incomplete; no retry')
 claim_condition(C['dataset'],spec['id'],alpha,'S2');claim(p/'started.json',{'method':spec['id'],'alpha':alpha})
 original=np.load(R/C['train_file']);a=np.load(O/'public_metadata.npz');sd,mask=a['sd'],a['mask'];coords=np.argwhere(mask)
 names=[m['series_name'] for m in load(R/C['series_file'])];ids=identities(coords,names,0)
 watermarked,conv,side,diag,es=protect_arrays(spec,alpha,original,sd,mask,ids)
 np.save(p/'train.npy',watermarked);np.save(p/'conversion.npy',conv);dump(p/'side.json',side);dump(p/'diagnostics.json',diag)
 del watermarked,conv
 received=np.load(p/'train.npy');key,message=credentials();begin=time.monotonic()
 bits=decode(spec,to_working(received,sd,coords),ids,alpha,key,load(p/'side.json'));seconds=time.monotonic()-begin
 record={'method':spec['id'],'label':spec['label'],'alpha':alpha,'recovery':score_information_bits(bits,message),'input_checks':checks(original,received,sd,mask,alpha,a['lengths']),'conversion_checks':checks(original,np.load(p/'conversion.npy'),sd,mask,alpha,a['lengths']),'embedding_seconds':es,'extraction_seconds':seconds,'auxiliary_bytes':(p/'side.json').stat().st_size,'utility':None}
 record['gate']=utility_gate(record)
 record['protected_files']={str(f.relative_to(R)):sha(f) for f in (p/'train.npy',p/'conversion.npy',p/'side.json',p/'diagnostics.json')}
 dump(p/'protection.json',record)
 print('PROTECTION',spec['label'],alpha,record['recovery']['ber'],record['gate']['eligible'],flush=True)

def launch(command,folder,timeout):
 folder.mkdir(parents=True,exist_ok=True)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MXNET_CPU_WORKER_NTHREADS='8',PYTHONHASHSEED=str(C['seed']),TZ='UTC',PYTHONUNBUFFERED='1')
 env['LD_LIBRARY_PATH']=str(R/C['environment']/'lib');env['CUDA_VISIBLE_DEVICES']=C['gpu_uuid']
 with (folder/'run.log').open('w') as log:
  proc=subprocess.Popen(command,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
  start=time.monotonic()
  while proc.poll() is None:
   dump(O/'heartbeat.json',{'pid':proc.pid,'stage':str(folder.relative_to(R)),'alive':True,'elapsed_seconds':time.monotonic()-start})
   if time.monotonic()-start>timeout:
    proc.terminate()
    try:proc.wait(15)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    break
   time.sleep(3)
 dump(folder/'process_exit.json',{'exit_code':proc.returncode,'elapsed_seconds':time.monotonic()-start})
 dump(O/'heartbeat.json',{'pid':proc.pid,'alive':False,'exit_code':proc.returncode})
 if proc.returncode:raise RuntimeError('Worker stopped; no retry: '+str(folder))

def ensure_job(condition,role,clean_hash):
 record=load(condition/'protection.json')
 if not utility_gate(record)['eligible']:raise PermissionError('Gate closed before training or conversion control')
 verify_hashes(record['protected_files'])
 inp=condition/('train.npy' if role=='watermark' else 'conversion.npy')
 digest=array_hash(np.load(inp,mmap_mode='r'))
 if digest==clean_hash:return {'reuse':'original','path':str((R/C['clean_prediction']).relative_to(R)),'new_fit':False}
 job=O/'jobs'/digest
 done=completed_job(job)
 if done:return {'reuse':'completed_same_input','path':str((job/'predictions.npy').relative_to(R)),'job':str(job.relative_to(R)),'new_fit':False}
 req={'condition':str(condition.relative_to(R)),'role':role,'input':str(inp.relative_to(R)),'input_sha256':sha(inp),'input_float32_sha256':digest}
 if (job/'request.json').exists():
  # An unstarted cached request may originate from another eligible condition.
  validate_request(C,job)
 else:dump(job/'request.json',req)
 validate_request(C,job)
 launch([str(R/C['environment']/'bin/python'),str(R/'scripts/rp1/train_tourism_s2_worker_v1.py'),str(job)],job,C['job_timeout_seconds'])
 completed_job(job)
 return {'reuse':'new','path':str((job/'predictions.npy').relative_to(R)),'job':str(job.relative_to(R)),'new_fit':True}

def run(resume=False):
 validate_frozen();O.mkdir(exist_ok=True)
 with (O/'batch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not resume:claim(O/'batch_started.json',{'conditions':24,'automatic_retry':False})
  elif not (O/'batch_started.json').exists():raise ValueError('No batch to resume')
  original=np.load(R/C['train_file'],mmap_mode='r');clean_hash=array_hash(original)
  truth=np.load(R/C['targets_file']);reference=np.load(R/C['clean_prediction']);refmean=float(np.sqrt(np.mean((reference-truth)**2,axis=1)).mean());assert refmean>0
  results=[]
  for spec in C['methods']:
   for alpha in C['alphas']:
    p=condition_dir(spec,alpha)
    if not (p/'protection.json').exists():
     if (p/'started.json').exists():raise RuntimeError('Incomplete protection; cannot resume by repeating it')
     launch([str(R/'.venv-rp1-k1/bin/python'),str(Path(__file__).resolve()),'protect','--method',spec['id'],'--alpha',str(alpha)],p,28800)
    record=load(p/'protection.json');verify_hashes(record['protected_files'])
    if (p/'utility.json').exists():
     utility=load(p/'utility.json');verify_hashes(utility['files'])
     for info in (utility['conversion'],utility['watermark']):
      if 'job' in info:completed_job(R/info['job'])
     saved_pred=np.load(R/utility['watermark']['path'])
     assert np.isclose(np.sqrt(np.mean((saved_pred-truth)**2,axis=1)).mean(),utility['mean_series_rmse'],rtol=1e-13)
     record['utility']=utility
    elif utility_gate(record)['eligible']:
     control=ensure_job(p,'conversion',clean_hash);wm=ensure_job(p,'watermark',clean_hash)
     pred=np.load(R/wm['path']);cpred=np.load(R/control['path'])
     mean=float(np.sqrt(np.mean((pred-truth)**2,axis=1)).mean());cm=float(np.sqrt(np.mean((cpred-truth)**2,axis=1)).mean())
     utility={'mean_series_rmse':mean,'clean_mean_series_rmse':refmean,'rmse_relative_increase_percent':100*(mean/refmean-1),'prediction_output_rmse':float(np.sqrt(np.mean((pred-reference)**2,axis=1)).mean()),'conversion_mean_rmse':cm,'conversion':control,'watermark':wm,'files':{wm['path']:sha(R/wm['path']),control['path']:sha(R/control['path'])}}
     dump(p/'utility.json',utility);record['utility']=utility
    results.append(record)
    dump(O/'progress.json',{'conditions_processed':len(results),'utility_scored':sum(r['utility'] is not None for r in results)})
  validate_frozen()
  verified=0
  for r in results:
   if r['utility']:
    u=r['utility'];verify_hashes(u['files']);pred=np.load(R/u['watermark']['path']);cp=np.load(R/u['conversion']['path'])
    measured=float(np.sqrt(np.mean((pred-truth)**2,axis=1)).mean())
    assert np.isclose(measured,u['mean_series_rmse'],rtol=1e-13)
    assert np.isclose(100*(measured/refmean-1),u['rmse_relative_increase_percent'],rtol=1e-12,atol=1e-12)
    assert np.isclose(np.sqrt(np.mean((cp-truth)**2,axis=1)).mean(),u['conversion_mean_rmse'],rtol=1e-13)
    verified+=1
  dump(O/'verification.json',{'status':'PASS','saved_prediction_scores_checked':verified,'repeated_fit':0,'repeated_extraction':0})
  dump(O/'run_summary.json',{'status':'completed','conditions':results,'protection_completed':len(results),'utility_completed':sum(r['utility'] is not None for r in results),'new_fits':len(list((O/'jobs').glob('*/fit_completed.json'))),'attacks':0})
  rows=''.join('<tr><td>'+r['label']+'</td><td>'+str(r['alpha'])+'</td><td>'+str(r['recovery']['ber'])+'</td><td>'+('%.6f%%'%r['utility']['rmse_relative_increase_percent'] if r['utility'] else r['gate']['reason'])+'</td></tr>' for r in results)
  (O/'Tourism_训练用途结果.html').write_text('<meta charset="utf-8"><h1>Tourism训练用途结果</h1><p>水印输入训练、原始目标监督；干净历史评价。无攻击BER和预算通过后才训练。原模型复用。</p><table border="1"><tr><th>方法</th><th>强度</th><th>BER</th><th>RMSE相对增加</th></tr>'+rows+'</table>')
  print('BATCH_COMPLETED')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['validate','prepare','freeze','run','resume','protect'],default='validate',nargs='?');p.add_argument('--method');p.add_argument('--alpha',type=float);a=p.parse_args()
 if a.action=='prepare':prepare()
 elif a.action=='freeze':freeze()
 elif a.action in ('run','resume'):run(a.action=='resume')
 elif a.action=='protect':
  s=next(s for s in C['methods'] if s['id']==a.method);assert a.alpha in C['alphas'];protect(s,a.alpha)
 else:
  if (O/'run_manifest.json').exists():validate_frozen()
  else:verify_hashes(load(O/'preparation.json')['files'])
  print('VALIDATE_PASS')
