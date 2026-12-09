"""Governed single-run supplement: 9 task/method combinations, 18 regional conditions."""
import os
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
from pathlib import Path
import json,hashlib,sys,time,subprocess,fcntl,concurrent.futures,traceback,shutil,html
import numpy as np
from task_supplement_adapter_v1 import METHODS,params,subkey,encode,extract
from benchmark_contract_v1 import require_admission,claim_condition,score_information_bits,native_information_bits
from k1_utility_gate_v1 import utility_gate
import tourism_watermark_adapter_v1 as forecast
import k4_mhw_domain_v1 as mhw
R=Path(__file__).resolve().parents[2];CFG=R/'configs/rp1/task_supplement_v1.json';O=R/'reports/rp1_task_supplement_20261116_v1';REG=R/'configs/rp1/benchmark_registry_v1.json'
OLD={'electricity':R/'reports/rp1_k2_watermark_s1_20261115_v2_gpu','tourism':R/'reports/rp1_tourism_watermark_20261116_v1','mhw':mhw.OUT}
def load(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item() if isinstance(a,np.generic) else str(a))+'\n');tmp.replace(p)
def config():return load(CFG)
def inp(task,region=None):
 if task=='mhw':
  a=mhw.inputs(region);return a['original'].T.copy(),a['sd'],np.ones(a['original'].T.shape,bool)
 a=np.load(OLD[task]/'inputs.npz');return a['history'],a['training_sd' if task=='electricity' else 'sd'],a['mask']
def validate():
 for p,h in load(O/'run_manifest.json')['files'].items():assert sha(R/p)==h,p
 for c in config()['conditions']:require_admission(c['id'],c['dataset'],c['stage'])
def prepare():
 assert not (O/'run_manifest.json').exists();assert load(O/'synthetic_checks.json')['status']=='PASS'
 C={'version':'1.0','authorization':'用户2026-11-16明确授权：完成9个组合适配、固定配置、合成检查并成批执行，高并发利用空闲GPU。','alpha':.01,'message_hex':hashlib.sha256(b'K1-utility-20261114/message').digest()[:8].hex(),'seed':20261114,'gpu_uuid':'GPU-87082df0-9e5e-cc2a-7d35-25eaf80f4265','gpu_parallel':3,'cpu_workers':12,'conditions':[],'single_run':True,'automatic_retry':False,'new_training':0,'new_attacks':0,'method_scope':'existing numerical adaptations, not full author-paper reproduction','DWT':'8 consecutive samples, Haar level1, 2 approximation coefficients per message vote; all full eligible windows; fixed boundaries, no Barker synchronization; sign retained; native floating output; no rounding/projection','WATERMILL':'per-entity opposite-LSB pairing; all eligible disjoint pairs, no 128-pair cap; balanced message map from existing numerical implementation; registration contains pair positions, not original values; conversion quantum alpha/4','NSHGW':'native peak-gap; fixed message groups over original eligible (entity,time) IDs; integer quantum alpha/4; registration predictor and bins retained','comparison':'common alpha budget, not equal actual distortion or security; entity x time fixed layout; physical masks/tails unchanged','gpu_note':'GPU2 free at launch planning; GPU0 occupied by another service, GPU1 busy. Original predictors and random seed retained; no new clean inference.'}
 for task in ['electricity','tourism','mhw']:
  for region in ([r['id'] for r in mhw.C['regions']] if task=='mhw' else [None]):
   x,sd,mask=inp(task,region);assert (sd>0).all();p=params(x,sd,mask,C['alpha'])
   for method in METHODS:
    cid=method+'-'+task+'-supp-v1';label=task+('/'+region if region else '')+'/'+method
    C['conditions'].append({'id':cid,'task':task,'region':region,'method':method,'condition':label,'dataset':mhw.dataset(region) if task=='mhw' else ('electricity_hourly_v3' if task=='electricity' else 'tourism_monthly_v3'),'stage':'S3' if task=='mhw' else 'S1','params':p,'shape':list(x.shape),'eligible_cells':int(mask.sum()),'context':label,'output':str((O/'conditions'/label).relative_to(R))})
 assert len(C['conditions'])==18;dump(CFG,C)
 files={}
 # Freeze all actual source modules and the reused predictors, inputs, climate and baselines.
 for folder in [R/'src/watermark',R/'scripts/rp1']:
  for f in folder.rglob('*.py'):files[str(f.relative_to(R))]=sha(f)
 for task,base in OLD.items():
  chosen=list(base.glob('inputs.npz'))+list(base.glob('training_inputs.npz'))+list(base.glob('series.json'))+list(base.glob('run_summary.json'))
  if task=='mhw':chosen+=list((base/'inputs').rglob('*'))+list((base/'baseline').rglob('*'))+list((base/'sources').rglob('*'))
  else:chosen+=list((base/('clean_control' if task=='electricity' else 'clean_control_v2')).rglob('*.npy'))
  for f in chosen:
   if f.is_file():files[str(f.relative_to(R))]=sha(f)
 for base in [R/'reports/rp1_k2_deepar_20261115_v4_gpu/condition/observed/model',R/'reports/rp1_tourism_baseline_20261115_v1/observed/model']:
  for f in base.rglob('*'):
   if f.is_file():files[str(f.relative_to(R))]=sha(f)
 for f in [CFG,O/'synthetic_checks.json',R/'data/rp1_k2_electricity_v1/train.npy',R/'data/rp1_k2_electricity_v1/targets.npy',R/'reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz',R/'results/rp1_daily_mhw_dhw_v1/extraction.json']:
  files[str(f.relative_to(R))]=sha(f)
 before=O/'before';before.mkdir(exist_ok=True);shutil.copy2(REG,before/REG.name);reg=load(REG);existing={r['id'] for r in reg['methods']};admission=[]
 for cid in sorted({c['id'] for c in C['conditions']}):
  assert cid not in existing;cc=[c for c in C['conditions'] if c['id']==cid];row={'id':cid,'aliases':[],'status':'admitted','reason':'当前用户授权下的固定任务数值适配；合成接口验证通过，真实BER和预算逐条件检查。','datasets':[c['dataset'] for c in cc],'stages':[cc[0]['stage']],'information_bits':64,'native_output':{'field':'bits','reviewed':True,'description':'native final message votes; ties/missing count as errors'},'source':'scripts/rp1/task_supplement_adapter_v1.py','approved_source_sha256':{p:h for p,h in files.items() if p in [str(CFG.relative_to(R))] or p.endswith(('task_supplement_adapter_v1.py','run_task_supplement_v1.py','literature_v11.py','literature_v12.py','benchmark_contract_v1.py','k1_utility_gate_v1.py'))},'runner':'scripts/rp1/run_task_supplement_v1.py','config':str(CFG.relative_to(R)),'family':cc[0]['method'],'implementation_label':'numeric-adaptation'}
  reg['methods'].append(row);admission.append(row)
 reg.setdefault('task_execution',{})['forecast_mhw_supplement_v1']={'config':str(CFG.relative_to(R)),'entrypoint':'scripts/rp1/run_task_supplement_v1.py','methods':[a['id'] for a in admission]}
 dump(REG,reg);dump(O/'admission_snapshot.json',admission);dump(O/'run_manifest.json',{'files':files,'conditions':18,'combinations':9,'new_training':0,'old_results_unchanged':True});validate();print('PREPARED',flush=True)
def gpu_predict(task,history,folder):
 C=config();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 # Use one of three process-shared slots; all six forecast cases may queue concurrently.
 locks=O/'gpu_slots';locks.mkdir(exist_ok=True);held=None
 while held is None:
  for i in range(C['gpu_parallel']):
   f=(locks/str(i)).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);held=f;break
   except BlockingIOError:f.close()
  if held is None:time.sleep(1)
 try:
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=C['gpu_uuid'],LD_LIBRARY_PATH=str(R/'.env-rp1-k2-deepar-gpu/lib'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MXNET_CPU_WORKER_NTHREADS='1',PYTHONHASHSEED=str(C['seed']),TZ='UTC')
  script='predict_k2_watermark_v2_gpu.py' if task=='electricity' else 'predict_tourism_watermark_v2.py'
  with (folder/'run.log').open('w') as log:
   code=subprocess.call([str(R/'.env-rp1-k2-deepar-gpu/bin/python'),str(R/'scripts/rp1'/script),str(history),str(folder)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert code==0,'Prediction failed '+str(folder)
 finally:fcntl.flock(held,fcntl.LOCK_UN);held.close()
 return np.load(folder/'predictions.npy')
def conversion(task,region,values,original):
 base=OLD[task]
 if np.array_equal(values,original):return {'reused_original':True,'path':str((base/('baseline/'+region if task=='mhw' else ('clean_control' if task=='electricity' else 'clean_control_v2'))).relative_to(R))}
 digest=hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest();p=O/'conversion'/task/(region or 'all')/digest;p.mkdir(parents=True,exist_ok=True)
 with (p/'lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (p/'completed.json').exists():return load(p/'completed.json')
  assert not (p/'started.json').exists(),'Conversion condition already started, no retry'
  dump(p/'started.json',{'digest':digest});np.save(p/'input.npy',values)
  if task=='mhw':mhw.calculate(region,values.T,p/'calculation')
  else:gpu_predict(task,p/'input.npy',p/'calculation')
  ref={'reused_original':False,'path':str((p/'calculation').relative_to(R))};dump(p/'completed.json',ref);return ref

def worker(c):
 C=config();p=R/c['output'];p.mkdir(parents=True,exist_ok=True);require_admission(c['id'],c['dataset'],c['stage']);claim_condition(c['dataset'],c['id'],C['alpha'],c['stage'])
 with (p/'started.json').open('x') as f:json.dump({'at':time.time(),'single_run':True},f)
 try:
  x,sd,mask=inp(c['task'],c['region']);key,payload=forecast.credentials();key=subkey(key,c['context']);start=time.monotonic()
  y,v,side,diag=encode(c['method'],x,sd,mask,key,payload,c['params']);embed_seconds=time.monotonic()-start
  np.save(p/'watermarked.npy',y);np.save(p/'conversion.npy',v);dump(p/'side.json',side);dump(p/'diagnostics.json',diag)
  delivered=np.load(p/'watermarked.npy');start=time.monotonic();bits=extract(c['method'],delivered,sd,mask,key,c['params'],load(p/'side.json'));bits=native_information_bits(c['id'],{'bits':bits},64);rec=score_information_bits(bits,payload)
  ck=mhw.checks(x.T,delivered.T,sd,C['alpha']) if c['task']=='mhw' else forecast.checks(x,delivered,sd,mask,C['alpha'])
  cc=mhw.checks(x.T,v.T,sd,C['alpha']) if c['task']=='mhw' else forecast.checks(x,v,sd,mask,C['alpha'])
  result={'condition':c['condition'],'method':c['id'],'label':c['method'],'task':c['task'],'region':c['region'],'alpha':C['alpha'],'recovery':rec,'input_checks':ck,'conversion_checks':cc,'embedding_seconds':embed_seconds,'extraction_seconds':time.monotonic()-start,'auxiliary_bytes':(p/'side.json').stat().st_size,'utility':None,'model_fits':0}
  result['gate']=utility_gate(result);dump(p/'protection.json',result);print('PROTECTION',c['condition'],rec['ber'],result['gate'],flush=True)
  if result['gate']['eligible']:
   assert cc['budget_pass'] and cc['constraints_pass'];ref=conversion(c['task'],c['region'],v,x)
   if c['task']=='mhw':
    u=mhw.calculate(c['region'],delivered.T,p/'utility');a=mhw.inputs(c['region']);wm=np.load(p/'utility/arrays.npz')['membership'][a['score']];cm=np.load(R/ref['path']/'arrays.npz')['membership'][a['score']];u['watermark_vs_conversion_change_percent']=100*float(np.mean(wm!=cm));u['conversion']=ref
   else:
    pred=gpu_predict(c['task'],p/'watermarked.npy',p/'utility');base=OLD[c['task']];clean=np.load(base/('clean_control' if c['task']=='electricity' else 'clean_control_v2')/'predictions.npy');conv=np.load(R/ref['path']/'predictions.npy');truth=np.load(R/'data/rp1_k2_electricity_v1/targets.npy') if c['task']=='electricity' else np.load(R/'reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz')['targets'];score=lambda a:float(np.sqrt(np.mean((a-truth)**2,axis=1)).mean());u={'mean_series_rmse':score(pred),'clean_mean_series_rmse':score(clean),'conversion_mean_rmse':score(conv),'rmse_relative_increase_percent':100*(score(pred)/score(clean)-1),'prediction_output_rmse':float(np.sqrt(np.mean((pred-clean)**2,axis=1)).mean()),'conversion':ref,'prediction_path':str((p/'utility/predictions.npy').relative_to(R))}
   result['utility']=u
  dump(p/'result.json',result);print('COMPLETED',c['condition'],flush=True);return result
 except Exception:
  dump(p/'failed.json',{'error':traceback.format_exc(),'automatic_retry':False});raise

def finalize():
 C=config();rr=[];fail=[]
 for c in C['conditions']:
  p=R/c['output']
  if (p/'result.json').exists():rr.append(load(p/'result.json'))
  else:fail.append({'condition':c['condition'],'error':load(p/'failed.json') if (p/'failed.json').exists() else 'not completed'})
 checked=0
 for r in rr:
  assert r['recovery']['ber']==r['recovery']['errors']/64
  if r['utility']:
   u=r['utility'];c=next(c for c in C['conditions'] if c['condition']==r['condition']);assert r['gate']['eligible'];p=R/c['output']
   if r['task']=='mhw':
    a=mhw.inputs(r['region']);wm=np.load(p/'utility/arrays.npz')['membership'][a['score']];orig=np.load(mhw.OUT/'baseline'/r['region']/'arrays.npz')['membership'][a['score']];assert np.count_nonzero(wm!=orig)==u['changed_grid_days']
   else:
    pred=np.load(R/u['prediction_path']);truth=np.load(R/'data/rp1_k2_electricity_v1/targets.npy') if r['task']=='electricity' else np.load(R/'reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz')['targets'];assert np.isclose(float(np.sqrt(np.mean((pred-truth)**2,axis=1)).mean()),u['mean_series_rmse'],rtol=1e-13)
   checked+=1
 validate();summary={'status':'completed' if not fail else 'completed_with_errors','conditions':rr,'failures':fail,'planned_conditions':18,'protection_completed':len(rr),'utility_completed':checked,'new_model_fits':0,'attacks':0};dump(O/'run_summary.json',summary);dump(O/'verification.json',{'status':'PASS' if not fail else 'INCOMPLETE','scores_recomputed':checked,'source_hashes_match':True,'extraction_repeated':False,'training':0})
 rows=''.join('<tr><td>'+html.escape(r['condition'])+'</td><td>'+str(r['recovery']['ber'])+'</td><td>'+str(r['input_checks']['nrmse'])+'</td><td>'+('%.6f%%'%(r['utility']['change_percent'] if r['task']=='mhw' else r['utility']['rmse_relative_increase_percent']) if r['utility'] else html.escape(r['gate']['reason']))+'</td></tr>' for r in rr)
 page='<meta charset="utf-8"><title>预测与热浪算法补充结果</title><style>body{font:16px/1.7 sans-serif;max-width:1150px;margin:35px auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}</style><h1>预测与热浪算法补充结果</h1><p>3种数值适配、9个任务组合，热浪保留4区域，共18个条件；每条件一次，α=0.01。预测原始模型固定，热浪原始程序及气候参照固定；新增训练0次。</p><p>完成保护 '+str(len(rr))+'，完成用途 '+str(checked)+'，异常 '+str(len(fail))+'。预测列为RMSE相对增加，热浪列为成员格点日改变率；两种百分比不能相互排名。</p><table><tr><th>条件</th><th>BER</th><th>实际NRMSE</th><th>用途结果</th></tr>'+rows+'</table><p>仅存在性方法仍排除；Dataset-DWT是固定窗口数值适配，不含Barker同步。负值不表示稳定收益；无用途合格线。</p><a href="run_summary.json">完整结果</a> · <a href="verification.json">核验</a>'
 (O/'预测与热浪算法补充结果.html').write_text(page);print('BATCH_COMPLETED',len(rr),checked,'failures',len(fail),flush=True)
 if fail:raise RuntimeError('Some conditions failed; retained without retry')
def run():
 validate();C=config()
 with (O/'batch_started.json').open('x') as f:json.dump({'at':time.time(),'conditions':18,'workers':C['cpu_workers']},f)
 with concurrent.futures.ProcessPoolExecutor(max_workers=C['cpu_workers']) as pool:
  futures={pool.submit(worker,c):c for c in C['conditions']};states=[]
  for future in concurrent.futures.as_completed(futures):
   c=futures[future]
   try:future.result();states.append({'condition':c['condition'],'status':'completed'})
   except Exception as e:states.append({'condition':c['condition'],'status':'error','error':str(e)})
   dump(O/'progress.json',{'finished':len(states),'planned':18,'states':states});print('PROGRESS',len(states),'/18',flush=True)
 finalize()
if __name__=='__main__':
 action=sys.argv[1] if len(sys.argv)>1 else 'validate'
 {'prepare':prepare,'validate':validate,'run':run,'finalize':finalize}[action]()
