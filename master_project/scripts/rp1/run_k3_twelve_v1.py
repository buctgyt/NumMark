"""Fixed single-run reconstruction supplement. Default is read-only validation."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import json,sys,time,hashlib,traceback,fcntl,concurrent.futures,subprocess
import numpy as np
import k3_reconstruction_v1 as k
import k3_twelve_adapter_v1 as a
from benchmark_contract_v1 import require_admission,claim_condition,native_information_bits,score_information_bits
from k1_utility_gate_v1 import utility_gate
R=k.ROOT;O=R/'reports/rp1_k3_twelve_20261117_v1';CFG=R/'configs/rp1/k3_twelve_v1.json';REG=R/'configs/rp1/benchmark_registry_v1.json'
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');k.dump(t,x);t.replace(p)
def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float64).tobytes()).hexdigest()
def validate():
 for path,h in k.load(O/'run_manifest.json')['files'].items():assert k.sha(R/path)==h,path
 for c in k.load(CFG)['conditions']:require_admission(c['id'],k.C['dataset'],'S1')
def prepare():
 assert not (O/'run_manifest.json').exists();assert k.load(O/'synthetic_checks.json')['status']=='PASS'
 meta=k.metadata();obs=np.load(k.OUT/'baseline/observations.npy');x=obs.T.copy();sd=meta['sd'];mask=np.ones_like(x,bool)
 assert x.shape==(100,576) and np.all(np.diff(meta['week_indices'])==1)
 dates=np.load(k.OUT/'inputs/dates.npy');assert np.all(np.diff(dates).astype('timedelta64[D]').astype(int)==7)
 c={'version':'1.0','authorization':'用户明确授权12种重建适配、固定配置、合成检查后整批执行。','dataset':k.C['dataset'],'stage':'S1','alpha':.01,'message_hex':k.credentials()[1].hex(),'seed':20261114,'key_derivation':'SHA256(root key + UTF8(k3-twelve-v1/method))','original_model':'fixed rank100 POD,100 original QR sensors, no refit','score_support':'all original unobserved ocean grid cells across576 evaluation weeks','carrier_shape':[576,100],'public_sensor_grid':meta['sensor_grid'].tolist(),'public_week_indices':meta['week_indices'].tolist(),'workers':6,'repeats':1,'automatic_retry':False,'extra_ecc_crc':False,'new_training':0,'new_attacks':0,'conditions':[]}
 for method in a.METHODS:c['conditions'].append({'id':method+'-sst-reconstruction-twelve-v1','label':method,'context':'k3-twelve-v1/'+method,'params':a.params(method,x,sd,mask,.01,meta['week_indices']),'information_bits':32 if method=='SelfID' else 64,'output':str((O/'conditions'/method).relative_to(R))})
 dump(CFG,c);idx={digest(obs):str((k.OUT/'baseline').relative_to(R))}
 for p in (k.OUT/'conversion').glob('*/observations.npy'):
  if (p.parent/'reference.json').exists():idx[digest(np.load(p))]=str(p.parent.relative_to(R))
 dump(O/'conversion_index.json',idx);files={}
 for folder in [R/'src/watermark',R/'scripts/rp1',k.OUT/'baseline',k.OUT/'inputs',k.OUT/'sources']:
  for p in folder.rglob('*'):
   if p.is_file() and ('src/watermark' not in str(folder) and 'scripts/rp1' not in str(folder) or p.suffix=='.py'):files[str(p.relative_to(R))]=k.sha(p)
 for p in [CFG,k.CFG,k.OUT/'data_quality.json',O/'synthetic_checks.json',O/'conversion_index.json']:files[str(p.relative_to(R))]=k.sha(p)
 for path in idx.values():
  for name in ['reference.json','result.json','coefficients.npy']:
   p=R/path/name
   if p.exists():files[str(p.relative_to(R))]=k.sha(p)
 reg=k.load(REG);dump(O/'registry_before.json',reg);known={r['id'] for r in reg['methods']};entries=[]
 deps={p:h for p,h in files.items() if p.startswith(('scripts/rp1/','src/watermark/')) or p==str(CFG.relative_to(R))}
 for c0 in c['conditions']:
  assert c0['id'] not in known
  entry={'id':c0['id'],'aliases':[],'status':'admitted','family':c0['label'],'reason':'用户授权固定100位置周海温观测适配，合成带符号输入检查通过；真实BER与预算逐条件检查。','datasets':[k.C['dataset']],'stages':['S1'],'information_bits':c0['information_bits'],'native_output':{'field':a.field(c0['label']),'reviewed':True,'description':'complete native final information bits, no fallback'},'approved_source_sha256':deps,'source':'scripts/rp1/k3_twelve_adapter_v1.py','runner':'scripts/rp1/run_k3_twelve_v1.py','config':str(CFG.relative_to(R)),'implementation_label':'numeric-adaptation'};entries.append(entry);reg['methods'].append(entry)
 reg.setdefault('task_execution',{})['k3_twelve_v1']={'config':str(CFG.relative_to(R)),'entrypoint':'scripts/rp1/run_k3_twelve_v1.py','methods':[e['id'] for e in entries]};dump(REG,reg);dump(O/'admission_snapshot.json',entries);dump(O/'run_manifest.json',{'files':files,'new_conditions':12,'original_model_refits':0})
 dump(R/'configs/rp1/k3_twelve_current.json',{'status':'prepared','config':str(CFG.relative_to(R)),'report':str((O/'海温重建_20种算法结果.html').relative_to(R))});validate();print('PREPARED_12',flush=True)
def conversion(v):
 d=digest(v);idx=k.load(O/'conversion_index.json')
 if d in idx:
  p=R/idx[d];rec=k.load(p/'result.json');score=rec['reconstruction'] if 'reconstruction' in rec else rec
  return {'source':idx[d],'reused':True,'rmse_C':score['rmse_C']}
 p=O/'conversion'/d;p.mkdir(parents=True,exist_ok=True)
 with (p/'lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if (p/'completed.json').exists():return k.load(p/'completed.json')
  with (p/'claimed.json').open('x') as g:json.dump({'single_run':True,'digest':d},g)
  np.save(p/'observations.npy',v);score=k.evaluate(v,p/'calculation');r={'source':str((p/'calculation').relative_to(R)),'reused':False,'rmse_C':score['rmse_C']};dump(p/'completed.json',r);return r

def worker(c):
 p=R/c['output'];p.mkdir(parents=True,exist_ok=True);require_admission(c['id'],k.C['dataset'],'S1');claim_condition(k.C['dataset'],c['id'],.01,'S1')
 with (p/'started.json').open('x') as f:json.dump({'at':k.now(),'single_run':True},f)
 try:
  meta=k.metadata();sd=meta['sd'];x=np.load(k.OUT/'baseline/observations.npy').T.copy();mask=np.ones_like(x,bool);key,payload=k.credentials();key=hashlib.sha256(key+c['context'].encode()).digest();payload=a.payload_for(c['label'],payload)
  t=time.monotonic();y,v,side,diag=a.encode(c['label'],x,sd,mask,key,payload,c['params']);et=time.monotonic()-t
  np.save(p/'observations.npy',y.T);np.save(p/'conversion.npy',v.T);dump(p/'side.json',side);dump(p/'diagnostics.json',diag)
  saved=np.load(p/'observations.npy');t=time.monotonic();native=a.extract(c['label'],saved.T,sd,mask,key,c['params'],k.load(p/'side.json'));dt=time.monotonic()-t;dump(p/'native_extraction.json',native)
  bits=native_information_bits(c['id'],native,len(payload)*8);rec={'method':c['id'],'label':c['label'],'dataset':k.C['dataset'],'stage':'S1','alpha':.01,'recovery':score_information_bits(bits,payload),'input_checks':k.checks(x.T,saved,sd,.01),'conversion_checks':k.checks(x.T,v.T,sd,.01),'embedding_seconds':et,'extraction_seconds':dt,'auxiliary_bytes':(p/'side.json').stat().st_size,'utility':None,'conversion_utility':None,'source':str(p.relative_to(R))};rec['gate']=utility_gate(rec);dump(p/'protection.json',rec);print('PROTECTION',c['label'],rec['recovery']['ber'],rec['gate'],flush=True)
  if rec['gate']['eligible']:
   assert rec['conversion_checks']['budget_pass'] and rec['conversion_checks']['constraints_pass'];ref=conversion(v.T);u=k.evaluate(saved,p/'utility');rec['conversion_utility']=ref;rec['utility']=u
   model=k.model();wc=np.load(p/'utility/coefficients.npy');cc=np.load(R/ref['source']/'coefficients.npy');hidden=model['hidden'];total=0.
   for lo in range(0,len(wc),32):total+=float(np.sum(((wc[lo:lo+32]-cc[lo:lo+32])@model['basis'][hidden].T)**2))
   u['watermark_vs_conversion_output_rmse_C']=float(np.sqrt(total/(len(wc)*hidden.sum())))
  rec['protected_files']={str(f.relative_to(R)):k.sha(f) for f in p.iterdir() if f.is_file() and f.name not in ['started.json','protection.json','result.json']};dump(p/'result.json',rec);print('COMPLETED',c['label'],flush=True);return rec
 except BaseException:dump(p/'failed.json',{'traceback':traceback.format_exc(),'automatic_retry':False});raise

def finalize():
 rows=[];fail=[]
 for c in k.load(CFG)['conditions']:
  p=R/c['output']
  if (p/'result.json').exists():rows.append(k.load(p/'result.json'))
  else:fail.append({'method':c['label'],'error':k.load(p/'failed.json') if (p/'failed.json').exists() else 'not completed'})
 validate();dump(O/'run_summary.json',{'status':'completed' if not fail else 'completed_with_errors','conditions':rows,'failures':fail,'protection_completed':len(rows),'utility_completed':sum(r['utility'] is not None for r in rows),'new_training':0,'attacks':0})
 subprocess.run([sys.executable,str(R/'scripts/rp1/build_k3_twelve_delivery_v1.py')],cwd=R,check=True)
 ptr=k.load(R/'configs/rp1/k3_twelve_current.json');ptr['status']='completed' if not fail else 'completed_with_errors';dump(R/'configs/rp1/k3_twelve_current.json',ptr)
 if fail:raise RuntimeError('Failures retained; no automatic retries')
def run():
 validate()
 with (O/'batch_started.json').open('x') as f:json.dump({'at':k.now(),'workers':6,'single_run':True},f)
 ptr=k.load(R/'configs/rp1/k3_twelve_current.json');ptr['status']='running';dump(R/'configs/rp1/k3_twelve_current.json',ptr);states=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
  futures={pool.submit(worker,c):c for c in k.load(CFG)['conditions']}
  for future in concurrent.futures.as_completed(futures):
   c=futures[future]
   try:future.result();states.append({'method':c['label'],'status':'completed'})
   except Exception as e:states.append({'method':c['label'],'status':'error','error':str(e)})
   dump(O/'progress.json',{'finished':len(states),'planned':12,'states':states});print('PROGRESS',len(states),'/12',flush=True)
 finalize()
if __name__=='__main__':{'prepare':prepare,'validate':validate,'run':run,'finalize':finalize}[sys.argv[1] if len(sys.argv)>1 else 'validate']()
