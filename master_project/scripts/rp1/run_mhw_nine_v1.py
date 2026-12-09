"""Single-run marine heatwave batch, 9 fixed methods x 4 regions."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,traceback,fcntl,concurrent.futures,subprocess,shutil
import numpy as np
import k4_mhw_domain_v1 as m
import mhw_nine_adapter_v1 as adapter
from benchmark_contract_v1 import require_admission,claim_condition,native_information_bits,score_information_bits
from k1_utility_gate_v1 import utility_gate
R=m.ROOT;O=R/'reports/rp1_mhw_nine_20261117_v1';CFG=R/'configs/rp1/mhw_nine_v1.json';REG=R/'configs/rp1/benchmark_registry_v1.json'
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');m.dump(tmp,d);tmp.replace(p)
def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float64).tobytes()).hexdigest()
def validate():
 for p,h in m.load(O/'run_manifest.json')['files'].items():assert m.sha(R/p)==h,p
 for c in m.load(CFG)['conditions']:require_admission(c['id'],m.dataset(c['region']),'S3')
def prepare():
 assert not (O/'run_manifest.json').exists();assert m.load(O/'synthetic_checks.json')['status']=='PASS'
 C={'version':'1.0','authorization':'用户要求按顺序同步三表、集中适配9种热浪算法并成批执行、整理用途保持证据。','alpha':.01,'information_bits':'SelfID32, others64','seed':20261114,'message_hex':m.credentials()[1].hex(),'key_derivation':'SHA256(root key + UTF8(mhw-nine-v1/region/method))','workers':12,'single_run':True,'automatic_retry':False,'new_training':0,'new_attacks':0,'original_program':'fixed marineHeatWaves author compatibility runtime, original climate reference','conditions':[]}
 for region in [r['id'] for r in m.C['regions']]:
  a=m.inputs(region);x=a['original'].T
  assert (a['sd']>0).all() and np.all(np.diff(a['t'])==1)
  for method in adapter.METHODS:
   C['conditions'].append({'region':region,'method':method,'id':method+'-mhw-nine-v1','params':adapter.params(method,.01,[int(a['t'][0])]*len(x)),'shape':list(x.shape),'candidate_cells':x.size,'public_grid_ids':a['grid'].tolist(),'context':'mhw-nine-v1/'+region+'/'+method,'output':str((O/'conditions'/region/method).relative_to(R))})
 dump(CFG,C)
 # Exact arrays only: previous conversions on the same region and fixed author protocol.
 index={}
 for region in [r['id'] for r in m.C['regions']]:
  idx={};a=m.inputs(region);idx[digest(a['original'])]=str((m.OUT/'baseline'/region).relative_to(R))
  for p in (m.OUT/'conversion'/region).glob('*/input.npy'):
   if (p.parent/'result.json').exists():idx[digest(np.load(p))]=str(p.parent.relative_to(R))
  for p in (R/'reports/rp1_task_supplement_20261116_v1/conversion/mhw'/region).glob('*/input.npy'):
   if (p.parent/'completed.json').exists():idx[digest(np.load(p).T)]=m.load(p.parent/'completed.json')['path']
  index[region]=idx
 dump(O/'conversion_index.json',index)
 files={}
 for folder in [R/'src/watermark',R/'scripts/rp1']:
  for p in folder.rglob('*.py'):files[str(p.relative_to(R))]=m.sha(p)
 for folder in [m.OUT/'inputs',m.OUT/'baseline',m.OUT/'sources']:
  for p in folder.rglob('*'):
   if p.is_file():files[str(p.relative_to(R))]=m.sha(p)
 for region,idx in index.items():
  for path in idx.values():
   for name in ['arrays.npz','events.json','result.json']:
    p=R/path/name;files[str(p.relative_to(R))]=m.sha(p)
 for p in [CFG,O/'synthetic_checks.json',O/'conversion_index.json',m.CFG,m.DATA/'extraction.json',R/'configs/rp1/utility_preservation_rules_v1.json']:
  files[str(p.relative_to(R))]=m.sha(p)
 reg=m.load(REG);dump(O/'registry_before.json',reg);old={r['id'] for r in reg['methods']};admitted=[]
 dep={p:h for p,h in files.items() if p.startswith('src/watermark/') or p.startswith('scripts/rp1/') or p==str(CFG.relative_to(R))}
 for method in adapter.METHODS:
  mid=method+'-mhw-nine-v1';assert mid not in old
  row={'id':mid,'aliases':[],'status':'admitted','reason':'用户授权的固定日海温数值适配，含负值和零值合成检查；实际条件BER及预算通过才评价用途。','datasets':[m.dataset(r['id']) for r in m.C['regions']],'stages':['S3'],'information_bits':32 if method=='SelfID' else 64,'native_output':{'field':adapter.field(method),'reviewed':True,'description':'complete native final information bits, no fallback'},'source':'scripts/rp1/mhw_nine_adapter_v1.py','approved_source_sha256':dep,'runner':'scripts/rp1/run_mhw_nine_v1.py','config':str(CFG.relative_to(R)),'family':method,'implementation_label':'numeric-adaptation'}
  reg['methods'].append(row);admitted.append(row)
 reg.setdefault('task_execution',{})['mhw_nine_v1']={'config':str(CFG.relative_to(R)),'entrypoint':'scripts/rp1/run_mhw_nine_v1.py','methods':[r['id'] for r in admitted]};dump(REG,reg);dump(O/'admission_snapshot.json',admitted);dump(O/'run_manifest.json',{'files':files,'conditions':36,'new_training':0})
 dump(R/'configs/rp1/mhw_nine_current.json',{'status':'prepared','config':str(CFG.relative_to(R)),'report':str((O/'热浪新增算法与用途保持.html').relative_to(R)),'summary':str((O/'run_summary.json').relative_to(R))})
 validate();print('PREPARED_36',flush=True)
def conversion(region,values):
 d=digest(values);idx=m.load(O/'conversion_index.json')[region]
 if d in idx:return {'path':idx[d],'reuse':'existing_exact_array'}
 p=O/'conversion'/region/d;p.mkdir(parents=True,exist_ok=True)
 with (p/'lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if (p/'completed.json').exists():return m.load(p/'completed.json')
  with (p/'claimed.json').open('x') as g:json.dump({'digest':d,'single_run':True},g)
  np.save(p/'input.npy',values);m.calculate(region,values,p/'calculation');ref={'path':str((p/'calculation').relative_to(R)),'reuse':'new_shared_conversion'};dump(p/'completed.json',ref);return ref

def worker(c):
 p=R/c['output'];p.mkdir(parents=True,exist_ok=True);require_admission(c['id'],m.dataset(c['region']),'S3');claim_condition(m.dataset(c['region']),c['id'],.01,'S3')
 with (p/'started.json').open('x') as f:json.dump({'at':m.now(),'single_run':True},f)
 try:
  a=m.inputs(c['region']);x=a['original'].T.copy();sd=a['sd'];mask=np.ones_like(x,bool);key,payload=m.credentials();key=hashlib.sha256(key+c['context'].encode()).digest();payload=adapter.payload_for(c['method'],payload)
  t=time.monotonic();y,v,side,diag=adapter.encode(c['method'],x,sd,mask,key,payload,c['params']);et=time.monotonic()-t
  np.save(p/'sst.npy',y.T);np.save(p/'conversion.npy',v.T);dump(p/'side.json',side);dump(p/'diagnostics.json',diag)
  saved=np.load(p/'sst.npy').T;t=time.monotonic();native=adapter.extract(c['method'],saved,sd,mask,key,c['params'],m.load(p/'side.json'));dt=time.monotonic()-t;dump(p/'native_extraction.json',native)
  bits=native_information_bits(c['id'],native,len(payload)*8)
  r={'region':c['region'],'dataset':m.dataset(c['region']),'stage':'S3','method':c['id'],'label':c['method'],'alpha':.01,'recovery':score_information_bits(bits,payload),'input_checks':m.checks(x.T,saved.T,sd,.01),'conversion_checks':m.checks(x.T,v.T,sd,.01),'embedding_seconds':et,'extraction_seconds':dt,'auxiliary_bytes':(p/'side.json').stat().st_size,'utility':None,'conversion_utility':None,'source':str(p.relative_to(R))}
  r['gate']=utility_gate(r);dump(p/'protection.json',r);print('PROTECTION',c['region'],c['method'],r['recovery']['ber'],r['gate']['eligible'],flush=True)
  if r['gate']['eligible']:
   assert r['conversion_checks']['budget_pass'] and r['conversion_checks']['constraints_pass']
   ref=conversion(c['region'],v.T);u=m.calculate(c['region'],saved.T,p/'utility');u['conversion']=ref
   wm=np.load(p/'utility/arrays.npz')['membership'][a['score']];conv=np.load(R/ref['path']/'arrays.npz')['membership'][a['score']]
   u['watermark_vs_conversion_changed_grid_days']=int(np.count_nonzero(wm!=conv));u['watermark_vs_conversion_change_percent']=100*float(np.mean(wm!=conv));r['utility']=u
  r['protected_files']={str(f.relative_to(R)):m.sha(f) for f in p.glob('*') if f.is_file() and f.name not in ['result.json','protection.json','started.json']}
  dump(p/'result.json',r);print('COMPLETED',c['region'],c['method'],flush=True);return r
 except BaseException:dump(p/'failed.json',{'traceback':traceback.format_exc(),'automatic_retry':False});raise

def finalize():
 C=m.load(CFG);rows=[];fail=[]
 for c in C['conditions']:
  p=R/c['output']
  if (p/'result.json').exists():rows.append(m.load(p/'result.json'))
  else:fail.append({'condition':c['output'],'error':m.load(p/'failed.json') if (p/'failed.json').exists() else 'not completed'})
 validate();dump(O/'run_summary.json',{'status':'completed' if not fail else 'completed_with_errors','conditions':rows,'failures':fail,'protection_completed':len(rows),'utility_completed':sum(bool(r['utility']) for r in rows),'new_training':0,'attacks':0})
 subprocess.run([sys.executable,str(R/'scripts/rp1/build_mhw_nine_delivery_v1.py')],cwd=R,check=True)
 if not fail:subprocess.run([sys.executable,str(R/'scripts/rp1/build_research_three_tables_v16.py'),'v17'],cwd=R,check=True)
 ptr=m.load(R/'configs/rp1/mhw_nine_current.json');ptr['status']='completed' if not fail else 'completed_with_errors';dump(R/'configs/rp1/mhw_nine_current.json',ptr)
 if fail:raise RuntimeError('Incomplete conditions retained; no retries')
def run():
 validate()
 with (O/'batch_started.json').open('x') as f:json.dump({'at':m.now(),'conditions':36,'workers':12},f)
 ptr=m.load(R/'configs/rp1/mhw_nine_current.json');ptr['status']='running';dump(R/'configs/rp1/mhw_nine_current.json',ptr)
 states=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
  futures={pool.submit(worker,c):c for c in m.load(CFG)['conditions']}
  for future in concurrent.futures.as_completed(futures):
   c=futures[future]
   try:future.result();states.append({'region':c['region'],'method':c['method'],'status':'completed'})
   except Exception as e:states.append({'region':c['region'],'method':c['method'],'status':'error','error':str(e)})
   dump(O/'progress.json',{'finished':len(states),'planned':36,'states':states});print('PROGRESS',len(states),'/36',flush=True)
 finalize()
if __name__=='__main__':{'prepare':prepare,'validate':validate,'run':run,'finalize':finalize}[sys.argv[1] if len(sys.argv)>1 else 'validate']()
