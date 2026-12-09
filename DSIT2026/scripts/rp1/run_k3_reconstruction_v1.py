"""Governed batch: one GPU original fit, then gated fixed-model watermark use."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,concurrent.futures,fcntl,shutil,subprocess,time,traceback
from scipy.io import netcdf_file
from k3_reconstruction_v1 import *
from benchmark_contract_v1 import require_admission,claim_condition,score_information_bits
from k1_utility_gate_v1 import utility_gate
REG=ROOT/'configs/rp1/benchmark_registry_v1.json'

def prepare():
 if (OUT/'preparation_manifest.json').exists():
  for p,h in load(OUT/'preparation_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
  print('PREPARATION_REUSED');return
 p=OUT/'inputs';p.mkdir(parents=True,exist_ok=True)
 with netcdf_file(ROOT/C['source_mask'],mmap=False) as f:
  mask=np.array(f.variables['mask'][0])==1;mlat=np.array(f.variables['lat'][:]);mlon=np.array(f.variables['lon'][:])
 with netcdf_file(ROOT/C['source_data'],mmap=False) as f:
  v=f.variables['sst'];timevalues=np.array(f.variables['time'][:]);lat=np.array(f.variables['lat'][:]);lon=np.array(f.variables['lon'][:]);assert np.array_equal(lat,mlat) and np.array_equal(lon,mlon)
  assert f.variables['time'].units==b'days since 1800-1-1 00:00:00'
  dates=np.datetime64('1800-01-01')+timevalues.astype('timedelta64[D]');sel=np.flatnonzero((dates>=np.datetime64('1990-01-01'))&(dates<np.datetime64('2017-01-01')))
  assert np.all(np.diff(dates[sel])==np.timedelta64(7,'D')) and len(sel)==1408
  raw=np.array(v[sel[0]:sel[-1]+1]).reshape(len(sel),-1)[:,mask.ravel()]
  assert not np.any(raw==v.missing_value) and (raw>=v.valid_range[0]).all() and (raw<=v.valid_range[1]).all()
  scale=float(v.scale_factor);offset=float(v.add_offset);x=raw.astype(np.float64)*scale+offset;valid=(np.asarray(v.valid_range,dtype=float)*scale+offset).tolist()
 assert x.shape==(1408,44219) and np.isfinite(x).all();grid=np.flatnonzero(mask.ravel())
 np.save(p/'train.npy',x[:832]);np.save(p/'evaluation.npy',x[832:]);np.save(p/'dates.npy',dates[sel])
 np.savez(p/'coordinates.npz',grid=grid,lat=lat,lon=lon,mask=mask,original_indices=sel,evaluation_original_indices=sel[832:])
 quality={'status':'PASS','weeks':1408,'ocean_cells':44219,'training_weeks':832,'evaluation_weeks':576,'first_training_date':str(dates[sel[0]]),'last_training_date':str(dates[sel[831]]),'first_evaluation_date':str(dates[sel[832]]),'last_evaluation_date':str(dates[sel[-1]]),'scale_factor':scale,'add_offset':offset,'valid_range_C':valid,'missing_ocean_values':0,'date_filter_note':'Source file begins 1989-12-31; that frame is excluded by the previously fixed 1990-2016 coordinate filter.','matrix_order':'C flatten [lat,lon] = MATLAB F flatten [lon,lat]'}
 dump(OUT/'data_quality.json',quality)
 parents={r['id']:r for r in load(REG)['methods']};deps={}
 for s in C['methods']:
  r=parents[s['parent']];assert r['status']=='admitted' and r['native_output']['field']==s['native_field']
  for fn,h in r['approved_source_sha256'].items():assert sha(ROOT/fn)==h,fn
  deps.update(r['approved_source_sha256'])
 dump(OUT/'parent_admission.json',{s['parent']:parents[s['parent']] for s in C['methods']})
 import scipy
 dump(OUT/'worker_environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'executable':sys.executable})
 files=[CFG,ROOT/C['source_data'],ROOT/C['source_mask'],OUT/'data_quality.json',OUT/'parent_admission.json',OUT/'worker_environment.json']+list(p.iterdir())+list((OUT/'sources').iterdir())
 deps.update({str(f.relative_to(ROOT)):sha(f) for f in files})
 dump(OUT/'preparation_manifest.json',{'files':deps,'at':now(),'new_experiments':0});print('PREPARED',quality,flush=True)

def freeze():
 if (OUT/'run_manifest.json').exists():validate();return
 assert load(OUT/'synthetic_tests.json')['status']=='PASS' and load(OUT/'gpu_preflight.json')['status']=='PASS'
 core=load(OUT/'preparation_manifest.json')['files']
 for p,h in core.items():assert sha(ROOT/p)==h,p
 before=OUT/'before'
 for rel in ['configs/rp1/benchmark_registry_v1.json','configs/rp1/research_three_tables_v5.json','configs/rp1/research_tables_current.json','scripts/rp1/build_research_three_tables_v5.py']:
  d=before/rel;d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,d)
 scripts=['k3_reconstruction_v1.py','k3_fit_author_v1.py','run_k3_reconstruction_v1.py','test_k3_reconstruction_v1.py','verify_k3_reconstruction_v1.py','build_k3_reconstruction_v1.py','sync_k3_reconstruction_v1.py','benchmark_contract_v1.py','k1_utility_gate_v1.py']
 files=dict(core)
 for p in [ROOT/'scripts/rp1'/s for s in scripts]+[OUT/'synthetic_tests.json',OUT/'gpu_preflight.json']:files[str(p.relative_to(ROOT))]=sha(p)
 approved={p:h for p,h in files.items() if p.startswith(('scripts/','src/','baselines_paper/')) or p==str(CFG.relative_to(ROOT))}
 reg=load(REG);parents=load(OUT/'parent_admission.json');rows=[]
 for s in C['methods']:
  assert s['id'] not in {r['id'] for r in reg['methods']}
  row={'id':s['id'],'aliases':[],'status':'admitted','reason':'已登记固定100观测位置、原生信息位与预算；原始模型完成并冻结后才能执行','datasets':[C['dataset']],'stages':['S1'],'information_bits':64,'native_output':parents[s['parent']]['native_output'],'source':'scripts/rp1/k3_reconstruction_v1.py','approved_source_sha256':approved,'parent_implementation':s['parent'],'family':s['label'],'runner':'scripts/rp1/run_k3_reconstruction_v1.py','config':str(CFG.relative_to(ROOT))}
  reg['methods'].append(row);rows.append(row)
 reg.setdefault('task_execution',{})[C['dataset']+'/S1']={'entrypoint':'scripts/rp1/run_k3_reconstruction_v1.py','config':str(CFG.relative_to(ROOT)),'methods':[s['id'] for s in C['methods']]};dump(REG,reg)
 dump(OUT/'admission_snapshot.json',rows);files[str((OUT/'admission_snapshot.json').relative_to(ROOT))]=sha(OUT/'admission_snapshot.json')
 old=ROOT/'reports/rp1_k4_mhw_20261115_v1';assert load(old/'independent_verification.json')['status']=='PASS'
 protected=load(old/'historical_protected.json');protected.update(load(old/'run_manifest.json')['input_sha256'])
 protected.update({str((old/p).relative_to(ROOT)):h for p,h in load(old/'delivery_manifest.json')['files'].items()})
 for p in old.rglob('*'):
  rel=str(p.relative_to(ROOT))
  if p.is_file() and p.suffix not in ('.log',) and rel not in protected:protected[rel]=sha(p)
 protected.pop(str(REG.relative_to(ROOT)),None);dump(OUT/'historical_protected.json',protected)
 dump(OUT/'run_manifest.json',{'input_sha256':files,'frozen_at':now(),'conditions':24,'original_model_fits':1,'watermark_model_fits':0,'historical_files':len(protected)});validate()

def validate():
 for p,h in load(OUT/'run_manifest.json')['input_sha256'].items():assert sha(ROOT/p)==h,p
 snap={r['id']:r for r in load(OUT/'admission_snapshot.json')}
 for s in C['methods']:assert require_admission(s['id'],C['dataset'],'S1')==snap[s['id']]
 print('VALIDATE PASS',flush=True)

def conversion(v):
 digest=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest();p=OUT/'conversion'/digest;p.mkdir(parents=True,exist_ok=True)
 with (p/'lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if (p/'reference.json').exists():return load(p/'reference.json')
  original=np.load(OUT/'baseline/observations.npy')
  if np.array_equal(v,original):
   base=load(OUT/'baseline/result.json')['reconstruction'];r={**base,'output_rmse_C':0.,'rmse_relative_increase_percent':0.,'rmse_absolute_increase_C':0.,'source':str((OUT/'baseline').relative_to(ROOT)),'reused_original':True}
  else:
   np.save(p/'observations.npy',v);r=evaluate(v,p);r.update(source=str(p.relative_to(ROOT)),reused_original=False)
  dump(p/'reference.json',r);return r

def worker(method,alpha):
 s=next(s for s in C['methods'] if s['id']==method);alpha=float(alpha);assert alpha in C['alphas']
 require_admission(method,C['dataset'],'S1')
 for p,h in load(OUT/'model_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
 p=path(s,alpha);p.mkdir(parents=True,exist_ok=True);claim_condition(C['dataset'],method,alpha,'S1')
 with (p/'started.json').open('x') as f:json.dump({'at':now(),'method':method,'alpha':alpha},f)
 try:
  meta=metadata();ids=identities(meta);sd=meta['sd'];x=np.load(OUT/'baseline/observations.npy');w=working(x,sd);key,payload=credentials();start=time.monotonic()
  y,cv,side,diag=encode(s,w,ids,alpha,key,payload);embed_t=time.monotonic()-start
  marked=restore(y,sd,x.shape);conv=x.copy() if np.array_equal(cv,w) else restore(cv,sd,x.shape)
  np.save(p/'observations.npy',marked);np.save(p/'conversion.npy',conv);dump(p/'side.json',side);dump(p/'embedding_diagnostics.json',diag)
  received=np.load(p/'observations.npy');start=time.monotonic();bits=decode(s,working(received,sd),ids,alpha,key,load(p/'side.json'));extract_t=time.monotonic()-start
  rec={'method':method,'label':s['label'],'dataset':C['dataset'],'stage':'S1','alpha':alpha,'recovery':score_information_bits(bits,payload),'input_checks':checks(x,received,sd,alpha),'conversion_checks':checks(x,conv,sd,alpha),'embedding_seconds':embed_t,'extraction_seconds':extract_t,'auxiliary_bytes':(p/'side.json').stat().st_size,'public_metadata_bytes':(OUT/'baseline/receiver_metadata.npz').stat().st_size,'utility':None,'conversion_utility':None}
  rec['gate']=utility_gate(rec);dump(p/'protection.json',rec)
  if rec['gate']['eligible']:
   rec['utility']=evaluate(received,p/'utility');rec['conversion_utility']=conversion(conv)
   m=model();wc=np.load(p/'utility/coefficients.npy');cc=np.load(ROOT/rec['conversion_utility']['source']/'coefficients.npy');h=m['hidden'];total=0.
   for lo in range(0,len(wc),32):total+=float(np.sum(((wc[lo:lo+32]-cc[lo:lo+32])@m['basis'][h].T)**2))
   rec['utility']['watermark_vs_conversion_output_rmse_C']=float(np.sqrt(total/(len(wc)*h.sum())))
  dump(p/'result.json',rec);print('COMPLETE',method,alpha,'BER',rec['recovery']['ber'],'utility',bool(rec['utility']),flush=True)
 except BaseException:dump(p/'failure.json',{'traceback':traceback.format_exc(),'at':now(),'automatic_retry':False});raise

def command(args,log):
 log.parent.mkdir(exist_ok=True,parents=True)
 with log.open('x') as f:r=subprocess.run([sys.executable,str(Path(__file__).resolve()),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=C['resources']['condition_timeout_seconds'])
 return {'args':args,'returncode':r.returncode,'log':str(log.relative_to(ROOT))}

def run():
 validate()
 with (OUT/'batch_started.json').open('x') as f:json.dump({'at':now(),'automatic_retry':False},f)
 with (OUT/'baseline.log').open('x') as log:subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/rp1/k3_fit_author_v1.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=C['resources']['baseline_timeout_seconds'])
 assert load(OUT/'baseline/result.json')['status']=='completed'
 dump(OUT/'model_manifest.json',{'files':{str(p.relative_to(ROOT)):sha(p) for p in (OUT/'baseline').iterdir() if p.is_file()},'fits':1})
 jobs=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=C['resources']['workers']) as ex:
  futures=[ex.submit(command,['worker','--method',s['id'],'--alpha',str(a)],OUT/'logs'/(s['id']+'_a'+str(a)+'.log')) for s in C['methods'] for a in C['alphas']]
  for f in concurrent.futures.as_completed(futures):jobs.append(f.result());dump(OUT/'progress.json',{'finished':len(jobs),'total':24,'jobs':jobs});print('JOB',len(jobs),jobs[-1],flush=True)
 dump(OUT/'jobs.json',jobs);rows=[]
 for s in C['methods']:
  for a in C['alphas']:
   p=path(s,a)/'result.json'
   if p.exists():rows.append(load(p))
 dump(OUT/'run_summary.json',{'status':'completed' if len(rows)==24 else 'incomplete','conditions':rows,'protection_completed':len(rows),'utility_completed':sum(r['utility'] is not None for r in rows),'failures':sum(j['returncode']!=0 for j in jobs),'finished_at':now()})
 assert len(rows)==24 and all(j['returncode']==0 for j in jobs)
 for name in ['verify_k3_reconstruction_v1.py','build_k3_reconstruction_v1.py','sync_k3_reconstruction_v1.py','build_research_three_tables_v5.py']:
  subprocess.run([sys.executable,str(ROOT/'scripts/rp1'/name)],cwd=ROOT,check=True)
 dump(OUT/'pipeline_completed.json',{'status':'completed','at':now(),'tables_synchronized':True})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='validate',choices=['prepare','freeze','validate','run','worker']);p.add_argument('--method');p.add_argument('--alpha');a=p.parse_args()
 if a.mode=='worker':worker(a.method,a.alpha)
 else:globals()[a.mode]()
