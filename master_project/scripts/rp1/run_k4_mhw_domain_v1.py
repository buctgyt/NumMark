"""Single-execution author MHW baseline and gated watermark domain evaluations."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import argparse, concurrent.futures, fcntl, hashlib, json, shutil, subprocess, sys, time, traceback
from k4_mhw_domain_v1 import *
from benchmark_contract_v1 import require_admission, score_information_bits, claim_condition
from k1_utility_gate_v1 import utility_gate
REG=ROOT/'configs/rp1/benchmark_registry_v1.json'

def prepare():
 if (OUT/'preparation_manifest.json').exists():
  for p,h in load(OUT/'preparation_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
  print('PREPARATION_REUSED');return
 ex=load(DATA/'extraction.json');assert ex['status']=='COMPLETE' and ex['raw_hashes_all_match']
 for f,k in [('original_packed.npy','packed_sha256'),('dates.npy','dates_sha256'),('coordinates.npz','coordinates_sha256')]:assert sha(DATA/f)==ex[k]
 dates=np.load(DATA/'dates.npy');co=np.load(DATA/'coordinates.npz');x=np.load(DATA/'original_packed.npy').astype(np.float64)*ex['scale_factor']
 assert np.array_equal(dates,np.arange('1982-01-01','2022-01-01',dtype='datetime64[D]')) and x.shape==(14610,932) and np.isfinite(x).all()
 cm=dates<np.datetime64('2012-01-01');hm=~cm;d=dates[hm];score=(d>=np.datetime64('2013-01-01'))&(d<np.datetime64('2021-01-01'))
 ordinal=lambda ds:np.array([datetime.date.fromisoformat(str(v)).toordinal() for v in ds],dtype=np.int64)
 rows=[];files=[CFG,DATA/'extraction.json',DATA/'original_packed.npy',DATA/'coordinates.npz',DATA/'dates.npy',DATA/'raw_sources.jsonl',OUT/C['author_source'],OUT/C['author_runtime'],OUT/'sources/compatibility.json']
 for ri,r in enumerate(C['regions']):
  ix=np.flatnonzero(co['region_id']==ri);lo,hi,le,re=r['bounds'];assert len(ix)==ex['cells_per_region'][ri]
  assert ((co['lat'][ix]>=lo)&(co['lat'][ix]<hi)&(co['lon'][ix]>=le)&(co['lon'][ix]<re)).all()
  climate=x[cm][:,ix];original=x[hm][:,ix];sd=climate.std(axis=0,ddof=0);assert (sd>0).all()
  assert ((original-.05*sd>=-300*ex['scale_factor'])&(original+.05*sd<=4500*ex['scale_factor'])).all()
  p=OUT/'inputs'/r['id'];p.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(p/'arrays.npz',original=original,climate=climate,sd=sd,t=ordinal(d),tc=ordinal(dates[cm]),dates=d,score=score,grid=co['indices'][ix],lat=co['lat'][ix],lon=co['lon'][ix])
  np.savez_compressed(p/'public_metadata.npz',sd=sd,t=ordinal(d),grid=co['indices'][ix],lat=co['lat'][ix],lon=co['lon'][ix])
  row=dict(region=r['id'],name=r['name'],cells=len(ix),host_days=len(d),climate_days=int(cm.sum()),score_days=int(score.sum()),host_cells=original.size,score_grid_days=int(score.sum())*len(ix),sd_C_min=float(sd.min()),sd_C_max=float(sd.max()),all_host_cells_are_candidates=True)
  dump(p/'input_checks.json',row);rows.append(row);files.extend(p.glob('*'))
 parents={r['id']:r for r in load(REG)['methods']};dependencies={}
 for s in C['methods']:
  r=parents[s['parent']];assert r['status']=='admitted' and r['native_output']['field']==s['native_field']
  for p,h in r['approved_source_sha256'].items():assert sha(ROOT/p)==h,p
  dependencies.update(r['approved_source_sha256'])
 dump(OUT/'parent_admission.json',{s['parent']:parents[s['parent']] for s in C['methods']});files.append(OUT/'parent_admission.json')
 dump(OUT/'data_quality.json',{'status':'PASS','regions':rows,'existing_extraction_reused':True,'original_baseline_run':False,'scale_factor':ex['scale_factor']})
 import scipy,platform
 dump(OUT/'environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'executable':sys.executable,'threads':1})
 files.extend([OUT/'data_quality.json',OUT/'environment.json'])
 dependencies.update({str(p.relative_to(ROOT)):sha(p) for p in files})
 dump(OUT/'preparation_manifest.json',{'files':dependencies,'prepared_at':now(),'new_experiments':0})
 print('PREPARED',rows,flush=True)

def freeze():
 assert load(OUT/'synthetic_tests.json')['status']=='PASS'
 if (OUT/'run_manifest.json').exists():validate();return
 core=load(OUT/'preparation_manifest.json')['files']
 for p,h in core.items():assert sha(ROOT/p)==h,p
 before=OUT/'before';before.mkdir(exist_ok=True)
 for rel in ['configs/rp1/benchmark_registry_v1.json','configs/rp1/research_three_tables_v5.json','configs/rp1/research_tables_current.json','scripts/rp1/build_research_three_tables_v5.py']:
  dest=before/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
 files=dict(core)
 for name in ['k4_mhw_domain_v1.py','run_k4_mhw_domain_v1.py','test_k4_mhw_domain_v1.py','verify_k4_mhw_domain_v1.py','build_k4_mhw_domain_v1.py','sync_k4_mhw_domain_v1.py','benchmark_contract_v1.py','k1_utility_gate_v1.py','daily_mhw_dhw_v1.py']:
  p=ROOT/'scripts/rp1'/name;files[str(p.relative_to(ROOT))]=sha(p)
 files[str((OUT/'synthetic_tests.json').relative_to(ROOT))]=sha(OUT/'synthetic_tests.json')
 approved={p:h for p,h in files.items() if p.startswith(('src/','scripts/','baselines_paper/')) or p==str(CFG.relative_to(ROOT))}
 reg=load(REG);parents=load(OUT/'parent_admission.json');rows=[]
 for s in C['methods']:
  assert s['id'] not in {r['id'] for r in reg['methods']}
  row={'id':s['id'],'aliases':[],'status':'admitted','reason':'登记真实海温格点日载体、原生消息位、固定气候参照与失真预算；实际BER逐条件判定','datasets':[dataset(r['id']) for r in C['regions']],'stages':['S3'],'information_bits':64,'native_output':parents[s['parent']]['native_output'],'source':'scripts/rp1/k4_mhw_domain_v1.py','approved_source_sha256':approved,'parent_implementation':s['parent'],'family':s['label'],'runner':'scripts/rp1/run_k4_mhw_domain_v1.py','config':str(CFG.relative_to(ROOT))}
  reg['methods'].append(row);rows.append(row)
 reg.setdefault('task_execution',{})['oisst_v21_daily/S3']={'entrypoint':'scripts/rp1/run_k4_mhw_domain_v1.py','config':str(CFG.relative_to(ROOT)),'methods':[s['id'] for s in C['methods']]}
 dump(REG,reg);dump(OUT/'admission_snapshot.json',rows);files[str((OUT/'admission_snapshot.json').relative_to(ROOT))]=sha(OUT/'admission_snapshot.json')
 # Protect every artifact of the immediately preceding K2 batch and its historical inputs.
 old=ROOT/'reports/rp1_k2_watermark_s1_20261115_v2_gpu'
 protected=load(old/'historical_protected.json')
 for p in old.rglob('*'):
  if p.is_file() and p.suffix not in ('.log',):protected[str(p.relative_to(ROOT))]=sha(p)
 protected.pop(str(REG.relative_to(ROOT)),None)
 for p in DATA.rglob('*'):
  if p.is_file() and p.suffix not in ('.log',):protected[str(p.relative_to(ROOT))]=sha(p)
 dump(OUT/'historical_protected.json',protected)
 dump(OUT/'run_manifest.json',{'frozen_at':now(),'input_sha256':files,'conditions':96,'model_fits':0,'historical_files':len(protected),'authorization':C['authorization']})
 validate()

def validate():
 for p,h in load(OUT/'run_manifest.json')['input_sha256'].items():assert sha(ROOT/p)==h,p
 snapshots={r['id']:r for r in load(OUT/'admission_snapshot.json')}
 for s in C['methods']:
  for r in C['regions']:assert require_admission(s['id'],dataset(r['id']),'S3')==snapshots[s['id']]
 print('VALIDATE PASS',flush=True)

def baseline(region):
 p=OUT/'baseline'/region;a=inputs(region)
 return calculate(region,a['original'],p,baseline=True)

def conversion(region,values):
 digest=hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
 p=OUT/'conversion'/region/digest;p.mkdir(parents=True,exist_ok=True)
 with (p/'lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if (p/'reference.json').exists():return load(p/'reference.json')
  a=inputs(region)
  if np.array_equal(values,a['original']):
   b=load(OUT/'baseline'/region/'result.json');r={**b,'changed_grid_days':0,'change_fraction':0.,'change_percent':0.,'source':str((OUT/'baseline'/region).relative_to(ROOT)),'reused_original':True}
  else:
   np.save(p/'input.npy',values);r=calculate(region,values,p);r.update(source=str(p.relative_to(ROOT)),reused_original=False)
  dump(p/'reference.json',r);return r

def worker(region,method,alpha):
 spec=next(s for s in C['methods'] if s['id']==method);alpha=float(alpha);assert alpha in C['alphas'] and region in [r['id'] for r in C['regions']]
 require_admission(method,dataset(region),'S3');p=condition_path(region,spec,alpha);p.mkdir(parents=True,exist_ok=True)
 claim_condition(dataset(region),method,alpha,'S3')
 with (p/'started.json').open('x') as f:json.dump({'at':now(),'region':region,'method':method,'alpha':alpha},f)
 try:
  a=inputs(region);x=a['original'];ids=identities(a);key,payload=credentials();start=time.monotonic()
  marked,conv,side,diag=encode(spec,working(x,a['sd']),ids,alpha,region,key,payload);et=time.monotonic()-start
  y=restore(marked,a['sd'],x.shape);v=x.copy() if np.array_equal(conv,working(x,a['sd'])) else restore(conv,a['sd'],x.shape)
  np.save(p/'sst.npy',y);np.save(p/'conversion.npy',v);dump(p/'side.json',side);dump(p/'embedding_diagnostics.json',diag)
  saved=np.load(p/'sst.npy');start=time.monotonic();bits=decode(spec,working(saved,a['sd']),ids,alpha,region,key,load(p/'side.json'));dt=time.monotonic()-start
  rec={'region':region,'dataset':dataset(region),'stage':'S3','method':method,'label':spec['label'],'alpha':alpha,'recovery':score_information_bits(bits,payload),'input_checks':checks(x,saved,a['sd'],alpha),'conversion_checks':checks(x,v,a['sd'],alpha),'embedding_seconds':et,'extraction_seconds':dt,'auxiliary_bytes':(p/'side.json').stat().st_size,'public_metadata_bytes':(OUT/'inputs'/region/'public_metadata.npz').stat().st_size,'utility':None,'conversion_utility':None}
  rec['gate']=utility_gate(rec);dump(p/'protection.json',rec)
  if rec['gate']['eligible']:
   rec['utility']=calculate(region,saved,p/'utility')
   rec['conversion_utility']=conversion(region,v)
   cm=np.load(ROOT/rec['conversion_utility']['source']/'arrays.npz')['membership'];wm=np.load(p/'utility/arrays.npz')['membership'];changed=int(np.count_nonzero(cm[a['score']]!=wm[a['score']]))
   rec['utility']['watermark_vs_conversion_changed_grid_days']=changed
   rec['utility']['watermark_vs_conversion_change_percent']=100*changed/wm[a['score']].size
  dump(p/'result.json',rec);print('COMPLETE',region,method,alpha,'BER',rec['recovery']['ber'],'utility',bool(rec['utility']),flush=True)
 except BaseException:
  dump(p/'failure.json',{'at':now(),'traceback':traceback.format_exc(),'automatic_retry':False});raise

def command(args,log):
 log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('x') as f:
  r=subprocess.run([sys.executable,str(Path(__file__).resolve()),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=C['resources']['per_job_timeout_seconds'])
 return {'args':args,'returncode':r.returncode,'log':str(log.relative_to(ROOT))}

def run():
 validate()
 with (OUT/'batch_started.json').open('x') as f:json.dump({'at':now(),'automatic_retry':False},f)
 jobs=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  fut=[ex.submit(command,['baseline','--region',r['id']],OUT/'logs'/('baseline_'+r['id']+'.log')) for r in C['regions']]
  for f in concurrent.futures.as_completed(fut):jobs.append(f.result());print('BASELINE',jobs[-1],flush=True)
 dump(OUT/'baseline_jobs.json',jobs);assert all(j['returncode']==0 for j in jobs)
 for r in C['regions']:assert load(OUT/'baseline'/r['id']/'result.json')['member_grid_days']>0
 jobs=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=C['resources']['workers']) as ex:
  fut=[]
  for spec in C['methods']:
   for alpha in C['alphas']:
    for r in C['regions']:
     args=['worker','--region',r['id'],'--method',spec['id'],'--alpha',str(alpha)]
     fut.append(ex.submit(command,args,OUT/'logs'/(r['id']+'_'+spec['id']+'_a'+format(alpha,'g')+'.log')))
  for f in concurrent.futures.as_completed(fut):jobs.append(f.result());dump(OUT/'progress.json',{'finished':len(jobs),'total':96,'jobs':jobs});print('JOB',len(jobs),jobs[-1],flush=True)
 dump(OUT/'jobs.json',jobs)
 records=[]
 for spec in C['methods']:
  for alpha in C['alphas']:
   for r in C['regions']:
    p=condition_path(r['id'],spec,alpha)/'result.json'
    if p.exists():records.append(load(p))
 dump(OUT/'run_summary.json',{'status':'completed' if len(records)==96 else 'incomplete','conditions':records,'protection_completed':len(records),'utility_completed':sum(r['utility'] is not None for r in records),'failures':sum(j['returncode']!=0 for j in jobs),'finished_at':now()})
 assert len(records)==96 and all(j['returncode']==0 for j in jobs)
 for script in ['verify_k4_mhw_domain_v1.py','build_k4_mhw_domain_v1.py','sync_k4_mhw_domain_v1.py','build_research_three_tables_v5.py']:
  subprocess.run([sys.executable,str(ROOT/'scripts/rp1'/script)],check=True,cwd=ROOT)
 dump(OUT/'pipeline_completed.json',{'status':'completed','at':now(),'tables_synchronized':True})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='validate',choices=['prepare','freeze','validate','run','baseline','worker']);p.add_argument('--region');p.add_argument('--method');p.add_argument('--alpha');a=p.parse_args()
 if a.mode=='worker':worker(a.region,a.method,a.alpha)
 elif a.mode=='baseline':baseline(a.region)
 else:globals()[a.mode]()
