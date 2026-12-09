"""Independent read-only checks on saved electricity baseline artifacts. No fit/predict."""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_baselines_20261115';DATA=ROOT/'data/rp1_k2_electricity_v1'
def load(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
checks=[]
def check(ok,text):
 if not ok:raise AssertionError(text)
 checks.append(text)
manifest=load(OUT/'run_manifest.json')
for p,h in manifest['frozen_inputs'].items():check(sha(ROOT/p)==h,'frozen: '+p)
for p,h in load(DATA/'manifest.json')['files'].items():check(sha(DATA/p)==h,'data: '+p)
original=np.load(DATA/'original.npy');train=np.load(DATA/'train.npy');target=np.load(DATA/'targets.npy');context=np.load(DATA/'context.npy');scales=np.load(DATA/'scales.npy');names=load(DATA/'series.json')['names']
check(original.shape==(321,26304),'full data dimensions')
check(np.array_equal(train,original[:,:-168]),'training contains no evaluation points')
check(np.array_equal(target,original[:,-168:]),'target tail exact')
check(np.array_equal(context,train[:,-30:]),'context before forecast origin')
check(np.array_equal(scales,train.mean(axis=1)),'scales from training only')
check(np.isfinite(original).all() and (original>=0).all(),'finite nonnegative original data')
# Parse source values independently rather than invoking the adapter.
with (DATA/'source/electricity_hourly_dataset.tsf').open() as f:
 source=[line.strip().split(':',2) for line in f if line.strip() and not line.startswith(('#','@'))]
check([row[0] for row in source]==names,'source series ordering')
for i,(_,_,values) in enumerate(source):check(np.array_equal(np.array(values.split(','),dtype=float),original[i]),f'source values series {names[i]}')
summary=load(OUT/'run_summary.json');check(summary['completed']==5,'all five fixed conditions completed')
check(summary['models_fitted']==2,'exactly two real model fits')
results=[]
for saved in summary['conditions']:
 method=saved['method'];p=OUT/method;pred=np.load(p/'predictions.npy')
 check(pred.shape==(321,168) and np.isfinite(pred).all(),method+' predictions shape and finite')
 rmse=np.array([math.sqrt(math.fsum((float(a)-float(b))**2 for a,b in zip(pred[i],target[i]))/168) for i in range(321)])
 check(np.allclose(rmse,np.load(p/'rmse_per_series.npy'),rtol=1e-12,atol=1e-10),method+' independent per-series RMSE')
 mean=math.fsum(rmse.tolist())/321
 check(math.isclose(mean,saved['primary_mean_series_rmse'],rel_tol=1e-12),method+' equal-series mean')
 pooled=math.sqrt(math.fsum((float(a)-float(b))**2 for a,b in zip(pred.ravel(),target.ravel()))/target.size)
 check(math.isclose(pooled,saved['diagnostic_pooled_rmse'],rel_tol=1e-12),method+' separate pooled RMSE')
 period={'persistence':1,'seasonal_24':24,'seasonal_168':168}.get(method)
 if period:
  expected=np.array([[train[i,-period+(h%period)] for h in range(168)] for i in range(321)])
  check(np.array_equal(pred,expected),method+' no-future reference')
 else:
  trace=np.load(p/'recursive_inputs.npy')
  check(np.array_equal(trace[0],context[:,::-1]/scales[:,None]),method+' first recursive input')
  check(np.allclose(trace[1:,:,0],(pred[:,:-1]/scales[:,None]).T,rtol=1e-14,atol=1e-12),method+' recursion uses prior predictions')
  check(np.array_equal(trace[1:,:,1:],trace[:-1,:,:-1]),method+' lag shift order')
  check(saved['fit_count']==1,method+' single fitting claim')
 if method=='pooled_regression':
  factor=np.load(p/'qr_factor.npy');beta=np.load(p/'coefficients.npy');a=factor[:,:30];b=factor[:,30]
  ratio=np.linalg.norm(a.T@(a@beta-b))/(np.linalg.norm(a)*np.linalg.norm(b))
  check(ratio<1e-10,'pooled QR optimality residual')
 if method=='catboost':
  x=np.load(p/'training_features.npy',mmap_mode='r');y=np.load(p/'training_labels.npy',mmap_mode='r');n=train.shape[1]-30
  check(x.shape==(8380026,30),'all CatBoost windows present')
  for i in range(321):
   normalized=train[i]/scales[i]
   expected=np.array([normalized[30-lag:len(normalized)-lag] for lag in range(1,31)]).T
   check(np.array_equal(x[i*n:(i+1)*n],expected),f'CatBoost input series {names[i]}')
   check(np.array_equal(y[i*n:(i+1)*n],normalized[30:]),f'CatBoost label series {names[i]}')
  params=load(p/'resolved_parameters.json')
  check(params['iterations']==1000 and params['depth']==6 and params['random_seed']==20261114,'CatBoost frozen iterations/depth/seed')
  check(params['use_best_model'] is False,'no evaluation-based iteration selection')
 for rel,h in load(p/'artifacts.json').items():check(sha(p/rel)==h,method+' artifact '+rel)
 results.append({'method':method,'mean_series_rmse':mean})
protected=load(OUT/'historical_protected.json')
for p,h in protected.items():check(sha(ROOT/p)==h,'historical '+p)
report={'status':'PASS','checks':len(checks),'historical_files_unchanged':len(protected),'checks_detail':checks,'scores':results,'new_fit_calls':0,'new_prediction_calls':0,'new_watermark_calls':0}
(OUT/'independent_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='checks_detail'},ensure_ascii=False),flush=True)
