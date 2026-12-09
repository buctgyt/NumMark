"""Verify saved native R outputs without invoking a fit or prediction."""
from pathlib import Path
import csv,hashlib,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_author_source_20261115_v2';OLD=ROOT/'reports/rp1_k2_baselines_20261115';DATA=ROOT/'data/rp1_k2_electricity_v1'
def load(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
checks=[]
def check(ok,msg):
 if not ok:raise AssertionError(msg)
 checks.append(msg)
manifest=load(OUT/'run_manifest.json');run=load(OUT/'run_summary.json')
check(run['status']=='completed','both native real conditions completed')
for p,h in manifest['frozen_inputs'].items():check(sha(ROOT/p)==h,'frozen: '+p)
check(sha(ROOT/'data/rp1_k2_electricity_v1/source/electricity_hourly_dataset.tsf')==manifest['data_sha256'],'source TSF unchanged')
original_names=load(DATA/'series.json')['names'];indices={n:i for i,n in enumerate(original_names)}
targets=np.load(DATA/'targets.npy');train=np.load(DATA/'train.npy',mmap_mode='r');scales=np.load(DATA/'scales.npy')
results={};comparisons=[]
for method in ('pooled_regression','catboost'):
 p=OUT/'conditions'/method;o=p/'observed';completed=load(o/'completed.json');entry=load(o/'fit_entry.json');score=load(o/'score_entry.json')
 check(completed['native_fit_calls']==completed['native_forecast_calls']==1,method+' exactly one native fit and forecast loop')
 check(entry['rows']==8380026 and entry['lag']==30 and entry['horizon']==168,method+' full fixed training count')
 check(score['train_lengths']==[26136]*321,method+' full fixed training lengths')
 f=p/f'results/fixed_horizon_forecasts/electricity_hourly_{method}_lag_30.txt'
 with f.open() as stream:rows=list(csv.reader(stream))
 names=[r[0] for r in rows]
 check(len(names)==321 and set(names)==set(original_names),method+' all source customers exactly once')
 order=np.array([indices[n] for n in names]);pred=np.array([r[1:] for r in rows],dtype=float)
 raw=np.loadtxt(o/'raw_forecasts.csv',delimiter=',');truth=np.loadtxt(o/'targets.csv',delimiter=',')
 check(pred.shape==raw.shape==truth.shape==(321,168),method+' forecast dimensions')
 check(np.isfinite(pred).all() and np.isfinite(raw).all(),method+' finite raw and final predictions; NA substitution not used')
 check(load(o/'raw_prediction_check.json')['nonfinite_count']==0,method+' native observation reports no nonfinite raw values')
 check(np.allclose(truth,targets[order],rtol=1e-13,atol=1e-10),method+' native targets equal held-out source values by customer ID')
 check(np.array_equal(pred,np.rint(raw)),method+' native final round follows raw forecasts')
 means=np.loadtxt(o/'training_means.csv',delimiter=',')
 check(np.allclose(means,scales[order],rtol=1e-13,atol=1e-10),method+' normalization uses original training only')
 context=np.loadtxt(o/'normalized_context.csv',delimiter=',')
 check(np.allclose(context,train[order,-30:][:,::-1]/scales[order,None],rtol=1e-13,atol=1e-10),method+' initial context and reverse lag order')
 rmse=np.array([math.sqrt(math.fsum((float(a)-float(b))**2 for a,b in zip(pred[i],targets[j]))/168) for i,j in enumerate(order)])
 native=np.loadtxt(p/f'results/fixed_horizon_errors/electricity_hourly_{method}_lag_30_rmse.txt')
 check(np.allclose(rmse,native,rtol=1e-12,atol=1e-9),method+' author RMSE independently confirmed')
 aligned=np.empty_like(pred);aligned[order]=pred
 aligned_raw=np.empty_like(raw);aligned_raw[order]=raw
 aligned_rmse=np.empty_like(rmse);aligned_rmse[order]=rmse
 # Independently verify the other author outputs without making them project metrics.
 error=np.abs(pred-targets[order]);denom=np.abs(pred)+np.abs(targets[order])
 with np.errstate(divide='ignore',invalid='ignore'):
  smape=np.nanmean(2*error/denom,axis=1)
 other={'mae':error.mean(axis=1),'smape':smape,'msmape':(2*error/np.maximum(.6,denom+.1)).mean(axis=1)}
 scale_mae=np.array([np.abs(train[j,24:]-train[j,:-24]).mean() for j in order])
 mase=error.mean(axis=1)/scale_mae;other['mase']=mase[np.isfinite(mase)]
 native_nonfinite={}
 for metric,v in other.items():
  actual=np.genfromtxt(p/f'results/fixed_horizon_errors/electricity_hourly_{method}_lag_30_{metric}.txt',missing_values='NA',filling_values=np.nan)
  check(v.shape==actual.shape and np.allclose(v,actual,rtol=1e-11,atol=1e-9,equal_nan=True),method+' native '+metric+' independently confirmed')
  native_nonfinite[metric]=int((~np.isfinite(actual)).sum())
 params=load(o/'resolved_parameters.json')
 if method=='catboost':
  check(params['random_seed']==0 and params['boosting_options']['iterations']==1000,'CatBoost native seed and iteration defaults')
  check((o/'model.cbm').stat().st_size>1000,'native CatBoost model saved')
 else:
  check(params['family']=='gaussian' and params['link']=='identity' and params['rank']==30 and params['converged'],'native glm configuration and convergence')
  check((o/'model.rds').stat().st_size>1000,'native glm object saved')
 dest=OUT/'aligned'/method;dest.mkdir(parents=True,exist_ok=True)
 np.save(dest/'predictions.npy',aligned);np.save(dest/'raw_predictions.npy',aligned_raw);np.save(dest/'rmse_per_series.npy',aligned_rmse)
 oldpred=np.load(OLD/method/'predictions.npy')
 oldscore=load(OLD/method/'result.json')['primary_mean_series_rmse']
 result={'method':method,'primary_mean_series_rmse':math.fsum(rmse.tolist())/321,'mean_raw_rmse':float(np.sqrt(((aligned_raw-targets)**2).mean(axis=1)).mean()),'fit_count':1,'series_count':321,'horizon':168,'rounding_applied':True,'nonfinite_replacements':0,'native_diagnostic_nonfinite_counts':native_nonfinite,'python_v1_mean_rmse':oldscore,'mean_absolute_raw_difference_from_python_v1':float(np.abs(aligned_raw-oldpred).mean()),'max_absolute_raw_difference_from_python_v1':float(np.abs(aligned_raw-oldpred).max()),'source_order_equals_python':names==original_names,'native_parameters':params}
 results[method]=result;dump(dest/'result.json',result)
protected=load(OUT/'historical_protected.json')
for p,h in protected.items():check(sha(ROOT/p)==h,'history: '+p)
report={'status':'PASS','checks':len(checks),'checks_detail':checks,'historical_files_unchanged':len(protected),'native_models':{k:{f:v[f] for f in ('primary_mean_series_rmse','mean_raw_rmse','source_order_equals_python','mean_absolute_raw_difference_from_python_v1','max_absolute_raw_difference_from_python_v1')} for k,v in results.items()},'new_fits':0,'new_model_predictions':0,'watermark_calls':0}
dump(OUT/'independent_verification.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='checks_detail'},ensure_ascii=False,indent=2))
