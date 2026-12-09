"""Read saved DeepAR outputs only; never fit or predict."""
from pathlib import Path
import json, re, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
C=json.loads((ROOT/'configs/rp1/k2_deepar_v4_gpu.json').read_text());OUT=ROOT/C['output_dir'];OBS=OUT/'condition/observed'
def load(p):return json.loads(p.read_text())
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
checks=[]
def check(test,name):
 if not test:raise AssertionError(name)
 checks.append(name)
check(load(OUT/'condition/exit.json')['exit_code']==0,'worker completed without retry')
d=load(OBS/'completed.json');check(d['fit_calls']==d['predict_calls']==1,'one real fit and one prediction call')
y=np.load(OBS/'targets.npy');original=np.load(ROOT/'data/rp1_k2_electricity_v1/targets.npy')
check(np.array_equal(y,original),'all original evaluation targets preserved')
pred=np.load(OBS/'predictions.npy');raw=np.load(OBS/'raw_median_predictions.npy');samples=np.load(OBS/'native_samples.npy')
check(pred.shape==raw.shape==y.shape==(321,168),'321 series x 168 hours')
check(samples.shape==(321,100,168),'native 100 paths per forecast')
check(np.isfinite(samples).all() and np.isfinite(pred).all(),'finite outputs')
# GluonTS 0.8.0 uses round((N-1)*q) as the order-statistic index, not np.median.
expected=np.partition(samples,50,axis=1)[:,50,:]
check(np.array_equal(expected,raw),'native GluonTS median exactly recovered from saved samples')
check(np.array_equal(np.round(raw),pred),'author integer rounding unchanged')
rmse=np.sqrt(np.square(pred-y).mean(axis=1))
check(np.array_equal(rmse,np.load(OBS/'rmse_per_series.npy')),'independent saved RMSE')
native_dir=OUT/'condition/results/fixed_horizon_errors'
native=np.loadtxt(native_dir/'electricity_hourly_deepar_lag_30_rmse.txt')
for i in range(321):check(np.isclose(rmse[i],native[i],rtol=1e-12,atol=1e-8),'native R RMSE series '+str(i))
text=(native_dir/'electricity_hourly_deepar_lag_30.txt').read_text()
native_mean=float(re.search(r'Mean RMSE: ([^\n]+)',text).group(1))
check(np.isclose(native_mean,rmse.mean(),rtol=1e-12),'native mean RMSE')
contract=load(OBS/'input_contract.json');pin=load(OBS/'prediction_inputs.json')
check(contract['training_inputs_match_original_float32'] and contract['train_length']==26136,'native train dataset uses original prefix only')
check(pin['future_targets_removed_by_native_backtest'] and pin['lengths']==[26136],'predictor receives no future ground truth')
check(contract['history_length']==751 and max(contract['lags_seq'])==721,'native seasonal lag history recorded')
check(contract['trainer_ctx']=='gpu(0)','training actually used GPU')
check(contract['trainer_epochs']==100 and contract['batches_per_epoch']==50,'native trainer budget unchanged')
check(any((OBS/'model').glob('*.params')),'serialized model parameters exist')
for rel,h in load(OUT/'run_manifest.json')['frozen_inputs'].items():check(sha(ROOT/rel)==h,'frozen '+rel)
protected=load(OUT/'historical_protected.json')
for rel,h in protected.items():check(sha(ROOT/rel)==h,'historical '+rel)
weekly=load(ROOT/'reports/rp1_k2_author_source_20261115_v2/baseline_quality.json')['best_reference_mean_rmse']
mean=float(rmse.mean());paper=C['selection']['published_scores']['DeepAR']
q={'status':'completed','implementation':'author_GluonTS_source','selected_models':['deepar'],
 'eligible_models':['deepar'],'eligibility_basis':'finite native outputs and verified implementation; paper-based model choice, not a weekly baseline gate',
 'data_valid':True,'implementation_checks':'passed','best_reference':'seasonal_168','best_reference_mean_rmse':weekly,
 'models':{'deepar':{'mean_series_rmse':mean,'beats_weekly_reference':mean<weekly,'paper_mean_rmse':paper}},
 'summary_rows':[
 {'方法':'DeepAR（当前用途模型）','结果来源':'作者源码，本轮单次运行','客户平均RMSE':mean,'后续安排':'用于水印用途评价'},
 {'方法':'周周期预测','结果来源':'复用已保存参照','客户平均RMSE':weekly,'后续安排':'只作原始表现参照'}],
 'paper_relative_difference_percent':100*(mean/paper-1),'weekly_relative_difference_percent':100*(mean/weekly-1),
 'quality_rule_origin':'paper Table 13, minimum mean RMSE; weekly comparison descriptive only',
 'watermark_experiments':False,'report':str((OUT/'电力负荷预测_DeepAR主模型.html').relative_to(ROOT))}
dump(OUT/'baseline_quality.json',q)
dump(OUT/'independent_verification.json',{'status':'PASS','checks':len(checks),'historical_files_unchanged':len(protected),
 'new_fits':0,'new_predictions':0,'details':checks})
print(json.dumps({'status':'PASS','checks':len(checks),'mean_RMSE':mean,'paper':paper,'weekly':weekly},ensure_ascii=False))
