"""Pinned Monash Tourism call; validate mode never calls fit or predict."""
import ast, json, sys, random, subprocess, types, hashlib
from pathlib import Path
import numpy as np
import mxnet as mx
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.trainer import Trainer
from gluonts.core.serde import dump_json
ROOT=Path(__file__).resolve().parents[2]
C=json.loads((ROOT/'configs/rp1/tourism_baseline_v1.json').read_text())
MODE=sys.argv[1]; WORK=ROOT/C['output']; OBS=WORK/'observed'
OBS.mkdir(parents=True,exist_ok=True)
def dump(name,x): (OBS/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str)+'\n')
SRC=ROOT/C['source_root']; source=SRC/'experiments/deep_learning_experiments.py'
sys.path.insert(0,str(SRC))
tree=ast.parse(source.read_text())
nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.Assign,ast.FunctionDef))]
ns={'__name__':'tourism_author_definitions','__file__':str(source)}
exec(compile(ast.Module(body=nodes),str(source),'exec'),ns)
ns['BASE_DIR']=str(WORK)
frame,freq,horizon,missing,equal=ns['loader'].convert_tsf_to_dataframe(str(WORK/'tsf_data/tourism_monthly_dataset.tsf'),'NaN','series_value')
values=[np.asarray(v,dtype=np.float64) for v in frame.series_value]
assert len(values)==366 and freq=='monthly' and horizon==24 and not missing and not equal
assert min(map(len,values))==91 and max(map(len,values))==333
assert all(np.isfinite(x).all() and len(x)>24 for x in values)
train=[v[:-24] for v in values]; truth=np.stack([v[-24:] for v in values])
# CPU construction in validate is read-only; actual fitting uses GPU only.
est=DeepAREstimator(freq='1M',context_length=15,prediction_length=24,
                   trainer=Trainer(ctx=mx.cpu() if MODE=='validate' else mx.gpu(0)))
dump('resolved_estimator_'+MODE+'.json',json.loads(dump_json(est)))
# Exercise native transform and shortest-history padding, without sampling/training.
from gluonts.dataset.common import ListDataset
from gluonts.transform import ValidationSplitSampler
shortest=int(np.argmin([len(t) for t in train]))
ds=ListDataset([{'target':train[shortest],'start':frame.iloc[shortest].start_timestamp}],freq='1M')
splitter=est._create_instance_splitter('validation')
window=list((est.create_transformation()+splitter)(ds,is_train=True))[0]
assert len(window['past_target'])==est.history_length
assert len(window['future_target'])==24
assert np.array_equal(window['future_target'],train[shortest][-24:].astype(np.float32))
assert np.isfinite(window['past_target']).all()
checks={'status':'PASS','series':366,'train_lengths':[min(map(len,train)),max(map(len,train))],
        'context_length':15,'history_length':est.history_length,'lags_seq':est.lags_seq,
        'shortest_series_training_window_padding':int(window['past_is_pad'].sum()),
        'future_targets_excluded_from_training':True,'prediction_rounding':False,
        'mode':MODE,'real_fits':0 if MODE=='validate' else 'see completion'}
dump('input_checks_'+MODE+'.json',checks)
if MODE=='validate':
    print(json.dumps(checks));sys.exit(0)
if MODE!='run' or not C['execution_authorized']:
    raise SystemExit('Real training is not authorized')
# Worker also requires the runner claim and exact frozen sources.
manifest=json.loads((WORK/'run_manifest.json').read_text())
assert (WORK/'started.json').exists()
for p,h in manifest['files'].items():
    assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
assert mx.context.num_gpus()==1 and mx.runtime.Features().is_enabled('CUDA')
seed=C['seed'];random.seed(seed);np.random.seed(seed);mx.random.seed(seed)
fit_calls=0;predict_calls=0
original_train=DeepAREstimator.train
def observe_fit(self,training_data,*args,**kwargs):
    global fit_calls
    fit_calls+=1;assert fit_calls==1
    items=list(training_data)
    assert len(items)==366
    for item,y in zip(items,train):assert np.array_equal(item['target'],y.astype(np.float32))
    dump('resolved_estimator_run.json',json.loads(dump_json(self)))
    predictor=original_train(self,items,*args,**kwargs)
    model=OBS/'model';model.mkdir();predictor.serialize(model)
    original_predict=predictor.predict
    def observe_predict(dataset,**kw):
        global predict_calls
        predict_calls+=1;assert predict_calls==1
        rows=list(dataset)
        for row,y in zip(rows,train):assert np.array_equal(row['target'],y.astype(np.float32))
        samples=[]
        for f in original_predict(rows,**kw):samples.append(f.samples.copy());yield f
        np.save(OBS/'samples.npy',np.stack(samples))
    predictor.predict=observe_predict
    return predictor
DeepAREstimator.train=observe_fit
ns['DeepAREstimator']=lambda **kw:DeepAREstimator(trainer=Trainer(ctx=mx.gpu(0)),**kw)
def checked_call(cmd):
    code=subprocess.call(cmd)
    if code:raise RuntimeError('Author R scoring failed: '+str(code))
    return code
ns['subprocess']=types.SimpleNamespace(call=checked_call)
ns['get_deep_nn_forecasts']('tourism_monthly',15,'tourism_monthly_dataset.tsf','deepar')
pred=np.loadtxt(WORK/'results/fixed_horizon_forecasts/tourism_monthly_deepar_lag_15.txt',delimiter=',')
assert pred.shape==truth.shape and np.isfinite(pred).all()
samples=np.load(OBS/'samples.npy');assert samples.shape==(366,100,24)
assert np.allclose(pred,np.sort(samples,axis=1)[:,int(np.round((samples.shape[1]-1)*.5)),:],rtol=1e-6,atol=1e-6)
rmse=np.sqrt(np.mean((pred-truth)**2,axis=1))
r_rmse=np.loadtxt(WORK/'results/fixed_horizon_errors/tourism_monthly_deepar_lag_15_rmse.txt')
assert np.allclose(rmse,r_rmse,rtol=1e-10,atol=1e-10)
seasonal=np.stack([np.tile(v[-12:],2) for v in train])
np.savez(OBS/'scores_and_predictions.npz',targets=truth,predictions=pred,rmse=rmse,
         seasonal12_predictions=seasonal,seasonal12_rmse=np.sqrt(np.mean((seasonal-truth)**2,axis=1)))
dump('completed.json',{'fit_calls':fit_calls,'predict_calls':predict_calls,'mean_series_rmse':float(rmse.mean()),
                      'seasonal12_mean_rmse':float(np.sqrt(np.mean((seasonal-truth)**2,axis=1)).mean()),'status':'completed'})
