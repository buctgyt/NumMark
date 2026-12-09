"""Execute only the selected native author call; observation hooks save evidence."""
from pathlib import Path
import ast, datetime, hashlib, json, logging, os, random, subprocess, sys, types
ROOT = Path(__file__).resolve().parents[2]
C = json.loads((ROOT/'configs/rp1/k2_deepar_v4_gpu.json').read_text())
SRC = ROOT/C['source_root']
WORK = Path(sys.argv[1]).resolve()
MODE = sys.argv[2]
OBS = WORK/'observed'
OBS.mkdir(exist_ok=True)

def dump(name, obj):
    (OBS/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)+'\n')

import numpy as np
import pandas as pd
import mxnet as mx
import gluonts
from gluonts.core.serde import dump_json
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.trainer import Trainer
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
seed = C['protocol']['seed']
random.seed(seed); np.random.seed(seed); mx.random.seed(seed)
sys.path.insert(0, str(SRC))
source = SRC/C['source_file']
tree = ast.parse(source.read_text())
# Import definitions only. The source file also launches every archive model at top level.
selected = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef))]
module = ast.Module(body=selected)
ns = {'__name__':'author_deep_learning_native','__file__':str(source)}
exec(compile(module, str(source), 'exec'), ns)
ns['BASE_DIR'] = str(WORK)
loader = ns['loader']
filename = 'electricity_hourly_dataset.tsf' if MODE=='real' else 'synthetic_preflight.tsf'
name = 'electricity_hourly' if MODE=='real' else 'synthetic_preflight'
horizon = 168 if MODE=='real' else 8
context = 30 if MODE=='real' else 3
frame, _, _, _, _ = loader.convert_tsf_to_dataframe(str(WORK/'tsf_data'/filename),'NaN','series_value')
full = np.asarray([np.asarray(x,dtype=np.float64) for x in frame['series_value']])
truth = full[:,-horizon:]
train = full[:,:-horizon]
if MODE=='real':
    assert full.shape==(321,26304)
    assert np.array_equal(full, np.load(ROOT/'data/rp1_k2_electricity_v1/original.npy'))
np.save(OBS/'targets.npy', truth)
dump('series.json', frame[['series_name','start_timestamp']].astype(str).to_dict('records'))
dump('environment.json', {'python':sys.version,'gluonts':gluonts.__version__,'mxnet':mx.__version__,
    'numpy':np.__version__,'pandas':pd.__version__,'seed':seed,'device':'gpu(0)', 'gpu_uuid':C['resources']['gpu_uuid'], 'mxnet_build':C['resources']['device_build'],'mode':MODE})
(OBS/'pip_freeze.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
fit_calls = 0
predict_calls = 0
original_train = DeepAREstimator.train

def train_observer(self, training_data, *args, **kwargs):
    global fit_calls
    fit_calls += 1
    assert fit_calls==1
    items = list(training_data)
    assert len(items)==len(train)
    for row, target in zip(items, train):
        assert np.array_equal(row['target'], target.astype(np.float32))
    config = json.loads(dump_json(self))
    dump('resolved_estimator.json', config)
    dump('input_contract.json', {'series_count':len(items),'train_length':train.shape[1],
        'horizon':horizon,'context_length':self.context_length,'history_length':self.history_length,
        'lags_seq':self.lags_seq,'training_inputs_match_original_float32':True,
        'targets_excluded_from_training':True,'trainer_ctx':str(self.trainer.ctx),'trainer_epochs':self.trainer.epochs,
        'batches_per_epoch':self.trainer.num_batches_per_epoch,'batch_size':self.batch_size})
    dump('fit_started.json', {'at':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'fits':fit_calls})
    predictor = original_train(self, training_data, *args, **kwargs)
    model_dir = OBS/'model'; model_dir.mkdir()
    predictor.serialize(model_dir)
    dump('fit_completed.json', {'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'fits':fit_calls})
    original_predict = predictor.predict
    def predict_observer(dataset, **predict_kwargs):
        global predict_calls
        predict_calls += 1
        assert predict_calls==1
        incoming = list(dataset)
        assert len(incoming)==len(train)
        for row, target in zip(incoming, train):
            assert np.array_equal(row['target'], target.astype(np.float32))
        dump('prediction_inputs.json', {'predict_calls':predict_calls,'series_count':len(incoming),
            'lengths':sorted(set(len(row['target']) for row in incoming)),
            'future_targets_removed_by_native_backtest':True, 'kwargs':predict_kwargs})
        samples=[]; medians=[]
        for forecast in original_predict(incoming, **predict_kwargs):
            samples.append(forecast.samples.copy()); medians.append(forecast.median.copy())
            yield forecast
        np.save(OBS/'native_samples.npy',np.asarray(samples))
        np.save(OBS/'raw_median_predictions.npy',np.asarray(medians))
    predictor.predict = predict_observer
    return predictor

DeepAREstimator.train = train_observer
# Explicit device only; all real trainer defaults are preserved.
assert mx.runtime.Features().is_enabled('CUDA') and mx.context.num_gpus()==1
assert float(mx.nd.ones((1,),ctx=mx.gpu(0)).asnumpy()[0])==1.0
native_estimator = ns['DeepAREstimator']
def gpu_estimator(**kwargs):
    trainer = Trainer(ctx=mx.gpu(0), epochs=1, num_batches_per_epoch=1) if MODE=='preflight' else Trainer(ctx=mx.gpu(0))
    return native_estimator(trainer=trainer, **kwargs)
ns['DeepAREstimator'] = gpu_estimator

def checked_call(args):
    result = subprocess.call(args)
    assert result==0, ('Native R scoring failed',result)
    return result
ns['subprocess'] = types.SimpleNamespace(call=checked_call)
ns['get_deep_nn_forecasts'](name,context,filename,'deepar',horizon,True)
forecast_path = WORK/'results/fixed_horizon_forecasts'/('%s_deepar_lag_%s.txt'%(name,context))
pred = np.loadtxt(forecast_path,delimiter=',')
raw = np.load(OBS/'raw_median_predictions.npy')
assert pred.shape==truth.shape and np.isfinite(pred).all()
assert np.array_equal(pred,np.round(raw))
np.save(OBS/'predictions.npy',pred)
rmse=np.sqrt(np.mean(np.square(pred-truth),axis=1))
np.save(OBS/'rmse_per_series.npy',rmse)
dump('completed.json',{'fit_calls':fit_calls,'predict_calls':predict_calls,'mean_series_rmse':float(rmse.mean()),
    'series_count':len(train),'horizon':horizon,'mode':MODE,'source_modified':False,
    'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
print('NATIVE_PIPELINE_COMPLETED',float(rmse.mean()),flush=True)
