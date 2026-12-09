"""One fixed-RNG inference on the saved DeepAR; no training code or future truth."""
from pathlib import Path
import json,os,random,sys,time,hashlib
import numpy as np
import pandas as pd
import mxnet as mx
from gluonts.model.predictor import Predictor
from gluonts.dataset.common import ListDataset
from gluonts.dataset.field_names import FieldName
ROOT=Path(__file__).resolve().parents[2]

def predict(model_dir,train,starts,out,seed,samples=100):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 with (out/'prediction_started.json').open('x') as f:json.dump({'seed':seed,'pid':os.getpid(),'fits':0},f)
 assert mx.runtime.Features().is_enabled('CUDA') and mx.context.num_gpus()==1
 started=time.monotonic()
 predictor=Predictor.deserialize(Path(model_dir),ctx=mx.gpu(0))
 dataset=ListDataset([{FieldName.TARGET:x,FieldName.START:pd.Timestamp(t,freq='1H')} for x,t in zip(train,starts)],freq='1H')
 # Model loading may consume randomness: initialize the comparison stream after loading.
 random.seed(seed);np.random.seed(seed);mx.random.seed(seed)
 forecasts=list(predictor.predict(dataset,num_samples=samples))
 paths=np.asarray([f.samples for f in forecasts]);raw=np.asarray([f.median for f in forecasts]);point=np.round(raw)
 assert paths.shape[0]==len(train) and paths.shape[1]==samples and np.isfinite(paths).all()
 np.save(out/'samples.npy',paths);np.save(out/'raw_predictions.npy',raw);np.save(out/'predictions.npy',point)
 d={'status':'completed','device':'gpu(0)','model_fits':0,'prediction_calls':1,'seed':seed,'samples':samples,
    'series_count':len(train),'history_lengths':[len(x) for x in train],
    'model_input_sha256':hashlib.sha256(np.asarray(train,dtype=np.float32).tobytes()).hexdigest(),
    'elapsed_seconds':time.monotonic()-started,'horizon':point.shape[1],
    'future_targets_loaded':False,'point_forecast':'native median then round'}
 (out/'prediction_completed.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d))

if __name__=='__main__':
 history_path,out_path=sys.argv[1:3]
 train=np.load(ROOT/'data/rp1_k2_electricity_v1/train.npy')
 if history_path!='clean':
  history=np.load(history_path);assert history.shape==(321,751)
  train[:,-751:]=history
 metadata=json.loads((ROOT/'reports/rp1_k2_deepar_20261115_v4_gpu/condition/observed/series.json').read_text())
 starts=[row['start_timestamp'] for row in metadata]
 predict(ROOT/'reports/rp1_k2_deepar_20261115_v4_gpu/condition/observed/model',train,starts,out_path,20261114)
