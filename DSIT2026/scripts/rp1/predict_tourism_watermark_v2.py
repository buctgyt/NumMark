"""Frozen Tourism predictor, original full prefixes, changed final52; no targets loaded."""
from pathlib import Path
import json,hashlib,sys,random,time
from datetime import datetime
import numpy as np
import pandas as pd
import mxnet as mx
from gluonts.model.predictor import Predictor
from gluonts.dataset.common import ListDataset
R=Path(__file__).resolve().parents[2]
C=json.loads((R/'configs/rp1/tourism_watermark_s1_v1.json').read_text());O=R/C['output']
for p,h in json.loads((O/'run_manifest.json').read_text())['files'].items():
 assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
history_path,output=sys.argv[1:3];out=Path(output);out.mkdir(parents=True,exist_ok=True)
with (out/'prediction_started.json').open('x') as f:json.dump({'seed':C['seed'],'fits':0},f)
a=np.load(O/'training_inputs.npz');meta=json.loads((O/'series.json').read_text())
train=[a['values'][a['offsets'][i]:a['offsets'][i+1]].copy() for i in range(len(meta))]
if history_path!='clean':
 h=np.load(history_path);assert h.shape==(366,52) and np.isfinite(h).all()
 for i,x in enumerate(train):x[-52:]=h[i]
digest=hashlib.sha256()
for x in train:digest.update(np.asarray(x,np.float32).tobytes())
assert mx.context.num_gpus()==1 and mx.runtime.Features().is_enabled('CUDA')
predictor=Predictor.deserialize(R/C['baseline_output']/'observed/model',ctx=mx.gpu(0))
data=ListDataset([{'target':x,'start':pd.Timestamp(datetime.strptime(m['start'],'%Y-%m-%d %H-%M-%S'),freq='1M')} for x,m in zip(train,meta)],freq='1M')
random.seed(C['seed']);np.random.seed(C['seed']);mx.random.seed(C['seed'])
start=time.monotonic();forecasts=list(predictor.predict(data,num_samples=100))
samples=np.stack([f.samples for f in forecasts]);pred=np.stack([f.median for f in forecasts])
assert samples.shape==(366,100,24) and np.isfinite(samples).all()
assert np.array_equal(pred,np.sort(samples,axis=1)[:,50,:])
np.save(out/'predictions.npy',pred);np.save(out/'samples.npy',samples)
(out/'prediction_completed.json').write_text(json.dumps({'status':'completed','prediction_calls':1,'model_fits':0,'rounding':False,'seed':C['seed'],'model_input_float32_sha256':digest.hexdigest(),'elapsed_seconds':time.monotonic()-start,'targets_loaded':False},indent=2)+'\n')
