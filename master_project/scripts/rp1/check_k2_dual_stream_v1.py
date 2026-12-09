"""Synthetic contract checks only: no real dataset import or watermark execution."""
from pathlib import Path
import json, tempfile, random
import numpy as np
import pandas as pd
import mxnet as mx
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.trainer import Trainer
from gluonts.mx.util import copy_parameters, get_hybrid_forward_input_names
from gluonts.mx.batchify import batchify
from gluonts.dataset.common import ListDataset
from gluonts.transform import ValidationSplitSampler
from gluonts.model.predictor import Predictor
from k2_dual_stream_v1 import DualStreamDeepAREstimator, DualStreamTrainingNetwork, training_record
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_forecast_adapters_20261115_v1'
OUT.mkdir(exist_ok=True)
checks=[]
def check(name, ok):
    if not ok: raise AssertionError(name)
    checks.append(name)
def equal(a,b): return np.allclose(a,b,rtol=2e-6,atol=2e-6)
random.seed(20261114);np.random.seed(20261114);mx.random.seed(20261114)
args=dict(freq='1H',prediction_length=2,context_length=3,lags_seq=[1,2],
          num_layers=1,num_cells=4,dropout_rate=0,batch_size=2,
          trainer=Trainer(ctx=mx.cpu(),epochs=1,num_batches_per_epoch=1,hybridize=True),
          train_sampler=ValidationSplitSampler(min_future=2))
e=DualStreamDeepAREstimator(**args);native_e=DeepAREstimator(**args)
y=np.arange(1,13,dtype=np.float32)
record=training_record(y,y,pd.Timestamp('2020-01-01',freq='1H'),12)
def split(rec, est=e):
    return list((est.create_transformation()+est._create_instance_splitter('training'))([rec],is_train=True))[0]
w=split(record)
check('clean and delivered past align',np.array_equal(w['past_target'],w['past_clean_target']))
check('clean and delivered future align',np.array_equal(w['future_target'],w['future_clean_target']))
short=split(training_record(y[:4],y[:4],record['start'],4))
check('shared left padding',np.array_equal(short['past_target'],short['past_clean_target']) and short['past_is_pad'].sum()>0)
check('supervision survives watermarked inputs',np.array_equal(split(training_record(y,y+.3,record['start'],12))['future_clean_target'],w['future_clean_target']))
for invalid in [dict(record,clean_target=y[:-1]),{k:v for k,v in record.items() if k!='clean_target'},dict(record,clean_target=y*np.nan)]:
    try: split(invalid)
    except ValueError: checks.append('reject malformed/missing supervision')
    else: raise AssertionError('Invalid supervision accepted')
full=np.r_[y,[1000,2000]].astype(np.float32)
a=training_record(full,full,record['start'],12)
full[-2:]=-999
b=training_record(full,full,record['start'],12)
check('held-out values absent from both streams',np.array_equal(a['target'],b['target']) and np.array_equal(a['clean_target'],b['clean_target']))
# Assert dataloader retains both streams under native batching.
data=ListDataset([record,dict(record)],freq='1H')
transformed=list(e.create_transformation()(data,is_train=True))
batch=next(iter(e.create_training_data_loader(transformed,num_batches_per_epoch=1)))
check('training loader carries clean supervision', 'past_clean_target' in batch and 'future_clean_target' in batch)
check('validation loader carries clean supervision','future_clean_target' in next(iter(e.create_validation_data_loader(transformed))))
names=get_hybrid_forward_input_names(DualStreamTrainingNetwork)
inputs=[batch[k] for k in names]
base=native_e.create_training_network();dual=e.create_training_network()
base.initialize(ctx=mx.cpu());dual.initialize(ctx=mx.cpu())
base(*inputs[:9]);dual(*inputs)
copy_parameters(base,dual)
with mx.autograd.record():
    loss_base=base(*inputs[:9]);loss_base[0].sum().backward()
with mx.autograd.record():
    loss_dual=dual(*inputs);loss_dual[0].sum().backward()
check('native forward loss equal without watermark',all(equal(x.asnumpy(),y.asnumpy()) for x,y in zip(loss_base,loss_dual)))
grad_errors=[]
for p,q in zip(base.collect_params().values(),dual.collect_params().values()):
    if p.grad_req!='null':
        grad_errors.append(float(np.max(np.abs(p.grad().asnumpy()-q.grad().asnumpy()))))
        check('native parameter gradient '+p.name,equal(p.grad().asnumpy(),q.grad().asnumpy()))
# Causal distribution: changing future input step0 affects later predictions, not itself.
def mean(inp):return dual.distribution(*inp[:9]).mean.asnumpy()
original_mean=mean(inputs)
changed=[v.copy() for v in inputs];changed[7][:,0]+=10
changed_mean=mean(changed)
check('future input cannot affect its own/earlier prediction',equal(original_mean[:,:4],changed_mean[:,:4]))
check('future teacher forcing uses delivered stream',not equal(original_mean[:,4:],changed_mean[:,4:]))
labels=[v.copy() for v in inputs];labels[-1][:]+=3
check('clean labels do not affect distribution',equal(mean(labels),original_mean))
check('clean labels determine loss',not equal(dual(*labels)[0].asnumpy(),dual(*inputs)[0].asnumpy()))
check('watermarked inputs change loss with labels fixed',not equal(dual(*changed)[0].asnumpy(),dual(*inputs)[0].asnumpy()))
dual.hybridize(); hybrid=dual(*inputs)
check('hybrid graph preserves loss',all(equal(x.asnumpy(),y.asnumpy()) for x,y in zip(hybrid,loss_base)))
# Export without any fit: verify actual inherited native prediction network and serialization.
predictor=e.create_predictor(e.create_transformation(),dual)
clean=ListDataset([{'target':y,'start':record['start']}],freq='1H')
mx.random.seed(123); f=list(predictor.predict(clean,num_samples=3))[0]
check('native predictor accepts clean input without labels',f.samples.shape==(3,2) and np.isfinite(f.samples).all())
with tempfile.TemporaryDirectory() as d:
    predictor.serialize(Path(d));loaded=Predictor.deserialize(Path(d),ctx=mx.cpu())
    mx.random.seed(123);g=list(loaded.predict(clean,num_samples=3))[0]
    check('serialized native predictor same sample output',equal(f.samples,g.samples))
# One tiny synthetic fit checks the complete estimator/trainer/export integration.
trained=e.train(ListDataset([record,dict(record)],freq='1H'))
check('one synthetic fit exports usable predictor',np.isfinite(list(trained.predict(clean,num_samples=3))[0].samples).all())
result={'status':'PASS','checks':checks,'check_count':len(checks),'max_gradient_absolute_error':max(grad_errors),'real_fits':0,'synthetic_fits':1,'synthetic_training_batches':1,'BER_experiments':0,'device':'cpu','tolerance':{'rtol':2e-6,'atol':2e-6}}
(OUT/'dual_stream_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
