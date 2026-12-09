"""Full Electricity architecture forward/export check, no parameter updates."""
from pathlib import Path
import json
import numpy as np
import mxnet as mx
import pandas as pd
from gluonts.model.deepar import DeepAREstimator
from gluonts.mx.trainer import Trainer
from gluonts.mx.util import copy_parameters,get_hybrid_forward_input_names
from gluonts.mx.batchify import batchify
from gluonts.transform import ValidationSplitSampler
from k2_dual_stream_v1 import *
R=Path(__file__).resolve().parents[2]
c=json.loads((R/'reports/rp1_k2_deepar_20261115_v4_gpu/condition/observed/resolved_estimator.json').read_text())['kwargs']
args={k:v for k,v in c.items() if k not in ('trainer','distr_output')}
e=DualStreamDeepAREstimator(trainer=Trainer(ctx=mx.cpu()),**args)
native=DeepAREstimator(trainer=Trainer(ctx=mx.cpu()),**args)
e.train_sampler=ValidationSplitSampler(min_future=168)
x=(10+np.sin(np.arange(1000)/12)).astype(np.float32)
r=training_record(x,x,pd.Timestamp('2020-01-01',freq='1H'),1000)
w=list((e.create_transformation()+e._create_instance_splitter('training'))([r],is_train=True))[0]
names=get_hybrid_forward_input_names(DualStreamTrainingNetwork)
b=batchify([{k:w[k] for k in names}],ctx=mx.cpu())
a=[b[k] for k in names]
n=native.create_training_network();d=e.create_training_network()
n.initialize(ctx=mx.cpu());d.initialize(ctx=mx.cpu());n(*a[:9]);d(*a);copy_parameters(n,d)
l1=n(*a[:9]);l2=d(*a)
errors=[float(np.max(np.abs(u.asnumpy()-v.asnumpy()))) for u,v in zip(l1,l2)]
assert max(errors)<2e-6
assert e.history_length==751 and e.prediction_length==168 and e.num_layers==2 and e.num_cells==40
out={'status':'PASS','profile':'original Electricity full architecture','history_length':e.history_length,'context':30,'horizon':168,'layers':e.num_layers,'cells':e.num_cells,'loss_max_absolute_error':max(errors),'fits':0,'synthetic_batch_size':1,'device':'cpu','default_dropout_config':e.dropout_rate,'note':'full-profile inference-mode loss equality; train-mode gradients checked in tiny deterministic profile'}
(R/'reports/rp1_forecast_adapters_20261115_v1/full_profile_check.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
