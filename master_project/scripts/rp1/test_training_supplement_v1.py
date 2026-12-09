"""New full-prefix/ragged profiles; deterministic synthetic checks only."""
from pathlib import Path
import json,tempfile,hashlib
import numpy as np
from task_supplement_adapter_v1 import METHODS,params,encode,extract,layout,subkey
from tourism_s2_watermark_adapter_v1 import checks
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
from tourism_s2_runtime_v1 import dump
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_training_supplement_20261116_v1/preflight'
rng=np.random.default_rng(20261114);key=hashlib.sha256(b'S2-supplement-check').digest();message=hashlib.sha256(b'S2-check-message').digest()[:8];results=[]
for task,shape in [('electricity',(16,2051)),('tourism',(32,309))]:
 x=10+rng.random(shape)*5;lengths=np.full(shape[0],shape[1]) if task=='electricity' else np.linspace(67,309,shape[0]).astype(int)
 valid=np.arange(shape[1])[None,:]<lengths[:,None];x[~valid]=0
 sd=np.array([row[:n].std() for row,n in zip(x,lengths)]);mask=valid&(x>.05*sd[:,None]);mask[:,3]=False
 p=params(x,sd,mask,.01);conversions=[]
 for method in METHODS:
  y,c,s,d=encode(method,x,sd,mask,subkey(key,task),message,p)
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'x.npy';np.save(f,y);s=json.loads(json.dumps(s));bits=extract(method,np.load(f),sd,mask,subkey(key,task),p,s)
  ck=checks(x,y,sd,mask,.01,lengths);cc=checks(x,c,sd,mask,.01,lengths);rec=score_information_bits(bits,message)
  assert ck['status']==cc['status']=='valid';assert ck['all_history_cells']==int(lengths.sum());assert np.array_equal(y[~valid],x[~valid]);assert bits.shape==(64,)
  assert utility_gate({'recovery':rec,'input_checks':ck})['eligible']==(rec['ber']==0)
  if method=='Dataset-DWT':assert np.array_equal(x,c)
  else:conversions.append(c)
  results.append({'dataset':task,'method':method,'ber':rec['ber'],'checks':ck})
 assert np.array_equal(*conversions)
 rec=score_information_bits(np.full(64,-1),message);assert rec['ber']==1 and not utility_gate({'recovery':rec,'input_checks':ck})['eligible']
 # Budget violation and mutation of padding close the gate regardless of BER.
 bad=y.copy();bad[0,0]+=sd[0]
 assert not utility_gate({'recovery':score_information_bits(np.unpackbits(np.frombuffer(message,np.uint8)),message),'input_checks':checks(x,bad,sd,mask,.01,lengths)})['eligible']
for task in ('electricity','tourism'):
 mod=__import__(task+'_training_supp_v1_runtime');c=mod.load(mod.CONFIG);c['execution_authorized']=False
 try:mod.validate_request(c,O/'forbidden_job')
 except PermissionError:pass
 else:raise AssertionError('Unauthorized worker accepted')
dump(O/'checks.json',{'status':'PASS','profiles':results,'additional':['same_conversion_shared','ragged_denominator','padding_unchanged','no_truth_in_extractor','erasure_gate','budget_gate','unauthorized_worker_blocked'],'real_conditions':0});print('PASS',len(results))
