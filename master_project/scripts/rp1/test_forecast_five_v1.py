from pathlib import Path
import json,tempfile,hashlib
import numpy as np
from forecast_five_adapter_v1 import *
from tourism_s2_watermark_adapter_v1 import checks,credentials
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
from tourism_s2_runtime_v1 import dump
O=R/'reports/rp1_forecast_five_20261116_v1';rg=np.random.default_rng(20261114);key,payload=credentials();rows=[]
for task in ['electricity','tourism']:
 x=10+rg.normal(0,1,(32,309));lengths=np.full(32,309) if task=='electricity' else np.linspace(67,309,32).astype(int);valid=np.arange(309)[None,:]<lengths[:,None];x[~valid]=0;sd=np.array([a[:n].std() for a,n in zip(x,lengths)]);mask=valid&(x>.05*sd[:,None]);mask[:,3]=False
 for m in METHODS:
  p=parameters(m,.01,np.zeros(32,int));y,c,s,d=encode(m,x,sd,mask,key,payload,p)
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'x.npy';np.save(f,y);bits=extract(m,np.load(f),sd,mask,key,p,json.loads(json.dumps(s)))
  ck=checks(x,y,sd,mask,.01,lengths);cc=checks(x,c,sd,mask,.01,lengths);assert ck['status']==cc['status']=='valid',(m,ck,cc)
  assert np.array_equal(y[~mask],x[~mask]);assert bits.shape==(64,);rec=score_information_bits(bits,payload);assert utility_gate({'recovery':rec,'input_checks':ck})['eligible']==(rec['ber']==0)
  rows.append({'task':task,'method':m,'ber':rec['ber'],'budget':ck['nrmse'],'immutable':True});print(rows[-1],flush=True)
  if m=='Shehab':assert np.array_equal(c,x) and d['selected_cells']<=8192
  if m in ['Sion','SDHSW']:
   win=windows(mask,16 if m=='Sion' else 2);assert np.all(win//309==(win[:,0]//309)[:,None])
 for m in METHODS:
  assert not utility_gate({'recovery':score_information_bits(np.full(64,-1),payload),'input_checks':ck})['eligible']
# Worker training body is byte-identical to previously checked worker, except runtime configuration import.
for task in ['electricity','tourism']:
 a=(R/'scripts/rp1'/('train_'+task+'_five_s2_v1.py')).read_text().replace(task+'_five_s2_v1_runtime',task+'_training_supp_v1_runtime')
 assert a==(R/'scripts/rp1'/('train_'+task+'_training_supp_v1.py')).read_text()
 dump(O/('worker_'+task+'_equivalence.json'),{'status':'PASS','source':'train_'+task+'_training_supp_v1.py','changed':'runtime config import only','GPU_smoke_reused':'reports/rp1_training_supplement_20261116_v1/preflight/'+task+'/synthetic_gpu/completed.json'})
dump(O/'preflight_checks.json',{'status':'PASS','cases':rows,'checks':['saved independent extraction','budget','ragged padding','entity-local windows','no conversion for Shehab','erasure gate','native worker body unchanged'],'real_conditions':0});print('PASS')
