"""Fixed synthetic tests for native-length scoring and forecast carrier mapping."""
from pathlib import Path
import json,tempfile
import numpy as np
from forecast_four_adapter_v1 import *
from tourism_s2_watermark_adapter_v1 import checks,credentials
from tourism_s2_runtime_v1 import dump,sha,verify_hashes
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate,run_if_eligible
O=R/'reports/rp1_forecast_four_20261117_v1';rng=np.random.default_rng(20261114);key,root=credentials();rows=[]
for task in ['electricity','tourism']:
 x=10+rng.normal(0,1,(24,151));lengths=np.full(24,151) if task=='electricity' else np.linspace(67,151,24).astype(int);valid=np.arange(151)[None,:]<lengths[:,None];x[~valid]=0;sd=np.array([a[:n].std() for a,n in zip(x,lengths)]);mask=valid&(x>.05*sd[:,None]);mask[:,3]=False
 for m in METHODS:
  p=parameters(m,.01,np.arange(24)*10);payload=message_for(m,root);y,c,side,diag=encode(m,x,sd,mask,key,payload,p)
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'x.npy';np.save(f,y);result=extract(m,np.load(f),sd,mask,key,p,json.loads(json.dumps(side)))
  bits=np.asarray(result[p['native_field']]);assert len(bits)==p['information_bits']==len(payload)*8
  ck=checks(x,y,sd,mask,.01,lengths);cc=checks(x,c,sd,mask,.01,lengths);assert ck['status']==cc['status']=='valid',(m,ck,cc)
  assert np.array_equal(x[~mask],y[~mask]) and np.array_equal(x[~mask],c[~mask]);assert ck['all_history_cells']==int(lengths.sum())
  rec=score_information_bits(bits,payload);assert utility_gate({'recovery':rec,'input_checks':ck})['eligible']==(rec['ber']==0)
  erasures=score_information_bits(np.full(len(bits),-1),payload);assert erasures['ber']==1 and erasures['information_bits']==len(bits)
  called=[];run_if_eligible({'recovery':erasures,'input_checks':ck},lambda:called.append(True));assert called==[]
  rows.append({'dataset':task,'method':m,'native_field':p['native_field'],'information_bits':len(bits),'ber':rec['ber'],'nrmse':ck['nrmse'],'budgets_pass':True,'saved_independent_extraction':True});print(rows[-1],flush=True)
 # No perturbation may reach storage padding or frozen cells, regardless of BER.
 bad=x.copy();bad[0,3]+=1;assert checks(x,bad,sd,mask,.01,lengths)['status']=='invalid'
for task in ['electricity','tourism']:
 new=(R/'scripts/rp1'/('train_'+task+'_four_s2_v1.py')).read_text().replace(task+'_four_s2_v1_runtime',task+'_five_s2_v1_runtime');assert new==(R/'scripts/rp1'/('train_'+task+'_five_s2_v1.py')).read_text()
 old=R/'reports/rp1_training_supplement_20261116_v1/preflight'/task/'synthetic_gpu/completed.json';done=json.loads(old.read_text());assert done['status']=='completed';verify_hashes(done['files'])
 mod=__import__(task+'_four_s2_v1_runtime');cfg=mod.load(mod.CONFIG);cfg['execution_authorized']=False
 try:mod.validate_request(cfg,O/'forbidden_job')
 except PermissionError:pass
 else:raise AssertionError('Unauthorized worker accepted')
dump(O/'preflight_checks.json',{'status':'PASS','cases':rows,'extra_checks':['native32/64 denominator','erasures gate before evaluator','immutable/padding budget','unauthorized worker blocked','new training body identical to checked prior worker','old GPU smoke results verified'],'real_conditions':0});print('PREFLIGHT_PASS')
