"""Synthetic end-to-end protection/gates/cache/state tests; no real data experiment."""
from pathlib import Path
import tempfile,json
import numpy as np
from run_k2_training_v1 import C,protect_arrays,ensure_job
from k2_s2_watermark_adapter_v1 import identities,credentials,decode,to_working,checks
from k2_s2_runtime_v1 import *
from benchmark_contract_v1 import score_information_bits
P=R/'reports/rp1_k2_s2_preflight_20261116_v1';P.mkdir(exist_ok=True)
checks_done=[]
def ok(name,condition):
 if not condition:raise AssertionError(name)
 checks_done.append(name)
rng=np.random.default_rng(20261114)
x=rng.uniform(500,1000,(8,512));x[:,0]=0
sd=np.arange(1,9,dtype=float);mask=x>.05*sd[:,None];coords=np.argwhere(mask)
ids=identities(coords,['S'+str(i) for i in range(8)],0);key,message=credentials()
with tempfile.TemporaryDirectory(dir=P) as temp:
 t=Path(temp)
 for spec in C['methods']:
  y,conv,side,diag,elapsed=protect_arrays(spec,.01,x,sd,mask,ids)
  np.save(t/'train.npy',y);dump(t/'side.json',side)
  saved=np.load(t/'train.npy');bits=decode(spec,to_working(saved,sd,coords),ids,.01,key,load(t/'side.json'))
  rec={'recovery':score_information_bits(bits,message),'input_checks':checks(x,saved,sd,mask,.01)}
  ok(spec['label']+' saved native extraction gate',utility_gate(rec)['eligible'])
  ok(spec['label']+' immutable values',np.array_equal(saved[~mask],x[~mask]))
  ok(spec['label']+' conversion budget',checks(x,conv,sd,mask,.01)['status']=='valid')
 # Gate must block ALL model/control execution before requesting any carrier.
 case=t/'blocked'
 bads=[{'recovery':{'information_bits':64,'errors':1,'ber':1/64},'input_checks':{'status':'valid'}},
       {'recovery':{'information_bits':64,'errors':0,'ber':0},'input_checks':{'status':'invalid','budget_pass':False}},
       {'recovery':{'information_bits':64,'errors':0,'ber':.2},'input_checks':{'status':'valid'}}]
 for b in bads:
  dump(case/'protection.json',b)
  for role in ['conversion','watermark']:
   try:ensure_job(case,role,'unused')
   except PermissionError:checks_done.append('closed gate blocks '+role)
   else:raise AssertionError('Closed gate reached trainer')
 good={'recovery':{'information_bits':64,'errors':0,'ber':0},'input_checks':{'status':'valid','budget_pass':True}}
 np.save(case/'train.npy',x);np.save(case/'conversion.npy',x)
 good['protected_files']={str((case/n).relative_to(R)):sha(case/n) for n in ['train.npy','conversion.npy']}
 dump(case/'protection.json',good)
 for role in ['conversion','watermark']:
  got=ensure_job(case,role,array_hash(x));ok('clean identical '+role+' reuse',got['reuse']=='original' and not got['new_fit'])
 ok('float32 key ignores invisible float64 difference',array_hash(x)==array_hash(x+1e-12*(x!=0)))
 ok('float32 key includes row order',array_hash(x)!=array_hash(x[::-1]))
 job=t/'job';claim(job/'started.json',{'fits':1})
 try:claim(job/'started.json',{})
 except FileExistsError:checks_done.append('atomic claim rejects second start')
 else:raise AssertionError('Duplicate accepted')
 try:completed_job(job)
 except RuntimeError:checks_done.append('incomplete job cannot retry')
 else:raise AssertionError('Incomplete job accepted')
 np.save(job/'predictions.npy',np.zeros((2,2)))
 done={'files':{str((job/'predictions.npy').relative_to(R)):sha(job/'predictions.npy')}};dump(job/'completed.json',done)
 ok('completed job reused by saved hashes',completed_job(job)==done)
 np.save(job/'predictions.npy',np.ones((2,2)))
 try:completed_job(job)
 except ValueError:checks_done.append('tampered output cannot reuse')
 else:raise AssertionError('Tamper accepted')
 try:validate_request(C,job)
 except PermissionError:checks_done.append('worker rejects unauthorized real training')
 else:raise AssertionError('Unauthorized worker accepted')
dump(P/'pipeline_checks.json',{'status':'PASS','count':len(checks_done),'checks':checks_done,'real_experiments':0})
print('PIPELINE_CHECKS_PASS',len(checks_done))
