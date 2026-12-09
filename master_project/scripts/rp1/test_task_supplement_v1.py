from pathlib import Path
import tempfile,json,hashlib
import numpy as np
from task_supplement_adapter_v1 import *
from benchmark_contract_v1 import score_information_bits,budget_metrics
from k1_utility_gate_v1 import utility_gate
O=R/'reports/rp1_task_supplement_20261116_v1';O.mkdir(exist_ok=True)
checks=[];seed=20261114;rg=np.random.default_rng(seed);key=hashlib.sha256(b'supplement-synthetic').digest();payload=hashlib.sha256(b'supplement-synthetic-message').digest()[:8]
for task,shape in [('electricity',(16,751)),('tourism',(64,52)),('mhw',(16,3653))]:
 sd=np.linspace(.5,2,shape[0]);x=(rg.normal(0,3,shape)+10)*sd[:,None];mask=np.ones(shape,bool);mask[:,3]=False
 if task=='mhw':x-=10*sd[:,None]
 p=params(x,sd,mask,.01)
 for method in METHODS:
  k=subkey(key,task);y,c,s,d=encode(method,x,sd,mask,k,payload,p)
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'x.npy';np.save(f,y);sf=Path(td)/'side.json';sf.write_text(json.dumps(s));bits=extract(method,np.load(f),sd,mask,k,p,json.loads(sf.read_text()))
  assert np.array_equal(x[~mask],y[~mask]);assert np.array_equal(x[~mask],c[~mask]);assert bits.shape==(64,)
  ck=budget_metrics(x.T,y.T,sd,list(range(len(sd))),.01,.01);assert ck['budget_pass'];ck.update(status='valid',constraints_pass=True)
  rec=score_information_bits(bits,payload);gate=utility_gate({'recovery':rec,'input_checks':ck});assert gate['eligible']==(rec['ber']==0)
  if method=='Dataset-DWT':assert np.array_equal(x[:,(shape[1]//8)*8:],y[:,(shape[1]//8)*8:]);assert np.array_equal(x,c)
  checks.append({'task':task,'method':method,'ber':rec['ber'],'budget_pass':True,'saved_independent_extraction':True,'immutable_pass':True})
# Mechanism equivalence: the WATERMILL pair flip matches native decode when native mapping is supplied.
from watermark.literature_v11 import watermill_embed,watermill_decode
x=np.arange(1024,dtype=float).reshape(1024,1);wp={'max_pairs_per_group':512,'max_bit':0,'valid_min_C':-2**40,'valid_max_C':2**40,'information_bits':64};b=np.unpackbits(np.frombuffer(payload,np.uint8))
y,_,aux,_=watermill_embed(x,key,b,wp,{'region_id':np.zeros(1024,int),'time_ids':np.array([0])},1.)
assert np.all((y-x).sum(axis=0)==0);assert np.max(abs(y-x))<=1;assert np.asarray(watermill_decode(y,key,wp,aux,1.)['bits']).shape==(64,)
# Metadata window mapping is entity-local and preserves invalid gaps and short tails.
m=np.ones((2,19),bool);m[0,2]=False;ix=layout(m);assert ix.shape==(3,8);assert all(len(set(a//19))==1 for a in ix)
rec=score_information_bits(np.full(64,-1),payload);assert rec['errors']==64 and rec['ber']==1
assert not utility_gate({'recovery':rec,'input_checks':{'status':'valid','budget_pass':True,'constraints_pass':True}})['eligible']
(O/'synthetic_checks.json').write_text(json.dumps({'status':'PASS','checks':checks,'additional_checks':['native_pairing_bounds_and_sum','entity_local_windows','erasures_count_as_errors','gate_blocks_errors'],'real_experiments':0},indent=2)+'\n');print('PASS',checks)
