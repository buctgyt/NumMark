"""Synthetic native-interface, scaling and gate tests. No real-data experiments."""
from pathlib import Path
import json,tempfile
import numpy as np
from tourism_watermark_adapter_v1 import credentials,encode,decode,to_working,restore,checks,identities,score_information_bits
from k1_utility_gate_v1 import utility_gate
ROOT=Path(__file__).resolve().parents[2];C=json.loads((ROOT/'configs/rp1/tourism_watermark_s1_v1.json').read_text());OUT=ROOT/C['output'];OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(20261114);h=rng.uniform(500,1000,(8,512));sd=np.arange(1,9,dtype=float)
h[:,0]=0;mask=h>0.05*sd[:,None];coords=np.argwhere(mask);ids=identities(coords,['S'+str(i) for i in range(8)],0)
x=to_working(h,sd,coords);key,payload=credentials();rows=[]
with tempfile.TemporaryDirectory(dir='/tmp') as temp:
 for spec in C['methods']:
  y,control,side,diag=encode(spec,x,ids,0.01,key,payload)
  delivered=restore(h,sd,coords,y);p=Path(temp)/'history.npy';np.save(p,delivered);received=np.load(p)
  bits=decode(spec,to_working(received,sd,coords),ids,0.01,key,side)
  rec=score_information_bits(bits,payload);ck=checks(h,received,sd,mask,0.01)
  assert ck['status']=='valid',spec['id']
  assert np.array_equal(received[~mask],h[~mask])
  native=decode(spec,y,ids,0.01,key,side);assert np.array_equal(native,bits),'scale round trip altered native bits'
  rows.append({'method':spec['id'],'errors':rec['errors'],'ber':rec['ber'],'constraints':'PASS','native_output':spec['native_field']})
record={'recovery':score_information_bits(np.full(64,-1),payload),'input_checks':{'status':'valid','budget_pass':True}}
assert record['recovery']['ber']==1 and not utility_gate(record)['eligible']
record['recovery']=score_information_bits(np.unpackbits(np.frombuffer(payload,np.uint8)),payload)
record['input_checks']['budget_pass']=False;assert not utility_gate(record)['eligible']
(OUT/'synthetic_interface_tests.json').write_text(json.dumps({'status':'PASS','methods':rows,'erasure_rule':'PASS','nonzero_BER_and_budget_gate':'PASS','real_experiments':0},ensure_ascii=False,indent=2)+'\n')
print(json.dumps(rows,ensure_ascii=False))
