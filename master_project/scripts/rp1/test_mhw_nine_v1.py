"""One fixed signed synthetic condition per method; not a real-data experiment."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,numpy as np
import mhw_nine_adapter_v1 as a
import k4_mhw_domain_v1 as m
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
O=m.ROOT/'reports/rp1_mhw_nine_20261117_v1';O.mkdir(exist_ok=True)
with (O/'synthetic_started.json').open('x') as f:json.dump({'seed':20261114,'repeats':1},f)
rng=np.random.default_rng(20261114);x=rng.uniform(-1.8,5,(64,128));x[0,0]=0;sd=np.ones(64);mask=np.ones_like(x,bool);key,payload=m.credentials();rows=[]
for method in a.METHODS:
 p=a.params(method,.01,[734503]*len(x));msg=a.payload_for(method,payload);y,c,side,diag=a.encode(method,x,sd,mask,key,msg,p)
 out=O/'synthetic'/method;out.mkdir(parents=True,exist_ok=True);np.save(out/'watermarked.npy',y);m.dump(out/'side.json',side)
 r=a.extract(method,np.load(out/'watermarked.npy'),sd,mask,key,p,m.load(out/'side.json'));score=score_information_bits(r[a.field(method)],msg);ck=m.checks(x.T,y.T,sd,.01);cc=m.checks(x.T,c.T,sd,.01)
 assert ck['budget_pass'] and ck['constraints_pass'] and cc['budget_pass'] and cc['constraints_pass'],(method,ck)
 assert np.array_equal(x, np.load(out/'watermarked.npy'))==False or method=='Shehab'
 gate=utility_gate({'recovery':score,'input_checks':ck});assert gate['eligible']==(score['ber']==0)
 rows.append({'method':method,'signed_and_zero_input':True,'save_reload_native_extraction':True,'information_bits':len(msg)*8,'ber':score['ber'],'budget':True,'gate':gate})
 print(method,score['ber'],flush=True)
m.dump(O/'synthetic_checks.json',{'status':'PASS','cases':rows,'real_experiments':0})
