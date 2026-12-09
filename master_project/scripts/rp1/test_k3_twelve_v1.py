"""Single signed synthetic case per method, plus reconstruction equation check."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json,numpy as np
import k3_reconstruction_v1 as k
import k3_twelve_adapter_v1 as a
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
O=k.ROOT/'reports/rp1_k3_twelve_20261117_v1';O.mkdir(exist_ok=True)
with (O/'synthetic_started.json').open('x') as f:json.dump({'seed':20261114,'conditions':12},f)
rng=np.random.default_rng(20261114);x=rng.uniform(-2,8,(32,259));x[0,0]=0;sd=rng.uniform(.5,1.5,32);mask=np.ones_like(x,bool);weeks=np.arange(833,833+x.shape[1]);key,payload=k.credentials();rows=[]
for method in a.METHODS:
 p=a.params(method,x,sd,mask,.01,weeks);msg=a.payload_for(method,payload);y,conv,side,diag=a.encode(method,x,sd,mask,key,msg,p)
 out=O/'synthetic'/method;out.mkdir(parents=True,exist_ok=True);np.save(out/'observations.npy',y.T);k.dump(out/'side.json',side)
 native=a.extract(method,np.load(out/'observations.npy').T,sd,mask,key,p,k.load(out/'side.json'));rec=score_information_bits(native[a.field(method)],msg);checks=k.checks(x.T,y.T,sd,.01);cc=k.checks(x.T,conv.T,sd,.01)
 assert checks['budget_pass'] and checks['constraints_pass'] and cc['budget_pass'] and cc['constraints_pass'],method
 gate=utility_gate({'recovery':rec,'input_checks':checks});assert gate['eligible']==(rec['ber']==0)
 if method=='Dataset-DWT':assert np.array_equal(y[:,-3:],x[:,-3:])
 rows.append({'method':method,'ber':rec['ber'],'information_bits':len(msg)*8,'save_reload_native_output':True,'signed_and_zero_values':True,'budget_and_constraints':True,'gate':gate});print(method,rec['ber'],flush=True)
# A known linear reconstruction: observations imply coefficients [2,3].
m={'basis':np.array([[1.,0.],[0.,1.],[1.,2.]]),'sensors':np.array([0,1]),'mean':np.array([10.,20.,30.]),'hidden':np.array([False,False,True])}
obs=np.array([[12.,23.]]);coef=k.coefficients(obs,m);assert np.array_equal(coef,[[2.,3.]])
truth=np.array([[12.,23.,39.]]);score=k.score(coef,m,truth);assert score['rmse_C']==1 and score['score_cells']==1
k.dump(O/'synthetic_checks.json',{'status':'PASS','cases':rows,'fixed_reconstruction_equation':True,'unobserved_scoring_support':True,'new_real_conditions':0})
