"""Synthetic numerical and native-interface checks; no dataset experiments."""
from k3_reconstruction_v1 import *
from k1_utility_gate_v1 import run_if_eligible
from benchmark_contract_v1 import score_information_bits,budget_metrics
def main():
 rng=np.random.default_rng(20261114);checks_done=[]
 grid=np.arange(24).reshape(4,6);assert np.array_equal(grid.ravel(),grid.T.ravel(order='F'));checks_done.append('MATLAB/Python grid ordering')
 u,_=linalg.qr(rng.normal(size=(50,5)),mode='economic');_,_,p=linalg.qr(u.T,pivoting=True);s=p[:5];mean=rng.normal(size=50);z=rng.normal(size=(12,5));truth=z@u.T+mean
 m={'basis':u,'mean':mean,'sensors':s,'hidden':~np.isin(np.arange(50),s)};coef=coefficients(truth[:,s],m)
 assert np.max(abs(coef-z))<1e-12 and score(coef,m,truth)['rmse_C']<1e-12;checks_done.append('POD/QR unobserved reconstruction and Celsius centering')
 assert run_if_eligible({'recovery':{'information_bits':64,'errors':1,'ber':1/64}},lambda:1/0) is None;checks_done.append('nonzero BER cannot invoke utility')
 x=rng.normal(size=(4096,1));ids=['synthetic-'+str(i) for i in range(len(x))];key,payload=credentials();rows=[]
 for spec in C['methods']:
  y,cv,side,diag=encode(spec,x,ids,.01,key,payload);bits=decode(spec,y,ids,.01,key,side);r=score_information_bits(bits,payload)
  b=budget_metrics(x,y,np.ones(1),[0],.01,.01);assert b['budget_pass'] and np.isfinite(y).all()
  assert np.array_equal(restore(working(x,np.ones(1)),np.ones(1),x.shape),x)
  rows.append({'method':spec['id'],'ber':r['ber'],'budget_pass':True})
 checks_done.append('eight native adapters, 64 information bits and fixed budget')
 dump(OUT/'synthetic_tests.json',{'status':'PASS','checks':checks_done,'methods':rows,'real_experiments':0});print('SYNTHETIC PASS',flush=True)
if __name__=='__main__':main()
