"""Synthetic rule boundaries and native interfaces, never real-data repetitions."""
from k4_mhw_domain_v1 import *
from verify_k4_mhw_domain_v1 import intervals
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate

def main():
 tests=[]
 # Constant yearly reference has a finite positive threshold-seasonal difference.
 tc=np.array([datetime.date.fromisoformat(str(d)).toordinal() for d in np.arange('1982-01-01','2012-01-01',dtype='datetime64[D]')]);xc=np.array([datetime.date.fromordinal(int(v)).year-1982 for v in tc],float)/30
 t=np.array([datetime.date.fromisoformat(str(d)).toordinal() for d in np.arange('2012-01-01','2013-01-01',dtype='datetime64[D]')]);x=np.full(len(t),-1.)
 x[10:14]=10;x[30:35]=10;x[37:42]=10;x[45:50]=10;x[58:63]=10;x[:5]=10;x[-5:]=10
 m=author();r,c=detect_column(m,t,x,tc,xc);expected=[[0,4],[30,41],[45,49],[58,62],[361,365]]
 assert list(map(list,zip(r['index_start'],r['index_end'])))==expected==intervals(x,c['thresh']);tests.append('4-day rejected; 5-day accepted; gap2 joined including gap; gap3 separate; leap day and both host edges retained')
 equal=c['thresh'].copy();rr,_=detect_column(m,t,equal,tc,xc);assert rr['n_events']==0;tests.append('threshold equality is not exceedance')
 try:detect_column(m,t,np.full(len(t),np.nan),tc,xc)
 except ValueError:tests.append('nonfinite rejected before source call')
 else:raise AssertionError('missing rejection')
 assert not utility_gate({'recovery':{'information_bits':64,'errors':1,'ber':1/64},'input_checks':{'status':'valid'}})['eligible'];tests.append('nonzero BER blocks utility')
 key,payload=credentials();ids=['synthetic/'+str(i) for i in range(16384)];rng=np.random.default_rng(20261114);x=rng.uniform(8,18,(len(ids),1));rows=[]
 for spec in C['methods']:
  y,conv,side,diag=encode(spec,x,ids,.01,'synthetic',key,payload)
  # Round trip original physical units and reload, using independent receiver inputs.
  p=OUT/'synthetic'/spec['id'];p.mkdir(parents=True,exist_ok=True);np.save(p/'sst.npy',y*2);dump(p/'side.json',side)
  bits=decode(spec,np.load(p/'sst.npy')/2,ids,.01,'synthetic',key,load(p/'side.json'))
  rec=score_information_bits(bits,payload);assert abs(y-x).max()<=.01+1e-12
  rows.append({'method':spec['id'],'recovery':rec,'max_delta_normalized':float(abs(y-x).max())})
  tests.append(spec['label']+' source interface, original-unit save/reload, native output and budget')
 dump(OUT/'synthetic_tests.json',{'status':'PASS','tests':tests,'rows':rows,'real_dataset_conditions':0,'note':'Synthetic BER is recorded, not used for tuning or selecting configurations.'})
 print('SYNTHETIC PASS',len(tests))

if __name__=='__main__':main()
