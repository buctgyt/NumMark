"""Read-only checks of frozen inputs, budgets, saved event intervals and scores."""
from k4_mhw_domain_v1 import *
from benchmark_contract_v1 import score_information_bits

def intervals(x,threshold):
 b=np.asarray(x)>np.asarray(threshold);z=np.diff(np.r_[False,b,False].astype(np.int8));starts=np.flatnonzero(z==1);ends=np.flatnonzero(z==-1)-1
 pairs=[]
 for s,e in zip(starts,ends):
  if e-s+1<5:continue
  if pairs and s-pairs[-1][1]-1<=2:pairs[-1][1]=int(e)
  else:pairs.append([int(s),int(e)])
 return pairs

def membership_check(x,arrays,events):
 # Load each compressed array once, not once per grid column.
 arrays={k:arrays[k] for k in arrays.files} if hasattr(arrays,"files") else arrays
 by={}
 for e in events:by.setdefault(e['column'],[]).append([e['start'],e['end']])
 for j in range(x.shape[1]):
  pairs=intervals(x[:,j],arrays['threshold'][:,j]);assert pairs==by.get(j,[])
  expected=np.zeros(len(x),bool)
  for s,e in pairs:expected[s:e+1]=True
  assert np.array_equal(expected,arrays['membership'][:,j])
 return x.shape[1]

def main():
 n=0
 for manifest,key in [('run_manifest.json','input_sha256'),('historical_protected.json',None)]:
  records=load(OUT/manifest);records=records[key] if key else records
  for p,h in records.items():assert sha(ROOT/p)==h,p;n+=1
 run=load(OUT/'run_summary.json');assert len(run['conditions'])==96 and run['failures']==0
 baseline={};sourcechecks=[]
 # Independent climatology calculation, with the same explicitly bounded 30-year input.
 from daily_mhw_dhw_v1 import mhw_climatology,calendar
 for r in C['regions']:
  a=inputs(r['id']);p=OUT/'baseline'/r['id'];arr=np.load(p/'arrays.npz');events=load(p/'events.json')
  n+=membership_check(a['original'],arr,events);baseline[r['id']]=arr
  dates=np.array([np.datetime64(datetime.date.fromordinal(int(t))) for t in a['tc']]);_,_,doy=calendar(a['dates'])
  ix=[0,len(a['sd'])//2,len(a['sd'])-1];seas,th=mhw_climatology(dates,a['climate'][:,ix],(1982,2011))
  delta=float(np.max(abs(arr['threshold'][:,ix]-th[doy])));assert delta<1e-10
  assert np.max(abs(arr['seasonal'][:,ix]-seas[doy]))<1e-10
  sourcechecks.append({'region':r['id'],'fixed_cells':ix,'max_threshold_delta_C':delta});n+=6
 cache=set();checks_rows=[];payload=credentials()[1]
 for rec in run['conditions']:
  region=rec['region'];a=inputs(region);spec=next(s for s in C['methods'] if s['id']==rec['method']);p=condition_path(region,spec,rec['alpha'])
  assert load(p/'result.json')==rec
  assert score_information_bits(rec['recovery']['extracted_bits'],payload)==rec['recovery'];n+=1
  y=np.load(p/'sst.npy');ck=checks(a['original'],y,a['sd'],rec['alpha']);assert ck==rec['input_checks'];n+=y.size
  # Every saved carrier is checked; native extraction already ran independently after save/reload.
  if not rec['gate']['eligible']:
   assert rec['utility'] is None and rec['conversion_utility'] is None and not (p/'utility').exists();n+=1;continue
  assert rec['recovery']['ber']==0 and ck['status']=='valid'
  arr=np.load(p/'utility/arrays.npz');base=baseline[region]
  assert np.array_equal(arr['threshold'],base['threshold']) and np.array_equal(arr['seasonal'],base['seasonal']);n+=2
  n+=membership_check(y,arr,load(p/'utility/events.json'))
  score=a['score'];ref=base['membership'][score];marked=arr['membership'][score];changed=int(np.count_nonzero(ref!=marked))
  assert changed==rec['utility']['changed_grid_days'] and rec['utility']['change_fraction']==changed/ref.size
  assert changed==rec['utility']['lost_member_days']+rec['utility']['added_member_days'];n+=3
  conv=rec['conversion_utility'];cp=ROOT/conv['source'];ca=np.load(cp/'arrays.npz')
  if str(cp) not in cache:
   if not conv['reused_original']:n+=membership_check(np.load(cp/'input.npy'),ca,load(cp/'events.json'))
   cache.add(str(cp))
  assert np.array_equal(ca['threshold'],base['threshold'])
  cd=int(np.count_nonzero(ca['membership'][score]!=ref));assert cd==conv['changed_grid_days'];n+=2
  checks_rows.append({'region':region,'method':rec['label'],'alpha':rec['alpha'],'changed_grid_days':changed,'score_grid_days':ref.size})
 # Hash the delivered result set; this is evidence, not a second experimental execution.
 evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.parts[len(OUT.parts)] in ['baseline','conditions','conversion'] and p.name not in ['lock']}
 dump(OUT/'delivery_manifest.json',{'files':evidence})
 dump(OUT/'independent_verification.json',{'status':'PASS','checks':n,'protection_conditions':96,'utility_scores':len(checks_rows),'historical_files_unchanged':len(load(OUT/'historical_protected.json')),'independent_climatology_checks':sourcechecks,'all_saved_event_intervals_independently_checked':True,'new_embedding':0,'new_training':0,'new_author_detector_runs':0,'rows':checks_rows})
 print('VERIFICATION PASS',n,flush=True)

if __name__=='__main__':main()
