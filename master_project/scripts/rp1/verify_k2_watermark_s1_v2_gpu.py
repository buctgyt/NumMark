"""Independent saved-carrier extraction and saved-prediction scoring; no new experiment."""
from pathlib import Path
import hashlib,json
import numpy as np
from k2_watermark_adapter_v1 import credentials,decode,to_working,checks,identities,score_information_bits
from k1_utility_gate_v1 import utility_gate
ROOT=Path(__file__).resolve().parents[2];C=json.loads((ROOT/'configs/rp1/k2_watermark_s1_v2_gpu.json').read_text());OUT=ROOT/C['output']
def load(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
count=0
checks_list=[]
def check(value,label):
 global count
 if not value:raise AssertionError(label)
 count+=1;checks_list.append(label)
run=load(OUT/'run_summary.json');data=np.load(OUT/'inputs.npz');original=data['history'];sd=data['training_sd'];mask=data['mask'];coords=np.argwhere(mask)
public=load(OUT/'public_metadata.json');ids=identities(coords,public['customer_names'],25385);key,payload=credentials()
truth=np.load(ROOT/'data/rp1_k2_electricity_v1/targets.npy');train=np.load(ROOT/'data/rp1_k2_electricity_v1/train.npy')
check(np.array_equal(original,train[:,-751:]),'original history matches immutable dataset')
check(np.array_equal(sd,train.std(axis=1)),'scale uses original training period only')
check(np.array_equal(mask,(sd[:,None]>0)&(original>0.05*sd[:,None])),'common candidate mask fixed before outcomes')
check(run['planned_conditions']==24,'24 registered conditions')
check(run['model_fits']==run['attacks']==0,'no new model fitting or attacks')
cache={}
def prediction(path,history):
 p=ROOT/path
 suffix_hash=hashlib.sha256(history.astype(np.float32).tobytes()).hexdigest()
 if path in cache:
  check(cache[path][1]==suffix_hash,path+' reused input equivalence')
  return cache[path][0]
 d=load(p/'prediction_completed.json');check(d['model_fits']==0 and d['prediction_calls']==1,path+' single prediction')
 check(d['seed']==20261114 and d['samples']==100,path+' fixed native sampling')
 check(d['series_count']==321 and d['history_lengths']==[26136]*321,path+' full history preserves time features')
 full=train.copy();full[:,-751:]=history
 check(hashlib.sha256(full.astype(np.float32).tobytes()).hexdigest()==d['model_input_sha256'],path+' input digest')
 samples=np.load(p/'samples.npy');raw=np.load(p/'raw_predictions.npy');pred=np.load(p/'predictions.npy')
 check(samples.shape==(321,100,168) and np.isfinite(samples).all(),path+' native sample shape')
 check(np.array_equal(np.partition(samples,50,axis=1)[:,50,:],raw),path+' native median')
 check(np.array_equal(np.round(raw),pred),path+' author rounding')
 cache[path]=(pred,suffix_hash);return pred
clean_path=str((OUT/'clean_control').relative_to(ROOT));clean=None;mean0=None
if run['utility_eligible']:
 clean=prediction(clean_path,original);mean0=float(np.sqrt(((clean-truth)**2).mean(axis=1)).mean())
 check(np.isclose(mean0,load(OUT/'clean_control/scores.json')['mean_series_rmse'],rtol=1e-13),'clean-control RMSE')
for result in run['conditions']:
 spec=next(s for s in C['methods'] if s['id']==result['method']);alpha=result['alpha'];p=OUT/'conditions'/spec['id']/('a'+format(alpha,'g'))
 check(load(p/'result.json')==result,spec['id']+' summary equality')
 received=np.load(p/'history.npy');conv=np.load(p/'conversion.npy');side=load(p/'side.json')
 bits=decode(spec,to_working(received,sd,coords),ids,alpha,key,side);scored=score_information_bits(bits,payload)
 check(scored==result['recovery'],str(p)+' native final bits independently extracted')
 ck=checks(original,received,sd,mask,alpha)
 check(ck==result['input_checks'],str(p)+' budgets and constraints')
 check(utility_gate(result)==result['utility_gate'],str(p)+' utility gate')
 check(np.array_equal(received[~mask],original[~mask]),str(p)+' protected cells')
 if not result['utility_gate']['eligible']:
  check(result['utility'] is None and not (p/'prediction').exists(),str(p)+' failed protection skipped inference');continue
 u=result['utility']
 if u is None:
  check(result['status']=='utility_error',str(p)+' explicit inference error retained');continue
 pred=prediction(u['prediction_path'],received)
 mean=float(np.sqrt(((pred-truth)**2).mean(axis=1)).mean())
 check(np.isclose(mean,u['mean_series_rmse'],rtol=1e-13),str(p)+' mean RMSE')
 check(np.isclose(100*(mean/mean0-1),u['rmse_relative_increase_percent'],atol=1e-12),str(p)+' relative RMSE increase')
 control=prediction(u['conversion_prediction'],conv)
 control_mean=float(np.sqrt(((control-truth)**2).mean(axis=1)).mean())
 check(np.isclose(control_mean,u['conversion_mean_rmse'],rtol=1e-13),str(p)+' conversion control score')
 check(np.isclose(np.sqrt(((pred-clean)**2).mean(axis=1)).mean(),u['prediction_output_rmse'],rtol=1e-12,atol=1e-12),str(p)+' output change')
 for field,array in [('history_float32_sha256',received),('conversion_float32_sha256',conv)]:
  check(hashlib.sha256(array.astype(np.float32).tobytes()).hexdigest()==u[field],str(p)+' '+field)
check(len(run['conditions'])==run['protection_completed'],'completed protection count')
check(sum(r['utility'] is not None for r in run['conditions'])==run['utility_completed'],'completed utility count')
for p,h in load(OUT/'run_manifest.json')['input_sha256'].items():check(sha(ROOT/p)==h,'frozen '+p)
registry={r['id']:r for r in load(ROOT/'configs/rp1/benchmark_registry_v1.json')['methods']}
for row in load(OUT/'admission_snapshot.json'):check(registry[row['id']]==row,'current admission '+row['id'])
protected=load(OUT/'historical_protected.json')
for p,h in protected.items():check(sha(ROOT/p)==h,'history '+p)
result={'status':'PASS','checks':count,'conditions':len(run['conditions']),'utility_scores':run['utility_completed'],'historical_files_unchanged':len(protected),
 'new_fits':0,'new_predictions':0,'new_embeddings':0,'checks_detail':checks_list}
(OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='checks_detail'},ensure_ascii=False))
