"""Read-only scoring of saved ETS outputs for the manuscript; never fits or predicts."""
from pathlib import Path
import json, hashlib, shutil, copy
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];E=P/'evidence/tourism_ets_20261119';E.mkdir(exist_ok=True)
BASE=ROOT/'reports/rp1_tourism_ets_baseline_20261119_v1';UTIL=ROOT/'reports/rp1_tourism_ets_utility_20261119_v1'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
hashes={}
def freeze(src,name):
 hashes[str(src.relative_to(ROOT))]=sha(src);dest=E/name
 if dest.exists():assert sha(dest)==sha(src)
 else:shutil.copy2(src,dest)
for src,name in [(BASE/'summary.json','baseline_summary.json'),(BASE/'verification.json','baseline_verification.json'),(BASE/'scores_and_predictions.npz','baseline_predictions.npz'),(UTIL/'summary.json','utility_summary.json'),(UTIL/'results.json','results.json'),(UTIL/'verification.json','utility_verification.json'),(UTIL/'model_semantics_verification.json','model_semantics_verification.json'),(ROOT/'configs/rp1/tourism_ets_utility_v1.json','utility_config.json'),(ROOT/'configs/rp1/tourism_ets_baseline_v1.json','baseline_config.json'),(ROOT/'scripts/rp1/tourism_ets_utility_adapter_v1.R','adapter.R')]:freeze(src,name)
assert read(E/'utility_verification.json')['status']==read(E/'model_semantics_verification.json')['status']==read(E/'baseline_verification.json')['status']=='PASS'
ref=np.load(E/'baseline_predictions.npz');truth=ref['targets'];original=ref['predictions'];assert truth.shape==original.shape==(366,24)
base=float(np.sqrt(np.mean((original-truth)**2,axis=1)).mean());assert abs(base-read(E/'baseline_summary.json')['mean_rmse'])<1e-9
cfg=read(E/'utility_config.json');rows=read(E/'results.json');assert len(rows)==30
prediction_hashes=read(E/'utility_verification.json')['prediction_sha256']
for r in rows:
 for label in ['carrier','conversion']:
  v=r[label];path=ROOT/v['prediction_file'] if 'prediction_file' in v else None
  pred=original if path is None else np.load(path)
  if path:
   assert sha(path)==prediction_hashes[str(path.relative_to(ROOT))];hashes[str(path.relative_to(ROOT))]=sha(path)
  assert pred.shape==truth.shape and np.isfinite(pred).all()
  score=float(np.sqrt(np.mean((pred-truth)**2,axis=1)).mean());output=float(np.sqrt(np.mean((pred-original)**2,axis=1)).mean())
  for k,value in [('mean_rmse',score),('relative_increase_percent',100*(score/base-1)),('output_rmse',output)]:assert abs(value-v[k])<1e-9,(r['method'],r['stage'],label,k)
 for name in [r['protection']]:hashes[name]=sha(ROOT/name)
old=read(P/'evidence/comparison_20261117/fixed_alpha_matrix.json');new=copy.deepcopy(old)
alias=lambda m:'Farfoura-rowwise' if m=='Farfoura' else m
status={alias(x['method']):x for x in cfg['methods']};scores={(alias(x['method']),x['stage']):x for x in rows}
assert set(status)=={x['method'] for x in new}
for r in new:
 for st in ['S1','S2']:
  m=r['method'];gate=status[m];key='tourism_'+st
  if gate['eligible']:
   s=scores[m,st]['carrier'];r[key]={'admitted':True,'relative':s['relative_increase_percent'],'output_rmse':s['output_rmse'],'model':'ETS','source':str((UTIL/'results.json').relative_to(ROOT))}
  else:
   assert gate['ber']!=0;r[key]={'admitted':False,'model':'ETS','reason':'nonzero clean BER','source':gate['protection']}
  hashes[gate['protection']]=sha(ROOT/gate['protection'])
for a,b in zip(old,new):
 for k in a:
  if not k.startswith('tourism_'):assert a[k]==b[k]
summary={'baseline_mean_rmse':base,'seasonal_mean_rmse':read(E/'baseline_summary.json')['seasonal_rmse'],'methods_tested':20,'methods_admitted':15,'utility_conditions':30,'alpha':.01,'stages':{}}
for st in ['S1','S2']:
 vals=[r['tourism_'+st] for r in new if r['tourism_'+st]['admitted']]
 summary['stages'][st]={'admitted':len(vals),'relative_range':[min(v['relative'] for v in vals),max(v['relative'] for v in vals)],'output_rmse_range':[min(v['output_rmse'] for v in vals),max(v['output_rmse'] for v in vals)]}
pairs=[r for r in new if r['tourism_S1']['admitted'] and r['tourism_S2']['admitted']]
summary['paired']=len(pairs);summary['opposite']=sum(r['tourism_S1']['relative']*r['tourism_S2']['relative']<0 for r in pairs)
assert summary['paired']==15 and summary['opposite']==7
(E/'fixed_alpha_matrix.json').write_text(json.dumps(new,ensure_ascii=False,indent=2)+'\n')
(E/'paper_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(E/'source_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')
(E/'verification.json').write_text(json.dumps({'status':'PASS','scored_conditions':30,'series':366,'horizon':24,'prediction_arrays_verified':len([x for x in hashes if x.endswith('/predictions.npy')]),'other_dataset_values_unchanged':True,'new_fits':0,'new_predictions':0,'new_experiments':0},indent=2)+'\n')
print(json.dumps(summary,indent=2))
