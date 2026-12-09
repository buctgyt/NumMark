"""Finite training-use supplement on existing CoverType marked products.

Existing validation input becomes a NEW small training sample for this experiment.
Clean original calibration split is the test, never used for parameter selection.
No original split or prior result is modified. No embedding, new key, or search.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,hashlib,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'artifacts/task_model_validation_v1_deps'),str(ROOT),str(ROOT/'src')]
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,accuracy_score
from scipy.special import softmax
from scripts.rp1.utility_framework_v1 import sha,read

OUT=ROOT/'results/rp1_utility_framework_v1/training_probe'
REP=ROOT/'reports/rp1_utility_framework_v1'
DATA=ROOT/'data/derived/covertype_v1/D24'
METHODS=['QIM','HGW','NSHGW','SCPW']

def digest(a):return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()
def write(p,r):p.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def score(y,p):return dict(macro_f1=float(f1_score(y,p,labels=np.arange(7),average='macro',zero_division=0)),accuracy=float(accuracy_score(y,p)))

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 uses={n:read(ROOT/f'results/rp1_recovery_evaluation_v1/uses/D24/{n}/record.json') for n in METHODS}
 indices=np.array(uses['QIM']['input_indices']);assert len(indices)==512
 assert all(np.array_equal(indices,r['input_indices']) for r in uses.values())
 with np.load(DATA/'prepared.npz',allow_pickle=False) as z:a=dict(z)
 assert np.all(a['split'][indices]==3)
 # Calibration is a fixed disjoint test in this supplementary experiment only.
 test=np.flatnonzero((a['split']==2)&a.get('eligible',True));assert not set(indices)&set(test)
 if 'group_ids' in a:assert not set(a['group_ids'][indices])&set(a['group_ids'][test])
 y=a['target'][indices];yt=a['target'][test];assert set(y)==set(range(7))
 raw=a['values'][indices];xt=np.column_stack([a['values'][test],a['protected'][test]])
 original_model=dict(np.load(DATA/'model.npz',allow_pickle=False))
 def fixed(values):
  x=np.column_stack([values,a['protected'][indices]])
  return softmax(((x-original_model['mean'])/original_model['std'])@original_model['weight']+original_model['intercept'],axis=1).argmax(1)
 baseline_fixed=score(y,fixed(raw));majority=score(yt,np.full(len(yt),np.bincount(y).argmax()))
 protocol=dict(dataset='D24',methods=METHODS,training_rows=len(indices),test_rows=len(test),
  scope='existing 512 validation records repurposed as training inputs; NOT full-original-training update',
  test='original split=2 clean calibration records, disjoint records/groups; previously used for detection, not a new blind dataset',
  training_indices_sha256=digest(indices),test_indices_sha256=digest(test),prepared_sha256=sha(DATA/'prepared.npz'),
  labels_sha256=digest(y),test_labels_sha256=digest(yt),training_class_counts=np.bincount(y,minlength=7).tolist(),
  test_class_counts=np.bincount(yt,minlength=7).tolist(),
  model_protocols={'LR':dict(C=1,max_iter=4000,solver='lbfgs',standardization='fit per training branch',seeds=[0]),
   'ExtraTrees':dict(n_estimators=96,max_depth=24,min_samples_leaf=2,max_features='sqrt',class_weight='balanced',n_jobs=1,seeds=[173,947])},
  watermark_selection='reuse all three frozen products and native successful parameters; no task-based selection',
  control='integer-valued inputs: unchanged export equals raw; checked from stored representation statistics',
  fixed_scope='same 512 records with existing clean model; do not substitute full-validation prior scores',
  no_new_embeddings=True,no_parameter_search=True,interpretation='scenario comparison; LR gives same model family but different fitting samples; not a pure causal effect of use mode')
 pp=OUT/'protocol.json'
 if pp.exists():assert read(pp)==protocol
 else:write(pp,protocol)
 cache={};rows=[];fits=0
 def fit(values,family,seed):
  nonlocal fits
  x=np.column_stack([values,a['protected'][indices]]);h=digest(x);key=f'{family}_{seed}_{h}'
  if key in cache:return cache[key]
  p=OUT/(key+'.json');q=p.with_suffix('.npz')
  if p.exists():
   r=read(p);assert r['protocol_sha256']==sha(pp) and sha(q)==r['prediction_sha256'];cache[key]=r;return r
  start=time.monotonic()
  if family=='LR':
   scale=StandardScaler().fit(x);model=LogisticRegression(C=1,max_iter=4000,solver='lbfgs',random_state=seed)
   model.fit(scale.transform(x),y);pred=model.predict(scale.transform(xt));iteration=model.n_iter_.tolist()
   assert max(iteration)<4000,'LR did not converge'
  else:
   model=ExtraTreesClassifier(n_estimators=96,max_depth=24,min_samples_leaf=2,max_features='sqrt',class_weight='balanced',n_jobs=1,random_state=seed)
   model.fit(x,y);pred=model.predict(xt);iteration=None
  np.savez_compressed(q,prediction=pred,test_indices=test)
  r=dict(model=family,seed=seed,training_features_sha256=h,protocol_sha256=sha(pp),metrics=score(yt,pred),
         prediction_file=str(q.relative_to(ROOT)),prediction_sha256=sha(q),fit_predict_seconds=time.monotonic()-start,iterations=iteration)
  write(p,r);cache[key]=r;fits+=1;return r
 controls={(f,s):fit(raw,f,s) for f,seeds in [('LR',[0]),('ExtraTrees',[173,947])] for s in seeds}
 for n in METHODS:
  r=uses[n]
  for c in r['checks']:
   assert all(x['rmse']==0 for x in c['input_statistics'] if x['comparison']=='representation')
   p=ROOT/c['saved_product'];assert sha(p)==c['artifact_sha256']
   with np.load(p,allow_pickle=False) as z:w=z['values']
   fm=score(y,fixed(w));fixed_drop=100*(baseline_fixed['macro_f1']-fm['macro_f1'])
   for (family,seed),control in controls.items():
    fitted=fit(w,family,seed)
    rows.append(dict(dataset='D24',method=n,watermark_repeat=c['repeat'],model=family,model_seed=seed,
      training_rows=512,clean_test_rows=len(test),source_product=c['saved_product'],artifact_sha256=c['artifact_sha256'],
      fixed_macro_f1_raw=baseline_fixed['macro_f1'],fixed_macro_f1_wm=fm['macro_f1'],fixed_drop_pp=fixed_drop,
      training_macro_f1_raw=control['metrics']['macro_f1'],training_macro_f1_wm=fitted['metrics']['macro_f1'],
      training_drop_pp=100*(control['metrics']['macro_f1']-fitted['metrics']['macro_f1']),
      majority_macro_f1=majority['macro_f1'],majority_accuracy=majority['accuracy'],
      raw_accuracy=control['metrics']['accuracy'],marked_accuracy=fitted['metrics']['accuracy'],
      fit_record=str((OUT/f"{family}_{seed}_{fitted['training_features_sha256']}.json").relative_to(ROOT)),
      BER=0))
  print('training probe',n,'done',flush=True)
 df=pd.DataFrame(rows);df.to_csv(REP/'current_training_probe.csv',index=False,encoding='utf-8-sig')
 summary=dict(configurations=4,existing_products=12,task_model_fits=len(cache),new_fits_this_run=fits,
              raw_model_fits=3,paired_observations=len(rows),new_embeddings=0,parameter_searches=0,
              baseline_fixed=baseline_fixed,majority=majority,protocol=str(pp.relative_to(ROOT)),
              clean_test_rows=len(test),training_rows=512)
 write(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
