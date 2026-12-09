"""Evaluate saved Farfoura v2 carrier with frozen models once; no embed/extract/fit."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
import argparse,csv,hashlib,importlib.metadata,json,platform,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from benchmark_contract_v1 import require_admission,budget_metrics
from run_k1_baselines import scores
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'configs/rp1/farfoura_utility_v1.json'
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def now():return datetime.now(timezone.utc).isoformat()
def claim(p):
 with Path(p).open('x') as f:json.dump(dict(started_utc=now(),automatic_retry=False),f)
def rows(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def inputs():
 c=read(CFG);out=ROOT/c['output'];base=ROOT/c['original_source'];source=ROOT/c['protection_source'];control=ROOT/c['conversion_source']
 require_admission(c['method'],c['dataset'],c['stage'])
 task=read(ROOT/c['task_config']);assert platform.python_version()==task['runtime']['python']
 for k,v in task['runtime']['packages'].items():assert importlib.metadata.version(k)==v,k
 br=read(source/'baseline/result.json');assert br['method']==c['method'] and br['gate_passed'] and br['recovery']['ber']==0 and br['budget']['budget_pass']
 assert read(source/'verification.json')['status']=='PASS'
 test=dict(np.load(base/'data/test.npz'));x=test['x'];y=np.load(source/'baseline/watermarked.npy');assert sha(source/'baseline/watermarked.npy')==br['watermarked_sha256']
 assert np.array_equal(np.load(source/'baseline/received_ids.npy'),np.array(['htru2/'+str(i) for i in test['row_id']]))
 sd=np.asarray(read(control/'input_checks.json')['training_std']);cols=c['mutable_indices'];q=np.asarray(br['quantum']);assert np.array_equal(q,c['alpha']*sd[cols]/10.5)
 assert budget_metrics(x,y,sd,cols,c['alpha'],c['alpha'])==br['budget']
 representation=x.copy();representation[:,cols]=np.rint(x[:,cols]/q)*q
 cr=read(control/'result.json');assert cr['representation_checks']['budget_pass'] and cr['representation_checks']['constraints_pass']
 assert np.array_equal(representation,np.load(control/'proposal.npy'))
 assert np.array_equal(test['row_id'],np.load(control/'row_ids.npy'))
 # CSV values are exactly the evaluated historical conversion input.
 converted=np.asarray([[float(v) for v in row.values()] for row in rows(control/'carrier.csv')]);assert np.array_equal(representation,converted)
 assert sha(control/'carrier.csv')==cr['representation_checks']['csv_sha256']
 selected=read(base/'selected_models.json')['selected'];raw=rows(base/'raw_predictions.csv');assert [str(i) for i in test['row_id']]==[r['row_id'] for r in raw]
 assert np.array_equal(test['y'],[int(r['true']) for r in raw])
 metrics={r['family']:r['metrics'] for r in read(base/'raw_quality.json')['results']}
 for family in c['models']:
  assert sha(base/'candidates'/selected[family]['id']/'model.joblib')==selected[family]['model_sha256']
  rr=read(control/family/'result.json');assert rr['status']=='completed' and rr['model_sha256']==selected[family]['model_sha256']
  assert sha(control/family/'paired_predictions.csv')==rr['prediction_file_sha256']
  assert rr['metrics']==next(r['metrics'] for r in cr['representation_results'] if r['family']==family)
  pr=rows(control/family/'paired_predictions.csv');assert [r['row_id'] for r in pr]==[r['row_id'] for r in raw]
  assert [int(r['true_code']) for r in pr]==test['y'].tolist()
  assert [r['original_prediction'] for r in pr]==[r[family] for r in raw]
  assert scores(test['y'],np.array([int(r[family]) for r in raw]),c['classes'])==metrics[family]
  assert scores(test['y'],np.array([int(r['candidate_prediction']) for r in pr]),c['classes'])==rr['metrics']
 return c,out,base,source,control,test,y,selected,raw,metrics

def freeze():
 c,out,base,source,control,test,y,selected,raw,metrics=inputs();out.mkdir(parents=True,exist_ok=True)
 assert not (out/'run_manifest.json').exists(),'Already frozen'
 files={}
 for p in [source/'run_manifest.json',source/'result_manifest.json',source/'delivery_manifest.json',ROOT/'reports/rp1_three_tables_20261115_v8/source_manifest.json']:
  for name,h in read(p)['files'].items():assert sha(ROOT/name)==h,name;files[name]=h
 paths=[CFG,Path(__file__),ROOT/'scripts/rp1/benchmark_contract_v1.py',ROOT/'scripts/rp1/run_k1_baselines.py',ROOT/'scripts/rp1/k1_data_adapter.py',ROOT/c['task_config'],base/'selected_models.json',base/'raw_quality.json',base/'raw_predictions.csv',base/'data/test.npz',source/'run_manifest.json',source/'result_manifest.json',source/'delivery_manifest.json']
 paths+=list(control.rglob('*.json'))+list(control.rglob('*.csv'))+list(control.glob('*.npy'))
 paths+=[base/'candidates'/v['id']/'model.joblib' for v in selected.values()]
 for p in paths:files[rel(p)]=sha(p)
 dump(out/'run_manifest.json',dict(protocol=c,files=files,frozen_utc=now(),python=platform.python_version(),new_predictions=3,new_training=0))
 print(json.dumps(dict(status='FROZEN',protected_files=len(files),new_predictions=3)))

def validate():
 c=read(CFG);out=ROOT/c['output'];m=read(out/'run_manifest.json')
 for p,h in m['files'].items():assert sha(ROOT/p)==h,p
 inputs();return len(m['files'])

def run():
 validate();c,out,base,source,control,test,y,selected,raw,metrics=inputs();claim(out/'batch_started.json');results=[]
 for family in c['models']:
  dest=out/family;dest.mkdir();claim(dest/'started.json');t=time.perf_counter()
  try:
   model_path=base/'candidates'/selected[family]['id']/'model.joblib'
   with threadpool_limits(limits=1):
    model=joblib.load(model_path);pred=model.predict(y)
   np.save(dest/'predictions.npy',pred,allow_pickle=False)
   original=np.array([int(r[family]) for r in raw]);cp=rows(control/family/'paired_predictions.csv');converted=np.array([int(r['candidate_prediction']) for r in cp])
   value=scores(test['y'],pred,c['classes']);cm=read(control/family/'result.json')['metrics'];before=metrics[family]
   with (dest/'paired_predictions.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['row_id','true_code','original_prediction','conversion_prediction','watermarked_prediction']);w.writerows(zip(test['row_id'],test['y'],original,converted,pred))
   result=dict(family=family,status='completed',model_id=selected[family]['id'],model_sha256=sha(model_path),fit_count=0,predict_count=1,metrics=value,original_metrics=before,conversion_metrics=cm,
    macro_f1_drop_pp=100*(before['macro_f1']-value['macro_f1']),accuracy_drop_pp=100*(before['accuracy']-value['accuracy']),conversion_macro_f1_drop_pp=100*(before['macro_f1']-cm['macro_f1']),conversion_accuracy_drop_pp=100*(before['accuracy']-cm['accuracy']),
    macro_f1_drop_vs_conversion_pp=100*(cm['macro_f1']-value['macro_f1']),accuracy_drop_vs_conversion_pp=100*(cm['accuracy']-value['accuracy']),prediction_changed_count=int((pred!=original).sum()),prediction_changed_vs_conversion=int((pred!=converted).sum()),conversion_reused=True,conversion_source=rel(control/family/'result.json'),predictions_sha256=sha(dest/'predictions.npy'),paired_predictions_sha256=sha(dest/'paired_predictions.csv'),seconds=time.perf_counter()-t)
   dump(dest/'result.json',result);results.append(result);print(json.dumps({k:result[k] for k in ['family','macro_f1_drop_pp','accuracy_drop_pp','prediction_changed_count']}),flush=True)
  except Exception as e:dump(dest/'exception.json',dict(error=str(e),traceback=traceback.format_exc(),automatic_retry=False));raise
 dump(out/'summary.json',dict(status='completed',method=c['method'],dataset=c['dataset'],stage=c['stage'],alpha=c['alpha'],protection_source=c['protection_source'],carrier_sha256=sha(source/'baseline/watermarked.npy'),results=results,new_utility_conditions=1,new_utility_scores=3,reused_conversion_scores=3,new_prediction_calls=3,new_training=0,new_embedding=0,new_extraction=0,new_attacks=0))
 verify()

def verify():
 count=validate();c,out,base,source,control,test,y,selected,raw,metrics=inputs();summary=read(out/'summary.json')
 for family in c['models']:
  dest=out/family;r=read(dest/'result.json');pred=np.load(dest/'predictions.npy');paired=rows(dest/'paired_predictions.csv');assert len(paired)==3580
  assert sha(dest/'predictions.npy')==r['predictions_sha256'] and sha(dest/'paired_predictions.csv')==r['paired_predictions_sha256'];count+=2
  assert [int(x['watermarked_prediction']) for x in paired]==pred.tolist();assert [x['row_id'] for x in paired]==[str(i) for i in test['row_id']];count+=2
  assert r==next(x for x in summary['results'] if x['family']==family);count+=1
  # Independent confusion-matrix arithmetic checks scores without another predict.
  cm=np.zeros((2,2),dtype=int)
  for truth,p in zip(test['y'],pred):cm[int(truth),int(p)]+=1
  f1=np.divide(2*np.diag(cm),cm.sum(0)+cm.sum(1),out=np.zeros(2),where=(cm.sum(0)+cm.sum(1))>0)
  assert cm.tolist()==r['metrics']['confusion_matrix'];assert abs(f1.mean()-r['metrics']['macro_f1'])<1e-14;assert np.trace(cm)/cm.sum()==r['metrics']['accuracy'];count+=3
  for field in ['macro_f1','accuracy']:
   assert r[field+'_drop_pp']==100*(r['original_metrics'][field]-r['metrics'][field]);assert r[field+'_drop_vs_conversion_pp']==100*(r['conversion_metrics'][field]-r['metrics'][field]);count+=2
  assert int((pred!=np.array([int(x[family]) for x in raw])).sum())==r['prediction_changed_count'];count+=1
 files={rel(p):sha(p) for f in c['models'] for p in (out/f).iterdir() if p.is_file()};files[rel(out/'summary.json')]=sha(out/'summary.json')
 dump(out/'result_manifest.json',dict(files=files));dump(out/'verification.json',dict(status='PASS',checks=count,new_scores=3,conversion_reused=3,verification_predict_calls=0,source_files_unchanged=True));print(json.dumps(read(out/'verification.json')))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','validate','run','verify'],default='validate',nargs='?');globals()[parser.parse_args().action]()
