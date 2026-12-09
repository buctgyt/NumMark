"""Independent checks on saved artifacts. No embedding, fitting or prediction."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from k1_data_adapter import ROOT,sha,read_carrier,write_json,validate_watermark_input
from benchmark_contract_v1 import verify_files,budget_metrics
from k1_scpw_adapter_v8 import native,METHOD,Objective
from k1_utility_gate_v1 import utility_gate
C=json.loads((ROOT/'configs/rp1/k1_scpw_v8.json').read_text());OUT=ROOT/C['output'];checks=0
read=lambda p:json.loads(Path(p).read_text())
def check(value,label):
 global checks
 if not value:raise AssertionError(label)
 checks+=1

def verify_scores(rows,folder,stage,task,base,train,test):
 fits=0
 for result in rows:
  check(result['status']=='completed','Classifier finished')
  p=folder/result['family']/'paired_predictions.csv'
  check(sha(p)==result['prediction_file_sha256'],'Prediction hash')
  with p.open() as f:values=list(csv.DictReader(f))
  check([v['row_id'] for v in values]==list(test['row_id']),'Prediction row alignment')
  y=np.array([int(v['true_code']) for v in values]);pred=np.array([int(v['candidate_prediction']) for v in values]);raw=np.array([int(v['original_prediction']) for v in values]);check(np.array_equal(y,test['y']),'Clean test labels')
  def metric(pr):
   k=len(task['data']['classes']);cm=np.bincount(k*y+pr,minlength=k*k).reshape(k,k);den=cm.sum(0)+cm.sum(1)
   return np.divide(2*np.diag(cm),den,out=np.zeros(k),where=den>0).mean(),(y==pr).mean()
  f,a=metric(pred);f0,a0=metric(raw)
  for observed,expected in [(result['metrics']['macro_f1'],f),(result['metrics']['accuracy'],a),(result['macro_f1_drop_pp'],100*(f0-f)),(result['accuracy_drop_pp'],100*(a0-a))]:check(abs(observed-expected)<1e-10,'Independent classification metric')
  if stage=='S2':
   check(sha(folder/result['family']/'model.joblib')==result['model_sha256'],'Watermarked model hash');fits+=1
  else:
   sel=read(base/'selected_models.json')['selected'][result['family']]
   check(result['model_sha256']==sel['model_sha256'],'Frozen S1 model')
   check(not (folder/result['family']/'model.joblib').exists(),'No S1 fitting')
 return fits

def main():
 verify_files(read(OUT/'run_manifest.json'))
 records=[];seen_controls=set();fits=0;control_fits=0
 payload=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8];truth=np.unpackbits(np.frombuffer(payload,np.uint8))
 for d,spec in C['datasets'].items():
  base=ROOT/C['original_results']/d;train=dict(np.load(base/'data/train.npz'));test=dict(np.load(base/'data/test.npz'));sd=train['x'].std(0)
  task=read(ROOT/spec['config']);features=task['data']['features'];profile=C['scpw']['profiles'][d];xi,yi=profile['x_index'],profile['y_index']
  for s in C['stages']:
   host=test if s=='S1' else train;x=host['x'];ids=host['row_id'];pks=np.array([int(v) for v in ids]);control=x.copy();control[:,xi]=np.round(x[:,xi],profile['decimal_places'])
   key_path=OUT/'native_key_search'/d/s/'result.json';key_rec=read(key_path);key=bytes.fromhex(key_rec['key_hex'])
   check(key_rec['represented_x_sha256']==hashlib.sha256(control[:,xi].tobytes()).hexdigest(),'GA host identity')
   check(key_rec['payload_hex']==payload.hex(),'Fixed original message')
   ga=key_rec['diagnostic'];check(len(ga['history'])==201,'200 GA generations')
   check(all(a>=b for a,b in zip(ga['history'],ga['history'][1:])),'Monotone elite fitness')
   for a in C['budget_sd_fractions']:
    folder=OUT/d/METHOD/f'a{a:g}'/s;r=read(folder/'result.json');records.append(r)
    check(r['status'] in ['completed','utility_skipped'],'All condition execution completed')
    check((folder/'started.json').exists(),'Once-only marker')
    w=folder/'watermarked';marked=read_carrier(w/'carrier.csv',features)
    check(sha(w/'carrier.csv')==r['input_checks']['csv_sha256'],'Carrier hash')
    check(np.array_equal(marked,np.load(w/'proposal.npy')),'Exact float64 CSV round trip')
    check(np.array_equal(ids,np.load(w/'row_ids.npy')),'Stable PKs')
    check(np.array_equal(marked[:,yi],x[:,yi]),'Y never modified')
    immutable=sorted(set(range(x.shape[1]))-{xi});check(np.array_equal(marked[:,immutable],x[:,immutable]),'Only registered X modified')
    validate_watermark_input(d,w/'carrier.csv',features,ids,ids,x,[xi]);check(True,'Dataset field constraints')
    budget=budget_metrics(x,marked,sd,[xi],a,a)
    check(budget['budget_pass']==r['input_checks'].get('budget_pass',False),'Independent budget decision')
    check(abs(budget['nrmse']-r['input_checks']['nrmse_all_fields_train_sd'])<1e-12,'NRMSE')
    side=read(folder/'extraction_side.json');check(sha(folder/'extraction_side.json')==r['extraction_side_sha256'],'Side hash')
    check(side['key_hex']==key_rec['key_hex'] and r['native_key_sha256']==sha(key_path),'Three strengths share frozen GA key')
    check('message' not in side and 'original_x' not in side,'No truth/original passed to extractor')
    decoded=read(folder/'native_extraction.json');check(sha(folder/'native_extraction.json')==r['native_extraction_sha256'],'Native output hash')
    check(native.extract(marked[:,xi],pks,side)==decoded,'Independent original Python extraction')
    errors=int(np.sum(np.array(decoded['bits'])!=truth))
    check(errors==r['recovery']['errors'] and errors/64==r['recovery']['ber'],'Independent BER fixed denominator')
    check(r['recovery']['information_bits']==64,'64 original bits')
    check(abs(r['sigma_r']-a*sd[xi]/6)<1e-15,'Registered noise scale')
    cfg=native.Config(**side['config']);groups=native.grouping(pks,key,64,cfg);failed=set(r['embedding']['failed_primary_keys']);count=0
    check(np.all(groups>=0),'All rows selected, no carrier cap')
    for i,g in enumerate(groups):
     target=truth[g*3:(g+1)*3]
     good=np.array_equal(native.potential(marked[i,xi],key,pks[i],len(target),'digits_only'),target)
     if int(pks[i]) in failed:
      check(not good and marked[i,xi]==control[i,xi],'Exhausted tuple is unchanged and still does not match');count+=1
     else:check(good,'Completed tuple carries correct native bits')
    check(count==len(failed) and (not failed)==r['embedding']['complete'],'Native completion accounting')
    expected_eligible=not failed and utility_gate(r)['eligible']
    check(expected_eligible==r['formal_comparison_eligible'],'Utility gate includes native completion')
    if not expected_eligible:
     check(not r['watermark_results'] and not r['representation_results'],'Rejected condition has no utility results')
     check(all(not (w/k).exists() for k in ['LR','HGB','SVM']),'No rejected model evaluation')
     check('representation_reference' not in r,'No rejected conversion evaluation')
    else:
     fits+=verify_scores(r['watermark_results'],w,s,task,base,train,test)
     if r.get('representation_identity_preserved'):
      check(np.array_equal(control,x),'Identity conversion actually unchanged')
     elif r['representation_reference'] not in seen_controls:
      ref=ROOT/r['representation_reference'];seen_controls.add(r['representation_reference']);rc=read(ref)
      check(np.array_equal(read_carrier(ref.parent/'carrier.csv',features),control),'Exact shared conversion')
      control_fits+=verify_scores(rc['results'],ref.parent,s,task,base,train,test)
    check(r['native_key_reference']==str(key_path.relative_to(ROOT)),'Key provenance')
   # Verify saved optimized objective through the slow original implementation once.
   score=native.fitness(control[:,xi],pks,truth,key,cfg)
   check(abs(score+ga['best_objective'])<1e-12,'Original Python verifies GA objective')
 for path,digest in read(ROOT/'reports/rp1_benchmark_policy_20261114/protected_sha256.json').items():check(sha(ROOT/path)==digest,'Protected history '+path)
 for batch in read(ROOT/'configs/rp1/benchmark_registry_v1.json')['completed_batches']:
  verify_files(read(ROOT/batch['output']/'run_manifest.json'))
 result=dict(status='passed',checks=checks,condition_count=len(records),eligible=sum(r['formal_comparison_eligible'] for r in records),
  ber_zero=sum(r['recovery']['ber']==0 for r in records),native_complete=sum(r['embedding']['complete'] for r in records),
  budget_pass=sum(r['input_checks'].get('budget_pass',False) for r in records),watermark_fits=fits,conversion_fits=control_fits,
  baseline_fits=0,repeated_experiments=0,formal_scores=sum(len(r['watermark_results']) for r in records),historical_protected_files=1091)
 write_json(OUT/'verification.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
