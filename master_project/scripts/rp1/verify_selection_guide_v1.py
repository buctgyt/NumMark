"""Read-only verification and matched-coverage summary; never embeds or decodes."""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,sys,math,statistics as st
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_guide_v1 as g
from scripts.rp1 import fair_validation_v1 as f
OUT=g.OUT;RES=g.RES;p=g.read(g.CFG)
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-11),(a,b)
for path,h in p['frozen_sources'].items():assert g.sha(ROOT/path)==h,path
initial=g.read(g.CFG.with_name('protocol_initial.json'))
assert initial['choices']==p['choices'] and initial['run_union']==p['run_union'] and initial['scenarios']==p['scenarios']
assert p['choices']==g.make_choices(g.profiles())
historical_protocol=g.read(f.CFG)
for profile in p['profiles']:
 for source in profile['source_records']:assert g.read(ROOT/source)['protocol_sha256']==g.sha(f.CFG)
data_model_files=0
for d in ['D04','D24']:
 for name in ['prepared.npz','model.npz','metadata.json']:
  path=f.u.data_dir(d)/name;relative=str(path.relative_to(ROOT))
  assert g.sha(path)==historical_protocol['sources'][relative];data_model_files+=1
assert len(list((RES/'execution').glob('**/record.json')))==p['expected_embeddings']==24
codehash=g.sha(ROOT/'scripts/rp1/selection_guide_v1.py');paths=[];checks=0;taskchecks=0
for d in ['D04','D24']:
 a,b=g.inputs(d,'confirm_A'),g.inputs(d,'confirm_B')
 assert not set(map(int,a['group_ids']))&set(map(int,b['group_ids']))
 for part in ['confirm_A','confirm_B']:
  rec=g.read(RES/'inputs'/d/(part+'.json'));assert rec['protocol_sha256']==g.sha(g.CFG)
  assert rec['input_sha256']==g.sha(RES/'inputs'/d/(part+'.npz'))
  assert rec['source_sha256']==g.sha(ROOT/rec['source'])
  for h,sh in rec['historical_input_sha256'].items():assert g.sha(ROOT/h)==sh
  # Directly check positive/other support separation from rule-development inputs.
  new=set(map(int,g.inputs(d,part)['indices']))
  for hp in rec['historical_input_sha256']:
   with np.load(ROOT/hp,allow_pickle=False) as old:
    assert not new&set(map(int,old['indices']));assert not new&set(map(int,old['other_indices']))
  if d=='D04':
   dates=g.inputs(d,part)['dates'];sc=g.inputs(d,part)['score_mask'];assert len(dates)==433 and sc.sum()==334
   assert str(dates[sc][0])=='2021-01-01' and str(dates[sc][-1])=='2021-11-30'
  c=g.context(d,part);raw,control=g.control(d,part)
  for conf in p['run_union'][d]:
   m,v=conf.rsplit('/',1);path=RES/'execution'/d/m/v/part/'record.json';r=g.read(path);paths.append(path)
   assert r['protocol_sha256']==g.sha(g.CFG) and r['execution_source_sha256']==codehash
   assert path.stat().st_mtime>g.CFG.stat().st_mtime
   for file,key in [('candidate.npz','candidate_sha256'),('side.json','side_sha256'),('prediction.npz','prediction_sha256')]:assert g.sha(path.parent/file)==r[key]
   payload=g.seed(d,part,'message')[:8];assert hashlib.sha256(payload).hexdigest()==r['payload_sha256'];truth=np.unpackbits(np.frombuffer(payload,np.uint8))
   for pos in [r['positive']]+[z['positive'] for z in r['operations']]:same(np.mean(truth!=np.asarray(pos['bits'])),pos['message_ber']);checks+=1
   with np.load(path.parent/'candidate.npz',allow_pickle=False) as z:candidate=z['values']
   delta=candidate-c['represented'];same(np.sqrt(np.mean((delta/c['rep'].std)**2)),r['nrmse']);same(np.mean(delta!=0),r['modified_fraction'])
   bound=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))
   assert r['budget_pass']==bool((abs(c['rep'].encode(candidate).reshape(c['x'].shape)-c['x'])<=bound+1e-9).all())
   assert r['field_pass']==bool(np.isfinite(candidate).all() and (candidate>=c['lo']).all() and (candidate<=c['hi']).all())
   with np.load(path.parent/'prediction.npz',allow_pickle=False) as z:pred=z['prediction']
   if d=='D24':
    # Independent macro-F1 arithmetic over all7 classes, as frozen CoverType task.
    def f1(prob):
     labels=prob.argmax(1);target=c['a']['target'];scores=[]
     for label in range(7):
      tp=np.sum((target==label)&(labels==label));den=np.sum(target==label)+np.sum(labels==label)
      scores.append(2*tp/den if den else 0)
     return np.mean(scores)
    same(f1(pred),r['task']['marked']['macro_f1']);same(100*(f1(control)-f1(pred)),r['task']['task_loss_pp'])
   else:
    delta=pred-control[0];same(np.mean(delta[...,0]!=0),r['task']['mhw_changed_fraction']);same(np.sqrt(np.mean(delta[...,2]**2)),r['task']['dhw_rmse'])
   taskchecks+=1
# Compare all policies on exactly the8 scenario/input cases where guide recommended.
decisions=g.rows(OUT/'forward_decisions.csv');keys={(x['scenario'],x['input']) for x in decisions if x['policy']=='guide' and int(x['recommended_configurations'])>0}
matched=[x for x in decisions if (x['scenario'],x['input']) in keys]
for x in matched:
 x['recommended_configurations']=int(x['recommended_configurations']);x['missed_feasible']=x['missed_feasible']=='True'
 for k in ['requirement_failure','message_failure','constraint_failure','task_failure','ber']:x[k]=float(x[k]) if x[k] else None
summary=g.summarize(matched,['policy']);g.emit('forward_matched_coverage.csv',summary)
guide={(x['scenario'],x['input']):x for x in matched if x['policy']=='guide'};comparisons=[]
for policy in sorted({x['policy'] for x in matched}-{'guide'}):
 z=[x for x in matched if x['policy']==policy]
 comparisons.append(dict(policy=policy,matched_cases=len(z),guide_better_cases=sum(guide[x['scenario'],x['input']]['requirement_failure']<x['requirement_failure']-1e-12 for x in z),
   guide_equal_cases=sum(abs(guide[x['scenario'],x['input']]['requirement_failure']-x['requirement_failure'])<=1e-12 for x in z),
   guide_worse_cases=sum(guide[x['scenario'],x['input']]['requirement_failure']>x['requirement_failure']+1e-12 for x in z),
   mean_requirement_failure_reduction_pp=100*st.mean(x['requirement_failure']-guide[x['scenario'],x['input']]['requirement_failure'] for x in z)))
g.emit('forward_paired_comparison.csv',comparisons)
# Frozen recommendations under alternate scoring thresholds; never reselect.
sensitivity=[]
for bertol in [0,1/64]:
 for f1tol in [0,.1,1]:
  for mhw,dhw in [(0,.001),(.001,.01),(.01,.1)]:
   ds=[]
   for choice in p['choices']:
    s=dict(next(x for x in p['scenarios'] if x['id']==choice['scenario']))
    if s['id']=='S_small_side':continue # matched8 cases, no abstention advantage
    for part in ['confirm_A','confirm_B']:
     scores=[]
     for conf in choice['selected']:
      m,v=conf.rsplit('/',1);r=g.read(RES/'execution'/s['dataset']/m/v/part/'record.json')
      pos=r['positive'] if s['operation']=='none' else next(z['positive'] for z in r['operations'] if z['operation']==s['operation'])
      task=r['task'];tf=task['task_loss_pp']>f1tol+1e-12 if s['dataset']=='D24' else task['mhw_changed_fraction']>mhw+1e-12 or task['dhw_rmse']>dhw+1e-12
      scores.append(pos['message_ber']>bertol or tf or not r['budget_pass'] or not r['field_pass'])
     ds.append((choice['policy'],st.mean(scores)))
   for policy in sorted({x[0] for x in ds}):sensitivity.append(dict(ber_tolerance=bertol,f1_loss_pp=f1tol,mhw_fraction=mhw,dhw_rmse=dhw,policy=policy,
      requirement_failure_pct=100*st.mean(x[1] for x in ds if x[0]==policy),selection='frozen original choices, alternate outcome tolerances only'))
g.emit('forward_tolerance_sensitivity.csv',sensitivity)
# Explain the observed one-bit error without a second embedding or a decoder call.
from watermark.benchmark.image_payload_v2 import arnold
c=g.context('D24','confirm_B');key=g.seed('D24','confirm_B','key');payload=g.seed('D24','confirm_B','message')[:8]
path=RES/'execution/D24/ATBaM-adapted/1/confirm_B/record.json';r=g.read(path);obj=f.instance('ATBaM-adapted','1',c)
with np.load(path.parent/'candidate.npz',allow_pickle=False) as z:y=c['rep'].encode(z['values']).astype(np.int64)
x=c['x'].astype(np.int64);ii,jj,bb,kk=obj.positions(x,key);target=arnold(np.unpackbits(np.frombuffer(payload,np.uint8)),rounds=obj.p['arnold_rounds']);obs=(y[ii,jj]>>bb)&1
votes=np.zeros((64,2),int);np.add.at(votes,(kk,obs),1);badgroups=[j for j in range(64) if votes[j,int(target[j])]<votes[j,1-int(target[j])]]
assert len(badgroups)==1;bad=badgroups[0];mask=kk==bad;bounds=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))
details=[]
for row,col,bit in zip(ii[mask],jj[mask],bb[mask]):
 required=(int(x[row,col])&~(1<<int(bit))) | (int(target[bad])<<int(bit))
 details.append(dict(row_position=int(row),column=int(col),bit_position=int(bit),original_ticks=int(x[row,col]),saved_ticks=int(y[row,col]),
  required_single_bit_assignment_ticks=required,required_change_ticks=required-int(x[row,col]),allowed_change_ticks=float(bounds[col])))
g.write(OUT/'atbam_one_bit_diagnosis.json',dict(source_record=str(path.relative_to(ROOT)),ber=r['positive']['message_ber'],
 encoded_message_group=bad,votes=votes[bad],selected_numeric_cells=int(mask.sum()),cells=details,
 explanation='saved input read only; compare required bit assignment against allowed field perturbation; no new embedding or decoding'))
# Verify the read-only user interface against frozen choices, including abstention.
from scripts.rp1.select_watermark_v1 import select
for scenario in p['scenarios']:
 req=g.read(ROOT/'configs/rp1/selection_guide_v1/examples'/(scenario['id']+'.json'))
 response=select(req)
 expected=next(x['selected'] for x in p['choices'] if x['scenario']==scenario['id'] and x['policy']=='guide')
 assert response['recommendations']==expected
assert select(dict(dataset='D24',function='message',unknown_constraint=True))['status']=='unsupported_requirements'
req=g.read(ROOT/'configs/rp1/selection_guide_v1/examples/F_keep.json');req['maximum_total_auxiliary_bytes']=1000
assert select(req)['status']=='insufficient_evidence'
diagnosis=[]
for part in ['confirm_A','confirm_B']:
 c=g.context('D24',part);_,clean=g.control('D24',part);truth=c['a']['target'];a=clean.argmax(1)
 for conf in ['ATBaM-adapted/1','QIM/2']:
  m,v=conf.rsplit('/',1);folder=RES/'execution/D24'/m/v/part
  with np.load(folder/'prediction.npz',allow_pickle=False) as z:b=z['prediction'].argmax(1)
  rec=g.read(folder/'record.json')
  diagnosis.append(dict(input=part,config=conf,class_counts=np.bincount(truth,minlength=7).tolist(),changed_predictions=int((a!=b).sum()),
    original_accuracy=float((a==truth).mean()),marked_accuracy=float((b==truth).mean()),macro_f1_change_pp=-rec['task']['task_loss_pp'],
    changed_truth_labels=truth[a!=b].tolist(),original_labels=a[a!=b].tolist(),marked_labels=b[a!=b].tolist(),source_record=str((folder/'record.json').relative_to(ROOT))))
g.emit('classification_change_diagnosis.csv',diagnosis)
result=dict(passed=True,frozen_choices_unchanged=True,source_hashes_verified=len(p['frozen_sources']),new_artifacts_checked=len(paths),
 ber_values_recomputed=checks,task_values_recomputed=taskchecks,input_pairs_disjoint=True,protocol_precedes_all_outcomes=True,selector_scenarios_checked=5,unsupported_constraint_checks=2,historical_data_model_files_unchanged=data_model_files,
 qualification='prospective same-source confirmation, not independent dataset/geographic generalization',new_embeddings_during_verification=0,new_decoder_calls_during_verification=0)
g.write(OUT/'verification.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
