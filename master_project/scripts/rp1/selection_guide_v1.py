"""Requirement-based numerical watermark guide: retrospective audit + frozen forward test.
No historical artifacts are modified. Forward choices never read new outcomes.
"""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import argparse,csv,json,hashlib,math,time,sys,statistics as st
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
OUT=ROOT/'reports/rp1_selection_guide_v1';RES=ROOT/'results/rp1_selection_guide_v1';CFG=ROOT/'configs/rp1/selection_guide_v1/protocol.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(v):
 if isinstance(v,np.ndarray):return clean(v.tolist())
 if isinstance(v,np.generic):return clean(v.item())
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [clean(x) for x in v]
 if isinstance(v,float) and not math.isfinite(v):return None
 return v
def write(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def emit(n,rs):
 OUT.mkdir(exist_ok=True,parents=True);keys=list(dict.fromkeys(k for r in rs for k in r))
 with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rs:w.writerow({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(list,tuple,dict)) else v for k,v in r.items()})
def seed(*s):return hashlib.sha256(json.dumps(['selection-guide-v1',*s],separators=(',',':')).encode()).digest()
def tied(v,key):
 if not v:return []
 best=min(key(x) for x in v);return [x for x in v if key(x)==best]
def summarize(rs,axes):
 by=defaultdict(list)
 for r in rs:by[tuple(r[k] for k in axes)].append(r)
 out=[]
 for k,v in sorted(by.items()):
  offered=[r for r in v if r['recommended_configurations']>0]
  out.append(dict(zip(axes,k),decision_cases=len(v),recommendation_coverage_pct=100*len(offered)/len(v),abstained_cases=len(v)-len(offered),
   conditional_requirement_failure_pct=100*st.mean(r['requirement_failure'] for r in offered) if offered else None,
   conditional_message_error_pct=100*st.mean(r['message_failure'] for r in offered) if offered else None,
   conditional_task_exceedance_pct=100*st.mean(r['task_failure'] for r in offered) if offered else None,
   conditional_constraint_failure_pct=100*st.mean(r['constraint_failure'] for r in offered) if offered else None,
   mean_ber_pct=100*st.mean(r['ber'] for r in offered) if offered else None,
   missing_eligible_candidate_cases=sum(r.get('missed_feasible',False) for r in v),
   tie_scope='uniform weight over tied configurations; descriptive expected choice, not random trials'))
 return out

def retrospective():
 a=rows(ROOT/'reports/rp1_core_findings_v1/panel_configurations.csv');by=defaultdict(list)
 for x in a:
  if x['function']=='message' and x['ber_mean']:
   r=dict(dataset=x['dataset'],group=x['condition_group'],method=x['method'],metric=x['task_metric'],ber=float(x['ber_max']),
    nrmse=float(x['nrmse_mean']),constraint=x['field_check']=='3' and x['budget_check']=='3',
    loss=max(0,float(x['loss_max'])),sources=json.loads(x['source_records']))
   by[r['group']].append(r)
 # Each metric keeps its units; no global task score. All thresholds are hypothetical.
 tol={'macro_f1':[0,.1,1],'rmse':[0,.1,1],'mhw_membership_change_fraction':[0,.001,.01],'slope_change_rmse_degrees':[0,.5,1]}
 decisions=[];chosen=[]
 for gid,v in sorted(by.items()):
  metric=v[0]['metric']
  for level in range(3):
   t=tol[metric][level];usable=lambda x:x['ber']==0 and x['constraint'] and x['loss']<=t+1e-12
   ready=[x for x in v if x['ber']==0 and x['constraint']]
   eligible=[x for x in v if usable(x)]
   policies={'guide':tied(eligible,lambda x:x['nrmse']),
    'min_nrmse':tied(v,lambda x:x['nrmse']),
    'min_ber_all_ties':tied(v,lambda x:x['ber']),
    'min_ber_then_nrmse':tied(v,lambda x:(x['ber'],x['nrmse'])),
    'recovery_constraints_then_nrmse':tied(ready,lambda x:x['nrmse'])}
   for fixed in ['QIM','HGW']:
    if any(x['method']==fixed for x in v):policies['fixed_'+fixed]=[x for x in v if x['method']==fixed]
   for policy,sel in policies.items():
    z=dict(dataset=v[0]['dataset'],condition_group=gid,metric=metric,tolerance_level=level,task_tolerance=t,policy=policy,
      recommended_methods=[x['method'] for x in sel],recommended_configurations=len(sel),available_configurations=len(v),
      feasible_configurations=len(eligible),fixed_QIM_available=any(x['method']=='QIM' for x in v),missed_feasible=bool(eligible) and not sel,
      interpretation='same-record retrospective audit, not predictive performance')
    for key,fn in [('requirement_failure',lambda x:not usable(x)),('message_failure',lambda x:x['ber']>0),('constraint_failure',lambda x:not x['constraint']),('task_failure',lambda x:x['loss']>t+1e-12),('ber',lambda x:x['ber'])]:
     z[key]=st.mean(fn(x) for x in sel) if sel else None
    decisions.append(z)
    for x in sel:chosen.append(dict(condition_group=gid,dataset=x['dataset'],tolerance_level=level,policy=policy,method=x['method'],source_records=x['sources']))
 emit('retrospective_decisions.csv',decisions);emit('retrospective_selected_sources.csv',chosen)
 emit('retrospective_summary.csv',summarize([r for r in decisions if not r['policy'].startswith('fixed_')],['tolerance_level','policy']))
 emit('retrospective_common_QIM_summary.csv',summarize([r for r in decisions if r['fixed_QIM_available']],['tolerance_level','policy']))
 emit('retrospective_by_metric.csv',summarize([r for r in decisions if not r['policy'].startswith('fixed_')],['tolerance_level','metric','policy']))
 write(OUT/'retrospective_scope.json',dict(groups=len(by),message_configurations=sum(map(len,by.values())),hypothetical_tolerances=tol,
  equal_group_weight=True,warning='guide uses the same task results being scored; zero failure is filtering by construction, not new-input success'))

SCENARIOS=[
 dict(id='F_keep',dataset='D24',operation='none',f1_loss_pp=.1,side_limit=None),
 dict(id='F_shuffle',dataset='D24',operation='shuffle_rows_keep_ids',f1_loss_pp=.1,side_limit=None),
 dict(id='F_rewrite_ids',dataset='D24',operation='rewrite_ids_keep_rows',f1_loss_pp=.1,side_limit=None),
 dict(id='S_events',dataset='D04',operation='none',mhw_fraction=.001,dhw_rmse=.01,side_limit=None),
 dict(id='S_small_side',dataset='D04',operation='none',mhw_fraction=.001,dhw_rmse=.01,side_limit=1024)]

def profiles():
 ans=[]
 for x in rows(ROOT/'reports/rp1_scenario_comparison_v1/scenario_main.csv'):
  if x['dataset'] not in ['D04','D24']:continue
  recs=[read(ROOT/p) for p in json.loads(x['source_records'])]
  p=dict(id=x['method']+'/'+x['parameter'],dataset=x['dataset'],method=x['method'],parameter=x['parameter'],
   ber=max(r['positive']['message_ber'] for r in recs),constraint=all(r['field_pass'] and r['budget_pass'] for r in recs),
   nrmse=st.mean(r['nrmse'] for r in recs),side_bytes=max(r['side_bytes'] for r in recs),source_records=json.loads(x['source_records']))
  if x['dataset']=='D24':p['f1_loss_pp']=max(0,*[r['task']['task_loss_pp'] for r in recs])
  else:
   for k in ['mhw_changed_fraction','dhw_rmse']:p[k]=max(r['task'][k] for r in recs)
  ans.append(p)
 return ans

def supported(p,operation):
 if operation=='none':return True
 if operation=='shuffle_rows_keep_ids':return p['method']=='ATBaM-adapted' and p['parameter']=='1'
 if operation=='rewrite_ids_keep_rows':return p['method']=='QIM' and p['parameter'] in ['2','10']
 return False

def profile_eligible(p,s,include_task=True,include_operation=True):
 if p['ber']!=0 or not p['constraint']:return False
 if s['side_limit'] is not None and p['side_bytes']>s['side_limit']:return False
 if include_operation and not supported(p,s['operation']):return False
 if not include_task:return True
 if s['dataset']=='D24':return p['f1_loss_pp']<=s['f1_loss_pp']+1e-12
 return p['mhw_changed_fraction']<=s['mhw_fraction']+1e-12 and p['dhw_rmse']<=s['dhw_rmse']+1e-12

def make_choices(ps):
 allchoices=[]
 for s in SCENARIOS:
  pool=[p for p in ps if p['dataset']==s['dataset']]
  guide=[p for p in pool if profile_eligible(p,s)]
  # Strong comparator knows recovery/constraints/side allowance, but not use or operation.
  ready=[p for p in pool if profile_eligible(p,s,False,False)]
  policy={'guide':tied(guide,lambda p:p['nrmse']),
   'min_nrmse':tied(pool,lambda p:p['nrmse']),
   'min_ber_all_ties':tied(pool,lambda p:p['ber']),
   'min_ber_then_nrmse':tied(pool,lambda p:(p['ber'],p['nrmse'])),
   'recovery_constraints_then_nrmse':tied(ready,lambda p:p['nrmse']),
   'fixed_QIM2':[p for p in pool if p['id']=='QIM/2'],
   'fixed_HGW_A':[p for p in pool if p['id']=='HGW/A']}
  for name,chosen in policy.items():allchoices.append(dict(scenario=s['id'],dataset=s['dataset'],policy=name,selected=[p['id'] for p in chosen],
    eligible=[p['id'] for p in guide] if name=='guide' else None,reason='historical complete recovery, constraints, side allowance, use tolerances and supported receiver operation' if name=='guide' else 'frozen simple policy'))
 return allchoices

def prepare():
 if CFG.exists():
  p=read(CFG)
  for f,h in p['frozen_sources'].items():assert sha(ROOT/f)==h,f
  return p
 from scripts.rp1 import fair_validation_v1 as f
 ps=profiles();choices=make_choices(ps)
 # Freeze decisions before loading new inputs or producing any watermark results.
 requested={d:sorted({v for r in choices if r['dataset']==d for v in r['selected']}) for d in ['D04','D24']}
 sources={ROOT/'reports/rp1_scenario_comparison_v1/scenario_main.csv',ROOT/'reports/rp1_core_findings_v1/panel_configurations.csv',Path(__file__),ROOT/'scripts/rp1/fair_validation_v1.py'}
 for p in ps:sources.update(ROOT/x for x in p['source_records'])
 sources.update((ROOT/'src/watermark').rglob('*.py'));sources.update((ROOT/'SciWaterBench/owb').glob('*.py'));sources.update((ROOT/'SciWaterBench/owb').glob('*.so'))
 sources.update(ROOT/'scripts/rp1'/n for n in ['daily_mhw_dhw_v1.py','legacy_uniform_v4.py','scientific_expansion_v3.py','prepare_covertype_v1.py'])
 protocol=dict(version='selection-guide-v1',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  scenarios=SCENARIOS,profiles=ps,choices=choices,run_union=requested,information_bits=64,credentials_per_input=1,
  receiver_evidence='existing Forest record-operation diagnostics; not predictions of all untested operations',
  rule='filter declared functionality/access/constraints/recovery/task/side/receiver conditions, then minimum mean NRMSE; preserve all exact ties; abstain on empty set',
  source_status='historical A/B outcomes known; forward choices frozen before new output',
  input_rule=dict(Forest='two 512-row sets, original validation split, excluding groups in historical canonical support/control and all fair-validation input indices; hash order, no label/performance selection',
    OISST='two disjoint 64-cell sets (16 per same four regions), excluding all fair-validation positive and other cells; 2021-01-01 to 2021-11-30 scoring, 90-day prehistory and 9-day postcontext'),
  sampling_seed='selection-guide-v1;fixed before outcomes',operation_seed=73017,
  comparison='all methods on identical selected input/key/message/budget; native coding/side info retained; one saved artifact reused for each operation and scenario',
  interpretation='small prospective same-source confirmation, not new datasets or universal independent geographic generalization; original data may have historical use elsewhere in project',
  restrictions=['no retuning after forward outcomes','no additional wrong-key trials or threshold calibration','no retraining','no robustness dataset beyond Forest','no new attack strength sweep'],
  expected_embeddings=sum(len(v)*2 for v in requested.values()),frozen_sources={str(x.relative_to(ROOT)):sha(x) for x in sorted(sources)})
 write(CFG,protocol);emit('frozen_choices.csv',choices)
 print('FROZEN',requested,'embeddings',protocol['expected_embeddings'],flush=True)
 return protocol

@lru_cache(None)
def inputs(d,part):
 p=RES/'inputs'/d/(part+'.npz')
 with np.load(p,allow_pickle=False) as a:return dict(a)

def prepare_inputs(protocol):
 from scripts.rp1 import fair_validation_v1 as f
 receipts=[]
 for d in ['D24','D04']:
  source,meta=f.source(d);excluded=set();oldpaths=list((f.OUT/'inputs'/d).glob('*.npz'))
  for p in oldpaths:
   with np.load(p,allow_pickle=False) as a:
    for k in ['indices','other_indices']:excluded.update(map(int,a[k]))
  if d=='D24':
   cc=f.forest.context(d,'validation');excluded.update(map(int,cc['idx']));excluded.update(map(int,cc['neg']))
   excluded_groups=set(map(int,source['group_ids'][sorted(excluded)]))
   pool=np.array([i for i in np.flatnonzero(source['split']==3) if int(source['group_ids'][i]) not in excluded_groups])
   # At most one row per identical-feature group, and groups disjoint across A/B.
   order=np.random.default_rng(int.from_bytes(seed(d,'input')[:8],'big')).permutation(pool)
   chosen=[];seen=set()
   for i in order:
    g=int(source['group_ids'][i])
    if g not in seen:chosen.append(int(i));seen.add(g)
    if len(chosen)==1024:break
   assert len(chosen)==1024
   blocks=[np.sort(chosen[:512]),np.sort(chosen[512:])]
  else:
   regions=source['region_id'];ids=np.arange(len(regions));blocks=[[],[]]
   for region in sorted(np.unique(regions)):
    pool=np.array([i for i in ids[regions==region] if int(i) not in excluded])
    order=np.random.default_rng(int.from_bytes(seed(d,'region',int(region))[:8],'big')).permutation(pool)
    assert len(order)>=32
    for j in range(2):blocks[j].extend(order[j*16:(j+1)*16].tolist())
   blocks=[np.sort(b) for b in blocks]
  for j,ix in enumerate(blocks):
   part='confirm_'+('A' if j==0 else 'B');p=RES/'inputs'/d/(part+'.npz');p.parent.mkdir(exist_ok=True,parents=True)
   if d=='D24':
    arrays={k:source[k][ix] for k in ['values','target','protected','row_ids','group_ids']};arrays.update(indices=ix,field_names=source['field_names'])
    receipt=dict(dataset=d,part=part,rows=len(ix),excluded_historical_indices=len(excluded),excluded_historical_groups=len(excluded_groups),group_overlap=0,
     class_counts=np.bincount(source['target'][ix]).tolist(),source=str(f.u.data_dir(d).relative_to(ROOT)/'prepared.npz'))
   else:
    dates=np.load(ROOT/'results/rp1_daily_mhw_dhw_v1/dates.npy');full=np.load(ROOT/'results/rp1_daily_mhw_dhw_v1/original_packed.npy',mmap_mode='r')
    first=np.datetime64('2021-01-01');last=np.datetime64('2021-11-30');keep=(dates>=first-np.timedelta64(90,'D'))&(dates<=last+np.timedelta64(9,'D'));dd=dates[keep]
    values=(np.asarray(full[np.ix_(np.flatnonzero(keep),ix)],float).T*meta['native_quantum'][0])[...,None]
    arrays=dict(values=values,indices=ix,dates=dd,score_mask=(dd>=first)&(dd<=last),row_ids=np.array([f'OISST/2021/cell/{i}' for i in ix]),group_ids=ix,field_names=source['field_names'])
    receipt=dict(dataset=d,part=part,rows=len(ix),excluded_historical_cells=len(excluded),cell_overlap=0,scoring_days=int(arrays['score_mask'].sum()),
     source='results/rp1_daily_mhw_dhw_v1/original_packed.npy',note='334 scoring days vs historical366; unchanged algorithms; same four regions, no new geographic extrapolation')
   assert not (set(map(int,ix))&excluded)
   if p.exists():
    with np.load(p,allow_pickle=False) as old:
     for k,v in arrays.items():np.testing.assert_array_equal(v,old[k])
   else:np.savez_compressed(p,**arrays)
   receipt.update(input_sha256=sha(p),source_sha256=sha(ROOT/receipt['source']),historical_input_sha256={str(q.relative_to(ROOT)):sha(q) for q in oldpaths},protocol_sha256=sha(CFG))
   write(p.with_suffix('.json'),receipt);receipts.append(receipt)
  assert not(set(map(int,blocks[0]))&set(map(int,blocks[1])))
 write(RES/'input_receipts.json',receipts)

@lru_cache(None)
def context(d,part):
 from scripts.rp1 import fair_validation_v1 as f
 a=inputs(d,part);rep,fit,ints,lo,hi=f.training(d);raw=a['values'];represented=rep.decode(rep.encode(raw)).astype(raw.dtype)
 inner=int(np.prod(raw.shape[1:-1])) if raw.ndim>2 else 1
 return dict(d=d,stage=part,a=a,rep=rep,fit=fit,lo=lo,hi=hi,raw=raw,x=rep.encode(raw).reshape(-1,raw.shape[-1]),represented=represented,
   shape=raw.shape,seq=raw.shape[1] if raw.ndim==3 else None,ids=np.array([f'{rid}/{j}' for rid in a['row_ids'] for j in range(inner)]),names=a['field_names'].astype(str).tolist())

@lru_cache(None)
def control(d,part):
 from scripts.rp1 import fair_validation_v1 as f
 c=context(d,part);return f.predict(c,c['raw']),f.predict(c,c['represented'])

def run_one(d,config,part):
 from scripts.rp1 import fair_validation_v1 as f
 m,value=config.rsplit('/',1);path=RES/'execution'/d/m/value/part/'record.json'
 if path.exists():
  r=read(path);assert r['protocol_sha256']==sha(CFG);return r
 c=context(d,part);obj=f.instance(m,value,c);key=seed(d,part,'key');payload=seed(d,part,'message')[:8]
 started=time.monotonic();proposal,side,diag=obj.embed(c['x'],key,payload);embed=time.monotonic()-started
 projected=c['rep'].project(proposal,c['x'],10);candidate=c['rep'].decode(projected.reshape(c['shape'])).astype(c['raw'].dtype)
 path.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(path.parent/'candidate.npz',values=candidate);write(path.parent/'side.json',side)
 with np.load(path.parent/'candidate.npz',allow_pickle=False) as z:candidate=z['values']
 y=c['rep'].encode(candidate).reshape(c['x'].shape);t=time.monotonic();pos=f.decode(obj,c,y,side,key,payload);decode_seconds=time.monotonic()-t
 # Reuse the existing task evaluator with local controls, without changing any files.
 original_control=f.control;f.control=control
 try:task,pred=f.task(c,candidate)
 finally:f.control=original_control
 np.savez_compressed(path.parent/'prediction.npz',prediction=pred)
 bound=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10));delta=candidate-c['represented']
 ops=[]
 if d=='D24':
  rng=np.random.default_rng(73017);perm=rng.permutation(len(y))
  for mode in ['shuffle_rows_keep_ids','rewrite_ids_keep_rows']:
   if mode=='shuffle_rows_keep_ids':z=y[perm];ids=c['ids'][perm]
   else:z=y;ids=np.array([f'rewritten/row/{i}' for i in range(len(y))])
   receiver=f.instance(m,value,c,ids=ids,x=z);ans=f.decode(receiver,c,z,side,key,payload)
   ops.append(dict(operation=mode,positive=ans,numeric_error_after_identity_alignment=0,task_evaluation='record-wise model; reuse task results after identity alignment'))
 r=dict(dataset=d,input=part,method=m,parameter=value,config=config,information_bits=64,coded_bits=240 if m=='QIM' else 64,
   positive=pos,operations=ops,task=task,nrmse=float(np.sqrt(np.mean((delta/c['rep'].std)**2))),modified_fraction=float(np.mean(delta!=0)),
   side_bytes=(path.parent/'side.json').stat().st_size,public_id_bytes=sum(len(i.encode()) for i in c['ids']),
   field_pass=bool(np.isfinite(candidate).all() and (candidate>=c['lo']).all() and (candidate<=c['hi']).all()),budget_pass=bool((abs(y-c['x'])<=bound+1e-9).all()),
   embed_seconds=embed,positive_decode_seconds=decode_seconds,parameters=obj.p,diagnostics=diag,
   input_sha256=sha(RES/'inputs'/d/(part+'.npz')),candidate_sha256=sha(path.parent/'candidate.npz'),side_sha256=sha(path.parent/'side.json'),prediction_sha256=sha(path.parent/'prediction.npz'),
   payload_sha256=hashlib.sha256(payload).hexdigest(),protocol_sha256=sha(CFG),execution_source_sha256=sha(Path(__file__)),new_embedding=True)
 write(path,r);print('DONE',d,config,part,'BER',pos['message_ber'],'task',task.get('task_loss_pp',task.get('mhw_changed_fraction')),'seconds',round(time.monotonic()-started,2),flush=True)
 return r

def forward():
 p=prepare();prepare_inputs(p)
 for d,configs in p['run_union'].items():
  for part in ['confirm_A','confirm_B']:
   for config in configs:run_one(d,config,part)


def outcome(r,s):
 pos=r['positive'] if s['operation']=='none' else next(x['positive'] for x in r['operations'] if x['operation']==s['operation'])
 ber=pos['message_ber'];task=r['task'];constraint=not(r['field_pass'] and r['budget_pass'])
 aux=s['side_limit'] is not None and r['side_bytes']>s['side_limit']
 taskfail=task['task_loss_pp']>s['f1_loss_pp']+1e-12 if s['dataset']=='D24' else task['mhw_changed_fraction']>s['mhw_fraction']+1e-12 or task['dhw_rmse']>s['dhw_rmse']+1e-12
 return dict(ber=ber,requirement_failure=bool(ber>0 or constraint or aux or taskfail),message_failure=ber>0,constraint_failure=constraint or aux,task_failure=taskfail)

def analyze():
 p=read(CFG);rr={};detail=[]
 for path in (RES/'execution').glob('*/*/*/*/record.json'):
  r=read(path);assert r['protocol_sha256']==sha(CFG);rr[r['dataset'],r['input'],r['config']]=r
 assert len(rr)==p['expected_embeddings'],(len(rr),p['expected_embeddings'])
 for s in p['scenarios']:
  for part in ['confirm_A','confirm_B']:
   for config in p['run_union'][s['dataset']]:
    r=rr[s['dataset'],part,config];detail.append(dict(scenario=s['id'],input=part,dataset=s['dataset'],config=config,**outcome(r,s),
     nrmse=r['nrmse'],modified_fraction=r['modified_fraction'],side_bytes=r['side_bytes'],task=r['task'],comparison_scope='evaluated union of policies; not all historical candidates'))
 emit('forward_configuration_outcomes.csv',detail)
 decisions=[]
 for c in p['choices']:
  s=next(s for s in p['scenarios'] if s['id']==c['scenario'])
  for part in ['confirm_A','confirm_B']:
   evaluated=[x for x in detail if x['scenario']==s['id'] and x['input']==part]
   sel=[outcome(rr[s['dataset'],part,config],s) for config in c['selected']]
   d=dict(scenario=s['id'],dataset=s['dataset'],input=part,policy=c['policy'],selected=c['selected'],recommended_configurations=len(sel),
    missed_feasible=not sel and any(not x['requirement_failure'] for x in evaluated),evaluated_pool=len(evaluated),
    all_historical_candidates_evaluated=len(evaluated)==len([x for x in p['profiles'] if x['dataset']==s['dataset']]))
   for key in ['requirement_failure','message_failure','constraint_failure','task_failure','ber']:d[key]=st.mean(x[key] for x in sel) if sel else None
   decisions.append(d)
 emit('forward_decisions.csv',decisions);emit('forward_summary.csv',summarize(decisions,['policy']));emit('forward_by_scenario.csv',summarize(decisions,['scenario','policy']))
 write(OUT/'execution_summary.json',dict(new_embeddings=len(rr),new_direct_decodes=len(rr),new_record_operation_decodes=sum(len(r['operations']) for r in rr.values()),
  new_training=0,new_calibration=0,new_negative_trials=0,forward_inputs=4,datasets=2,scenarios=5,scenario_input_cases=10,
  ambiguity='10 scenarios/input cases reuse4 inputs; not10 independent datasets; equal weighting of selected scenarios is illustrative only',protocol_sha256=sha(CFG)))
 print('ANALYZED',len(rr),'artifacts',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['retrospective','prepare','run','analyze']);args=parser.parse_args()
 {'retrospective':retrospective,'prepare':prepare,'run':forward,'analyze':analyze}[args.action]()
