"""Descriptive synthesis of frozen RP1 panels. No embedding/detection/training.
Exploratory (prior results known); preserves failures, units, and matched panels.
"""
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
import csv, json, hashlib, math, statistics as st
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'reports/rp1_full_comparison_audit_v1'
OUT=ROOT/'reports/rp1_core_findings_v1'
SOURCES={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def track(p):
 p=ROOT/p;SOURCES[str(p.relative_to(ROOT))]=sha(p);return p
def read(p):return json.loads(track(p).read_text())
def rows(p):return list(csv.DictReader(track(p).open(encoding='utf-8-sig')))
def dump(name,x): (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def emit(name,rs):
 keys=list(dict.fromkeys(k for r in rs for k in r))
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rs:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-12),(a,b)
def stats(a):
 a=list(a);return dict(n=len(a),min=min(a),median=st.median(a),max=max(a)) if a else dict(n=0)
def eligible(x,ber=0,checks=False):return float(x['ber_max'])<=ber and x['field_check']=='3' and x['budget_check']=='3' and (not checks or x['saved_correctness_all']=='True')
def run():
 OUT.mkdir(exist_ok=True)
 dump('analysis_scope.json',dict(status='exploratory synthesis; not preregistered; prior results known',
  base='76 multimethod input panels; include every configuration and failure',
  comparison='within-panel only; native coding/message patterns and parameter search may differ',
  recovery='worst saved-credential BER; zero required only in complete-message scenario',
  task='signed F1 degradation in percentage points; signed relative RMSE degradation in percent; scientific changes in original units',
  sensitivity='report numeric cutoffs explicitly, not domain usability thresholds',
  inference='no p values, no independence claim for pairs or credentials, no cross-task mean score',
  resources='actual modified cells / numeric cells in processed input; side JSON bytes exclude other receiver information',
  restrictions=['no new embedding','no detector calls','no training','no attacks','no source changes']))
 a=rows(BASE/'all_combinations.csv');groups=rows(BASE/'comparison_groups.csv');records=rows(BASE/'primary_records.csv')
 ids={x['condition_group'] for x in groups if int(x['combinations'])>1}
 b=[x.copy() for x in a if x['condition_group'] in ids]
 rr=defaultdict(list)
 for x in records:rr[x['dataset'],x['method']].append(x)
 enriched=[];modrecovered=0;bitchecked=0
 for x in b:
  mods=[];aux=[]
  for old in rr[x['dataset'],x['method']]:
   p=old['source_record'];r=read(p);assert SOURCES[p]==old['source_sha256']
   n=old['actual_modified_cells'];den=old['allowed_support_cells'];origin='prior_verified_record'
   if not n or not den:
    n=r.get('actual_modified_cells',r.get('changed_cells',r.get('changed_scalar_cells')))
    den=r.get('input_cells',r.get('support_cells'))
    if den is None and r.get('support_shape'):den=math.prod(r['support_shape'])
    origin='recovered_raw_record';modrecovered+=n is not None and den is not None
   frac=float(n)/float(den) if n is not None and n!='' and den is not None and den!='' and float(den)>0 else None
   if frac is not None: assert 0<=frac<=1;mods.append(frac)
   aux.append(float(old['auxiliary_bytes']))
   pos=r.get('positive',{})
   if r.get('payload_hex') and pos.get('bits') is not None:
    truth=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8))[:int(old['information_bits'])]
    bits=np.asarray(pos['bits'])
    if len(bits)==len(truth) and len(bits):close(np.mean(bits!=truth),old['ber']);bitchecked+=1
   enriched.append(dict(dataset=x['dataset'],method=x['method'],repeat=old['repeat'],source_record=p,
    actual_modified_cells=n,numeric_support_cells=den,actual_modified_fraction=frac,denominator_source=origin,
    auxiliary_json_bytes=old['auxiliary_bytes'],source_sha256=old['source_sha256']))
  x['modified_fraction_mean']=st.mean(mods) if len(mods)==3 else None
  x['auxiliary_json_bytes_mean']=st.mean(aux)
 emit('panel_configurations.csv',b);emit('modification_records.csv',enriched)
 msg=[x for x in b if x['ber_mean']!=''];by=defaultdict(list)
 for x in msg:by[x['condition_group']].append(x)
 gate=[]
 for ber in [0,1/64,.05,.1]:
  for checks in [False,True]:
   for gid,v in sorted(by.items()):
    ok=[x for x in v if eligible(x,ber,checks)]
    mm=min(float(x['nrmse_mean']) for x in v);mins=[x for x in v if abs(float(x['nrmse_mean'])-mm)<=1e-15]
    gate.append(dict(condition_group=gid,dataset=v[0]['dataset'],ber_max_tolerance=ber,include_saved_checks=checks,
      configurations=len(v),eligible_methods=[x['method'] for x in ok],min_nrmse_methods=[x['method'] for x in mins],
      min_nrmse_mean=mm,minimum_ineligible_despite_alternative=bool(ok) and not any(eligible(x,ber,checks) for x in mins),
      min_nrmse_ber_max=[float(x['ber_max']) for x in mins],min_nrmse_constraints=[(x['field_check'],x['budget_check']) for x in mins]))
 emit('recovery_condition_sensitivity.csv',gate)
 class_sens=[]
 for tol in [0,.01,.1,1]:
  z=[x for x in msg if x['task_metric']=='macro_f1' and max(abs(float(t)) for t in json.loads(x['loss_values']))<=tol+1e-12]
  bad=[x for x in z if not eligible(x)]
  class_sens.append(dict(absolute_f1_pp_tolerance=tol,configurations=len(z),message_error_configurations=sum(float(x['ber_max'])>0 for x in z),
     incomplete_message_datasets=sorted({x['dataset'] for x in z if float(x['ber_max'])>0}),ineligible_including_constraints=len(bad)))
 emit('classification_sensitivity.csv',class_sens)
 # All method pairs, including failures; no selection based on significance.
 pairs=[]
 for gid,v in sorted(by.items()):
  for u,w in combinations(sorted(v,key=lambda x:x['method']),2):
   low,high=sorted((u,w),key=lambda x:float(x['nrmse_mean']))
   pairs.append(dict(condition_group=gid,dataset=u['dataset'],dataset_name=u['dataset_name'],task_metric=u['task_metric'],loss_unit=u['loss_unit'],
    method_a=u['method'],method_b=w['method'],both_recovery_and_constraints=eligible(u) and eligible(w),both_saved_checks=u['saved_correctness_all']==w['saved_correctness_all']=='True',
    ber_a=u['ber_mean'],ber_b=w['ber_mean'],nrmse_a=u['nrmse_mean'],nrmse_b=w['nrmse_mean'],
    modification_a=u['modified_fraction_mean'],modification_b=w['modified_fraction_mean'],auxiliary_json_bytes_a=u['auxiliary_json_bytes_mean'],auxiliary_json_bytes_b=w['auxiliary_json_bytes_mean'],
    loss_a=u['loss_mean'],loss_b=w['loss_mean'],coded_bits_a=u['coded_bits'],coded_bits_b=w['coded_bits'],
    lower_nrmse_method=low['method'],higher_nrmse_method=high['method'],nrmse_ratio=float(high['nrmse_mean'])/float(low['nrmse_mean']) if float(low['nrmse_mean'])>0 else None,
    lower_nrmse_extra_loss=float(low['loss_mean'])-float(high['loss_mean']),
    lower_nrmse_extra_abs_change=abs(float(low['loss_mean']))-abs(float(high['loss_mean']))))
 emit('message_pair_comparisons.csv',pairs)
 reverse=[]
 cutoffs={'macro_f1':[0,.01,.1,1],'rmse':[0,.001,.01,.1],'mhw_membership_change_fraction':[0,1e-6,1e-5,1e-4],'slope_change_rmse_degrees':[0,.01,.1,1]}
 for metric,cuts in cutoffs.items():
  for ratio in [1,1.1,2]:
   for checks in [False,True]:
    z=[r for r in pairs if r['task_metric']==metric and r['both_recovery_and_constraints'] and (not checks or r['both_saved_checks']) and r['nrmse_ratio'] is not None and r['nrmse_ratio']>ratio]
    for t in cuts:
     zz=[r for r in z if r['lower_nrmse_extra_loss']>max(t,1e-10)]
     reverse.append(dict(task_metric=metric,nrmse_ratio_above=ratio,minimum_task_loss_difference=t,include_saved_checks=checks,
       compared_pairs=len(z),opposite_pairs=len(zz),datasets=sorted({r['dataset'] for r in zz}),condition_groups=len({r['condition_group'] for r in zz}),
       maximum_opposite_difference=max((r['lower_nrmse_extra_loss'] for r in zz),default=0),note='overlapping descriptive pairs, not independent samples'))
 emit('proxy_sensitivity.csv',reverse)
 profiles=[]
 for aa,bb in [('HGW','QIM'),('NSHGW','QIM'),('HGW','SCPW'),('NSHGW','SCPW')]:
  z=[]
  for gid,v in sorted(by.items()):
   d={x['method']:x for x in v}
   if aa not in d or bb not in d:continue
   u,w=d[aa],d[bb];z.append((u,w))
  for subset in ['all','both_complete','both_complete_and_saved_checks']:
   zz=[(u,w) for u,w in z if subset=='all' or (eligible(u) and eligible(w) and (subset!='both_complete_and_saved_checks' or u['saved_correctness_all']==w['saved_correctness_all']=='True'))]
   profiles.append(dict(method_a=aa,method_b=bb,subset=subset,datasets=[u['dataset'] for u,w in zz],
     datasets_count=len(zz),nrmse_ratio_b_over_a=stats(float(w['nrmse_mean'])/float(u['nrmse_mean']) for u,w in zz),
     modification_ratio_b_over_a=stats(w['modified_fraction_mean']/u['modified_fraction_mean'] for u,w in zz if u['modified_fraction_mean'] and w['modified_fraction_mean'] is not None),
     aux_bytes_a=stats(u['auxiliary_json_bytes_mean'] for u,w in zz),aux_bytes_b=stats(w['auxiliary_json_bytes_mean'] for u,w in zz),
     a_lower_nrmse=sum(float(u['nrmse_mean'])<float(w['nrmse_mean']) for u,w in zz),
     a_lower_signed_task_loss=sum(float(u['loss_mean'])<float(w['loss_mean'])-1e-12 for u,w in zz),
     a_equal_signed_task_loss=sum(abs(float(u['loss_mean'])-float(w['loss_mean']))<=1e-12 for u,w in zz)))
 dump('resource_profiles.json',profiles)
 # Necessary scientific check: recompute selected DEM errors from saved output arrays.
 basepath='results/rp1_dem_benchmark_v1/baselines/validation/terrain.npz'
 br=read('results/rp1_dem_benchmark_v1/baselines/validation/record.json');bp=track(basepath);assert sha(bp)==br['terrain_sha256']
 with np.load(bp,allow_pickle=False) as z:slope=z['slope']
 terrain=[]
 for x in b:
  if x['dataset']!='D25' or x['method'] not in ['Gort2017-adapted','GAHSW','HGW','NSHGW']:continue
  for p in json.loads(x['source_records']):
   r=read(p);tp=track(Path(p).parent/'terrain.npz');assert sha(tp)==r['artifacts']['terrain.npz']
   with np.load(tp,allow_pickle=False) as z:delta=z['candidate_slope']-slope;mask=z['dependent_mask']
   for scope,d in [('all_interior',delta),('changed_input_stencil',delta[mask])]:
    val=float(np.sqrt(np.mean(d*d)));close(val,r['task'][scope]['slope_degrees']['rmse'])
    terrain.append(dict(dataset='D25',method=x['method'],repeat=r['repeat'],scope=scope,scored_positions=d.size,slope_change_rmse_degrees=val,
     source_record=p,source_array=str(tp.relative_to(ROOT)),original_array=basepath))
 emit('terrain_recalculation.csv',terrain)
 # Re-read all existing representative records; verify chosen science and budget values.
 representative=[];stages=[]
 for old in rows(ROOT/'reports/rp1_scenario_comparison_v1/scenario_main.csv'):
  for p in json.loads(old['source_records']):
   r=read(p);suffix=r['stage'][-1]
   close(r['positive']['message_ber'],old['ber_'+suffix]);close(r['nrmse'],old['nrmse_'+suffix])
   tp=track(Path(p).parent/'candidate.npz');assert sha(tp)==r['candidate_sha256']
   for k in ['mhw_changed_cell_days','mhw_changed_fraction','mhw_category_changed','dhw_rmse','task_loss_pp']:
    if k in r['task']:close(r['task'][k],old[k+'_'+suffix])
   representative.append(dict(dataset=r['dataset'],input=r['stage'],method=r['method'],parameter=r['value'],ber=r['positive']['message_ber'],
      nrmse=r['nrmse'],modified_fraction=r['changed_fraction'],side_json_bytes=r['side_bytes'],public_id_bytes=r['public_id_bytes'],
      task=r['task'],source_record=p))
   stages.append(dict(dataset=r['dataset'],input=r['stage'],method=r['method'],parameter=r['value'],
      proposal_ber=r['native_proposal_detection']['message_ber'],rounded_ber=r['rounded_unbounded_detection']['message_ber'],saved_ber=r['positive']['message_ber'],
      proposal_violation_cells=r['proposal_violation_cells'],projection_changed_cells=r['budget_projection_changed_cells'],source_record=p))
 emit('representative_rechecked.csv',representative);emit('budget_stages_rechecked.csv',stages)
 diag=read('results/rp1_scenario_comparison_v1/receiver_diagnostics.json');decoded=[]
 track('scripts/rp1/fair_validation_v1.py')
 for kind,arr in [('record_operations',diag['record_operations']),('alignment',diag['oracle'])]:
  for old in arr:
   r=read(old['source_record'])
   # Reconstruct the saved experiment message only; no embedding or decoding.
   payload=hashlib.sha256(json.dumps(['fair-validation-v1',r['dataset'],r['stage'],r['credential'],'message'],separators=(',',':')).encode()).digest()[:8]
   assert hashlib.sha256(payload).hexdigest()==r['payload_sha256']
   truth=np.unpackbits(np.frombuffer(payload,np.uint8))
   close(np.mean(truth!=np.asarray(r['positive']['bits'])),r['positive']['message_ber'])
   ber=float(np.mean(truth!=np.asarray(old['decoder_bits'])));close(ber,old['ber'])
   out={k:v for k,v in old.items() if k!='decoder_bits'};out.update(kind=kind,ber_recomputed=ber);decoded.append(out)
 emit('receiver_ber_recalculation.csv',decoded)
 gs=[x for x in gate if x['ber_max_tolerance']==0 and not x['include_saved_checks']]
 failures=[x for x in gs if x['minimum_ineligible_despite_alternative']]
 summary=dict(panels=len(ids),panel_configurations=len(b),message_panels=len(by),message_configurations=len(msg),presence_configurations=len(b)-len(msg),
  datasets=len({x['dataset'] for x in b}),complete_message_configurations=sum(x['exact_message_all']=='True' for x in msg),
  groups_with_complete_constrained_candidate=sum(bool(x['eligible_methods']) for x in gs),minimum_nrmse_ineligible_groups=len(failures),minimum_nrmse_ineligible_datasets=sorted({x['dataset'] for x in failures}),
  classification_sensitivity=class_sens,source_records_checked=len(enriched),modification_records_recovered=modrecovered,modification_records_unresolved=sum(x['actual_modified_fraction'] is None for x in enriched),
  saved_primary_bit_arrays_rechecked=bitchecked,dem_rmse_values_recomputed=len(terrain),receiver_bers_recomputed=len(decoded),representative_records_rechecked=len(representative),
  new_embeddings=0,new_detector_calls=0,new_training=0,new_attacks=0)
 dump('summary.json',summary);dump('source_manifest.json',SOURCES)
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':run()
