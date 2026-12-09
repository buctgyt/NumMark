from __future__ import annotations
import hashlib,json,math,os,sys,time
from pathlib import Path
import netCDF4
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_multitask_v1/RP1_PHASE6_PILOT_20261008'
HOST=ROOT/'manifests/rq1_formal_host_blocks_v1.34.json'
MASK=ROOT/'data/lsmask.nc'
TRAIN=ROOT/'data/processed/oisst_train_original.nc'
CANDIDATES={
 'RP2_DA_PENALTY_FULL240_EMBED001_S70_V1':ROOT/'artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1',
 'RP2_DA_PENALTY_TASKOFF_EMBED001_S70_V1':ROOT/'artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_TASKOFF_EMBED001_S70_V1',
 'RP2_DA_V2_ONLY_EMBED001_S70_V1':ROOT/'artifacts/rp2_da/development/feasibility/RP2_DA_V2_ONLY_EMBED001_S70_V1',
}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def gate_record(p):
 out={}
 for n in ['detection_results.json','representation_results.json','physical_results.json','serialization_results.json']:
  d=json.loads((p/n).read_text());out[n]={'status':d.get('status'),'sha256':sha(p/n)}
 return out
# gate and identity preflight; only metadata and file headers before numerical metrics
host=json.loads(HOST.read_text())
assert host['status']=='LOCKED_GENERATED_NOT_EXECUTED'
assert host['split']['confirmation']['time_indices']==list(range(1618,1670))
assert sha(HOST)=='11b896c272e9bfa5cb608b891524cad277fe14ad51e7fb20cd6352383a9cc179'
assert sha(MASK)==host['mask']['observed_sha256']
# Load mask and host source; Test path is never referenced.
with netCDF4.Dataset(MASK) as ds:
 mask=np.asarray(ds.variables['mask'][0],dtype=np.int16)==1
 lat=np.asarray(ds.variables['lat'][:],dtype=np.float64)
 lon=np.asarray(ds.variables['lon'][:],dtype=np.float64)
with netCDF4.Dataset(TRAIN) as ds:
 v=ds.variables['sst'];v.set_auto_maskandscale(False)
 raw=np.asarray(v[1618:1670],dtype=np.int16)
 raw_mask=raw==32767
 truth_full=raw.astype(np.float64)*0.01
 truth_full[raw_mask]=np.nan
 assert raw.shape==(52,180,360)
# verify candidate gates and collect frozen provenance
preflight=[]
for cid,p in CANDIDATES.items():
 assert p.exists(),cid
 gates=gate_record(p)
 gate_pass=all(x['status']=='PASS' for x in gates.values())
 tw=p/'Tw.nc'
 with netCDF4.Dataset(tw) as ds:
  assert tuple(ds.variables['sst'].shape)==(1670,180,360)
  assert str(ds.variables['sst'].dtype)=='float64'
 preflight.append({'candidate_id':cid,'tw_path':str(tw.relative_to(ROOT)),'tw_sha256':sha(tw),'gates':gates,'detection_validity_gate':'PASS' if gate_pass else 'FAIL','test_access':False})
 if not gate_pass: raise RuntimeError(f'candidate gate failed: {cid}')
# locked two spatial families
families=[]
for s in host['spatial_blocks']:
 lo,hi=s['lat_index_bounds']; llo,lhi=s['lon_index_bounds']
 sel=mask[lo:hi+1,llo:lhi+1]
 idx=np.flatnonzero(sel.reshape(-1))
 locked=np.asarray(s['ocean_pk_indices'],dtype=np.int64)
 glob=(np.arange(lo,hi+1)[:,None]*360+np.arange(llo,lhi+1)[None,:]).reshape(-1)[idx]
 assert np.array_equal(glob,locked)
 families.append({'family_id':next(f['family_id'] for f in host['confirmation_block_families'] if f['spatial_id']==s['spatial_id']),'spatial_id':s['spatial_id'],'lat0':lo,'lat1':hi,'lon0':llo,'lon1':lhi,'ocean_count':int(len(locked)),'global_pk':locked.tolist()})
# metrics: pre-registered primary weighted spatial RMSE plus fixed descriptive secondaries.
def metrics(truth,cand,weights):
 err=cand-truth
 good=np.isfinite(truth)&np.isfinite(cand)
 assert good.all()
 w=weights[:,None]
 wrmse=float(np.sqrt(np.sum(w*err**2)/err.shape[1]))
 bias=float(np.sum(w*err)/err.shape[1])
 # weighted variances around weighted means across cell-time observations
 tflat=truth.T.reshape(-1);cflat=cand.T.reshape(-1);wflat=np.repeat(weights,truth.shape[1])
 tw=np.sum(wflat);tm=float(np.sum(wflat*tflat)/tw);cm=float(np.sum(wflat*cflat)/tw)
 tv=float(np.sum(wflat*(tflat-tm)**2)/tw);cv=float(np.sum(wflat*(cflat-cm)**2)/tw)
 q=[0.05,0.5,0.95]
 tq=np.quantile(tflat,q).tolist();cq=np.quantile(cflat,q).tolist()
 return {'primary_metric':'weighted_spatial_RMSE_common_truth','weighted_spatial_RMSE':wrmse,'area_weighted_mean_bias':bias,'variance_ratio':(cv/tv if tv>0 else None),'quantile_deviation':[(float(prob),float(diff)) for prob,diff in zip(q,np.asarray(cq)-np.asarray(tq))], 'n_cells':int(truth.shape[0]),'weeks':int(truth.shape[1]),'aggregation_unit':'candidate_seed x host_block','seed':70,'secondary_NA':{'gradient_RMSE':'N/A_GRADIENT_BOUNDARY_RULE_NOT_LOCKED','temporal_autocorrelation':'N/A_METRIC_FORMULA_NOT_LOCKED'}}
rows=[]
for pf in preflight:
 cid=pf['candidate_id'];p=CANDIDATES[cid];tw=p/'Tw.nc'
 with netCDF4.Dataset(tw) as ds:
  dsvar=ds.variables['sst']
  for fam in families:
   lo,hi,llo,lhi=fam['lat0'],fam['lat1'],fam['lon0'],fam['lon1']
   local=mask[lo:hi+1,llo:lhi+1]
   idx=np.flatnonzero(local.reshape(-1))
   weights=np.repeat(np.cos(np.deg2rad(lat[lo:hi+1]))[:,None],lhi-llo+1,axis=1).reshape(-1)[idx]
   weights=weights/weights.sum()
   truth=truth_full[:,lo:hi+1,llo:lhi+1].reshape(52,-1)[:,idx].T
   cand=np.asarray(dsvar[1618:1670,lo:hi+1,llo:lhi+1],dtype=np.float64).reshape(52,-1)[:,idx].T
   m=metrics(truth,cand,weights)
   rows.append({'task_id':'field_physical_indicators','candidate_id':cid,'host_block':fam['family_id'],'spatial_id':fam['spatial_id'],'status':'PASS_DESCRIPTIVE','truth_role':'common T','candidate_gate':'PASS','metrics':m,'test_access':False})
# explicit N/A rows for tasks not legally executable in this static host-block pilot
for cid in CANDIDATES:
 for task,reason in [('fixed_reconstruction','NO_FROZEN_ORIGINAL_SDEIM_ADAPTER_FOR_52_WEEK_CONFIRMATION_HOST_BLOCK'),('regional_weekly_index_proxy','REGION_AND_DENOMINATOR_NOT_LOCKED'),('weekly_warm_anomaly_persistence','THRESHOLD_PROVENANCE_NOT_LOCKED')]:
  for fam in families:
   rows.append({'task_id':task,'candidate_id':cid,'host_block':fam['family_id'],'status':'N/A','reason':reason,'test_access':False})
dump(OUT/'campaign_manifest.json',{
 'schema_version':'rp1_multitask_campaign_manifest_v1','campaign_id':'RP1_PHASE6_PILOT_20261008','status':'PHASE6_PARTIAL_WITH_EXPLICIT_NA','scientific_execution':True,'test_access':False,
 'authorization_basis':'user requested next phase; existing candidates only; no candidate construction',
 'host_manifest':{'path':str(HOST.relative_to(ROOT)),'sha256':sha(HOST),'temporal_block':'T01_confirmation_2021_full','time_indices':[1618,1669],'weeks':52,'families':[{'family_id':f['family_id'],'spatial_id':f['spatial_id'],'ocean_count':f['ocean_count']} for f in families]},
 'source_policy':{'train_path':str(TRAIN.relative_to(ROOT)),'train_sha256':sha(TRAIN),'test_access':False,'new_embedding':False,'new_detection':False,'new_training':False},
 'candidates':preflight,'task_policy':{'field_physical_indicators':'executed descriptive-only','fixed_reconstruction':'N/A','regional_weekly_index_proxy':'N/A','weekly_warm_anomaly_persistence':'N/A','composite_score':False,'equivalence_test':False,'margin':None},
 'rows_expected':len(rows),'independent_unit':'candidate_seed x spatial_family','claim_scope':'descriptive field/physical indicators only; no universal preservation, equivalence or causal increment claim'
})
dump(OUT/'task_records.json',{'schema_version':'rp1_task_records_v1','campaign_id':'RP1_PHASE6_PILOT_20261008','records':rows})
# summary and source hashes
summary={'schema_version':'rp1_multitask_summary_v1','campaign_id':'RP1_PHASE6_PILOT_20261008','status':'PHASE6_PARTIAL_WITH_EXPLICIT_NA','field_physical_rows':sum(r['status']=='PASS_DESCRIPTIVE' for r in rows),'na_rows':sum(r['status']=='N/A' for r in rows),'composite_score':None,'equivalence_status':'NOT_REQUESTED_NO_DOMAIN_MARGIN','test_access':False,'scientific_claims':['descriptive only'],'failures':[]}
dump(OUT/'summary.json',summary)
# Write raw metrics as JSONL, no field arrays/candidate copies.
with (OUT/'raw_metrics.jsonl').open('w') as f:
 for r in rows:
  f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
# file manifest after writing
files=[]
for q in sorted(OUT.iterdir()):
 if q.is_file():files.append({'path':q.name,'sha256':sha(q),'bytes':q.stat().st_size})
dump(OUT/'artifact_manifest.json',{'schema_version':'rp1_phase6_artifact_manifest_v1','status':'PASS_WITH_EXPLICIT_NA','campaign_id':'RP1_PHASE6_PILOT_20261008','files':files,'test_access':False})
print(json.dumps({'status':summary['status'],'field_rows':summary['field_physical_rows'],'na_rows':summary['na_rows'],'out':str(OUT)}))
