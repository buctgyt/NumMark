"""Read-only numerical/provenance checks; no embedding or parameter search."""
from pathlib import Path
import sys,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u,recovery_robustness_v1 as rob
A=u.A;OUT=u.OUT

def main():
 registry=u.jobs();assert len(registry)==529;old=A.read(ROOT/'configs/rp1/all_dataset_recovery_v1/configurations.json');hashes=0
 for r in old['methods']:
  for f in ['summary','verification']:assert A.sha(ROOT/r[f+'_path'])==r[f+'_sha256'];hashes+=1
 rows={(r['dataset'],r['method']):r for r in u.m.b.rows()};checks=0;orig={};contexts={};task_shapes={};errors=[]
 for reg in registry:
  d,n=reg['dataset'],reg['method'];record=A.read(OUT/'uses'/d/n/'record.json');assert record['status']=='complete';assert len(record['checks'])==3
  row=rows[d,n];_,base,c,o,policy=u.selected(row);x0=u.m.export(c,c['x'],policy)
  assert A.fingerprint(c['raw'])==record['input_sha256'];assert list(c['raw'].shape)==record['input_shape']
  if 'a' in c:
   a=c['a'];key=id(a['values'])
   if key not in contexts:contexts[key]=(d,A.fingerprint(a['values']),A.fingerprint(a['split']),A.fingerprint(a['target']))
   orig.setdefault(d,set()).add(contexts[key][1:])
  for i,(c0,ref) in enumerate(zip(record['checks'],reg['configurations'])):
   assert c0['saved_product']==ref['saved_product'];path=ROOT/ref['saved_product'];assert A.sha(path)==c0['artifact_sha256'];hashes+=1
   wm=u.load(path)['values'];assert wm.shape==c['raw'].shape
   metrics=u.m.b.distortion(c['_metric_context'],wm,reference=c['raw']);assert metrics['field_constraints_pass'];assert np.isclose(metrics['total_nrmse'],c0['distortion']['total_nrmse'],rtol=1e-12,atol=1e-14)
   # Independently check complete-input per-field mean/variance/RMSE.
   xx,yy=[z.reshape(-1,len(c['names'])).astype(float) for z in [x0,wm]]
   stat=[s for s in c0['input_statistics'] if s['comparison']=='watermark']
   assert len(stat)==len(c['names'])
   for j,s in enumerate(stat):
    for k,value in [('mean_change',(yy[:,j]-xx[:,j]).mean()),('variance_change',yy[:,j].var()-xx[:,j].var()),('rmse',np.sqrt(np.mean((yy[:,j]-xx[:,j])**2)))]:assert np.isclose(value,s[k],rtol=1e-10,atol=1e-12),(d,n,k)
   for label,v in c0['task'].items():
    ma,mb=v['reference_metrics'],v['marked_metrics'];kind=v['primary_metric']
    if kind=='macro_f1_drop_pp':expected=100*(ma['macro_f1']-mb['macro_f1'])
    elif kind=='rmse_relative_increase_percent':
     k=v.get('source_metric','rmse');expected=None if ma[k]==0 else 100*(mb[k]-ma[k])/ma[k]
    else:continue
    assert (expected is None and v['primary'] is None) or np.isclose(expected,v['primary'],rtol=1e-12,atol=1e-12)
   checks+=1
  print('USE VERIFIED',d,n,flush=True)
 assert all(len(v)==1 for v in orig.values()),{d:len(v) for d,v in orig.items()}
 # Independently extract one attacked saved product per method using exact fixed credentials.
 attack_checks=[]
 for p in (OUT/'robustness').glob('*/record.json'):
  r=A.read(p);assert r['status']=='complete';row=rows['D24',r['method']];reg,base,c,o,policy=u.selected(row);ref=reg['configurations'][0];w=u.load(ROOT/ref['saved_product'])['values'];side=A.read(ROOT/ref['side_file'])
  for attack,level in [('update',50),('delete',90)]:
   matches=[x for x in r['observations'] if x['configuration']=='selected' and x['repeat']==0 and x['attack']==attack and x['level']==level and x['attack_seed']==0]
   if not matches:assert attack=='delete' and r['method'] not in rob.DELETE_SUPPORTED;continue
   z=rob.mapping(c,attack,level,0);v=rob.transform(c,w,z);cc=dict(c);cc['x']=c['x'][z['keep']]
   obj=rob.receiver(o,c,z,r['method']) if r['method'] in rob.DELETE_SUPPORTED else rob.clone_receiver(o)
   try:
    dec=u.m.decode(obj,cc,u.m.restored(c,v),side,bytes.fromhex(ref['key_hex']),bytes.fromhex(ref['payload_hex']));assert dec['ber']==matches[0]['ber']
   except ValueError as e:
    assert r['method']=='QIM' and 'invalid coded scores' in str(e) and matches[0]['status']=='decoder_failure'
   attack_checks.append(dict(method=r['method'],attack=attack,level=level,match=True))
  for variant in {x['configuration'] for x in r['observations']}:
   none=[x for x in r['observations'] if x['configuration']==variant and x['attack']=='none'];assert len(none)==3 and all(x['ber']==0 for x in none)
   for attack in rob.ATTACKS:
    actual=[x for x in r['observations'] if x['configuration']==variant and x['attack']==attack]
    assert len(actual)==(450 if r['method'] in rob.DELETE_SUPPORTED or attack not in ('delete','multifaceted') else 0)
 # Cost fixed inputs must exactly reproduce the registered successful product, all timing repetitions.
 costs=[A.read(p) for p in (OUT/'cost').glob('*/*/*/r*.json')];assert len(costs)==147
 for r in costs:
  if r['scale_rows'] is None:assert r['status']=='complete' and r['ber']==0 and r['matches_registered_product']
 groups=collections.Counter((r['dataset'],r['method'],r['scale_rows']) for r in costs);assert all(v==3 for v in groups.values())
 supplements=[A.read(p) for p in (OUT/'supplement').glob('*/*/record.json')];assert len(supplements)==sum(r['dataset'] in ('D12','D20','D21','D22') for r in registry) and all(r['status']=='complete' for r in supplements)
 assert A.sha(u.m.CFG/'selected_configurations.json')==A.read(u.CFG/'protocol.json')['selection_sha256']
 sources=[ROOT/'scripts/rp1'/f for f in ['recovery_use_update_v1.py','recovery_use_supplement_v1.py','recovery_robustness_v1.py','recovery_cost_v1.py','report_recovery_evaluation_v1.py','verify_recovery_evaluation_v1.py']]
 result=dict(status='verified',compatible_pairs=529,saved_products_checked=checks,hash_checks=hashes,consistent_original_dataset_contexts={d:len(v) for d,v in orig.items()},attack_replays=attack_checks,cost_record_count=len(costs),cost_conditions=len(groups),reused_cost_records=sum('reused_from' in r for r in costs),supplement_pairs=len(supplements),original_recovery_registry_unchanged=True,new_searches=0,new_embeddings=0,source_sha256={str(p.relative_to(ROOT)):A.sha(p) for p in sources})
 u.write(OUT/'verification.json',result);print('VERIFIED',checks,len(attack_checks),len(costs),len(supplements),flush=True)
if __name__=='__main__':main()
