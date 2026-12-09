"""Independent saved-file checks for every passing lower-parameter candidate."""
from pathlib import Path
import sys,traceback,signal
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import minimum_budget_v1 as run
A=run.A

def differences(a,b,path=()):
 if isinstance(a,dict) and isinstance(b,dict):
  assert a.keys()==b.keys(),('changed_parameter_structure',path)
  return sum((differences(a[k],b[k],path+(k,)) for k in a),[])
 if isinstance(a,list) and isinstance(b,list):
  assert len(a)==len(b),('changed_parameter_length',path)
  return sum((differences(x,y,path+(i,)) for i,(x,y) in enumerate(zip(a,b))),[])
 return [] if a==b else [path]

def verify(row):
 root=run.folder(row);f=root/'search.json'
 if not f.exists():return None
 s=A.read(f);a=A.read(root/'audit.json');base=run.read_entry(row);result=dict(dataset=row['dataset'],method=row['method'],search_sha256=A.sha(f),status='verified',checks=[],new_embeddings=0)
 signal.signal(signal.SIGALRM,run.v1.time_limit);signal.alarm(240)
 try:
  assert A.sha(ROOT/a['baseline_summary'])==a['baseline_sha256']
  assert s['new_candidates']<=4
  for t in s['trials']:
   if not t['passed']:continue
   assert len(t['checks'])==3
   for i,rec in enumerate(t['checks']):
    c,o=run.build(row,base);assert A.fingerprint(c['raw'])==a['input_sha256'];run.set_value(o,row['method'],t['value'])
    assert A.clean(run.parameters(o))==rec['parameters_after']
    changes=differences(rec['parameters_before'],rec['parameters_after'])
    allowed={'b','budget_ticks'} if a['parameter_kind']=='b' else {a['parameter']}
    assert changes and all(p[-1] in allowed for p in changes),changes
    reference=base['checks'][i];assert rec['key_hex']==reference['key_hex'] and rec['payload_hex']==reference['payload_hex']
    path=ROOT/rec['saved_product'];side=A.read(ROOT/rec['side_file'])
    for fn,sha in rec['artifact_sha256'].items():assert A.sha(path.parent/fn)==sha
    values=np.load(path,allow_pickle=False)['values'];assert values.shape==c['raw'].shape and values.dtype==c['raw'].dtype
    d=run.decode(o,c,run.restored(c,values),side,bytes.fromhex(rec['key_hex']),bytes.fromhex(rec['payload_hex']))
    metrics=run.b.distortion(c['_metric_context'],values,reference=c['raw'])
    assert run.qualified(dict(decoded=d,**metrics)) and d==rec['decoded']
    for k in ('total_nrmse','total_modified_fraction'):
     assert np.isclose(metrics[k],rec[k],rtol=1e-12,atol=1e-15)
    result['checks'].append(dict(parameter_value=t['value'],repeat=i,ber=d['ber'],message_bits=d['message_bits'],field_constraints_pass=True,saved_product=rec['saved_product'],artifact_sha256=rec['artifact_sha256']))
  assert len(result['checks'])==3*sum(t['passed'] for t in s['trials'])
 except Exception as e:result.update(status='verification_error',error=repr(e),traceback=traceback.format_exc())
 finally:signal.alarm(0)
 A.write(root/'verification.json',result);return result

if __name__=='__main__':
 rows=run.b.rows();results=[]
 with ProcessPoolExecutor(max_workers=10) as pool:
  for f in as_completed([pool.submit(verify,row) for row in rows]):
   r=f.result()
   if r is not None:
    results.append(r)
    if r['status']!='verified':print(r,flush=True)
 A.write(run.OUT/'verification.json',dict(results=results,verified_pairs=sum(r['status']=='verified' for r in results),verified_saved_candidates=sum(len(r['checks']) for r in results),errors=[r for r in results if r['status']!='verified'],new_embeddings=0))
 print('verified',len(results),'saved candidates',sum(len(r['checks']) for r in results),'errors',sum(r['status']!='verified' for r in results),flush=True)
