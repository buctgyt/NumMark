"""Freeze and execute the 20 previously blocked HTRU2 deletion conditions once."""
import argparse,contextlib,io,subprocess,sys,unittest
from robustness_single_config_v1 import ROOT,load,dump,sha,rel,npz,now,key,payload,saved_carrier,dataset_inputs
import numpy as np
CFG=ROOT/'configs/rp1/htru2_deletion_completion_v2.json';C=load(CFG);OUT=ROOT/C['output'];OLD=ROOT/C['parent_batch']

def freeze():
 from benchmark_contract_v1 import require_admission
 import test_htru2_deletion_receivers_v2 as tests
 if (OUT/'run_manifest.json').exists():raise RuntimeError('Already frozen')
 OUT.mkdir(parents=True,exist_ok=True)
 stream=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromModule(tests)
 result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
 dump(OUT/'synthetic_tests.json',dict(at=now(),passed=result.wasSuccessful(),tests=result.testsRun,detail=stream.getvalue()))
 if not result.wasSuccessful():raise RuntimeError('Synthetic checks failed')
 rows=[r for r in load(OLD/'sources.json') if r['dataset']=='htru2' and r['eligible']]
 selected=[r for r in rows if r['method'] in C['methods']];assert len(selected)==4
 plans=[p for p in load(OLD/'datasets/htru2/attacks.json') if p['kind']=='delete_random' and p['level'] in C['deleted_fractions']];assert len(plans)==5
 dump(OUT/'sources.json',rows);dump(OUT/'attacks.json',plans)
 protected={CFG,ROOT/'configs/rp1/benchmark_registry_v1.json',OLD/'run_manifest.json',OLD/'independent_verification.json',OLD/'sources.json',OLD/'datasets/htru2/attacks.json'}
 protected.update((ROOT/'scripts/rp1').glob('*htru2*_*v2.py'))
 for r in rows:
  a=require_admission(r['method'],'htru2','S1');protected.update(ROOT/p for p in a['approved_source_sha256'])
  base=ROOT/r['source'];protected.add(base/'result.json')
  for f in (OLD/'conditions'/r['id']).rglob('result.json'):protected.add(f)
  if r not in selected:continue
  ids=np.load(base/'watermarked/row_ids.npy');rec=load(base/'result.json')
  manifest=dict(canonical_public_ids=sorted('htru2/'+str(v) for v in ids),columns=rec['mutable_columns'])
  ident=OUT/'receivers'/r['method']/'identity.json';dump(ident,manifest)
  dump(ident.parent/'parameters.json',dict(quantum=rec['quantum'],alpha=C['alpha'],side_reference=rel(base/'extraction_side.json'),identity_bytes=ident.stat().st_size,identity_sha256=sha(ident)))
  protected.update([ident,ident.parent/'parameters.json',base/'watermarked/row_ids.npy',base/'watermarked/carrier.csv',base/'extraction_side.json'])
  for p in plans:
   previous=OLD/'conditions'/r['id']/p['id'];assert load(previous/'result.json')['status']=='unsupported'
   assert not (previous/'attacked.npy').exists(),'Prior extraction might have started'
  for x in dataset_inputs(r)['reference_paths']:protected.add(ROOT/x)
 for f in OUT.rglob('*'):
  if f.is_file():protected.add(f)
 dump(OUT/'run_manifest.json',dict(frozen_at=now(),files={rel(p):sha(p) for p in sorted(protected)},protocol=C,receiver_revision=C['receiver_revision'],source_conditions=20,python=sys.version,numpy=np.__version__))
 print('Frozen: 4 methods x 5 deletion levels; synthetic checks passed',flush=True)

def validate():
 bad=[p for p,h in load(OUT/'run_manifest.json')['files'].items() if sha(ROOT/p)!=h]
 if bad:raise RuntimeError('Frozen dependency changed: '+str(bad))

def run():
 from benchmark_contract_v1 import require_admission,score_information_bits
 from htru2_deletion_receivers_v2 import extract
 validate()
 with (OUT/'started.json').open('x') as f:f.write(now())
 for row in load(OUT/'sources.json'):
  if row['method'] not in C['methods']:continue
  require_admission(row['method'],'htru2','S1')
  data=dataset_inputs(row);x=saved_carrier(row,data);source=ROOT/row['source'];ids=np.load(source/'watermarked/row_ids.npy')
  base=OUT/'receivers'/row['method'];identity=load(base/'identity.json');params=load(base/'parameters.json');side=load(ROOT/params['side_reference'])
  mutable=[data['features'].index(n) for n in identity['columns']]
  for plan in load(OUT/'attacks.json'):
   p=OUT/'conditions'/row['method']/plan['id'];p.mkdir(parents=True,exist_ok=True)
   with (p/'started.json').open('x') as f:f.write(now())
   import hashlib,time,traceback
   claim=ROOT/'reports/rp1_execution_claims_v1/robustness_completion'/ (hashlib.sha256((row['source']+'/'+plan['id']+'/'+C['receiver_revision']).encode()).hexdigest()+'.json')
   claim.parent.mkdir(parents=True,exist_ok=True)
   with claim.open('x') as f:f.write(rel(p))
   r=dict(method=row['method'],source_id=row['id'],dataset='htru2',zero=False,information_bits=64,attack='delete_random',level=plan['level'],actual_retained_fraction=plan['actual_retained_fraction'],retained_records=len(plan['rows']),original_records=len(x),receiver_revision=C['receiver_revision'],previous_blocked_result=rel(OLD/'conditions'/row['id']/plan['id']/'result.json'),started_at=now())
   start=time.monotonic()
   try:
    keep=np.array(plan['rows'],int);y=x[keep];received_ids=np.array(['htru2/'+str(v) for v in ids[keep]])
    np.save(p/'attacked.npy',y);np.save(p/'received_ids.npy',received_ids)
    native=extract(row['method'],np.load(p/'attacked.npy')[:,mutable],np.load(p/'received_ids.npy'),key(),params['quantum'],side,identity)
    dump(p/'native.json',native);r.update(status='completed',recovery=score_information_bits(native['bits'],payload(64)),diagnostics=native['diagnostics'],attacked_sha256=sha(p/'attacked.npy'),received_ids_sha256=sha(p/'received_ids.npy'),native_sha256=sha(p/'native.json'))
   except Exception as e:r.update(status='execution_error',reason=str(e),traceback=traceback.format_exc())
   r.update(seconds=time.monotonic()-start,finished_at=now());dump(p/'result.json',r)
   print(row['method'],plan['id'],r['status'],r.get('recovery',{}).get('ber'),flush=True)
 dump(OUT/'execution_completed.json',dict(at=now()))
 verify()

def verify():
 from benchmark_contract_v1 import score_information_bits
 checks=0;fail=[]
 def check(v,label):
  nonlocal checks
  checks+=1
  if not v:fail.append(label)
 for p,h in load(OUT/'run_manifest.json')['files'].items():check(sha(ROOT/p)==h,'frozen:'+p)
 # Verify the previous attack batch's frozen files too, without extraction.
 for p,h in load(OLD/'run_manifest.json')['files'].items():check(sha(ROOT/p)==h,'previous:'+p)
 for row in load(OUT/'sources.json'):
  if row['method'] not in C['methods']:continue
  data=dataset_inputs(row);x=saved_carrier(row,data);ids=np.load(ROOT/row['source']/'watermarked/row_ids.npy')
  for plan in load(OUT/'attacks.json'):
   p=OUT/'conditions'/row['method']/plan['id'];r=load(p/'result.json');check(r['status']=='completed','status:'+str(p))
   if r['status']!='completed':continue
   keep=plan['rows'];native=load(p/'native.json');votes=np.asarray(native['votes']);bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
   check(np.array_equal(np.load(p/'attacked.npy'),x[keep]),'actual_deletion:'+str(p))
   check(np.array_equal(np.load(p/'received_ids.npy'),['htru2/'+str(v) for v in ids[keep]]),'preserved_IDs:'+str(p))
   check(len(keep)/len(x)==r['actual_retained_fraction'],'retention:'+str(p))
   check(np.array_equal(bits,native['bits']),'native_votes:'+str(p))
   check(score_information_bits(bits,payload(64))==r['recovery'],'BER:'+str(p))
   for name,k in [('attacked.npy','attacked_sha256'),('received_ids.npy','received_ids_sha256'),('native.json','native_sha256')]:check(sha(p/name)==r[k],'hash:'+str(p/name))
 result=dict(at=now(),passed=not fail,checks=checks,issues=fail,no_embedding=True,no_training=True,no_repeated_extraction=True)
 dump(OUT/'independent_verification.json',result);print(result,flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','validate','run','verify']);a=p.parse_args();globals()[a.action]()
