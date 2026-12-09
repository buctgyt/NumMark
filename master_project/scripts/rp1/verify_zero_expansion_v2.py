import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import zero_expansion_v2 as z

def run():
 cfg=z.check();counts=dict(registrations=0,new_registration_replays=0,reused_registrations_checked=0,new_case_replays=0,reused_cases=0,strongest_null_replays=0,decisions=0)
 thresholds={}
 for d in z.DATASETS:
  for size in [64,512]:
   rs=[z.read(z.folder(dict(dataset=d,method=z.new.CX,size=size,phase='calibration',repeat=r))/'record.json') for r in range(3)]
   thresholds[d+':'+str(size)]=float(np.nextafter(max(s for rec in rs for op in z.CORE for s in [rec['nulls'][op]['other_score']]+[t['score'] for t in rec['nulls'][op]['trials']]),np.inf))
 assert thresholds==z.read(z.OUT/'thresholds.json')
 mechanism=[]
 for j in cfg['jobs']:
  folder=z.folder(j);r=z.read(folder/'record.json');c=z.read(folder/'certificate.json');x,y,ids,q=z.inputs(j);k=bytes.fromhex(r['key_hex']);payload=z.msg(j['dataset'],j['phase'],j['repeat']);before=x.copy();name=j['method']
  assert z.sha(folder/'certificate.json')==r['certificate_file_sha256']
  if r['reused']:
   source=z.read(ROOT/r['source']);assert z.read((ROOT/r['source']).parent/'certificate.json')==c;counts['reused_registrations_checked']+=1
  else:
   c2=z.legacy.register(name,x,ids,k,c['owner'],c['registered_utc']) if name in z.METHODS[:2] else z.new.register(name,x,ids,k,c['owner'],c['registered_utc'],z.columns(x),payload)
   assert c==c2;counts['new_registration_replays']+=1
  for (label,xx,ii,cert),out in zip(z.allcases(x,ids,k,y,q,c),r['outcomes']):
   assert label==out['case']
   if out['reused']:counts['reused_cases']+=1;continue
   rr=z.verify(name,xx,ii,k,cert,r['expected'],payload,r['threshold'])
   assert rr['accepted']==out['accepted'] and rr['score']==out['score'] and rr['payload_match']==out['payload_match']
   counts['new_case_replays']+=1
   if 'detection_checks_pass' in out:
    nr=r['nulls'][label];false=sum(any(t['score']>=r['threshold'] for t in nr['trials'] if t['family']==i) for i in range(59));upper=z.upper_binomial(false,59)
    assert out['false_families']==false and out['conditional_upper95']==upper
    assert out['detection_checks_pass']==bool(out['accepted'] and nr['other_score']<r['threshold'] and upper<=.05);counts['decisions']+=1
  if name==z.new.CX:
   for op in z.CORE:
    xx,ii=z.transform(op,x,ids,q);yy,jj=z.transform(op,y,ids,q);nr=r['nulls'][op]
    assert z.verify(name,yy,jj,k,c,r['expected'],payload)['score']==nr['other_score']
    top=max(nr['trials'],key=lambda t:t['score']);i=top['family']
    bad=z.old.methods.digest('zero-v2-null',j['dataset'],j['phase'],j['repeat'],i)
    bp=np.unpackbits(np.frombuffer(z.old.methods.digest('zero-v2-message-null',j['dataset'],j['phase'],j['repeat'],i)[:4],np.uint8))
    kk,mm=(bad,payload) if top['kind']=='wrong_key' else (k,bp)
    assert z.verify(name,xx,ii,kk,c,r['expected'],mm)['score']==top['score'];counts['strongest_null_replays']+=1
   mechanism.append(dict(dataset=j['dataset'],phase=j['phase'],repeat=j['repeat'],size=j['size'],**c['diagnostics'],
    original_other_score=r['nulls']['self']['other_score'],original_wrong_key_max=max(t['score'] for t in r['nulls']['self']['trials'] if t['kind']=='wrong_key')))
  np.testing.assert_array_equal(x,before);counts['registrations']+=1
 # Tasks were frozen before their run; their original parent protocol remains available after logging fix.
 taskcfg=z.read(ROOT/'configs/rp1/zero_expansion_v2/task_protocol.json')
 for path,h in taskcfg['files'].items():assert z.sha(ROOT/path)==h
 index=z.read(z.OUT/'task_index.json');seen=set()
 for item in index['records']:
  path=ROOT/item['record'];r=z.read(path);assert z.sha(path.parent/'prediction.npz')==r['prediction_sha256'];assert r['watermark_added_task_change']==0
  seen.add(item['record'])
 # Representative independent task invocation per dataset/support/operation; all64 outputs hashed.
 replays=0
 for path in sorted(seen):
  r=z.read(ROOT/path)
  if r['flat_start']!=0:continue
  d=r['dataset'];a,m,rep,idx,neg,raw,*_=z.old.context(d,'validation');local=raw.copy();flat=local.reshape(-1,local.shape[-1]);x=flat[:r['size']].copy();op=r['operation']
  proc=x.astype(np.float32).astype(x.dtype) if op=='float32' else (np.rint(x/rep.quantum/(1 if op=='round_1q' else int(op[1:])))*rep.quantum*(1 if op=='round_1q' else int(op[1:]))).astype(x.dtype)
  flat[:len(x)]=proc;values=a['values'].copy();values[idx]=local;task=z.old.old.evaluate(d,values,'validation')
  with np.load((ROOT/path).parent/'prediction.npz') as f:np.testing.assert_allclose(f['prediction'],task['prediction'],rtol=1e-10,atol=1e-12)
  replays+=1
 z.write(z.OUT/'mechanism_audit.json',mechanism)
 z.write(z.OUT/'verification.json',dict(status='verified_by_local_replay',counts=counts,task_outputs_hashed=len(seen),task_replays=replays,
  frozen_sources=True,thresholds_recomputed=True,original_input_unchanged=True,
  limits='shared implementation replay, not independent reviewer; wrong-key strongest trial replay only, all saved trial scores used for decisions; no new independent dataset'))
 print(counts,'task replays',replays,flush=True)
if __name__=='__main__':run()
