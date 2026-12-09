import sys,json,hashlib
from pathlib import Path
import numpy as np
root=Path('/home/gaoyutao/OISSTv2');sys.path.insert(0,str(root))
from scripts.rp1 import protection_extension_v1 as e
p=e.A.read(e.CFG);out=[]
for job in p['jobs']:
 if job['dataset'] not in ['D08','D14','D18','D19','D21'] or job['method']!='QIM':continue
 c,o,policy,recs=e.build(job);w=e.u.load(root/job['products'][0]['path'])['values'];valid=np.flatnonzero(np.isfinite(w).ravel());fields=w.shape[-1]
 label=f'protection-extension-v1/{job["input_sha256"]}/0/0';rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
 pos=rng.permutation(valid);signs=rng.choice(np.array([-1,1],np.int8),size=len(valid));cols=pos%fields
 raw=e.A.read(e.OUT/job['config_id']/'complete.json');q=float(job['parameter_value'])
 for a in [.01,.1]:
  amp=a*np.asarray(c['rep'].std)[cols];integer=np.isin(cols,c['ints']);amp[integer]=np.maximum(1,np.rint(amp[integer]))
  y=w.copy();before=y.ravel()[pos].copy();proposal=before+signs*amp;limited=np.clip(proposal,np.asarray(c['lo'])[cols],np.asarray(c['hi'])[cols]);y.ravel()[pos]=limited
  recorded=next(r for r in raw['attacks'] if r['repeat']==0 and r['seed']==0 and r['fraction']==1 and r['amplitude_sd']==a)
  assert e.A.fingerprint(y)==recorded['attacked_hash']
  delta=(e.m.restored(c,y)-e.m.restored(c,w)).ravel();units=np.abs(delta)/q
  period=np.isclose(units/2,np.rint(units/2),rtol=0,atol=1e-7)
  half=np.isclose(units,2*np.rint((units-1)/2)+1,rtol=0,atol=1e-7)
  out.append(dict(config_id=job['config_id'],dataset=job['dataset'],strength=q,amplitude_sd=a,repeat=0,seed=0,fraction=1,hash_matched=True,clipped_count=int((proposal!=limited).sum()),receiver_cells=len(delta),same_lattice_period_fraction=float(period.mean()),opposite_lattice_fraction=float(half.mean()),delta_abs_min=float(abs(delta).min()),delta_abs_max=float(abs(delta).max()),recorded_BER=recorded['ber']))
  print(out[-1],flush=True)
(root/'reports/rp1_extension_analysis_v1/periodicity_audit.json').write_text(json.dumps(out,indent=2)+'\n')
# Reconstruct two existing AK attacks; inspect native least-significant bits.
from scripts.rp1 import presence_attack_extension_v1 as pe
pres=[]
for j in e.A.read(pe.CFG)['jobs']:
 if j['method']!='AK' or j['dataset'] not in ['D14','D18']:continue
 c,o,r,w,side,key,payload=pe.build(j,j['records'][0]);ih=e.A.fingerprint(c['raw']);valid=np.flatnonzero(np.isfinite(w).ravel());fields=w.shape[-1]
 label=f'presence-attack-v1/{ih}/0/0';rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
 pos=rng.permutation(valid)[:len(valid)*10//100];cols=pos%fields;signs=rng.choice([-1,1],len(pos));amp=.01*np.asarray(c['rep'].std)[cols]
 integer=np.isin(cols,c['ints']);amp[integer]=np.maximum(1,np.rint(amp[integer]));y=w.copy();proposal=y.ravel()[pos]+signs*amp
 y.ravel()[pos]=np.clip(proposal,np.asarray(c['lo'])[cols],np.asarray(c['hi'])[cols])
 raw=e.A.read(pe.OUT/j['config_id']/'complete.json')['records'][0];rec=next(a for a in raw['attacks'] if a['level_percent']==10 and a['seed']==0)
 assert e.A.fingerprint(y)==rec['attacked_hash']
 original=c['rep'].encode(w).astype(np.int64);attacked=c['rep'].encode(y).astype(np.int64)
 pres.append(dict(config_id=j['config_id'],dataset=j['dataset'],level_percent=10,repeat=0,seed=0,hash_matched=True,selected_cells=len(pos),lsb_changed_cells=int(np.count_nonzero((original&1)!=(attacked&1))),clean_score=raw['clean']['score'],attack_score=rec['score']))
(root/'reports/rp1_extension_analysis_v1/presence_periodicity_audit.json').write_text(json.dumps(pres,indent=2)+'\n')
print('PRESENCE_PERIOD_AUDIT',pres)
