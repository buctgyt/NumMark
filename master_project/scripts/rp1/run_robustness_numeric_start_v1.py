"""Single-execution numerical attacks on four existing K1 S2 products."""
from pathlib import Path
import argparse,hashlib,json,sys,time,os,csv,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from benchmark_contract_v1 import require_admission,score_information_bits
from k1_data_adapter import read_carrier
from k1_qim_grouped_v2 import qim_extract
from k1_watermark_adapter import li_extract
CFG=ROOT/'configs/rp1/robustness_numeric_start_v1.json'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rel(p):return str(Path(p).relative_to(ROOT))
def inputs(c):
 p=ROOT/c['source'];r=load(p/'result.json');mf=load(ROOT/c['manifest'])
 require_admission(c['method'],c['dataset'],'S2')
 assert r['stage']=='S2' and r['alpha']==.01 and r['recovery']['ber']==0
 assert r['input_checks']['constraints_pass'] and r['input_checks']['budget_pass']
 assert r.get('embedding',{}).get('complete',True)
 fields=load(ROOT/'configs/rp1'/f"k1_{c['dataset']}_task_v1.json")['data']['features']
 carrier=p/'watermarked/carrier.csv';assert sha(carrier)==r['input_checks']['csv_sha256']
 idsfile=p/'watermarked/row_ids.npy';assert sha(idsfile)==r['input_checks']['row_ids_sha256']
 x=read_carrier(carrier,fields);ids=np.load(idsfile,allow_pickle=False)
 trainfile=ROOT/'reports/rp1_k1_baselines_20261114'/c['dataset']/'data/train.npz'
 with np.load(trainfile,allow_pickle=False) as z:
  assert np.array_equal(ids,z['row_id']);sd=z['x'].std(0)
 assert np.allclose(sd,r['input_checks']['training_std'],rtol=1e-12,atol=1e-12)
 for f in ['scripts/rp1/k1_watermark_adapter.py','scripts/rp1/k1_data_adapter.py']+(['scripts/rp1/k1_qim_grouped_v2.py'] if c['method'].startswith('QIM') else []):assert sha(ROOT/f)==mf['input_sha256'][f]
 ix=[fields.index(f) for f in r['mutable_columns']];mask=np.zeros(x.shape,bool);mask[:,ix]=sd[ix]>0
 assert np.isfinite(x).all() and len(x)==len(ids)
 files=[carrier,idsfile,trainfile,p/'result.json',ROOT/c['manifest'],ROOT/'configs/rp1'/f"k1_{c['dataset']}_task_v1.json"]
 return x,ids,sd,ix,mask,r,mf,files

def preflight():
 cfg=load(CFG);out=ROOT/cfg['output'];out.mkdir(exist_ok=True)
 if (out/'batch_started.json').exists():raise RuntimeError('Batch already started; never retry')
 hashes={rel(CFG):sha(CFG),rel(Path(__file__)):sha(__file__)};sources=[]
 for c in cfg['sources']:
  x,ids,sd,ix,mask,r,mf,files=inputs(c)
  for p in files:hashes[rel(p)]=sha(p)
  for p in require_admission(c['method'],c['dataset'],'S2')['approved_source_sha256']:hashes[p]=sha(ROOT/p)
  sources.append(dict(**c,shape=list(x.shape),mutable_columns=r['mutable_columns'],quantum=r['quantum'],baseline_ber=r['recovery']['ber'],csv_sha256=r['input_checks']['csv_sha256']))
 # Search prior attack batches for this exact saved source. No new extraction here.
 dirs=[p for p in (ROOT/'reports').iterdir() if p.is_dir() and ('robust' in p.name or 'attack' in p.name) and p!=out]
 dirs.append(ROOT/'reports/rp1_execution_claims_v1/robustness')
 hits=[];scanned=0
 for root in dirs:
  for p in root.rglob('*.json'):
   if p.stat().st_size>30_000_000:continue
   text=p.read_text(errors='replace');scanned+=1
   if any(c['source'] in text for c in cfg['sources']):
    obj=json.loads(text)
    if isinstance(obj,dict) and obj and all(isinstance(v,str) and len(v)==64 and all(t in '0123456789abcdef' for t in v) for v in obj.values()):
     hashes[rel(p)]=sha(p) # preservation hash inventory, not an attack execution
    else:hits.append(rel(p))
 if hits:raise RuntimeError('Prior exact source references require manual review: '+str(hits[:15]))
 # Synthetic transform and BER checks; no real carrier decode.
 a=np.array([.04,.16]);assert np.allclose(.1*np.rint(a/.1),[0,.2])
 assert score_information_bits([-1,0,0,0,0,0,0,0],bytes([0]))['ber']==.125
 for f in ['scripts/rp1/benchmark_contract_v1.py','configs/rp1/benchmark_registry_v1.json']:hashes[f]=sha(ROOT/f)
 dump(out/'preflight.json',dict(status='passed',source_hashes=hashes,sources=sources,prior_json_scanned=scanned,prior_exact_source_hits=hits,clean_extractions=0,planned_attacks=len(sources)*14))
 print('Preflight passed:',len(sources),'existing data files;',scanned,'prior records searched',flush=True)

def run():
 cfg=load(CFG);out=ROOT/cfg['output'];pf=load(out/'preflight.json')
 assert cfg['execution_authorized']
 for p,h in pf['source_hashes'].items():assert sha(ROOT/p)==h,p
 with (out/'batch_started.json').open('x') as f:json.dump(dict(started=time.time(),conditions=56),f)
 rows=[];attackhashes={};start=time.time()
 for c in cfg['sources']:
  x,rawids,sd,ix,mask,r,mf,_=inputs(c)
  scope=f"{c['dataset']}/S2";seed=int.from_bytes(hashlib.sha256(f"20261112/{scope}/gaussian".encode()).digest()[:8],'big')
  noise=np.random.Generator(np.random.PCG64(seed)).standard_normal(x.shape)
  ids=np.array([f"{c['dataset']}/{rid}" for rid in rawids]);key=bytes.fromhex(mf['key_hex'])
  # Payload goes only to independent scorer, never to receiver.
  q=np.array(r['quantum']);scale=np.broadcast_to(sd,x.shape)
  for attack in ['noise','quantization']:
   for beta in cfg['levels']:
    name=f"{c['dataset']}/{c['method']}/{attack}_{beta:g}";dest=out/'conditions'/name;dest.mkdir(parents=True,exist_ok=True)
    identity=dict(source_sha256=c['carrier_sha256'],stage='S2',attack=attack,beta=beta,scope=scope,seed=20261112,scale_sha256=hashlib.sha256(sd.tobytes()).hexdigest())
    fp=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();claim=ROOT/'reports/rp1_execution_claims_v1/robustness_numeric'/f'{fp}.json';claim.parent.mkdir(exist_ok=True)
    with claim.open('x') as f:json.dump(dict(identity=identity,destination=rel(dest)),f)
    with (dest/'started.json').open('x') as f:json.dump(dict(started=time.time()),f)
    row=dict(dataset=c['dataset'],method=c['method'],stage='S2',alpha=.01,attack=attack,beta=beta,source=c['source'],status='started')
    t=time.time()
    try:
     y=x.copy()
     if attack=='noise':y[mask]=x[mask]+beta*scale[mask]*noise[mask]
     else:
      delta=beta*scale[mask];y[mask]=delta*np.rint(x[mask]/delta)
     assert np.array_equal(y[~mask],x[~mask]);assert np.isfinite(y).all()
     np.save(dest/'attacked.npy',y,allow_pickle=False);received=np.load(dest/'attacked.npy',allow_pickle=False);assert np.array_equal(received,y)
     if c['method']=='QIM-grouped64-v2':bits=qim_extract(received[:,ix],ids,r['mutable_columns'],key,q,scope)
     else:bits=li_extract(received[:,ix],ids,key,q)
     scored=score_information_bits(bits,bytes.fromhex(mf['payload_hex']))
     row.update(status='completed',recovery=scored,attack_nrmse=float(np.sqrt(np.mean(((received[mask]-x[mask])/scale[mask])**2))),attacked_sha256=sha(dest/'attacked.npy'),negative_cells=int((received<0).sum()))
     attackhashes[rel(dest/'attacked.npy')]=row['attacked_sha256']
    except Exception as e:row.update(status='execution_error',reason=str(e),traceback=traceback.format_exc())
    row['seconds']=time.time()-t;dump(dest/'result.json',row);rows.append(row)
    dump(out/'progress.json',dict(completed=len(rows),planned=56,errors=sum(z['status']!='completed' for z in rows)))
    print(name,row['status'],row.get('recovery',{}).get('ber'),flush=True)
 dump(out/'results.json',rows)
 # Recompute scores from saved bits only; do not call any extraction again.
 checks=0
 for c in cfg['sources']:
  expected=bytes.fromhex(load(ROOT/c['manifest'])['payload_hex'])
  for row in rows:
   if row['dataset']!=c['dataset'] or row['method']!=c['method'] or row['status']!='completed':continue
   v=row['recovery'];assert score_information_bits(v['extracted_bits'],expected)==v;checks+=1
 for p,h in pf['source_hashes'].items():assert sha(ROOT/p)==h,p
 for p,h in attackhashes.items():assert sha(ROOT/p)==h,p
 dump(out/'verification.json',dict(status='passed',saved_score_checks=checks,frozen_files_unchanged=len(pf['source_hashes']),attack_files_verified=len(attackhashes),new_embeddings=0,new_registrations=0,new_training=0,new_predictions=0,repeat_extractions=0))
 dump(out/'completed.json',dict(status='completed' if checks==56 else 'completed_with_errors',conditions=len(rows),successful=checks,seconds=time.time()-start))
 with (out/'结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['数据集','算法','用途阶段','攻击方式','攻击强度β','BER','状态'])
  for r in rows:w.writerow([r['dataset'],r['method'],'S2',r['attack'],r['beta'],r.get('recovery',{}).get('ber',''),r['status']])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','run']);a=p.parse_args();preflight() if a.action=='preflight' else run()
