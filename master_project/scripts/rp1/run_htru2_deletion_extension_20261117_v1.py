"""One-time, explicitly authorized additional deletion levels on saved HTRU2 carriers."""
import argparse,sys,hashlib,json,math,time,traceback,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/rp1'),str(ROOT/'src'),str(ROOT)]
import numpy as np
from robustness_single_config_v1 import load,dump,sha,rel,now,key,payload,saved_carrier,receiver
from benchmark_contract_v1 import require_admission,native_information_bits,score_information_bits
OUT=ROOT/'reports/rp1_htru2_deletion_extension_20261117_v1';CFG=ROOT/'configs/rp1/htru2_deletion_extension_20261117_v1.json'
OLD=ROOT/'reports/rp1_robustness_20261115_v1';CLOSE=ROOT/'reports/rp1_htru2_robustness_closure_20261115_v1'
LEVELS=[.2,.4,.6,.8,.95];QNS=['QIM-grouped64-v2','NSHGW-k1-v7'];COMPACT=['WATERMILL-k1-v7','GAHSW-k1-v7','SDHSW-k1-v7'];FAR='Farfoura-rowwise64-v2'
def claim(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(obj,f,ensure_ascii=False)
def metadata():
 d=load(OLD/'datasets/htru2/metadata.json')
 for k in ['sd','ids']:d[k]=np.asarray(d[k])
 return d

def prepare():
 assert not (OUT/'run_manifest.json').exists(),'Already prepared'
 OUT.mkdir(parents=True,exist_ok=True)
 main=load(CLOSE/'main_results.json');methods=list(dict.fromkeys(r['method'] for r in main));assert len(methods)==19
 allsources=load(OLD/'sources.json');meta=metadata();n=meta['shape'][0];assert n==3580
 order=sorted(range(n),key=lambda i:hashlib.sha256(f'20261112/htru2/delete/{i}'.encode()).digest())
 oldplans={p['level']:p for p in load(OLD/'datasets/htru2/attacks.json') if p['kind']=='delete_random'}
 def makeplan(l):
  rows=sorted(order[:max(1,int(math.floor((1-l)*n+1e-9)))]);return dict(id=f'delete_random_{l:g}',kind='delete_random',level=l,rows=rows,cols=list(range(8)),actual_retained_fraction=len(rows)/n)
 for l,p in oldplans.items():assert makeplan(l)['rows']==p['rows'],'Frozen deletion schedule differs'
 plans=[makeplan(l) for l in LEVELS];dump(OUT/'attack_plans.json',plans)
 sources=[];conditions=[];files={}
 def protect(p):
  p=Path(p)
  if p.is_file():files[rel(p)]=sha(p)
 for m in methods:
  a=require_admission(m,'htru2','S1')
  for f in a['approved_source_sha256']:protect(ROOT/f)
  baseline=next(r for r in main if r['method']==m and r['attack']=='baseline');assert baseline['recovery']['ber']==0
  if m==FAR:
   src=ROOT/'reports/rp1_farfoura_robustness_20261115_v2/baseline';r=load(src/'result.json');assert r['gate_passed']
   spec=dict(method=m,source=rel(src),bits=64,zero=False,receiver='farfoura_rowwise_v2',mutable_columns=r['mutable_columns'],quantum=r['quantum'],carrier=rel(src/'watermarked.npy'),ids=rel(src/'received_ids.npy'),side=rel(src/'receiver.json'))
   protect(src/'result.json')
  else:
   row=next(r for r in allsources if r['dataset']=='htru2' and r['method']==m);assert row['eligible'];src=ROOT/row['source'];r=load(src/'result.json')
   assert r['recovery']['ber']==0 and r['input_checks']['status']=='valid' and r.get('embedding',{}).get('complete',True)
   side=next((src/k for k in ['extraction_side.json','side.json','receiver_certificate.json'] if (src/k).exists()),None)
   spec=dict(method=m,source=rel(src),source_id=row['id'],group='K1',dataset='htru2',bits=row['bits'],zero=row['zero'],receiver='legacy_native',mutable_columns=r.get('mutable_columns',[meta['features'][i] for i in meta['cols']]),quantum=r.get('quantum',[]),row=row,side=rel(side) if side else None)
   if m in QNS:
    pp=ROOT/'reports/rp1_qns_deletion_correction_20261115_v4/receivers'/m/'parameters.json';pars=load(pp);spec.update(receiver='qns-original-identity-v4',identity=pars['identity'],quantum=pars['quantum']);protect(pp);protect(ROOT/spec['identity'])
   elif m in COMPACT:
    pp=ROOT/'reports/rp1_htru2_deletion_completion_20261115_v2/receivers'/m/'identity.json'
    if not pp.exists():
     pp=ROOT/'reports/rp1_htru2_robustness_20261115_v2/receivers'/m/'identity.json'
    assert pp.exists(),pp
    spec.update(receiver='compact-public-identity-v2',identity=rel(pp));protect(pp)
   for f in src.iterdir():protect(f)
   for f in (src/'watermarked').glob('*'):protect(f)
  if spec.get('side'):protect(ROOT/spec['side'])
  if spec.get('carrier'):protect(ROOT/spec['carrier']);protect(ROOT/spec['ids'])
  sources.append(spec)
  for plan in plans:
   prior=OLD/'conditions'/spec.get('source_id','none')/plan['id']/'result.json'
   prev=load(prior) if prior.exists() else None
   reuse=bool(prev and prev.get('status')=='completed' and spec['receiver']=='legacy_native')
   if prev and prev.get('status')=='completed' and not reuse:assert m in QNS,'Unexpected old completed condition'
   if prev and prev.get('status') not in ['completed','unsupported']:raise RuntimeError('Prior started/error condition requires review: '+str(prior))
   mode='reuse' if reuse else 'saved_attack_new_receiver' if prev and prev.get('status')=='completed' else 'new_attack_extract'
   conditions.append(dict(method=m,level=plan['level'],mode=mode,prior=rel(prior) if prior.exists() else None))
   if prior.exists():protect(prior);protect(prior.parent/'attacked.npy')
 assert sum(r['mode']=='reuse' for r in conditions)==13
 assert sum(r['mode']=='saved_attack_new_receiver' for r in conditions)==2
 assert sum(r['mode']=='new_attack_extract' for r in conditions)==80
 c=dict(authorization='用户2026-11-17明确要求HTRU2删除新增20%、40%、60%、80%、95%，更新表格及指定PPT第5、6页。取代旧95%暂缓限制。',output=rel(OUT),dataset='htru2',stages=['S1'],alpha=.01,attack_seed=20261112,levels=LEVELS,original_records=3580,message='unchanged SHA256(K1-utility-20261114/message) first 32/64 bits',key='unchanged SHA256(K1-utility-20261114/key)',methods=methods,new_extractions=82,reused_scores=13,new_attacked_carriers=80,saved_attacks_reextracted_with_current_receiver=2,repeats=1,automatic_retry=False,workers=6,extra_ecc_crc=False,new_embedding=0,new_training=0,new_utility=0,receiver_rule='reuse frozen native receivers; final information bits; erasures count as errors; no expected bits in receiver',deletion_rule='same frozen SHA256 order by seed/dataset/original row; nested retained prefix; preserve original public IDs and field order')
 dump(CFG,c);dump(OUT/'sources.json',sources);dump(OUT/'conditions_plan.json',conditions)
 for f in [CFG,OUT/'sources.json',OUT/'conditions_plan.json',OUT/'attack_plans.json',OLD/'datasets/htru2/metadata.json',OLD/'datasets/htru2/attacks.json',CLOSE/'main_results.json',CLOSE/'plot_series.json',ROOT/'configs/rp1/benchmark_registry_v1.json']:protect(f)
 for base in ['scripts/rp1','src/watermark']:
  for f in (ROOT/base).rglob('*.py'):protect(f)
 # Preserve the prior report and original baselines, not mutable reading pointers.
 for f in CLOSE.rglob('*'):protect(f)
 dump(OUT/'preflight.json',dict(status='PASS',checked_current_admission=19,all_original_baselines_pass=True,original_deletion_plan_equal=True,reused_conditions=13,new_extraction_conditions=82,synthetic_receiver_changes=0))
 dump(OUT/'run_manifest.json',dict(files=files,created_utc=now(),config=c))
 print('PREPARED 19 x 5; 82 new extractions + 13 reuse',flush=True)

def validate():
 for p,h in load(OUT/'run_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
 for r in load(OUT/'sources.json'):require_admission(r['method'],'htru2','S1')
 return True

def native_generic(spec,data,received,plan,side):
 # The frozen dispatcher already selects reviewed native final output, including paper_bits.
 receive={k:spec[k] for k in ['group','dataset','method','bits','mutable_columns','quantum']}
 bits=receiver(receive,data,received,plan,side)
 return dict(final_information_bits=bits.tolist(),native_selection='frozen native_information_bits contract',receiver=spec['receiver'])

def worker(method):
 spec=next(r for r in load(OUT/'sources.json') if r['method']==method);require_admission(method,'htru2','S1');meta=metadata();side=load(ROOT/spec['side']) if spec.get('side') else {}
 x=np.load(ROOT/spec['carrier']) if method==FAR else saved_carrier(spec['row'],meta);assert x.shape==(3580,8)
 public=np.load(ROOT/spec['ids']) if method==FAR else np.array(['htru2/'+str(i) for i in meta['ids']])
 if spec.get('identity'):
  identity=load(ROOT/spec['identity']);assert identity['canonical_public_ids']==sorted(public.tolist())
 cols=[meta['features'].index(n) for n in spec['mutable_columns']]
 q=np.asarray(spec['quantum']);allplans=load(OUT/'attack_plans.json');rows=[]
 for cond in [r for r in load(OUT/'conditions_plan.json') if r['method']==method]:
  plan=next(r for r in allplans if r['level']==cond['level']);dest=OUT/'conditions'/method/plan['id'];dest.mkdir(parents=True,exist_ok=True);claim(dest/'started.json',dict(at=now(),mode=cond['mode']))
  try:
   if cond['mode']=='reuse':
    old=load(ROOT/cond['prior']);a=np.load((ROOT/cond['prior']).parent/'attacked.npy');assert np.array_equal(a,x[plan['rows']]);assert old['recovery']==score_information_bits(old['recovery']['extracted_bits'],payload(spec['bits']))
    result=dict(method=method,zero=spec['zero'],information_bits=spec['bits'],attack='delete_random',level=plan['level'],recovery=old['recovery'],source=cond['prior'],origin='reused',status='completed',actual_retained_fraction=plan['actual_retained_fraction'],remaining_records=len(plan['rows']))
   else:
    sig=hashlib.sha256(json.dumps([method,spec['source'],spec['receiver'],'delete_random',plan['level']],sort_keys=True).encode()).hexdigest();claim(ROOT/'reports/rp1_execution_claims_v1/htru2_deletion_extension'/f'{sig}.json',dict(destination=rel(dest),at=now()))
    if cond['mode']=='saved_attack_new_receiver':
     attackfile=(ROOT/cond['prior']).parent/'attacked.npy';a=np.load(attackfile);assert np.array_equal(a,x[plan['rows']])
    else:
     a=x[plan['rows']].copy();attackfile=dest/'attacked.npy';np.save(attackfile,a)
    received=np.load(attackfile);ids=public[plan['rows']];np.save(dest/'received_ids.npy',ids)
    start=time.monotonic()
    if method in QNS:
     from qns_deletion_receivers_v4 import extract
     native=extract(method,received[:,cols],ids,spec['mutable_columns'],key(),q,side,identity);bits=native['bits']
    elif method in COMPACT:
     from htru2_deletion_receivers_v2 import extract
     native=extract(method,received[:,cols],ids,key(),q,side,identity);bits=native['bits']
    elif method==FAR:
     from farfoura_rowwise_v2 import extract
     native=extract(received[:,cols],ids,spec['mutable_columns'],key(),q,side);bits=native_information_bits(method,native,spec['bits'])
    else:
     native=native_generic(spec,meta,received,plan,side);bits=native['final_information_bits']
    seconds=time.monotonic()-start;dump(dest/'native.json',native)
    recovery=score_information_bits(bits,payload(spec['bits']))
    result=dict(method=method,zero=spec['zero'],information_bits=spec['bits'],attack='delete_random',level=plan['level'],status='completed',recovery=recovery,origin=cond['mode'],actual_retained_fraction=plan['actual_retained_fraction'],remaining_records=len(plan['rows']),original_records=3580,receiver=spec['receiver'],attacked_file=rel(attackfile),attacked_sha256=sha(attackfile),ids_sha256=sha(dest/'received_ids.npy'),native_sha256=sha(dest/'native.json'),seconds=seconds,source=rel(dest/'result.json'))
   dump(dest/'result.json',result);rows.append(result);print(method,plan['level'],result['origin'],result['recovery']['ber'],flush=True)
  except Exception as e:
   dump(dest/'exception.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),automatic_retry=False));raise
 return rows

def run():
 validate();claim(OUT/'batch_started.json',dict(at=now(),automatic_retry=False));res=[];fails=[]
 with ProcessPoolExecutor(max_workers=6) as pool:
  fs={pool.submit(worker,r['method']):r['method'] for r in load(OUT/'sources.json')}
  for future in as_completed(fs):
   try:res.extend(future.result())
   except Exception as e:fails.append(dict(method=fs[future],error=str(e)))
   dump(OUT/'progress.json',dict(completed_conditions=len(res),total=95,failed_methods=fails))
 dump(OUT/'new_results.json',res);dump(OUT/'completion.json',dict(status='completed' if len(res)==95 and not fails else 'incomplete',conditions=len(res),new_extractions=sum(r['origin']!='reused' for r in res),reused=sum(r['origin']=='reused' for r in res),new_embedding=0,new_training=0,failures=fails))
 if fails:raise RuntimeError(str(fails))
 verify()

def verify():
 validate();checks=0;results=load(OUT/'new_results.json');assert len(results)==95;assert len({(r['method'],r['level']) for r in results})==95
 specs={r['method']:r for r in load(OUT/'sources.json')};plans={r['level']:r for r in load(OUT/'attack_plans.json')};meta=metadata()
 for method,spec in specs.items():
  x=np.load(ROOT/spec['carrier']) if method==FAR else saved_carrier(spec['row'],meta);pub=np.load(ROOT/spec['ids']) if method==FAR else np.array(['htru2/'+str(i) for i in meta['ids']])
  for r in [r for r in results if r['method']==method]:
   assert r['recovery']==score_information_bits(r['recovery']['extracted_bits'],payload(r['information_bits']));plan=plans[r['level']];assert r['actual_retained_fraction']==len(plan['rows'])/3580;checks+=2
   if r['origin']=='reused':assert r['recovery']==load(ROOT/r['source'])['recovery'];checks+=1;continue
   p=(ROOT/r['source']).parent;native=load(p/'native.json');bits=native['bits'] if 'bits' in native else native['final_information_bits'];assert bits==r['recovery']['extracted_bits'];checks+=1
   assert np.array_equal(np.load(ROOT/r['attacked_file']),x[plan['rows']]);assert np.array_equal(np.load(p/'received_ids.npy'),pub[plan['rows']]);checks+=2
   assert sha(ROOT/r['attacked_file'])==r['attacked_sha256'] and sha(p/'native.json')==r['native_sha256'] and sha(p/'received_ids.npy')==r['ids_sha256'];checks+=3
 dump(OUT/'verification.json',dict(status='PASS',checks=checks,source_files_unchanged=True,verification_extractions=0,conditions=95,new_extractions=82,reused=13))
 print('VERIFICATION PASS',checks,flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','validate','run','verify'],nargs='?',default='validate');globals()[parser.parse_args().action]()
