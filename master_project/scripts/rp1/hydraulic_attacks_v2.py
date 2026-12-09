"""Conventional attacks, D15 only. Frozen artifacts and thresholds are reused."""
from pathlib import Path
import sys,time,argparse,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import hydraulic_robustness_v1 as h, hydraulic_receiver_addendum_v1 as fix
from watermark.benchmark.detection_protocol import upper_binomial
from watermark.benchmark.numerical_timeseries_v1 import class_metrics
read,write,sha=h.read,h.write,h.sha
OUT=ROOT/'results/rp1_hydraulic_attacks_v2';CFG=ROOT/'configs/rp1/hydraulic_attacks_v2/protocol.json'
ATTACKS=('delete','update','replace','zero');LEVELS=(10,30,50,70,90)
def rel(p):return str(p.relative_to(ROOT))
def rng(*parts):return np.random.default_rng(int.from_bytes(h.seed('attacks-v2',*parts)[:8],'big'))
def prepare():
 if CFG.exists():return lock()
 h.lock();files=dict(read(h.CFG)['source_files'])
 for p in [Path(__file__),Path(fix.__file__)]+list(h.OUT.glob('processing/D15/*/keep50/r*/record.json')):files[rel(p)]=sha(p)
 write(CFG,dict(dataset='D15',methods=h.METHODS,attacks=ATTACKS,levels=LEVELS,repeats=3,source_files=files,
  paper='Rani-Halder2022 III.C pp12-13; adaptation, not exact reproduction',
  delete='Keep floor((1-p)*N) complete60step cycles using old v6 ID hash order; same across repeats. Reuse prior50% deletion.',
  update='floor(p*N*60*4) cells, nested seeded permutation per support/repeat shared across methods; same-field training-pool draws; original representation; IDs and targets unchanged; actual changed cells separately.',
  replace='floor(p*N) whole cycles; nested seeded permutation; disjoint eligible DEVELOPMENT donors without replacement. Destination IDs preserved; donor labels only for scoring. Same-ID replacement, not append-only insertion.',
  zero='Same cell masks as update, set0; no constraint repair.',
  controls='Identical attack mask/donors on marked, unmarked and other-content input. Original-access reference is aligned processed original as before.',
  evaluation='Frozen original thresholds;59 paired wrong-credential families; SelfID wrong public message; Li wrong recipient. Three paired key/attack repeats, no population-rate claim.',
  task='Fixed classifier, same retained targets; replacement uses donor targets. Means/variances, constraints, nRMSE, task changes and message recovery separate.',
  scope='Only D15;no new embedding/training/zero watermark; q2/q4 supplemental. Unsupported compact receivers separate. No combination attack this batch.'))
 print('FROZEN',flush=True)
def lock():
 cfg=read(CFG);assert cfg['dataset']=='D15'
 for p,d in cfg['source_files'].items():assert sha(ROOT/p)==d,p
 return cfg
def attacked(name,attack,level,r):
 c=h.context(name);a=c['a'];rep=c['rep'];idx=c['idx'];n=len(idx);sp=h.source(name,r);old=read(sp)
 marked=h.readnp(sp.parent/'candidate.npz')['values'];clean=c['represented'].copy();other=rep.decode(rep.encode(a['values'][c['neg']])).astype(clean.dtype)
 pos=np.arange(n);target=a['target'][idx].copy();donors=np.array([],int);mask=np.array([],int)
 if attack=='delete':pos=h.positions(c,'keep'+str(100-level));marked=marked[pos];clean=clean[pos];other=other[pos];target=target[pos]
 elif attack=='replace':
  mask=np.sort(rng(n,r,'records').permutation(n)[:int(n*level/100)])
  pool=np.flatnonzero((a['split']==1)&a['eligible']);donors=rng(n,r,'donors').permutation(pool)[:len(mask)]
  assert len(donors)==len(mask) and not set(donors)&set(idx) and not set(donors)&set(c['neg'])
  values=rep.decode(rep.encode(a['values'][donors])).astype(clean.dtype);marked=marked.copy()
  marked[mask]=values;clean[mask]=values;other[mask]=values;target[mask]=a['target'][donors]
 else:
  mask=rng(n,r,'cells').permutation(marked.size)[:int(marked.size*level/100)]
  if attack=='zero':values=np.zeros(len(mask),dtype=clean.dtype)
  else:
   pool=np.flatnonzero((a['split']==0)&a['eligible']);train=rep.decode(rep.encode(a['values'][pool])).reshape(-1,4)
   draw=rng(n,r,'cell-values').integers(len(train),size=marked.size);values=train[draw[mask],mask%4]
  marked=marked.copy();marked.reshape(-1)[mask]=values;clean.reshape(-1)[mask]=values;other.reshape(-1)[mask]=values
 return c,old,sp,pos,target,marked,clean,other,mask,donors
def one(name,attack,level,r):
 folder=OUT/'execution'/name/attack/str(level)/f'r{r}';dest=folder/'record.json'
 if dest.exists():
  rec=read(dest);assert rec['protocol_sha256']==sha(CFG)
  for p,d in rec['artifacts'].items():assert sha(ROOT/p)==d
  return rec
 t=time.monotonic();c,old,sp,pos,target,mv,cv,ov,mask,donors=attacked(name,attack,level,r);rep=c['rep'];folder.mkdir(parents=True,exist_ok=True)
 rp=h.OUT/'processing/D15'/name/'keep50'/f'r{r}'/'record.json' if attack=='delete' and level==50 else None
 reuse=read(rp) if rp else None
 if reuse:
  arr=h.readnp(ROOT/reuse['processed_path']);assert np.array_equal(mv,arr['marked']) and np.array_equal(cv,arr['unmarked'])
 np.savez_compressed(folder/'arrays.npz',marked=mv,unmarked=cv,other=ov,positions=pos,indices=c['idx'][pos],target=target,mask=mask,donors=donors)
 arr=h.readnp(folder/'arrays.npz');mv,cv,ov=arr['marked'],arr['unmarked'],arr['other']
 cc=np.rint(cv/rep.quantum).reshape(-1,4);mc=np.rint(mv/rep.quantum).reshape(-1,4);oc=np.rint(ov/rep.quantum).reshape(-1,4)
 meth,policy=fix.receiver(name,pos);key,payload=h.credentials(name,r,old);side=read(sp.parent/'side.json');threshold=old.get('detection_validation',old.get('validation'))['threshold']
 rec=dict(dataset='D15',method=name,attack=attack,level=level,repeat=r,protocol_sha256=sha(CFG),source_record=rel(sp),source_sha256=sha(sp),threshold=threshold,
  source_validation=old.get('detection_validation',old.get('validation')),information_bits=old['information_bits'],side_bytes=old['side_bytes'],
  original_required=old.get('original_required',old.get('capability',{}).get('original_access',False)),receiver_policy=policy,
  source_samples=len(c['idx']),scored_samples=len(pos),selected_units=len(c['idx'])-len(pos) if attack=='delete' else len(mask),
  rate_denominator=len(c['idx']) if attack in ('delete','replace') else c['raw'].size,donor_phase='development' if attack=='replace' else ('training' if attack=='update' else None),reused_record=rel(rp) if rp else None,new_embedding=False)
 if reuse:
  for k in ('detection_status','validation','positive','unmarked_control','other_data','null_trials','receiver_limitation'):
   if k in reuse:rec[k]=reuse[k]
 else:
  try:
   results=[h.detect(name,meth,cc,x,side,key,payload) for x in (mc,cc,oc)];trials=[]
   for k in range(59):
    bad=h.seed(name,r,'wrong-key',k);bp=h.seed(name,r,'wrong-message',k)[:len(payload)] if name=='SelfID' else payload
    rr=[h.detect(name,meth,cc,x,side,bad,bp) for x in (cc,mc)];accepted=any(h.accepted(name,x,threshold) for x in rr)
    item=dict(family=k,unmarked_score=rr[0]['score'],marked_score=rr[1]['score'])
    if name=='Li2005-adapted':
     wrong=np.unpackbits(np.frombuffer(h.seed(name,r,'wrong-recipient',k)[:8],np.uint8));score=float(np.mean(np.asarray(results[0]['bits'])==wrong));item['wrong_recipient_score']=score;accepted=accepted or score>=threshold
    item['accepted']=accepted;trials.append(item)
   pp,cl,ot=[h.accepted(name,x,threshold) for x in results];false=sum(x['accepted'] for x in trials);upper=upper_binomial(false,59)
   rec.update(detection_status='evaluated',positive=results[0],unmarked_control=results[1],other_data=results[2],null_trials=trials,
    validation=dict(positive_accepted=pp,unmarked_accepted=cl,other_accepted=ot,wrong_family_false_count=false,wrong_family_count=59,conditional_upper95=upper,detection_checks_pass=pp and not cl and not ot and upper<=.05))
  except (IndexError,ValueError,RuntimeError) as e:
   if attack!='delete':raise
   rec.update(detection_status='unsupported_compact_subset',validation=None,receiver_limitation=dict(type=type(e).__name__,reason=str(e)))
 locations=np.searchsorted(c['fullidx'],c['idx'][pos]);pred=[]
 if attack=='delete':pred=[h.readnp(sp.parent/'prediction.npz')['prediction'][locations],c['control_prediction'][locations]]
 else:
  for values in (mv,cv):
   full=c['a']['values'].copy();full[c['idx']]=values;pred.append(h.prior.v3.evaluate('D15',full,'validation')['prediction'][locations])
 classes=h.readnp(h.prior.v3.entry('D15')/'model.npz')['classes'];mp,cp=pred
 np.savez_compressed(folder/'prediction.npz',marked=mp,unmarked=cp,target=target)
 original=c['represented'][pos];sd=np.where(rep.std>0,rep.std,1)
 def stats(x):
  flat=x.reshape(-1,4)
  return dict(mean=flat.mean(0),variance=flat.var(0),below_lower=int((flat<c['lo']).sum()),above_upper=int((flat>c['hi']).sum()),nonfinite=int((~np.isfinite(flat)).sum()))
 rec.update(task_marked=class_metrics(target,mp,classes),task_control=class_metrics(target,cp,classes),class_flips=int(np.count_nonzero(mp!=cp)),
  original_control_task=class_metrics(c['a']['target'][c['idx'][pos]],c['control_prediction'][locations],classes),stats_marked=stats(mv),stats_control=stats(cv),stats_original=stats(original),
  watermark_nrmse=float(np.sqrt(np.mean(((mv-cv)/sd)**2))),processing_nrmse=float(np.sqrt(np.mean(((cv-original)/sd)**2))),actually_changed_control_cells=int(np.count_nonzero(cv!=original)),
  seconds=time.monotonic()-t,status='complete_including_failures',artifacts={rel(p):sha(p) for p in folder.glob('*.npz')})
 write(dest,rec);print(name,attack,level,r,rec['detection_status'],round(rec['seconds'],2),flush=True);return rec
def job(name,attack):
 for level in LEVELS:
  for r in range(3):one(name,attack,level,r)
 return name,attack
def run():
 lock();errors=[]
 with ProcessPoolExecutor(max_workers=16,mp_context=mp.get_context('spawn')) as pool:
  fs={pool.submit(job,n,a):(n,a) for n in h.METHODS for a in ATTACKS}
  for f in as_completed(fs):
   try:print('DONE',f.result(),flush=True)
   except Exception:errors.append(dict(job=fs[f],traceback=traceback.format_exc()));print(errors[-1],flush=True)
 if errors:write(OUT/'errors.json',errors);raise RuntimeError('unresolved jobs')
 print('ALL_COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args();prepare() if a.action=='prepare' else run()
