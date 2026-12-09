"""Numerical zero-watermark batch: reuse old registrations/challenges; freeze new profiles."""
import argparse,csv,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_comparison_v9 as old
from scripts.rp1 import zero_evaluation_v1 as previous
from watermark.benchmark import zero_numeric_v2 as new
from watermark.benchmark import zero_numeric_v8 as legacy
from watermark.benchmark.detection_protocol import upper_binomial
read,write,sha=old.read,old.write,old.sha
OUT=ROOT/'results/rp1_zero_expansion_v2';CFG=ROOT/'configs/rp1/zero_expansion_v2/execution_fix_protocol.json'
DATASETS=['D08','D10','D17','D19'];METHODS=['Camara2014-adapted','CanonicalHash',new.KH,new.CX]
CORE=['self','q2','q4','keep75','keep50']

def rel(p):return str(p.resolve().relative_to(ROOT))
def key(d,phase,r):return old.seed('zero',d,phase,r)
def msg(d,phase,r):return np.unpackbits(np.frombuffer(old.methods.digest('zero-expansion-v2-message',d,phase,r)[:4],np.uint8))
def source(d,phase,r,name='Camara2014-adapted'):return old.priorrun.OUT/'zero'/d/name/phase/f'r{r}'
def inputdir(d,phase,r,size):return OUT/'inputs'/d/phase/f'n{size}'/f'r{r}'
def folder(j):return OUT/'execution'/j['dataset']/j['method']/f"n{j['size']}"/j['phase']/f"r{j['repeat']}"
def columns(x):return [f'field_{i}' for i in range(x.shape[1])]

def prepare():
 if CFG.exists():check();return
 old.check_frozen();jobs=[];files=[Path(__file__),Path(new.__file__),Path(legacy.__file__),Path(previous.__file__),ROOT/'tests/test_zero_numeric_v2.py']
 files+=list((ROOT/'reports/rp1_zero_expansion_v2/sources').glob('*'))
 files += [ROOT/'configs/rp1/zero_expansion_v2/method_contracts.json',ROOT/'results/rp1_zero_evaluation_v1/cases.csv',ROOT/'results/rp1_zero_evaluation_v1/registration_results.json']
 for d in DATASETS:
  files+=list(old.old.directory(d).glob('*.npz'))+list(old.old.directory(d).glob('*.json'))
  for phase in ['calibration','validation']:
   a,m,rep,idx,neg,raw,*_=old.context(d,phase);flat=raw.reshape(-1,raw.shape[-1]);other=a['values'][neg].reshape(flat.shape)
   for r in range(3):
    for size in [64,512]:
     p=inputdir(d,phase,r,size);p.mkdir(parents=True,exist_ok=True)
     if size==64 and d!='D17':
      src=source(d,phase,r);original=read(src/'record.json')
      for f,h in original['artifacts'].items():assert sha(src/f)==h
      with np.load(src/'inputs.npz') as z:x,y,ids=z['values'],z['other'],z['row_ids']
      start=r*64;assert np.array_equal(x,flat[start:start+64]) and np.array_equal(y,other[start:start+64])
      files+=list(src.glob('*'));origin=rel(src/'inputs.npz')
     else:
      start=r*64 if size==64 else 0;x=flat[start:start+size].copy();y=other[start:start+size].copy();ids=np.array([f'record-{i}' for i in range(size)]);origin=rel(old.old.directory(d)/'prepared.npz')
     assert len(x)==len(y)==size
     np.savez_compressed(p/'arrays.npz',values=x,other=y,row_ids=ids,quantum=rep.quantum,source_indices=idx)
     write(p/'record.json',dict(dataset=d,phase=phase,repeat=r,size=size,origin=origin,flat_start=start,source_sha256=sha(ROOT/origin),arrays_sha256=sha(p/'arrays.npz')))
     files+=list(p.glob('*'))
     for method in METHODS if size==64 else [new.CX]:jobs.append(dict(dataset=d,phase=phase,repeat=r,size=size,method=method))
 write(CFG,dict(version='zero-expansion-v2',jobs=jobs,methods=METHODS,literature_methods=[METHODS[0],new.KH,new.CX],reference='CanonicalHash',datasets=DATASETS,
  support='64-row shared reference profile; additional512-row Cui profile predeclared to expose small-group effects. Same512 rows across3 keys, NOT3 independent datasets.',
  primary_robust_profile='Cui n512; n64 is matched-small-support diagnostic; do not pool or select profile after results',
  cases=list(previous.CASES)+['q2','q4','keep75','keep50','within_column_permutation'],
  calibration='Cui:3 calibration registrations per dataset/support; threshold nextafter(max correct-key other-data AND wrong-key AND alternative-message scores across5 CORE processing states), shared across operations',
  core=CORE,null_families={'calibration':39,'validation':59},
  robust_requirement='self/reorder/lossless and proposed q2/q4/keep75/keep50 accepted under fixed threshold, foreign data and wrong credentials rejected; complete message recovery separate',
  fragile_requirement='equivalent representations accepted; effective content changes rejected; no forced full-input hash added to statistical features',
  processing='rint to1q/2q/4q; float32; retain deterministic key-independent subset; original stable row IDs; no re-registration after change',
  task='unmodified registration reuses original task; precision-only task inputs shared by all methods; row deletion task unsupported for existing fixed-context tasks, not imputed',
  exposure='previously exposed data; frozen implementation/protocol before this run; fresh methods not independent new datasets',
  trust='Local immutable certificate hash; not deployed CA/blockchain. Khan HMAC replacement for unspecified encryption has no confidentiality claim.',
  files={rel(p):sha(p) for p in files if p.is_file()}))
 print('FROZEN',len(jobs),'registration evaluations',flush=True)

def check():
 cfg=read(CFG)
 for f,h in cfg['files'].items():assert sha(ROOT/f)==h,f
 return cfg

def inputs(j):
 with np.load(inputdir(j['dataset'],j['phase'],j['repeat'],j['size'])/'arrays.npz') as z:return [z[k] for k in ('values','other','row_ids','quantum')]
def transform(label,x,ids,q):
 if label=='self':return x,ids
 if label in ['q2','q4']:return (np.rint(x/q/int(label[1:]))*q*int(label[1:])).astype(x.dtype),ids
 if label.startswith('keep'):
  n=int(len(x)*int(label[4:])/100);selected=np.sort(np.random.default_rng(20261023+len(x)).permutation(len(x))[:n]);return x[selected],ids[selected]
 if label=='within_column_permutation':
  out=x.copy();out[:,0]=out[::-1,0];return out,ids
 raise ValueError(label)
def allcases(x,ids,k,y,q,cert):
 result=previous.cases(x,ids,k,y,q,cert)
 result += [(op,*transform(op,x,ids,q),cert) for op in ['q2','q4','keep75','keep50','within_column_permutation']]
 return result

def registration(j):
 p=folder(j);p.mkdir(parents=True,exist_ok=True);rp=p/'registration.json'
 if rp.exists():
  rec=read(rp);assert sha(p/'certificate.json')==rec['certificate_file_sha256'];return rec
 d,phase,r,size,name=[j[k] for k in ['dataset','phase','repeat','size','method']];x,y,ids,q=inputs(j);k=key(d,phase,r);payload=msg(d,phase,r);before=x.copy()
 reuse=name in METHODS[:2] and d!='D17';t=time.monotonic()
 if reuse:
  src=source(d,phase,r,name);cert=read(src/'certificate.json');origin=rel(src/'record.json')
 else:
  cert=legacy.register(name,x,ids,k,'benchmark-owner','2026-10-23T00:00:00Z') if name in METHODS[:2] else new.register(name,x,ids,k,'benchmark-owner','2026-10-23T00:00:00Z',columns(x),payload)
  origin=None
 elapsed=time.monotonic()-t;write(p/'certificate.json',cert);np.testing.assert_array_equal(x,before)
 rec=dict(**j,reused=reuse,source=origin,certificate_file_sha256=sha(p/'certificate.json'),expected=cert['certificate_sha256'],
    certificate_bytes=(p/'certificate.json').stat().st_size,registration_seconds=None if reuse else elapsed,
    key_hex=k.hex(),payload_bits=payload.tolist() if name==new.CX else None,information_bits=32 if name==new.CX else 0,
    input_sha256=sha(inputdir(d,phase,r,size)/'arrays.npz'),original_unchanged=True,protocol_sha256=sha(CFG))
 write(rp,rec);return rec

def verify(name,x,ids,k,cert,expected,payload,threshold=1):
 if name in METHODS[:2]:
  r=legacy.verify(x,ids,k,cert,expected);return dict(r,score=r['match_fraction'],feature_score=r['match_fraction'],payload_match=None)
 return new.verify(x,ids,k,cert,expected,columns(x),payload,threshold)

def nulls(j,cert,expected):
 x,y,ids,q=inputs(j);d,phase,r=j['dataset'],j['phase'],j['repeat'];k=key(d,phase,r);payload=msg(d,phase,r);n=39 if phase=='calibration' else 59;out={}
 for op in CORE:
  xx,ii=transform(op,x,ids,q);yy,jj=transform(op,y,ids,q);correct_other=verify(new.CX,yy,jj,k,cert,expected,payload)['score'];trials=[]
  for i in range(n):
   bad=old.methods.digest('zero-v2-null',d,phase,r,i);bp=np.unpackbits(np.frombuffer(old.methods.digest('zero-v2-message-null',d,phase,r,i)[:4],np.uint8))
   for label,kk,mm in [('wrong_key',bad,payload),('wrong_message',k,bp)]:
    res=verify(new.CX,xx,ii,kk,cert,expected,mm);trials.append(dict(family=i,kind=label,score=res['score']))
  out[op]=dict(other_score=correct_other,trials=trials)
 return out

def runone(j):
 p=folder(j);rp=p/'record.json'
 if rp.exists():return read(rp)
 reg=registration(j);cert=read(p/'certificate.json');x,y,ids,q=inputs(j);name=j['method'];k=bytes.fromhex(reg['key_hex']);payload=msg(j['dataset'],j['phase'],j['repeat']);before=x.copy()
 threshold=1.
 if name==new.CX and j['phase']=='validation':threshold=read(OUT/'thresholds.json')[j['dataset']+':'+str(j['size'])]
 reused_cases={}
 if reg['reused']:
  with (previous.OUT/'cases.csv').open() as f:
   reused_cases={r['case']:r for r in csv.DictReader(f) if (r['dataset'],r['method'],r['phase'],int(r['repeat']))==(j['dataset'],name,j['phase'],j['repeat'])}
 nr=nulls(j,cert,reg['expected']) if name==new.CX else None
 outcomes=[]
 for label,xx,ii,cc in allcases(x,ids,k,y,q,cert):
  changed=legacy.content_hash(xx,ii)!=legacy.content_hash(x,ids) or xx.shape!=x.shape
  expected=(label in ['self','row_reorder','lossless_serialization']) or (name==new.CX and label in ['q2','q4','keep75','keep50','round_1q','float32'])
  effective=True if label in ['self','row_reorder','lossless_serialization','rename_ids','certificate_owner_tamper','certificate_rehashed_tamper','other_data_same_ids'] else changed
  t=time.monotonic()
  if label in reused_cases:
   saved=reused_cases[label];res=dict(accepted=saved['accepted']=='True',certificate_valid=saved['certificate_valid']=='True',score=float(saved['match_fraction']),payload_match=None);seconds=None
  else:res=verify(name,xx,ii,k,cc,reg['expected'],payload,threshold);seconds=time.monotonic()-t
  row=dict(case=label,expected_accept=expected,effective=effective,content_changed=changed,passed=bool(res['accepted']==expected) if effective else None,reused=label in reused_cases,seconds=seconds,**res)
  if nr is not None and j['phase']=='validation' and label in CORE:
   n=nr[label];false=sum(any(t['score']>=threshold for t in n['trials'] if t['family']==i) for i in range(59));upper=upper_binomial(false,59)
   row.update(false_families=false,conditional_upper95=upper,other_score=n['other_score'],detection_checks_pass=bool(res['accepted'] and n['other_score']<threshold and upper<=.05))
  outcomes.append(row)
 wrong=None
 if name not in [new.CX,'CanonicalHash']:
  if reg['reused']:
   rr=read(previous.OUT/'registration_results.json');wrong=next(t for t in rr if (t['dataset'],t['method'],t['phase'],t['repeat'])==(j['dataset'],name,j['phase'],j['repeat']))
  else:
   trials=[verify(name,x,ids,old.methods.digest('zero-v2-integrity-key',j['dataset'],j['phase'],j['repeat'],i),cert,reg['expected'],payload)['accepted'] for i in range(59)]
   wrong=dict(false_accepts=sum(trials),wrong_keys=59,conditional_upper95=upper_binomial(sum(trials),59),trials=trials)
 np.testing.assert_array_equal(before,x)
 rec=dict(reg,outcomes=outcomes,nulls=nr,wrong_key=wrong,threshold=threshold,original_unchanged=True,execution_protocol_sha256=sha(CFG))
 write(rp,rec);print('DONE',name,j['dataset'],j['size'],j['phase'],j['repeat'],flush=True);return rec

def run(workers):
 cfg=check()
 for phase in ['calibration','validation']:
  with ProcessPoolExecutor(max_workers=workers) as pool:
   for f in as_completed([pool.submit(runone,j) for j in cfg['jobs'] if j['phase']==phase]):f.result()
  if phase=='calibration':
   thresholds={}
   for d in DATASETS:
    for size in [64,512]:
     rs=[read(folder(dict(dataset=d,method=new.CX,size=size,phase=phase,repeat=r))/'record.json') for r in range(3)]
     thresholds[d+':'+str(size)]=float(np.nextafter(max(s for rec in rs for op in CORE for s in [rec['nulls'][op]['other_score']]+[t['score'] for t in rec['nulls'][op]['trials']]),np.inf))
   target=OUT/'thresholds.json'
   if target.exists():assert read(target)==thresholds
   else:write(target,thresholds)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);parser.add_argument('--workers',type=int,default=4);a=parser.parse_args()
 prepare() if a.action=='prepare' else run(a.workers)
