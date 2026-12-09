"""Single-execution attack protocol; no embedding, fitting or truth-fed extraction."""
from pathlib import Path
import csv, datetime, hashlib, json, math, os, signal, sys, time, traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
CFG=ROOT/'configs/rp1/robustness_single_config_v1.json'
C=json.loads(CFG.read_text()); OUT=ROOT/C['output']
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 s=json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+'\n'
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(s);tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def npz(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def key():return hashlib.sha256(b'K1-utility-20261114/key').digest()
def payload(n):return hashlib.sha256(b'K1-utility-20261114/message').digest()[:n//8]
def source_gate(r):
 return r.get('recovery',{}).get('ber')==0 and r.get('input_checks',{}).get('status')=='valid' and r.get('embedding',{}).get('complete',True)

def inventory():
 from benchmark_contract_v1 import require_admission
 rows=[]
 names=['k1_watermark_utility_v1','k1_qim_grouped_v2','k1_extensions_v4','k1_extensions_v5','k1_remaining_v7','k1_scpw_v8','k1_phimark_v9']
 for name in names:
  cfg=ROOT/'configs/rp1'/f'{name}.json';c=load(cfg)
  for d in ['dry_bean','htru2']:
   for m in c.get('methods',['PhiMark-k1-v9']):
    if m=='QIM-raw64':continue
    zero=m.startswith(('CuiXu','Zhao2024','PhiMark'))
    level='registration' if m.startswith('PhiMark') else 'a0.001' if zero else 'a0.01'
    p=ROOT/c['output']/d/m/level/'S1';r=load(p/'result.json')
    a=require_admission(m,d,'S1')
    rows.append(dict(group='K1',dataset=d,method=m,parent=m,stage='S1',source=rel(p),source_config=rel(cfg),zero=zero,bits=r['recovery']['information_bits'],eligible=source_gate(r),baseline=r['recovery'],checks=r['input_checks'],embedding_complete=r.get('embedding',{}).get('complete',True)))
 for group,name in [('K2','k2_watermark_s1_v2_gpu'),('K3','k3_reconstruction_v1'),('K4','k4_mhw_domain_v1')]:
  cfg=ROOT/'configs/rp1'/f'{name}.json';c=load(cfg);o=ROOT/c['output']
  regions=sorted(p.name for p in (o/'conditions').iterdir() if p.is_dir()) if group=='K4' else ['']
  for region in regions:
   for spec in c['methods']:
    p=o/'conditions'/region/spec['id']/'a0.01';r=load(p/'result.json')
    require_admission(spec['id'],r['dataset'],r['stage'])
    rows.append(dict(group=group,dataset=r['dataset'],method=spec['id'],parent=spec['parent'],stage=r['stage'],region=region,source=rel(p),source_config=rel(cfg),spec=spec,zero=False,bits=64,eligible=source_gate(r),baseline=r['recovery'],checks=r['input_checks'],embedding_complete=True))
 for i,r in enumerate(rows):r['id']=f's{i:03d}'
 return rows

def dataset_inputs(row):
 """Original values used here only for attack coordinates/scales, never decoding."""
 g=row['group'];d=row['dataset'];o=ROOT/load(ROOT/row['source_config'])['output']
 if g=='K1':
  base=ROOT/'reports/rp1_k1_baselines_20261114'/d/'data'
  a=npz(base/'test.npz');train=npz(base/'train.npz')['x']
  features=load(ROOT/'configs/rp1'/f'k1_{d}_task_v1.json')['data']['features']
  cols=[1,7,10,11,12,13,14,15] if d=='dry_bean' else [0,2,3,4,6,7]
  mask=np.zeros(a['x'].shape,bool);mask[:,cols]=True
  return dict(shape=a['x'].shape,sd=train.std(0),mask=mask,ids=a['row_id'],features=features,cols=cols,random_axis=0,temporal_axis=None,spatial=False,reference_paths=[rel(base/'test.npz'),rel(base/'train.npz'),f'configs/rp1/k1_{d}_task_v1.json'])
 if g=='K2':
  a=npz(o/'inputs.npz');meta=load(o/'public_metadata.json');sd=a['training_sd'][:,None]
  return dict(shape=a['history'].shape,sd=sd,mask=a['mask'],names=meta['customer_names'],start=meta['start_index'],random_axis=1,temporal_axis=1,spatial=False,reference_paths=[rel(o/'inputs.npz'),rel(o/'public_metadata.json')])
 if g=='K3':
  a=npz(o/'baseline/receiver_metadata.npz');shape=(len(a['week_indices']),len(a['sensor_grid']))
  grid=a['sensor_grid'];a.update(shape=shape,mask=np.ones(shape,bool),random_axis=1,temporal_axis=0,spatial=True,grid_rows=grid//360,grid_cols=grid%360,spatial_height=180,spatial_width=360,reference_paths=[rel(o/'baseline/receiver_metadata.npz')]);return a
 a=npz(o/'inputs'/row['region']/'public_metadata.npz');shape=(len(a['t']),len(a['grid']))
 _,rr=np.unique(a['lat'],return_inverse=True);_,cc=np.unique(a['lon'],return_inverse=True)
 a.update(shape=shape,mask=np.ones(shape,bool),random_axis=1,temporal_axis=0,spatial=True,grid_rows=rr,grid_cols=cc,spatial_height=int(rr.max()+1),spatial_width=int(cc.max()+1),reference_paths=[rel(o/'inputs'/row['region']/'public_metadata.npz')]);return a

def attack_plan(data,dataset):
 shape=data['shape'];plans=[];seen={}
 def add(kind,level,rows,cols,**extra):
  rows=np.asarray(rows,np.int64);cols=np.asarray(cols,np.int64)
  sig=hashlib.sha256(rows.tobytes()+b'|'+cols.tobytes()).hexdigest()
  alias=seen.get((kind,sig)) if kind.startswith(('delete','crop')) else None
  p=dict(id=f'{kind}_{level:g}',kind=kind,level=level,rows=rows.tolist(),cols=cols.tolist(),actual_retained_cells=int(len(rows)*len(cols)),original_cells=int(np.prod(shape)),actual_retained_fraction=len(rows)*len(cols)/np.prod(shape),alias_of=alias,**extra)
  if not alias:seen[(kind,sig)]=p['id']
  plans.append(p)
 axis=data['random_axis'];n=shape[axis]
 order=sorted(range(n),key=lambda i:hashlib.sha256(f'{C["seed"]}/{dataset}/delete/{i}'.encode()).digest())
 for d in C['deleted_fractions']:
  k=max(1,int(math.floor((1-d)*n+1e-9)));keep=np.sort(order[:k]);ix=[np.arange(shape[0]),np.arange(shape[1])];ix[axis]=keep
  add('delete_random',d,*ix,unit_axis=axis,retained_units=k,original_units=n)
 axis=data['temporal_axis']
 if axis is not None:
  n=shape[axis]
  for q in C['retained_fractions']:
   k=max(1,int(math.floor(q*n+1e-9)));start=(n-k)//2;ix=[np.arange(shape[0]),np.arange(shape[1])];ix[axis]=np.arange(start,start+k)
   add('crop_time',q,*ix,unit_axis=axis,retained_units=k,original_units=n)
 if data['spatial']:
  h,w=data['spatial_height'],data['spatial_width']
  for q in C['retained_fractions']:
   hh,ww=math.ceil(math.sqrt(q)*h),math.ceil(math.sqrt(q)*w);lo,le=(h-hh)//2,(w-ww)//2
   keep=np.flatnonzero((data['grid_rows']>=lo)&(data['grid_rows']<lo+hh)&(data['grid_cols']>=le)&(data['grid_cols']<le+ww))
   add('crop_space',q,np.arange(shape[0]),keep,rectangle=[lo,lo+hh,le,le+ww],retained_units=len(keep),original_units=shape[1])
 for kind,levels in [('noise',C['normalized_noise_sd']),('quantization',C['normalized_rounding_step'])]:
  for v in levels:add(kind,v,np.arange(shape[0]),np.arange(shape[1]))
 return plans

def noise_field(shape,dataset):
 seed=int.from_bytes(hashlib.sha256(f'{C["seed"]}/{dataset}/gaussian'.encode()).digest()[:8],'big')
 return np.random.Generator(np.random.PCG64(seed)).standard_normal(shape)

def apply_attack(x,data,plan,noise):
 rr=np.asarray(plan['rows']);cc=np.asarray(plan['cols']);y=x[np.ix_(rr,cc)].copy()
 if plan['kind'] in ('noise','quantization'):
  mask=data['mask'];scale=np.broadcast_to(data['sd'],x.shape);v=plan['level']
  if plan['kind']=='noise':y[mask]=x[mask]+v*scale[mask]*noise[mask]
  else:
   delta=v*scale[mask];assert (delta>0).all();y[mask]=delta*np.rint(x[mask]/delta)
  assert np.array_equal(y[~mask],x[~mask])
 return y

def saved_carrier(row,data):
 p=ROOT/row['source']
 if row['group']=='K1':
  if row['method'].startswith('PhiMark'):return npz(p/'carrier.npz')['x']
  from k1_data_adapter import read_carrier
  return read_carrier(p/'watermarked/carrier.csv',data['features'])
 return np.load(p/({'K2':'history.npy','K3':'observations.npy','K4':'sst.npy'}[row['group']]),allow_pickle=False)

def receiver(row,data,y,plan,side):
 """No original carrier or expected payload is accepted by this interface."""
 from benchmark_contract_v1 import native_information_bits
 rr=np.asarray(plan['rows']);cc=np.asarray(plan['cols']);g=row['group'];m=row['method'];root_key=key()
 if g=='K1':
  columns=row['mutable_columns'];ix=[data['features'].index(c) for c in columns]
  x=y[:,ix];rawids=data['ids'][rr];ids=np.array([f'{row["dataset"]}/{rid}' for rid in rawids]);q=np.array(row['quantum']);sd=data['sd'][ix]
  if m=='QIM-grouped64-v2':
   from k1_qim_grouped_v2 import qim_extract
   native={'bits':qim_extract(x,ids,columns,root_key,q,row['dataset']+'/S1')}
  elif m=='Li-T-lattice64':
   from k1_watermark_adapter import li_extract
   native={'bits':li_extract(x,ids,root_key,q)}
  elif m.startswith(('ATBaM','Li2005')):
   from k1_message_extensions_v1 import extract
   native=extract(m,x,ids,root_key,q)
  elif m.startswith(('Zhang2011','Gort2017','Huang2009','DCT2010')):
   from k1_message_extensions_v2 import extract
   native=extract(m,x,ids,root_key,q,sd,side)
  elif m.startswith('SCPW'):
   from k1_scpw_adapter_v8 import extract
   native=extract(x[:,0],np.asarray(rawids,np.int64),side)
  elif m.startswith('PhiMark'):
   from k1_phimark_adapter_v1 import extract
   native=extract(x,columns,root_key,side)
  else:
   from k1_remaining_adapters_v7 import extract
   native=extract(m,x,ids,root_key,q,sd,C['alpha'],side)
  return native_information_bits(m,native,row['bits'])
 if g=='K2':
  from k2_watermark_adapter_v1 import decode
  mask=data['mask'][np.ix_(rr,cc)];coords=np.argwhere(mask);original_r=rr[coords[:,0]];original_c=cc[coords[:,1]]
  x=(y[mask]/data['sd'][original_r,0])[:,None];ids=[str(data['names'][int(i)])+'/t'+str(data['start']+int(j)) for i,j in zip(original_r,original_c)]
  return decode(row['spec'],x,ids,C['alpha'],root_key,side)
 sd=data['sd'][cc];x=(y/sd).reshape(-1,1)
 if g=='K3':
  from k3_reconstruction_v1 import decode
  ids=['g'+str(int(g))+'/w'+str(int(w)) for w in data['week_indices'][rr] for g in data['sensor_grid'][cc]]
  return decode(row['spec'],x,ids,C['alpha'],root_key,side)
 from k4_mhw_domain_v1 import decode
 ids=['g'+str(int(g))+'/d'+str(int(t)) for t in data['t'][rr] for g in data['grid'][cc]]
 return decode(row['spec'],x,ids,C['alpha'],row['region'],root_key,side)

def unsupported(row,data,plan):
 deletion=plan['kind'].startswith(('delete','crop'))
 if plan['actual_retained_cells']==0:return '截取区域没有登记的载体位置'
 if deletion and row['parent'].startswith(('WATERMILL','Farfoura-PEE','GAHSW','SDHSW')):return '当前原生辅助信息依赖原始行号或数组形状，未提供紧凑删除输入接口'
 if row['parent']=='QIM-grouped64-v2':
  n=len(plan['rows'])*len(data['cols']) if row['group']=='K1' else int(data['mask'][np.ix_(plan['rows'],plan['cols'])].sum())
  if n<64:return '原生 QIM 至少需要64个候选载体单元'
 return None

def freeze():
 if (OUT/'run_manifest.json').exists():raise RuntimeError('Already frozen')
 rows=inventory();OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'sources.json',rows)
 datasets={}
 for row in rows:
  if row['dataset'] in datasets:continue
  data=dataset_inputs(row);p=OUT/'datasets'/row['dataset'];p.mkdir(parents=True,exist_ok=True)
  plans=attack_plan(data,row['dataset']);dump(p/'attacks.json',plans);np.save(p/'noise.npy',noise_field(data['shape'],row['dataset']))
  dump(p/'metadata.json',{k:v for k,v in data.items() if k!='mask'})
  np.save(p/'attack_mask.npy',data['mask']);datasets[row['dataset']]=dict(shape=data['shape'],conditions_per_source=len(plans))
 dump(OUT/'plan_summary.json',dict(sources=len(rows),eligible_sources=sum(r['eligible'] for r in rows),excluded_sources=sum(not r['eligible'] for r in rows),planned_attack_records=sum(datasets[r['dataset']]['conditions_per_source'] for r in rows if r['eligible']),datasets=datasets))
 protected=set([CFG,ROOT/'configs/rp1/benchmark_registry_v1.json'])
 protected.update((ROOT/'scripts/rp1').glob('*robustness_single_config_v1.py'))
 protected.update((ROOT/'src/watermark/benchmark').rglob('*.py'))
 # Protect native adapters, source result evidence, carriers, all referenced metadata.
 protected.update((ROOT/'scripts/rp1').glob('k1_*.py'))
 for n in ['benchmark_contract_v1.py','k2_watermark_adapter_v1.py','k3_reconstruction_v1.py','k4_mhw_domain_v1.py']:
  protected.add(ROOT/'scripts/rp1'/n)
 for row in rows:
  protected.add(ROOT/row['source_config']);p=ROOT/row['source']
  for name in ['result.json','watermark_condition.json','extraction_side.json','side.json','receiver_certificate.json','carrier.npz','history.npy','observations.npy','sst.npy','watermarked/carrier.csv','watermarked/row_ids.npy']:
   if (p/name).is_file():protected.add(p/name)
  for path in dataset_inputs(row)['reference_paths']:protected.add(ROOT/path)
 # Preserve the previous batch's historical evidence without modifying its hashes.
 hist=load(ROOT/'reports/rp1_k3_reconstruction_20261115_v1/historical_protected.json')
 dump(OUT/'previous_historical_snapshot.json',hist)
 for p in OUT.glob('datasets/**/*'):
  if p.is_file():protected.add(p)
 protected.update([OUT/'sources.json',OUT/'plan_summary.json',OUT/'previous_historical_snapshot.json'])
 hashes={rel(p):sha(p) for p in sorted(protected)}
 dump(OUT/'run_manifest.json',dict(frozen_at=now(),files=hashes,python=sys.version,numpy=np.__version__,protocol=load(CFG),no_retries=True))
 print(json.dumps(load(OUT/'plan_summary.json'),ensure_ascii=False),flush=True)

def validate():
 m=load(OUT/'run_manifest.json');bad=[p for p,h in m['files'].items() if sha(ROOT/p)!=h]
 if bad:raise RuntimeError('Frozen inputs changed: '+str(bad))
 return len(m['files'])

def worker(source_id):
 from benchmark_contract_v1 import require_admission,score_information_bits
 row=next(r for r in load(OUT/'sources.json') if r['id']==source_id);assert row['eligible']
 require_admission(row['method'],row['dataset'],row['stage'])
 dest=OUT/'conditions'/source_id;dest.mkdir(parents=True,exist_ok=True)
 with (dest/'started.json').open('x') as f:json.dump({'at':now(),'source':row},f)
 data=dataset_inputs(row);x=saved_carrier(row,data);assert x.shape==tuple(data['shape'])
 p=ROOT/row['source'];side={}
 for n in ['extraction_side.json','side.json','receiver_certificate.json']:
  if (p/n).exists():side=load(p/n);break
 # Separate receiver inputs from the baseline/expected-message scoring record.
 receive_row={k:row[k] for k in ['group','dataset','method','bits']}
 for k in ['spec','region']:
  if k in row:receive_row[k]=row[k]
 if row['group']=='K1':
  record=load(p/'result.json')
  receive_row.update(mutable_columns=record.get('mutable_columns',[data['features'][i] for i in data['cols']]),quantum=record.get('quantum',[]))
 plans=load(OUT/'datasets'/row['dataset']/'attacks.json');noise=np.load(OUT/'datasets'/row['dataset']/'noise.npy',mmap_mode='r')
 def timeout(signum,frame):raise TimeoutError('Frozen per-condition timeout')
 signal.signal(signal.SIGALRM,timeout)
 for plan in plans:
  folder=dest/plan['id'];folder.mkdir(parents=True,exist_ok=True)
  identity=dict(source=row['source'],dataset=row['dataset'],method=row['method'],stage=row['stage'],alpha=None if row['zero'] else C['alpha'],attack=plan['kind'],level=plan['level'],protocol_sha256=sha(CFG))
  fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
  claim=ROOT/'reports/rp1_execution_claims_v1/robustness'/f'{fingerprint}.json';claim.parent.mkdir(parents=True,exist_ok=True)
  with claim.open('x') as f:json.dump(dict(at=now(),identity=identity,destination=rel(folder)),f)
  with (folder/'started.json').open('x') as f:json.dump({'at':now()},f)
  result=dict(source_id=source_id,dataset=row['dataset'],method=row['method'],parent=row['parent'],zero=row['zero'],information_bits=row['bits'],attack=plan['kind'],level=plan['level'],actual_retained_fraction=plan['actual_retained_fraction'],actual_retained_cells=plan['actual_retained_cells'],started_at=now())
  reason=unsupported(row,data,plan)
  if plan['alias_of']:result.update(status='reused_identical_subset',reference=plan['alias_of'])
  elif reason:result.update(status='unsupported',reason=reason)
  else:
   t=time.monotonic();signal.alarm(C['condition_timeout_seconds'])
   try:
    y=apply_attack(x,data,plan,noise);np.save(folder/'attacked.npy',y,allow_pickle=False);received=np.load(folder/'attacked.npy',allow_pickle=False)
    assert np.array_equal(y,received) and np.isfinite(received).all()
    result.update(attacked_sha256=sha(folder/'attacked.npy'),shape=list(received.shape))
    if plan['kind'] in ('noise','quantization'):
     scales=np.broadcast_to(data['sd'],x.shape);mask=data['mask'];delta=received[mask]-x[mask]
     result.update(attack_rmse=float(np.sqrt(np.mean(delta**2))),attack_nrmse=float(np.sqrt(np.mean((delta/scales[mask])**2))),negative_cells=int((received<0).sum()))
    bits=receiver(receive_row,data,received,plan,side)
    result.update(status='completed',recovery=score_information_bits(bits,payload(row['bits'])))
   except Exception as e:
    result.update(status='execution_error',error_type=type(e).__name__,reason=str(e),traceback=traceback.format_exc())
   finally:signal.alarm(0)
   result['seconds']=time.monotonic()-t
  result['finished_at']=now();dump(folder/'result.json',result)
  print(source_id,plan['id'],result['status'],result.get('recovery',{}).get('ber'),flush=True)
 dump(dest/'completed.json',dict(at=now(),attack_records=len(plans)))
 return source_id
