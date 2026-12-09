"""Fixed author marineHeatWaves calls and separately governed numerical carriers."""
from pathlib import Path
import datetime, hashlib, importlib.util, json, sys, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import k1_qim_grouped_v2 as qim
import k1_watermark_adapter as li
import k1_message_extensions_v1 as e1
import k1_message_extensions_v2 as e2
from benchmark_contract_v1 import budget_metrics
CFG=ROOT/'configs/rp1/k4_mhw_domain_v1.json'
C=json.loads(CFG.read_text());OUT=ROOT/C['output'];DATA=ROOT/C['source_data']

def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def credentials():return hashlib.sha256(b'K1-utility-20261114/key').digest(),hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
def dataset(region):return 'oisst_v21_daily_'+region
def condition_path(region,spec,alpha):return OUT/'conditions'/region/spec['id']/('a'+format(alpha,'g'))
def inputs(region):
 a=np.load(OUT/'inputs'/region/'arrays.npz')
 return {k:a[k] for k in a.files}
def identities(a):return ['g'+str(int(g))+'/d'+str(int(t)) for t in a['t'] for g in a['grid']]
def working(x,sd):return (x/sd).reshape(-1,1)
def restore(x,sd,shape):return x.reshape(shape)*sd
def context(region):return dataset(region)+'/S3/2012-2021/sst_over_reference_sd'

def encode(spec,x,ids,alpha,region,key,payload):
 parent=spec['parent'];q=np.array([alpha/spec['divisor']]);side={}
 if parent=='QIM-grouped64-v2':
  y=qim.qim_embed(x,ids,['sst_over_reference_sd'],key,payload,q,context(region));conv=x.copy();diag={'selected_scalar_cells':x.size,'candidate_scalar_cells':x.size,'aggregation':'mean normalized squared-distance evidence'}
 elif parent=='Li-T-lattice64':y,conv,diag=li.li_embed(x,ids,key,payload,q)
 elif parent in (e1.AT,e1.LI):y,conv,diag=e1.embed(parent,x,ids,key,payload,q)
 else:y,conv,side,diag=e2.embed(parent,x,ids,key,payload,q,np.ones(1))
 return y,conv,side,diag

def decode(spec,x,ids,alpha,region,key,side):
 parent=spec['parent'];q=np.array([alpha/spec['divisor']])
 if parent=='QIM-grouped64-v2':r={'bits':qim.qim_extract(x,ids,['sst_over_reference_sd'],key,q,context(region))}
 elif parent=='Li-T-lattice64':r={'bits':li.li_extract(x,ids,key,q)}
 elif parent in (e1.AT,e1.LI):r=e1.extract(parent,x,ids,key,q)
 else:r=e2.extract(parent,x,ids,key,q,np.ones(1),side)
 b=np.asarray(r[spec['native_field']]);assert b.shape==(64,) and np.isin(b,[-1,0,1]).all()
 return b.astype(np.int8)

def checks(x,y,sd,alpha):
 r=budget_metrics(x,y,sd,list(range(x.shape[1])),alpha,alpha)
 sf=load(DATA/'extraction.json')['scale_factor']
 r.update(finite=bool(np.isfinite(y).all()),physical_range_pass=bool(((y>=-300*sf)&(y<=4500*sf)).all()),modified_cells=int(np.count_nonzero(x!=y)),all_cells=x.size,max_abs_change_C=float(np.max(abs(y-x))),rmse_C=float(np.sqrt(np.mean((y-x)**2))))
 r['constraints_pass']=r['finite'] and r['physical_range_pass'] and r['immutable_fields_unchanged']
 r['status']='valid' if r['constraints_pass'] and r['budget_pass'] else 'invalid'
 return r

def author():
 spec=importlib.util.spec_from_file_location('marineHeatWaves_pinned',OUT/C['author_runtime'])
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def detect_column(m,t,x,tc,xc):
 if not np.isfinite(x).all() or not np.isfinite(xc).all():raise ValueError('Nonfinite SST rejected before author detect')
 return m.detect(t,x.copy(),alternateClimatology=[tc,xc.copy()],**C['detect'])

def calculate(region,x,destination,baseline=False):
 """Run the complete author routine, including its fixed reference climatology."""
 p=Path(destination);p.mkdir(parents=True,exist_ok=True)
 with (p/'started.json').open('x') as f:json.dump({'at':now(),'kind':'original' if baseline else 'utility'},f)
 a=inputs(region);assert x.shape==a['original'].shape and np.isfinite(x).all()
 m=author();membership=np.zeros(x.shape,bool);threshold=np.empty_like(x);seasonal=np.empty_like(x);events=[]
 base=None if baseline else np.load(OUT/'baseline'/region/'arrays.npz')
 start=time.monotonic()
 for j,g in enumerate(a['grid']):
  mhw,clim=detect_column(m,a['t'],x[:,j],a['tc'],a['climate'][:,j])
  assert not clim['missing'].any()
  threshold[:,j]=clim['thresh'];seasonal[:,j]=clim['seas']
  if base is not None:
   assert np.array_equal(clim['thresh'],base['threshold'][:,j])
   assert np.array_equal(clim['seas'],base['seasonal'][:,j])
  for k,(s,e) in enumerate(zip(mhw['index_start'],mhw['index_end'])):
   s=int(s);e=int(e);membership[s:e+1,j]=True
   events.append({'column':j,'grid':int(g),'start':s,'end':e,'start_date':str(a['dates'][s]),'end_date':str(a['dates'][e]),'duration':int(mhw['duration'][k]),'intensity_max_C':float(mhw['intensity_max'][k]),'touches_host_edge':s==0 or e==len(x)-1,'crosses_year':str(a['dates'][s])[:4]!=str(a['dates'][e])[:4],'overlaps_score':bool(a['score'][s:e+1].any())})
  if (j+1)%64==0:print(region,p.name,'cells',j+1,'/',x.shape[1],flush=True)
 np.savez_compressed(p/'arrays.npz',membership=membership,threshold=threshold,seasonal=seasonal)
 dump(p/'events.json',events)
 scored=membership[a['score']];result={'status':'completed','region':region,'cells':x.shape[1],'host_days':len(x),'score_days':int(a['score'].sum()),'score_grid_days':scored.size,'event_count_full_host':len(events),'events_overlapping_score':sum(e['overlaps_score'] for e in events),'member_grid_days':int(scored.sum()),'touching_edge_events':sum(e['touches_host_edge'] for e in events),'cross_year_events':sum(e['crosses_year'] for e in events),'seconds':time.monotonic()-start}
 if base is not None:
  ref=base['membership'][a['score']];changed=int(np.count_nonzero(scored!=ref))
  result.update(changed_grid_days=changed,change_fraction=changed/scored.size,change_percent=100*changed/scored.size,lost_member_days=int(np.count_nonzero(ref&~scored)),added_member_days=int(np.count_nonzero(~ref&scored)))
 dump(p/'result.json',result);return result
