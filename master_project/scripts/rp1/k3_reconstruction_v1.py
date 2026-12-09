"""Author POD/QR reconstruction equations and raw-message observation profiles."""
from pathlib import Path
import datetime,hashlib,json,sys
import numpy as np
from scipy import linalg
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
CFG=ROOT/'configs/rp1/k3_reconstruction_v1.json';C=json.loads(CFG.read_text());OUT=ROOT/C['output']
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+'\n')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def credentials():return hashlib.sha256(b'K1-utility-20261114/key').digest(),hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
def path(spec,alpha):return OUT/'conditions'/spec['id']/('a'+format(alpha,'g'))
def model():
 with np.load(OUT/'baseline/model.npz') as z:return {k:z[k] for k in z.files}
def metadata():
 with np.load(OUT/'baseline/receiver_metadata.npz') as z:return {k:z[k] for k in z.files}
def identities(meta):return ['g'+str(int(g))+'/w'+str(int(w)) for w in meta['week_indices'] for g in meta['sensor_grid']]
def working(x,sd):return (x/sd).reshape(-1,1)
def restore(x,sd,shape):return x.reshape(shape)*sd

def encode(spec,x,ids,alpha,key,payload):
 import k1_qim_grouped_v2 as qim
 import k1_watermark_adapter as li
 import k1_message_extensions_v1 as e1
 import k1_message_extensions_v2 as e2
 parent=spec['parent'];q=np.array([alpha/spec['divisor']]);side={}
 if parent=='QIM-grouped64-v2':
  y=qim.qim_embed(x,ids,['sst_over_training_sd'],key,payload,q,C['dataset']+'/S1/observations100');conv=x.copy();diag={'selected_scalar_cells':x.size,'candidate_scalar_cells':x.size,'aggregation':'mean normalized squared-distance evidence'}
 elif parent=='Li-T-lattice64':y,conv,diag=li.li_embed(x,ids,key,payload,q)
 elif parent in (e1.AT,e1.LI):y,conv,diag=e1.embed(parent,x,ids,key,payload,q)
 else:y,conv,side,diag=e2.embed(parent,x,ids,key,payload,q,np.ones(1))
 return y,conv,side,diag

def decode(spec,x,ids,alpha,key,side):
 import k1_qim_grouped_v2 as qim
 import k1_watermark_adapter as li
 import k1_message_extensions_v1 as e1
 import k1_message_extensions_v2 as e2
 parent=spec['parent'];q=np.array([alpha/spec['divisor']])
 if parent=='QIM-grouped64-v2':r={'bits':qim.qim_extract(x,ids,['sst_over_training_sd'],key,q,C['dataset']+'/S1/observations100')}
 elif parent=='Li-T-lattice64':r={'bits':li.li_extract(x,ids,key,q)}
 elif parent in (e1.AT,e1.LI):r=e1.extract(parent,x,ids,key,q)
 else:r=e2.extract(parent,x,ids,key,q,np.ones(1),side)
 b=np.asarray(r[spec['native_field']]);assert b.shape==(64,) and np.isin(b,[-1,0,1]).all();return b.astype(np.int8)

def checks(x,y,sd,alpha):
 from benchmark_contract_v1 import budget_metrics
 r=budget_metrics(x,y,sd,list(range(x.shape[1])),alpha,alpha);limits=load(OUT/'data_quality.json')['valid_range_C']
 r.update(finite=bool(np.isfinite(y).all()),physical_range_pass=bool(((y>=limits[0])&(y<=limits[1])).all()),modified_cells=int(np.count_nonzero(x!=y)),observation_cells=x.size,max_abs_change_C=float(np.max(abs(y-x))),input_rmse_C=float(np.sqrt(np.mean((y-x)**2))))
 r['constraints_pass']=r['finite'] and r['physical_range_pass'] and r['immutable_fields_unchanged'];r['status']='valid' if r['constraints_pass'] and r['budget_pass'] else 'invalid';return r

def coefficients(observations,m):
 b=m['basis'][m['sensors']];rhs=(observations-m['mean'][m['sensors']]).T
 return linalg.solve(b,rhs,assume_a='gen',check_finite=True).T

def score(coeff,m,truth,reference=None,save_full=None):
 """Stream full fields, scoring only fixed unobserved cells; no spatial subsampling."""
 hidden=m['hidden'];basis=m['basis'];mean=m['mean'];sse=[];out_sse=[];maxerr=0.
 for lo in range(0,len(coeff),32):
  hi=min(lo+32,len(coeff));pred=coeff[lo:hi]@basis.T+mean
  assert np.isfinite(pred).all()
  if save_full is not None:save_full[lo:hi]=pred
  err=pred[:,hidden]-truth[lo:hi,hidden];sse.extend(np.sum(err**2,axis=1));maxerr=max(maxerr,float(np.max(abs(err))))
  if reference is not None:out_sse.extend(np.sum((pred[:,hidden]-reference[lo:hi,hidden])**2,axis=1))
 n=len(coeff)*int(hidden.sum());r={'rmse_C':float(np.sqrt(np.sum(sse)/n)),'sse':float(np.sum(sse)),'score_cells':n,'weeks':len(coeff),'unobserved_cells':int(hidden.sum()),'max_abs_error_C':maxerr,'per_week_rmse_C':np.sqrt(np.array(sse)/hidden.sum()).tolist()}
 if reference is not None:r.update(output_rmse_C=float(np.sqrt(np.sum(out_sse)/n)),per_week_output_rmse_C=np.sqrt(np.array(out_sse)/hidden.sum()).tolist())
 return r

def evaluate(observations,destination):
 p=Path(destination);p.mkdir(parents=True,exist_ok=True)
 with (p/'started.json').open('x') as f:json.dump({'at':now()},f)
 m=model();truth=np.load(OUT/'inputs/evaluation.npy',mmap_mode='r');base=np.load(OUT/'baseline/reconstructed.npy',mmap_mode='r')
 coef=coefficients(observations,m);np.save(p/'coefficients.npy',coef);r=score(coef,m,truth,base)
 clean=load(OUT/'baseline/result.json')['reconstruction']['rmse_C'];assert clean>0
 r.update(rmse_relative_increase_percent=100*(r['rmse_C']/clean-1),rmse_absolute_increase_C=r['rmse_C']-clean,original_rmse_C=clean)
 dump(p/'result.json',r);return r
