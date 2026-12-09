"""Frozen recovery configurations: saved-data utility evaluation, no embedding/search."""
from pathlib import Path
import sys,json,hashlib,time,os,traceback,argparse
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import minimum_budget_v1 as m
from scripts.rp1 import domain_expansion_v5 as domain,covertype_expansion_v1 as cover
from scripts.rp1 import scientific_existing_v1 as se,scientific_expansion_v2 as sx,evaluation_revision_v1 as ev
A=m.A;OUT=ROOT/'results/rp1_recovery_evaluation_v1';CFG=ROOT/'configs/rp1/recovery_evaluation_v1';REP=ROOT/'reports/rp1_recovery_evaluation_v1'
PAIRS=[('representation',0,1),('watermark',1,2),('total',0,2)]
SCI={'D04','D07','D09','D10','D13','D14','D18','D19','D20','D21','D22','D25'}
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(A.clean(v),ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def load(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def jobs():return A.read(m.CFG/'selected_configurations.json')['configurations']
def setup():
 p=CFG/'protocol.json'
 if p.exists():assert A.read(p)['selection_sha256']==A.sha(m.CFG/'selected_configurations.json');return
 write(p,dict(selection_sha256=A.sha(m.CFG/'selected_configurations.json'),scope='529 compatible message-method pairs; all 3 existing products, no new keys/messages/search',
  task='frozen original models and immutable targets; full original validation scoring, independent of expanded embedding support',
  controls='raw; unchanged-input export through frozen numeric representation/export; saved watermarked product',
  comparisons=['representation','watermark','total'],reuse='content-addressed evaluation cache; unchanged arrays share results; historical marked results used only with matching scope and controls',
  science='12 existing science datasets; exact existing formulas, no new application thresholds',
  no_embedding=True,no_search=True,no_training=True,cost='serial fresh-process fixed-input groups D24/D14/D04; native selected parameters fixed',
  robustness='D24 only; original records as attack unit; 5 attacks and 5 strengths, 30 attack seeds, all fixed registered credentials; missing receiver support NA'))
def selected(row):
 reg=next(j for j in jobs() if (j['dataset'],j['method'])==(row['dataset'],row['method']))
 base=m.read_entry(row);c,o=m.build(row,base)
 if reg['status']=='lower_budget_found':m.set_value(o,row['method'],reg['selected_value'])
 a=A.read(m.folder(row)/'audit.json');policy=a.get('export_policy',m.preferred_export(c['_source'],c['_spec'].get('mode','')))
 return reg,base,c,o,policy

def views(c,control,wm):
 if c.get('dem'):return None,[c['raw'],control,wm]
 a=c['a'];ids=np.flatnonzero((a['split']==3)&(a.get('eligible',True) if c.get('did') not in ('D09','D10') else True))
 # Calendar science needs all validation hours; task scoring independently uses eligible targets.
 if c.get('did') in ('D09','D10'):ids=np.flatnonzero(a['split']==3)
 raw=a['values'][ids];x0=raw.copy();xw=raw.copy();inside=np.isin(c['idx'],ids);pos=np.searchsorted(ids,c['idx'][inside]);x0[pos]=control[inside];xw[pos]=wm[inside]
 return ids,[raw,x0,xw]

def task(did,c,values):
 """Cache by actual replaced values plus indices. Keep original validation targets."""
 idx=np.asarray(c.get('idx',[]));sig=hashlib.sha256((did+A.fingerprint(values)+A.fingerprint(idx)).encode()).hexdigest();p=OUT/'task_cache'/did/(sig+'.json');q=p.with_suffix('.npz')
 if p.exists() and q.exists():return A.read(p),load(q)['prediction'],True
 start=time.monotonic()
 if did=='D25':
  from scripts.rp1 import dem_benchmark_v1 as dem
  r,arr=dem.task(c['raw'],values,c['lat']);pred=arr['candidate_slope'];result=dict(metrics={'slope_rmse_degrees':r['all_interior']['slope_degrees']['rmse']},constraints=r,indices='62x62 shared interior')
 elif did=='D24':
  a=c['a'];cache=load(cover.cover.DATA/'validation_prediction.npz');ids=cache['indices'];prob=cache['probability'].copy();keep=np.isin(idx,ids);pos=np.searchsorted(ids,idx[keep])
  prob[pos]=cover.cover.predict(values[keep],a['protected'][idx[keep]],cover.model());pred=prob
  result=dict(metrics=cover.cover.metrics(a['target'][ids],prob),indices=ids)
 elif did=='D20':
  from scripts.rp1 import prepare_ptbxl_v3 as ptb
  a=c['a'];ids=np.flatnonzero((a['split']==3)&a['eligible']);full=a['values'][ids].copy();keep=np.isin(idx,ids);full[np.searchsorted(ids,idx[keep])]=values[keep]
  model=load(ptb.DATA/'model.npz');pred=ptb.predict(ptb.features(full),model);result=dict(metrics=ptb.metrics(a['target'][ids],pred,model['threshold']),indices=ids)
 else:
  full=c['a']['values'].copy();full[idx]=values;r=domain.evaluate(did,full,'validation');pred=np.asarray(r.pop('prediction'));result=dict(metrics=r['metrics'],constraints=r.get('task_constraints',r.get('constraints',{})),indices=r.get('indices',None))
 assert np.isfinite(pred).all()
 result.update(dataset=did,input_values_sha256=A.fingerprint(values),indices_sha256=A.fingerprint(idx),seconds=time.monotonic()-start,prediction_shape=pred.shape)
 q.parent.mkdir(parents=True,exist_ok=True);tmp=q.with_name(q.name+'.'+str(os.getpid())+'.npz');np.savez_compressed(tmp,prediction=pred);tmp.replace(q);write(p,result)
 return result,pred,False

def contrasts(did,records,preds):
 out={}
 for label,a,b in PAIRS:
  ma,mb=records[a]['metrics'],records[b]['metrics'];pa,pb=preds[a],preds[b];assert pa.shape==pb.shape
  r=dict(reference_metrics=ma,marked_metrics=mb,prediction_change_rmse=float(np.sqrt(np.mean((pb-pa)**2))),scored_entries=pa.size)
  if 'macro_f1' in ma:r.update(primary_metric='macro_f1_drop_pp',primary=100*(ma['macro_f1']-mb['macro_f1']))
  elif any(k=='rmse' or k.startswith('rmse_') for k in ma):
   k=next(k for k in ma if k=='rmse' or k.startswith('rmse_'));r.update(primary_metric='rmse_relative_increase_percent',primary=100*(mb[k]-ma[k])/ma[k] if ma[k]!=0 else None,rmse_absolute_change=mb[k]-ma[k],source_metric=k)
  elif did=='D04':r.update(primary_metric='mhw_membership_change_percent',primary=100*float(np.mean(pa[...,0]!=pb[...,0])),DHW_change_rmse=float(np.sqrt(np.mean((pa[...,2]-pb[...,2])**2))))
  elif did=='D25':r.update(primary_metric='slope_change_rmse_degrees',primary=r['prediction_change_rmse'])
  else:raise ValueError((did,ma.keys()))
  if 'macro_f1' in ma:
   if did=='D20':
    from scripts.rp1 import prepare_ptbxl_v3 as ptb
    threshold=load(ptb.DATA/'model.npz')['threshold'];r['label_change_percent']=100*float(np.mean((pa>=threshold)!=(pb>=threshold)))
   elif pa.ndim==2:r['label_change_percent']=100*float(np.mean(pa.argmax(1)!=pb.argmax(1)))
   else:r['label_change_percent']=100*float(np.mean(pa!=pb))
  out[label]=r
 return out

def statistics(xs,names):
 ans=[]
 for label,a,b in PAIRS:
  x,y=[np.asarray(xs[i],float).reshape(-1,len(names)) for i in (a,b)];delta=y-x
  for j,n in enumerate(names):ans.append(dict(comparison=label,field=str(n),count=len(x),mean0=x[:,j].mean(),meanw=y[:,j].mean(),mean_change=delta[:,j].mean(),variance0=x[:,j].var(),variancew=y[:,j].var(),variance_change=y[:,j].var()-x[:,j].var(),rmse=np.sqrt(np.mean(delta[:,j]**2)),max_abs=np.max(abs(delta[:,j])),modified_fraction=np.mean(delta[:,j]!=0)))
 return ans

def science(did,c,ids,xs):
 if did not in SCI:return {}
 fields=list(map(str,c['names']));out={}
 if did in se.DATASETS:
  mm=se.metrics(did,[se.derive(did,x,fields) for x in xs]);spec=se.SPECS[did]
 elif did=='D10':
  calendar=load(ROOT/'results/rp1_scientific_expansion_v2/air_calendar.npz');assert np.array_equal(ids,calendar['indices']);mm=sx.day_metrics([sx.day_view(x,calendar['groups'],fields) for x in xs]);spec=sx.SPECS[did]
 elif did=='D22':
  gas=load(ROOT/'results/rp1_scientific_expansion_v2/gas_context.npz');assert np.array_equal(ids,gas['indices']);mm=sx.gas_metrics(xs,gas['scale']);spec=sx.SPECS[did]
 elif did=='D25':
  from scripts.rp1 import dem_benchmark_v1 as dem
  return {label:dem.task(xs[a],xs[b],c['lat'])[0] for label,a,b in PAIRS}
 elif did=='D04':return dict(status='MHW and DHW in primary task comparisons; same fixed reference and common grid-days')
 else:
  if did=='D07':vv=[ev.pde_quantities(x) for x in xs]
  elif did=='D18':
   vv=[]
   for x in xs:
    grid=x.reshape(-1,4,4,8,5)[...,0];vv.append(dict(temperature_increment=np.diff(x[...,0],axis=-1),temperature_adjacent_difference=np.concatenate([np.diff(grid,axis=1).reshape(len(x),-1),np.diff(grid,axis=2).reshape(len(x),-1)],axis=1),surface_pressure=x[...,1]))
  elif did=='D19':
   refs=A.read(ROOT/'results/rp1_evaluation_revision_v1/camels_training_references.json');vv=[ev.flow_quantities(x,c['a']['basin_id'][ids],refs) for x in xs]
  elif did=='D20':vv=[dict(waveform=x,time_derivative=np.diff(x,axis=1)/.01,lead_relation=x[:,:,fields.index('I')]+x[:,:,fields.index('III')]-x[:,:,fields.index('II')]) for x in xs]
  else:raise ValueError(did)
  for label,a,b in PAIRS:
   out[label]={k:ev.comparison(vv[a][k],vv[b][k]) for k in vv[0]}
  return out
 for label in mm:out[label]={metric:dict(unit=unit,kind=kind,**se.aggregate(mm[label][metric],kind)) for metric,unit,kind in spec}
 return out

@lru_cache(None)
def anomaly_functions():
 # Load unchanged pure evaluation functions without obsolete experiment-runner imports.
 import ast,types
 path=ROOT/'scripts/rp1/parameter_anomaly_v1.py';tree=ast.parse(path.read_text());wanted={'anomaly_metrics','scores','changes'}
 nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted];assert len(nodes)==3
 env={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
 return types.SimpleNamespace(**{k:env[k] for k in wanted})

def supplementary(did,c,ids,xs):
 if did=='D15':
  ano=anomaly_functions()
  model=load(ROOT/'results/rp1_parameter_anomaly_v1/anomaly_model/model.npz');threshold=A.read(ROOT/'results/rp1_parameter_anomaly_v1/anomaly_model/record.json')['threshold'];scores=[ano.scores(model,x) for x in xs];truth=c['a']['target'][ids]!=100;changed=np.any(xs[2]!=xs[1],axis=tuple(range(1,xs[1].ndim)))
  return dict(anomaly={label:ano.changes(truth,scores[a],scores[b],threshold) for label,a,b in PAIRS},modified_normal_records=int((changed&~truth).sum()),modified_anomaly_records=int((changed&truth).sum()),threshold=threshold)
 if did=='D21':
  from scripts.rp1 import zero_cluster_v1 as clu
  model=load(ROOT/'results/rp1_zero_cluster_v1/cluster_model/model.npz');truth=c['a']['target'][ids]
  return dict(fixed_cluster={label:clu.contrast(model,xs[a],xs[b],truth) for label,a,b in PAIRS})
 return {}

def work(row):
 p=OUT/'uses'/row['dataset']/row['method']/'record.json'
 if p.exists() and A.read(p)['status']=='complete':return A.read(p)
 start=time.monotonic();result=dict(dataset=row['dataset'],method=row['method'],status='complete',checks=[],new_embeddings=0)
 try:
  reg,base,c,o,policy=selected(row);c['did']=row['dataset'];x0=m.export(c,c['x'],policy);raw=c['raw'];tasks0=[task(row['dataset'],c,x) for x in [raw,x0]]
  # Each product refers to the same exact source input; only artifact values vary.
  result.update(message_bits=reg['message_bits'],source=reg['baseline_summary'],selection_status=reg['status'],input_sha256=A.fingerprint(raw),input_shape=raw.shape,input_indices=c.get('idx'),export_policy=policy,parameter=reg['parameter'],parameter_value=reg['selected_value'],original_required=getattr(o,'original_required',getattr(o,'capability',{}).get('original_access')),parameters=m.parameters(o))
  variants={};reuse=0
  for i,rec in enumerate(reg['configurations']):
   w=load(ROOT/rec['saved_product'])['values'];assert w.shape==raw.shape
   sig=A.fingerprint(w)
   if sig in variants:
    check=dict(variants[sig],repeat=i,reused_repeat=variants[sig]['repeat'],saved_product=rec['saved_product'],artifact_sha256=A.sha(ROOT/rec['saved_product']),side_bytes=(ROOT/rec['side_file']).stat().st_size);reuse+=1
    upper=load(ROOT/base['checks'][i]['saved_product'])['values'];check['same_as_upper']=bool(np.array_equal(w,upper))
    if check['same_as_upper']:check['upper_task']=check['task']
    else:
     tu=task(row['dataset'],c,upper);check['upper_task']=contrasts(row['dataset'],[q[0] for q in tasks0]+[tu[0]],[q[1] for q in tasks0]+[tu[1]])
   else:
    tw=task(row['dataset'],c,w);records=[q[0] for q in tasks0]+[tw[0]];preds=[q[1] for q in tasks0]+[tw[1]]
    ids,xs=views(c,x0,w);metrics=m.b.distortion(c['_metric_context'],w,reference=raw)
    check=dict(repeat=i,saved_product=rec['saved_product'],artifact_sha256=A.sha(ROOT/rec['saved_product']),output_sha256=sig,task=contrasts(row['dataset'],records,preds),input_statistics=statistics([raw,x0,w],c['names']),validation_statistics=statistics(xs,c['names']),science=science(row['dataset'],c,ids,xs),supplementary=supplementary(row['dataset'],c,ids,xs),distortion=metrics,task_cache_reused=tw[2],side_bytes=(ROOT/rec['side_file']).stat().st_size)
    # Previous successful upper configuration: reuse exactly equal arrays; otherwise evaluate saved upper product.
    upper=load(ROOT/base['checks'][i]['saved_product'])['values'];check['same_as_upper']=bool(np.array_equal(w,upper))
    if check['same_as_upper']:check['upper_task']=check['task']
    else:
     tu=task(row['dataset'],c,upper);check['upper_task']=contrasts(row['dataset'],[q[0] for q in tasks0]+[tu[0]],[q[1] for q in tasks0]+[tu[1]])
    variants[sig]=check
   result['checks'].append(check)
  result['reused_identical_repeats']=reuse
 except Exception as e:result.update(status='error',error=repr(e),traceback=traceback.format_exc())
 result['seconds']=time.monotonic()-start;write(p,result);return result
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6);ap.add_argument('--datasets',nargs='*');args=ap.parse_args();setup();pairs={(j['dataset'],j['method']) for j in jobs()};rows=[r for r in m.b.rows() if (r['dataset'],r['method']) in pairs and (not args.datasets or r['dataset'] in args.datasets)]
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  for f in as_completed([pool.submit(work,r) for r in rows]):
   r=f.result();print(r['dataset'],r['method'],r['status'],r.get('error',''),flush=True)
