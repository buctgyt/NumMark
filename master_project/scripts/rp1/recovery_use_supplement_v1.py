"""Existing QRS, paired clustering and frozen improved classifiers on saved products."""
from pathlib import Path
import sys,ast,types,hashlib,traceback,warnings
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u,zero_cluster_v1 as clu
A=u.A;OUT=u.OUT/'supplement';CACHE={}
def pure(file,names,env):
 tree=ast.parse(file.read_text());ns=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(ns)==len(names);exec(compile(ast.Module(body=ns,type_ignores=[]),str(file),'exec'),env);return types.SimpleNamespace(**{k:env[k] for k in names})

def run(did):
 if did in ('D12','D22'):
  # Original model pickle runtime is explicitly retained.
  sys.path.insert(0,str(ROOT/'artifacts/task_model_validation_v1_deps'));import joblib
  spec=A.read(ROOT/'results/rp1_task_model_validation_v1/selection.json')['selected'][did];assert A.sha(ROOT/spec['model'])==spec['model_sha256'];model=joblib.load(ROOT/spec['model'])
  if hasattr(model,'set_params'):model.set_params(n_jobs=1)
  metric=pure(ROOT/'scripts/rp1/task_model_validation_v1.py',{'metrics'},{'np':np}).metrics
 elif did=='D21':
  model=u.load(ROOT/'results/rp1_zero_cluster_v1/cluster_model/model.npz');ref=u.load(ROOT/'results/rp1_use_depth_v1/recluster/clean.npz');info=A.read(ROOT/'results/rp1_use_depth_v1/recluster/clean.json')
  depth=pure(ROOT/'scripts/rp1/use_depth_v1.py',{'align','fit_clusters','cluster_compare'},{'np':np,'warnings':warnings,'kmeans2':kmeans2,'cdist':cdist,'linear_sum_assignment':linear_sum_assignment,'clu':clu})
  base=dict(centers=ref['centers'],labels=ref['labels'],runs=info['runs'],best=info['best'])
 rows=[r for r in u.m.b.rows() if r['dataset']==did and any(j['dataset']==did and j['method']==r['method'] for j in u.jobs())]
 for row in rows:
  dest=OUT/did/row['method']/'record.json'
  if dest.exists() and A.read(dest)['status']=='complete':continue
  result=dict(dataset=did,method=row['method'],status='complete',checks=[],new_embeddings=0)
  try:
   reg,old,c,o,policy=u.selected(row);c['did']=did;x0=u.m.export(c,c['x'],policy)
   for i,rec in enumerate(reg['configurations']):
    w=u.load(ROOT/rec['saved_product'])['values'];ids,xs=u.views(c,x0,w);digests=[A.fingerprint(x) for x in xs];meta=dict(repeat=i,saved_product=rec['saved_product'],candidate_sha256=A.sha(ROOT/rec['saved_product']))
    if did=='D20':
     fields=list(map(str,c['names']));vv=[]
     for key,x in zip(digests,xs):
      if key not in CACHE:CACHE[key]=u.sx.peak_view(x,fields)
      vv.append(CACHE[key])
     mm=u.sx.peak_comparisons(vv);comp={label:{k:dict(unit=unit,kind=kind,**u.se.aggregate(mm[label][k],kind)) for k,unit,kind in u.sx.SPECS[did]} for label in mm}
     result['checks'].append(dict(**meta,comparisons=comp,full_records=len(ids),scoring='II/V5, fixed XQRS; output consistency only'))
    elif did=='D21':
     assert np.array_equal(ids,ref['indices']);zs=[(x-model['mean'])/model['scale'] for x in xs];fits=[]
     for j,(key,z) in enumerate(zip(digests,zs)):
      if key not in CACHE:CACHE[key]=base if j==0 else depth.fit_clusters(z,ref['starts'])
      fits.append(CACHE[key])
     inside=c['idx'][np.isin(c['idx'],ids)];support=np.searchsorted(ids,inside);truth=c['a']['target'][ids]
     comp={label:depth.cluster_compare(zs[a],fits[a],zs[b],fits[b],truth,support) for label,a,b in u.PAIRS};result['checks'].append(dict(**meta,comparisons=comp,full_records=len(ids),initializations=5))
    else:
     truth=c['a']['target'][ids];classes=np.unique(c['a']['target'][c['a']['split']==0]);pp=[]
     for key,x in zip(digests,xs):
      if key not in CACHE:
       f=np.column_stack([x,c['a']['protected_encoded'][ids]]) if did=='D12' else x
       CACHE[key]=model.predict(f)
      pp.append(CACHE[key])
     mm=[metric(truth,p,classes) for p in pp];comp={label:dict(reference=mm[a],watermarked=mm[b],macro_f1_drop_pp=100*(mm[a]['macro_f1']-mm[b]['macro_f1']),label_change_percent=100*np.mean(pp[a]!=pp[b])) for label,a,b in u.PAIRS}
     result['checks'].append(dict(**meta,model=spec,comparisons=comp,full_records=len(ids)))
  except Exception as e:result.update(status='error',error=repr(e),traceback=traceback.format_exc())
  u.write(dest,result);print(did,row['method'],result['status'],result.get('error',''),flush=True)
if __name__=='__main__':run(sys.argv[1])
