"""Shared processing-only task outputs; never rerun an unchanged zero-watermark task."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import zero_expansion_v2 as z
from scripts.rp1.report_budget_processing_v6 import comparison
CFG=ROOT/'configs/rp1/zero_expansion_v2/task_protocol.json'
def run():
 cfg=z.check();files={z.rel(Path(__file__)):z.sha(Path(__file__)),z.rel(z.CFG):z.sha(z.CFG)}
 config=dict(files=files,operations=['round_1q','q2','q4','float32'],control='old v9 original predictions; full fixed model; original inputs shared across methods',
  affected='input-row alignment for lagged Air; source window/row membership otherwise',
  unsupported='delete/insert/subset task not run: requires separate missing-input protocol; detector test is still executed',
  reuse='same512-row input repeats share task output; unmodified task uses saved original results')
 if CFG.exists():assert z.read(CFG)==config
 else:z.write(CFG,config)
 entries=[];cache={}
 for d in z.DATASETS:
  a,m,rep,idx,neg,raw,*_=z.old.context(d,'validation')
  control=z.old.OUT/'controls'/d/'validation'
  with np.load(control/'arrays.npz') as f:base=f['original_prediction']
  original_metrics=z.read(control/'record.json')['original_metrics']
  for size in [64,512]:
   for r in range(3):
    ip=z.inputdir(d,'validation',r,size);meta=z.read(ip/'record.json');j=dict(dataset=d,phase='validation',repeat=r,size=size);x,y,ids,q=z.inputs(j);start=meta['flat_start']
    for op in config['operations']:
     signature=(d,size,start,op)
     if signature in cache:entries.append(dict(**j,operation=op,reused=True,record=cache[signature]));continue
     folder=z.OUT/'shared_tasks'/d/f'n{size}'/f'start{start}'/op;folder.mkdir(parents=True,exist_ok=True);path=folder/'record.json'
     if path.exists():
      rec=z.read(path);assert z.sha(folder/'prediction.npz')==rec['prediction_sha256']
     else:
      if op=='float32':processed=x.astype(np.float32).astype(x.dtype)
      else:
       factor=1 if op=='round_1q' else int(op[1:]);processed=(np.rint(x/q/factor)*q*factor).astype(x.dtype)
      values=a['values'].copy();local=raw.copy();flat=local.reshape(-1,local.shape[-1]);np.testing.assert_array_equal(flat[start:start+size],x);flat[start:start+size]=processed;values[idx]=local
      task=z.old.old.evaluate(d,values,'validation');pred=task['prediction']
      changed_rows=idx[np.any(local.reshape(len(local),-1)!=raw.reshape(len(raw),-1),axis=1)]
      if d=='D10':
       phase=a['split'][a['task_target_indices']]==3;affected=np.isin(a['task_input_indices'][phase],changed_rows).any(axis=1)
      else:
       score_idx=np.flatnonzero((a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool)));affected=np.isin(score_idx,changed_rows)
      assert len(affected)==len(pred);np.testing.assert_array_equal(pred[~affected],base[~affected])
      np.savez_compressed(folder/'prediction.npz',prediction=pred,affected=affected)
      rec=dict(**j,operation=op,flat_start=start,input_sha256=z.sha(ip/'arrays.npz'),task_protocol_sha256=z.sha(CFG),original_metrics=original_metrics,
       processed_metrics=task['metrics'],task_constraints=task.get('task_constraints',{}),affected=int(affected.sum()),total=len(pred),
       processing_change_full=comparison(d,base,pred),processing_change_affected=comparison(d,base[affected],pred[affected]) if affected.any() else {},
       watermark_added_task_change=0.,new_training=False,source_control=z.rel(control/'record.json'),source_control_sha256=z.sha(control/'record.json'),
       prediction_sha256=z.sha(folder/'prediction.npz'))
      z.write(path,rec)
     cache[signature]=z.rel(path);entries.append(dict(**j,operation=op,reused=False,record=z.rel(path)))
 z.write(z.OUT/'task_index.json',dict(unique_task_evaluations=len(cache),references=len(entries),records=entries,
  unmodified_task_recomputed=0,new_training=0,scope='processing-only, shared by all methods; subset tasks explicitly unsupported'))
 print('SHARED_TASKS',len(cache),'REFERENCES',len(entries),flush=True)
if __name__=='__main__':run()
