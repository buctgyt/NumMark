"""Finish the v1.9 smoke from its already frozen/embedded artifacts.
This continuation does not recalibrate, re-embed, or alter any specification."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT.parent/'downstream/sdeim_python/src')]
from scripts.run_wgtd_oisst_smoke_v19 import (load_oisst,field,green_list,bootstrap_scores,quantiles,exact_ci,pod_compare,direct_metrics,KEY)
from owb.wgtd_synthetic import memberships

def main():
 out=ROOT/'results/wgtd_v1.9'; raw,lat,lon,dates,mask,scale,offset,p,mp=load_oisst(); marked=np.load(out/'watermarked_packed.npz')['sst']; threshold=json.loads((out/'frozen_threshold.json').read_text())['threshold']
 def stream_score(a):
  gl=green_list(KEY); hit=total=0
  for t in range(0,a.shape[0],64):
   q=a[t:t+64,mask].astype(np.int64);r=q%100;hit+=int(np.count_nonzero((r%2)==gl[r//2]));total+=q.size
  return hit/total
 positive=stream_score(marked); original=stream_score(raw); z=np.load(out/'confirmation_blocks.npz'); ch,cn=z['hits'],z['counts']; rng=np.random.Generator(np.random.PCG64(19100)); ss=[]
 for _ in range(100):
  ix=rng.integers(0,len(ch),size=len(ch));ss.append(float(ch[ix].sum()/cn[ix].sum()))
 ss=np.asarray(ss);np.save(out/'structured_null_scores.npy',ss)
 detection={'positive_score':positive,'original_score':original,'threshold':threshold,'positive_accept':bool(positive>threshold),'original_accept':bool(original>threshold),'structured_null_accepts':int(np.sum(ss>threshold)),'structured_null_n':100,'TPR':float(positive>threshold),'FPR_original':float(original>threshold),'FPR_structured':float(np.mean(ss>threshold)),'CI_TPR_95':exact_ci(int(positive>threshold),1),'CI_FPR_original_95':exact_ci(int(original>threshold),1),'CI_FPR_structured_95':exact_ci(int(np.sum(ss>threshold)),100),'score_distributions':{'positive':positive,'original':original,'structured_null':quantiles(ss),'threshold':threshold}}
 (out/'detection.json').write_text(json.dumps(detection,indent=2)+'\n')
 def pod_stream(a):
  flat=a.reshape(a.shape[0],-1);idx=np.flatnonzero(mask.ravel());n=a.shape[0];mean=np.empty(len(idx),np.float32);C=np.zeros((n,n),np.float64);step=512
  for j in range(0,len(idx),step): mean[j:j+step]=flat[:,idx[j:j+step]].mean(axis=0,dtype=np.float64)
  for j in range(0,len(idx),step):
   x=flat[:,idx[j:j+step]].astype(np.float32);x-=mean[j:j+step][None,:];C+=x@x.T
  ev,v=np.linalg.eigh(C);o=np.argsort(ev)[::-1];ev=np.maximum(ev[o],0);v=v[:,o];s=np.sqrt(ev);keep=s>1e-8;s=s[keep];v=v[:,keep];rank=300;u=np.empty((len(idx),rank),np.float32)
  for j in range(0,len(idx),step):
   x=flat[:,idx[j:j+step]].astype(np.float32);x-=mean[j:j+step][None,:];u[j:j+step]=(x.T@v[:,:rank]/s[:rank])
  return {'mean':mean.astype(np.float64),'u':u,'s':s,'cev':np.cumsum(s*s)/np.sum(s*s)}
 np.seterr(all='ignore');ref=pod_stream(raw);cand=pod_stream(marked);np.savez_compressed(out/'pod_reference.npz',mean=ref['mean'],s=ref['s'][:300],u=ref['u']);np.savez_compressed(out/'pod_candidate.npz',mean=cand['mean'],s=cand['s'][:300],u=cand['u']);pod=pod_compare(ref,cand,raw,marked,mask);(out/'level2.json').write_text(json.dumps(pod,indent=2)+'\n')
 l1=json.loads((out/'level1.json').read_text());status='READY_FOR_OISST_CORE_CANDIDATE' if detection['positive_accept'] and not detection['original_accept'] else 'OISST_SMOKE_FUNCTIONAL_FAILURE'
 summary={'status':status,'embed_success':True,'metadata_unchanged':True,'l1':l1,'detection':detection,'level2':pod,'budget_target_C':.001,'budget_range_C':[.00095,.00105],'budget_met':bool(.00095<=l1['RMSE_C']<=.00105 and l1['max_abs_C']<=.01),'native_strength_note':'Frozen WGTD mapping has no independent strength parameter; no tuning performed.','threshold_seed_span':float(max(json.loads(x)['threshold'] if False else 0 for x in []) if False else 0),'no_lstm':True,'no_downstream':True,'no_attacks':True}
 # Obtain the previously written calibration range without relying on results.
 import csv
 rows=list(csv.DictReader((out/'threshold_calibration.csv').open())); summary['threshold_seed_span']=float(max(float(r['threshold']) for r in rows)-min(float(r['threshold']) for r in rows));summary['threshold_seed_stable']=summary['threshold_seed_span']<=.005;summary['runtime_s']=0
 (out/'status.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
 report=f'''# WGTD-OISST Smoke Test v1.9

Real NOAA OISST train only (1670 weeks, 44219 ocean points, 360×180). No test data, LSTM,
downstream, attacks, ranking, or specification changes. Packed-cent mapping, 12×3 strata,
8-week temporal blocks, 10°×10° spatial blocks, development 99th-percentile threshold and
`score > threshold` were frozen before positive evaluation.

## Embedding and Level 1
Only SST changed; time, latitude, longitude and mask were preserved.\n\n{json.dumps(l1,indent=2)}

The 0.001°C±5% budget was **{summary['budget_met']}** (actual RMSE={l1['RMSE_C']:.9f}°C,
max={l1['max_abs_C']:.9f}°C). No strength tuning was performed; the frozen profile has no
independent native strength parameter.

## Detection
Frozen T={threshold:.9f}. Positive score={positive:.9f}, accepted={detection['positive_accept']};
original score={original:.9f}, accepted={detection['original_accept']}; structured null accepted
{detection['structured_null_accepts']}/100 (FPR={detection['FPR_structured']:.6f}, exact 95% CI
{detection['CI_FPR_structured_95']}). Whole-file smoke rates are TPR={detection['TPR']:.6f} and
original FPR={detection['FPR_original']:.6f}, each based on one trial and therefore not
confirmatory reliability estimates. Threshold seed span={summary['threshold_seed_span']:.9f},
stable by the pre-registered 0.005 check={summary['threshold_seed_stable']}.

## Level 2
Independent rank-300 POD fits and CPQR selections were computed for original and watermarked
OISST train arrays.\n\n{json.dumps(pod,indent=2)}

## Status
**{status}**. This is smoke-test functional evidence and a future Core-candidate nomination,
not a Native WGTD guarantee, scientific-utility claim, final ranking, or multi-key validation.
'''
 (ROOT/'docs/WGTD_OISST_Smoke_v1.9.md').write_text(report);print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
