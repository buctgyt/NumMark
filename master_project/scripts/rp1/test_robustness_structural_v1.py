"""Synthetic checks only; never extract a real saved research carrier."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import robustness_six_numeric_adapter_v1 as base
import robustness_structural_adapter_v1 as ad
from run_six_numeric_robustness_v1 import dump
R=base.R;O=R/'reports/rp1_six_structural_robustness_20261122_v1'
checks=[]
def check(name,condition):
 assert condition,name
 checks.append(name)

def main():
 rng=np.random.default_rng(3001);x=rng.uniform(1,5,(24,64));sd=np.ones(24);mask=np.ones(x.shape,bool);key=hashlib.sha256(b'synthetic-structural-key').digest();msg=b'12345678'
 jobs=json.loads((R/'reports/rp1_six_numeric_robustness_20261122_v1/jobs.json').read_text())
 for name in ['Farfoura','HGW','Hu2009','SelfID','WATERMILL']:
  if name=='WATERMILL':mod=base.module('task_supplement_adapter_v1');p=mod.params(x,sd,mask,.01)
  else:mod=base.module('mhw_nine_adapter_v1');p=mod.params(name,.01,[100]*24)
  payload=msg[:4] if name=='SelfID' else msg
  y,conv,side,diag=mod.encode(name,x,sd,mask,key,payload,p)
  original=mod.extract(name,y,sd,mask,key,p,side)
  expected=np.asarray(original if not isinstance(original,dict) else original['paper_bits' if name=='Hu2009' else 'bits'])
  impl=next(j['carrier']['实现版本'] for j in jobs if j['carrier']['数据集']=='Electricity' and j['carrier']['算法']==name)
  v=dict(route='panel',name=name,impl=impl,key=key,side=side,original_shape=x.shape,mask=mask,working_sd=sd,params=p,bits=len(payload)*8,source=mod.__name__)
  full={'flat':np.arange(x.size)};got=ad.receive(v,y.ravel(),full);check(name+' full native equivalence',np.array_equal(got,expected))
  keep=np.flatnonzero((np.arange(x.size)%5)!=0);got=ad.receive(v,y.ravel()[keep],{'flat':keep});check(name+' compact bit shape',got.shape==(len(payload)*8,) and np.isin(got,[-1,0,1]).all())
  # Same public observations encoded as time x entity must receive identically.
  sea=dict(v,route='sea_panel',original_shape=x.T.shape,mask=mask.T)
  flat=(keep%x.shape[1])*x.shape[0]+keep//x.shape[1];order=np.argsort(flat);f=flat[order];rr=np.arange(x.shape[1]);cc=np.arange(x.shape[0])
  fullsea=ad.receive(sea,y.T,{'rows':rr,'cols':cc});check(name+' sea transpose equivalence',np.array_equal(fullsea,expected))
  # Sparse selection presented in sea flattening has same original identity.
  sparse=ad.receive(sea,y.T.ravel()[f],{'flat':f});check(name+' sparse coordinate equivalence',np.array_equal(sparse,got))
 # Attack nesting, original indices, and actual counts, synthetic records.
 v=dict(x=np.arange(2000).reshape(250,8),dataset='synthetic',stage='S2')
 plans=list(ad.selections(v,{'数据集':'HTRU2'}));d=[p for p in plans if p['attack']=='delete_random']
 check('deletion nesting',all(set(b['rows']).issubset(a['rows']) for a,b in zip(d,d[1:])))
 check('retention floor',len(d[-1]['rows'])==12)
 c=[p for p in plans if p['attack']=='crop_records_center'];check('crop center',np.array_equal(c[-1]['rows'],np.arange(112,137)))
 # Every source dispatch route is known; static, no actual dataset extraction.
 sources={}
 for j in jobs:
  c=j['carrier'];v=base.load(c);limit=ad.receiver_limit(v)
  if not limit:
   if v['route'] in ['panel','sea_panel']:check(j['id']+' admitted panel route',v['name'] in ['Farfoura','HGW','Hu2009','SelfID','WATERMILL'])
   if v['name']=='SCPW':check(j['id']+' integral SCPW IDs',np.array_equal(np.asarray(v['rawids']).astype(str),np.asarray(v['rawids']).astype(np.int64).astype(str)))
  sources[j['id']]=dict(route=v['route'],limit=limit)
 dump(O/'synthetic_tests.json',dict(status='passed',checks=len(checks),names=checks,real_extractions=0,source_route_review=sources))
 print('passed',len(checks),'synthetic/static checks')
if __name__=='__main__':main()
