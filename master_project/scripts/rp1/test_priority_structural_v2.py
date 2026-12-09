from pathlib import Path
import hashlib,json
import numpy as np
import task_supplement_capacity_v2 as panel
from priority_structural_receivers_v2 import extract_compact
from watermark.literature_v11 import dwt_maps,geometric_index
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_priority_interfaces_20261123_v1'
rng=np.random.default_rng(20261123);x=rng.normal(8,2,(32,128));sd=np.full(32,2.);mask=np.ones(x.shape,bool);mask[:,-3:]=False;key=hashlib.sha256(b'compact-receiver-synthetic').digest();msg=hashlib.shake_256(b'compact-message').digest(16);checks=[]
for method in ['NSHGW','Dataset-DWT']:
 for L in [64,128]:
  p=panel.params(x,sd,mask,.01,L);y,_,side,_=panel.encode(method,x,sd,mask,key,msg[:L//8],p);full=panel.extract(method,y,sd,mask,key,p,side);ids=np.arange(x.size);out=extract_compact(method,y.ravel(),ids,mask,sd,key,p,side)
  assert np.array_equal(out['bits'],full);checks.append(f'{method}/{L}:全量紧凑接收与原生流程一致')
  selected=np.sort(rng.choice(ids,len(ids)//2,replace=False));rr=rng.permutation(len(selected));v=extract_compact(method,y.ravel()[selected],selected,mask,sd,key,p,side);w=extract_compact(method,y.ravel()[selected][rr],selected[rr],mask,sd,key,p,side)
  assert v==w and len(v['bits'])==L;checks.append(f'{method}/{L}:删除后保留原坐标且乱序不改变结果')
  empty=extract_compact(method,np.array([]),np.array([],int),mask,sd,key,p,side);assert empty['bits']==[-1]*L;checks.append(f'{method}/{L}:无可用观测时信息位擦除')
  for badids in [np.array([0,0]),np.array([-1,0]),np.array([0,x.size])]:
   try:extract_compact(method,np.ones(2),badids,mask,sd,key,p,side)
   except ValueError:pass
   else:raise AssertionError('Invalid coordinates accepted')
  checks.append(f'{method}/{L}:拒绝重复及越界原坐标')
  if method=='Dataset-DWT':
   # Remove one sample: exactly its native four-point coefficient frame loses a vote.
   selected=ids[ids!=0];z=extract_compact(method,y.ravel()[selected],selected,mask,sd,key,p,side)
   assert z['incomplete_frames_skipped']==1 and z['received_complete_frames']==out['received_complete_frames']-1
   assert sum(map(sum,z['votes']))==sum(map(sum,out['votes']))-1;checks.append(f'Dataset-DWT/{L}:缺失一观测仅移除对应原生系数帧的票数')
result=dict(passed=True,checks=len(checks),details=checks,real_dataset_executions=0,admission='synthetic_only',required_schema='原始公开形状、候选掩码、原坐标、尺度、参数及原生辅助信息；未逐数据集完成登记，不接入旧攻击批次')
(O/'structural_synthetic_tests.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)
