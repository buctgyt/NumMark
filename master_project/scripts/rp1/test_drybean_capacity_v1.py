"""Synthetic-only equivalence and receiver tests; no real dataset extraction."""
from pathlib import Path
import json,hashlib,inspect
import numpy as np
import drybean_capacity_adapters_v1 as cap
from k1_qim_grouped_v2 import qim_embed,decode_details
from k1_watermark_adapter import li_embed,li_extract
from k1_message_extensions_v1 import embed as ext_embed,extract as ext_extract
from k1_remaining_adapters_v7 import embed as old_embed,extract as old_extract
import farfoura_rowwise_v2 as old_far
from watermark.benchmark.common import json_value
from atbam_capacity_v1 import ATBaMCapacity,arnold
from watermark.benchmark.image_payload_v1 import arnold as arnold64
import task_supplement_capacity_v2 as panel
import task_supplement_adapter_v1 as panel_old
R=Path(__file__).resolve().parents[2]
def main():
 rng=np.random.default_rng(20261123);x=rng.normal(80,8,(2048,8));ids=np.array([f'synthetic/{i}' for i in range(len(x))]);cols=[f'f{j}' for j in range(8)];q=np.full(8,.1);sd=np.full(8,100.);key=hashlib.sha256(b'capacity-synthetic-v2').digest();message=hashlib.shake_256(b'capacity-synthetic-message').digest(128);checks=[]
 methods=['QIM-grouped64-v2','Li-T-lattice64','Li2005-lattice64-v1','WATERMILL-k1-v7','HGW-k1-v7','NSHGW-k1-v7','SDHSW-k1-v7','Farfoura-rowwise64-k1-completion-v1','ATBaM-lattice64-v1']
 for m in methods:
  xx=x[:,:1] if m.startswith('ATBaM') else x;cc=cols[:xx.shape[1]];qq=q[:xx.shape[1]];ss=sd[:xx.shape[1]];payload=message[:8]
  y,side,diag=cap.embed(m,xx,ids,cc,key,payload,qq,ss,.01);n=cap.extract(m,y,ids,cc,key,qq,ss,.01,64,side)
  if m.startswith('QIM'):old=qim_embed(xx,ids,cc,key,payload,qq,'dry_bean/S1');before=decode_details(old,ids,cc,key,qq,'dry_bean/S1')
  elif m.startswith('Li-T'):old,_,_=li_embed(xx,ids,key,payload,qq);before={'bits':li_extract(old,ids,key,qq)}
  elif m.startswith(('Li2005','ATBaM')):old,_,_=ext_embed(m,xx,ids,key,payload,qq);before=ext_extract(m,old,ids,key,qq)
  elif m.startswith('Farfoura'):old,os,_=old_far.embed(xx,ids,cc,key,payload,qq);before=old_far.extract(old,ids,cc,key,qq,os)
  else:old,_,os,_=old_embed(m,xx,ids,key,payload,qq,ss,.01);before=old_extract(m,old,ids,key,qq,ss,.01,os)
  field='paper_bits' if m.startswith('ATBaM') else 'bits'
  assert np.array_equal(y,old),m;assert n[field]==before[field],m;checks.append(m+':64位嵌入逐值及原生提取逐位一致')
  for L in ([16,256,1024] if m.startswith('ATBaM') else [8,128,1024]):
   yy,s,_=cap.embed(m,xx,ids,cc,key,message[:L//8],qq,ss,.01);v=cap.extract(m,yy,ids,cc,key,qq,ss,.01,L,s)
   assert len(v[field])==L and np.isin(v[field],[-1,0,1]).all();checks.append(m+f':{L}位独立提取接口')
 for L in [16,64,256,1024]:
  values=np.arange(L);assert np.array_equal(arnold(arnold(values),True),values);checks.append(f'ATBaM:{L}位Arnold正逆变换')
 assert np.array_equal(arnold(np.arange(64)),arnold64(np.arange(64)));checks.append('ATBaM:8×8变换与旧函数逐值一致')
 # Empty evidence must keep ATBaM paper tie-to-one, not shared erasure output.
 obj=ATBaMCapacity([],16);n=obj.detect(np.empty((0,1)),key,{});assert n['paper_bits']==[1]*16 and n['bits']==[-1]*16;checks.append('ATBaM:空组保留原生平票取1')
 for L in [8,32,128,512]:
  try:ATBaMCapacity(ids,L)
  except ValueError:checks.append(f'ATBaM:拒绝非方形{L}位消息')
  else:raise AssertionError('nonsquare message admitted')
 a=rng.normal(5,1,(32,128));sd2=np.full(32,2.);mask=np.ones(a.shape,bool);mask[:,-3:]=False
 for method in ['NSHGW','Dataset-DWT']:
  p=panel.params(a,sd2,mask,.01,64);op=panel_old.params(a,sd2,mask,.01);assert p==op
  y,conv,side,diag=panel.encode(method,a,sd2,mask,key,message[:8],p);oy,oc,os,od=panel_old.encode(method,a,sd2,mask,key,message[:8],op)
  assert np.array_equal(y,oy) and np.array_equal(conv,oc) and json_value(side)==json_value(os)
  assert np.array_equal(panel.extract(method,y,sd2,mask,key,p,side),panel_old.extract(method,oy,sd2,mask,key,op,os));checks.append(method+':任务适配64位逐值逐位一致')
  for L in [8,128,1024]:
   p=panel.params(a,sd2,mask,.01,L);y,_,side,_=panel.encode(method,a,sd2,mask,key,message[:L//8],p);b=panel.extract(method,y,sd2,mask,key,p,side)
   assert len(b)==L and np.array_equal(a[~mask],y[~mask]);checks.append(method+f':{L}位接口且非载体单元不变')
 out=dict(passed=True,checks=len(checks),details=checks,real_dataset_executions=0)
 for directory in ['rp1_drybean_capacity_20261123_v1','rp1_priority_interfaces_20261123_v1']:(R/'reports'/directory/'synthetic_tests.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(out,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
