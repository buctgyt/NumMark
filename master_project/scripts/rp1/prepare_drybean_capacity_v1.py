"""Freeze the Dry Bean S1 capacity plan and source reuse; no real embedding."""
from pathlib import Path
import json,hashlib,copy
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_drybean_capacity_20261123_v1';C=R/'configs/rp1/drybean_capacity_v1.json'
def read(p):return json.loads((R/p).read_text())
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
assert not (O/'batch_started.json').exists() and not C.exists()
old=read('configs/rp1/htru2_capacity_v1.json');formal=read('reports/rp1_metric_completion_20261123_v2/inputs.json');chosen=['QIM','Li-T','Li2005','WATERMILL','HGW','NSHGW','SDHSW','Farfoura','ATBaM'];mutable=read('configs/rp1/k1_remaining_v7.json')['datasets']['dry_bean']['mutable_indices'];features=read('configs/rp1/k1_dry_bean_task_v1.json')['data']['features'];methods=[]
for name in chosen:
 r=next(x for x in formal if x['task']=='dry_bean' and x['stage']=='S1' and x['alpha']==.01 and x['algorithm']==name);core='Farfoura-rowwise64-v2' if name=='Farfoura' else r['method'];s=copy.deepcopy(next(x for x in old['methods'] if x['method']==core));s['method']=r['method'];s['algorithm']=name;s['source_result']=r['source'];s['source_carrier']=r['carrier'];s['mutable']=mutable[:1] if name=='ATBaM' else mutable.copy();s['source_side']=None
 for candidate in ['extraction_side.json','receiver.json']:
  p=Path(r['source']).parent/candidate
  if (R/p).exists():s['source_side']=str(p);break
 s['lengths']=[16,64,256,1024] if name=='ATBaM' else old['length_grid'];s['length_support']='variable';s['reuse_lengths']=[64];s['original_length']=64
 s['length_rule']='Nw×Nw二值消息，Nw进入分组哈希；保持原生Arnold变换和平票取1，主BER取paper_bits。' if name=='ATBaM' else s['length_rule']
 files=[s['source_result'],s['source_carrier']]+([s['source_side']] if s['source_side'] else []);s['source_hashes']={p:sha(p) for p in files}
 src=read(s['source_result']);assert src['recovery']['ber']==0
 if 'mutable_columns' in src:assert src['mutable_columns']==[features[j] for j in s['mutable']]
 methods.append(s)
c={k:copy.deepcopy(v) for k,v in old.items() if k not in ['conditions','new_conditions','reused_conditions','methods']}
c.update(version='1.0',authorization='用户：先安排Dry Bean的容量实验，复用HTRU2已有结果；同步优先核对ATBaM、NSHGW和Dataset-DWT的必要接口。',output=str(O.relative_to(R)),dataset='dry_bean',data='reports/rp1_k1_baselines_20261114/dry_bean/data',task='configs/rp1/k1_dry_bean_task_v1.json',mutable_indices=mutable,methods=methods,workers=4,timeout_seconds=3600,scope='Dry Bean S1 α=B=0.01；8种已有变长机制及已核验方形消息扩展的ATBaM；64位复用，不训练，不攻击。',budget_rule='MSE按全部16字段记录；NRMSE按冻结train正标准差字段等权；逐单元改动≤0.01×trainSD；整数字段及未登记字段保持不变，遵守Dry Bean字段约束。',htru2_reuse='reports/rp1_htru2_capacity_20261115_v1/display_summary.json')
c['conditions']=[dict(method=s['method'],length=L,reuse=L in s['reuse_lengths']) for s in methods for L in s['lengths']];c['new_conditions']=sum(not r['reuse'] for r in c['conditions']);c['reused_conditions']=len(methods);assert c['new_conditions']==59
write(C,c)
# Previous experiment artifacts remain frozen, including HTRU2 capacity outputs.
protected={}
for p in (R/'reports/rp1_htru2_capacity_20261115_v1').rglob('*'):
 if p.is_file():protected[str(p.relative_to(R))]=sha(str(p.relative_to(R)))
for s in methods:protected.update(s['source_hashes'])
for p in ['configs/rp1/htru2_capacity_v1.json','scripts/rp1/htru2_capacity_adapters_v1.py','scripts/rp1/task_supplement_adapter_v1.py','src/watermark/benchmark/image_payload_v2.py','reports/rp1_priority_interfaces_20261123_v1/synthetic_tests.json']:protected[p]=sha(p)
write(O/'protected_history.json',protected)
regpath=R/'configs/rp1/benchmark_registry_v1.json';reg=json.loads(regpath.read_text());write(O/'registry_before.json',reg)
sources=['scripts/rp1/run_drybean_capacity_v1.py','scripts/rp1/drybean_capacity_adapters_v1.py','scripts/rp1/atbam_capacity_v1.py','scripts/rp1/htru2_capacity_adapters_v1.py','scripts/rp1/farfoura_capacity_v1.py']
entry=dict(status='admitted',authorization=c['authorization'],config=str(C.relative_to(R)),config_sha256=sha(str(C.relative_to(R))),runner=sources[0],approved_source_sha256={p:sha(p) for p in sources},lengths_by_method={s['method']:s['lengths'] for s in methods},scope=c['scope'],native_final_output='ATBaM paper_bits; remaining bits; existing registry native contracts apply',no_repeat=True)
reg['task_execution']['drybean_capacity_v1']=entry;write(regpath,reg);write(O/'admission_snapshot.json',entry)
write(O/'preflight.json',dict(status='PASS',methods=len(methods),new_conditions=59,reused_conditions=9,stage='S1',dataset='Dry Bean',alpha=.01,new_training=0,new_attacks=0,prior_htru2_artifacts=len(protected),message=old['message'],history_search='已有容量目录未发现Dry Bean真实容量条件；当前64位已完成条件逐项关联。'))
print('PREPARED: 59 new lengths, 9 reused, HTRU2 untouched')
