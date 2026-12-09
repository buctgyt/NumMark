"""Bounded one-parameter recovery search. Freeze registered inputs/credentials/export.
No task inference, attack, retraining, message shortening, or hidden output clipping.
A baseline replay identifies the *existing* exporter; existing clipping stays frozen.
"""
from pathlib import Path
import sys,json,time,hashlib,traceback,signal,inspect,argparse,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import verify_all_dataset_recovery_v1 as old
from scripts.rp1 import remaining_recovery_v6 as v6
v1,v2,v3,v4,v5=old.v1,old.v2,old.v3,old.v4,old.v5
A,b,refine=old.audit,old.b,old.refine
OUT=ROOT/'results/rp1_minimum_budget_v1';CFG=ROOT/'configs/rp1/minimum_budget_v1'
ACTIVE={'QIM','Shehab','Dataset-DWT','SCPW','Ontology-guided','Sion','ECGMetadata'}
REASONS={
'Energy-frequency-NN':'当前保存的网络配置将残差界限写入前向计算；本轮固定权重及前向过程，不新增训练或参数化变体。',
'Medical-CP':'比例系数来自训练集IG／PSO；本轮固定拟合系数，不重做优化或任意缩放系数。',
'ST-Mark':'空间QIM幅度在当前实现中为常数20；配置delta_ticks不直接控制原实现。',
'DEM-DCT':'当前实现的系数幅度及最大变化限制为内部常数，配置delta_ticks不是独立有效接口。',
'RCV':'回归残差能量确定补偿幅度；未发现保持原补偿构造的独立幅度接口。',
'SensorStream':'分箱宽度改变极值及消息映射；搜索次数改变求解过程，本轮均固定。',
'Farfoura-PEE':'budget_ticks控制可嵌入位置筛选，改变支持集合；本轮固定修改范围，不将其作为幅度搜索。',
'DCT2010-relational-adapted':'保留系数绝对值、改变符号；固定变换、低位数及分组，无独立幅度参数。',
}

def read_entry(row):return A.read(v1.output(row)/'summary.json')
def folder(row):return OUT/'pairs'/row['dataset']/row['method']
def nodes(obj):
 seen=set();out=[]
 while id(obj) not in seen:
  seen.add(id(obj));out.append(obj)
  if hasattr(obj,'method') and not isinstance(obj.method,str):obj=obj.method
  elif hasattr(obj,'inner'):obj=obj.inner
  else:break
 return out

def build(row,r):
 source=r['configuration_source'];spec=r.get('selected_spec');cols=None;v2.context=v5.old_context
 if source in ('historical','method_foundation'):c,o=v1.verify.build(r)
 elif source=='previous_recovery':
  path=ROOT/r['previous_configuration']['selection_folder'];selected=A.read(path/'summary.json')
  if '/refinement/' in str(path):
   refine.ACTIVE=selected.get('selected_spec');c,o,_=refine.construct(row,'validation');refine.ACTIVE=None
  else:c,o,cols=v1.previous.rebuild_initial(row,A.read(ROOT/r['checks'][0]['source_record']))
 elif source=='all_dataset_search':c,o=v1.make(row,'validation',spec)
 elif source=='all_dataset_refinement_v2':c,o=v2.make(row,'validation',spec)
 elif source=='all_dataset_precision_v3':c,o=v3.make(row,'validation',spec)
 elif source=='spatial_coordinate_v4':c,o=v4.make(row,'validation',spec)
 elif source=='capacity_v5':c,o=v5.make(row,'validation',spec)
 elif source=='remaining_recovery_v6':c,o=v6.make(row,'validation',spec)
 else:raise ValueError(source)
 c=dict(c);c['_selected_cols']=cols;c['_source']=source;c['_spec']=spec or {}
 cm=dict(c);cm['x']=np.asarray(c['raw']).reshape(-1,len(c['names']));c['_metric_context']=cm
 mode=(spec or {}).get('mode','')
 c['_coordinate']='physical' if (source=='method_foundation' and row['method']=='Shehab') or mode in ('continuous_shehab','shehab_capacity','shehab') else 'float_ticks' if (source=='method_foundation' and row['method']=='RCV') or mode in ('continuous_rcv','dwt_float','energy_float','dwt','rcv') else 'integer_ticks'
 return c,o

def control(o,name):
 ns=nodes(o)
 if name=='QIM':
  target=next(z for z in reversed(ns) if 'strength' in getattr(z,'p',{}));return 'p','strength',float(target.p['strength']),1.,target
 if name=='Shehab':
  target=next((z for z in ns if 'budget_training_sd_fraction' in getattr(z,'p',{}) and hasattr(z,'sd')),None)
  if target:return 'p','budget_training_sd_fraction',float(target.p['budget_training_sd_fraction']),0.,target
  target=next((z for z in reversed(ns) if z.__class__.__name__=='Controlled'),None)
  if target:return 'p','budget_ticks',float(target.p['budget_ticks']),1.,target
  raise ValueError('Shehab adapter has no independent registered bound interface')
 if name=='Dataset-DWT':
  target=next(z for z in reversed(ns) if 'ratio' in getattr(z,'p',{}));return 'ratio','ratio',float(target.p['ratio']),1.,target
 if name=='SCPW':
  target=next(z for z in reversed(ns) if 'residual_fraction' in getattr(z,'p',{}));return 'p','residual_fraction',float(target.p['residual_fraction']),0.,target
 if name=='Ontology-guided':
  target=next(z for z in reversed(ns) if hasattr(z,'b'));return 'b','rotation_bound_ticks',float(target.b),1.,target
 if name=='Sion':
  target=next(z for z in ns if hasattr(z,'sion'));return 'sion','bound_C',float(target.sion['bound_C']),1.,target
 if name=='ECGMetadata':
  target=next(z for z in reversed(ns) if hasattr(z,'power'));return 'attr','power',float(target.power),0.,target
 raise ValueError(name)

def set_value(o,name,value):
 kind,field,oldvalue,floor,target=control(o,name)
 if kind in ('p','ratio'):target.p=dict(target.p,**{field:value})
 elif kind=='b':target.b=int(value);target.p=dict(target.p,budget_ticks=int(value))
 elif kind=='sion':target.sion=dict(target.sion,**{field:value})
 elif kind=='attr':setattr(target,field,value)
 return kind,field,oldvalue

def parameters(o):
 return [dict(type=type(z).__module__+'.'+type(z).__name__,p=getattr(z,'p',{}),**{k:getattr(z,k) for k in ['b','power','sion'] if hasattr(z,k)}) for z in nodes(o)]

def full_proposal(c,proposal):
 if c['_selected_cols'] is None:return np.asarray(proposal).reshape(-1,len(c['names'])),c['x']
 before=c['rep'].encode(c['raw']).reshape(-1,len(c['names']));out=before.copy();out[:,c['_selected_cols']]=proposal;return out,before

def preferred_export(source,mode):
 if source=='historical':return 'historical_projected'
 if source=='all_dataset_refinement_v2' and mode=='continuous_shehab':return 'preserve_integer'
 if source=='previous_recovery':return 'full'
 if source=='method_foundation':return 'preserve' if mode=='continuous_rcv' else 'full'
 if source=='all_dataset_search':return 'preserve' if mode=='continuous_rcv' else 'full'
 if source in ('all_dataset_precision_v3','capacity_v5','remaining_recovery_v6'):return 'preserve_integer'
 return 'preserve'

def export(c,proposal,policy):
 p,before=full_proposal(c,proposal);raw=c['raw'].reshape(p.shape);coord=c['_coordinate']
 if policy=='historical_projected':
  if c.get('dem'):z=np.clip(np.clip(np.rint(p),before-1,before+1),-32767,32767)
  else:z=c['rep'].project(p.reshape(c['raw'].shape),before.reshape(c['raw'].shape),10).reshape(p.shape)*c['rep'].quantum
 elif coord=='physical':z=p.copy()
 elif coord=='float_ticks':z=p*c['rep'].quantum
 else:z=np.rint(p)*c['rep'].quantum
 if policy in ('preserve_integer','full_integer'):
  z[:,c['ints']]=np.rint(z[:,c['ints']])
 if policy.startswith('preserve'):
  values=raw.astype(float).copy();changed=p!=before;values[changed]=z[changed]
 else:values=z
 return values.reshape(c['raw'].shape).astype(c['raw'].dtype)

def restored(c,values):
 z=values.reshape(-1,len(c['names']))
 if c['_coordinate']=='physical':y=z
 elif c['_coordinate']=='float_ticks':y=z/c['rep'].quantum
 else:y=np.rint(z/c['rep'].quantum)
 if c['_selected_cols'] is not None:y=y[:,c['_selected_cols']]
 return y

def decode(o,c,y,side,key,payload):
 if c['_source']=='remaining_recovery_v6':return v6.decoded(o,c,y,side,key,payload)
 if c['_source']=='all_dataset_precision_v3':return v3.decode(o,c,y,side,key,payload)
 return A.decode(o,c,y,side,key,payload)

def qualified(r):return r.get('decoded',{}).get('ber')==0 and r.get('field_constraints_pass',False) and r['decoded'].get('crc') is not False

def audit_one(row):
 root=folder(row);path=root/'audit.json'
 if path.exists():return A.read(path)
 t=time.monotonic();r=read_entry(row);result=dict(dataset=row['dataset'],method=row['method'],baseline_summary=str((v1.output(row)/'summary.json').relative_to(ROOT)),baseline_sha256=A.sha(v1.output(row)/'summary.json'))
 if r['status']!='zero_ber':result.update(status='incompatible',reason=r['reason']);A.write(path,result);return result
 result.update(message_bits=r['checks'][0]['decoded']['message_bits'],baseline_source=r['configuration_source'])
 if row['method'] not in ACTIVE:
  result.update(status='fixed_configuration',reason=REASONS.get(row['method'],'当前采用固定刻度／位操作；嵌入间隔、位位置、分组和冗余保持不变，无独立幅度参数。'));A.write(path,result);return result
 signal.signal(signal.SIGALRM,v1.time_limit);signal.alarm(180)
 try:
  c,o=build(row,r);kind,field,value,lower,target=control(o,row['method']);integer=kind in ('b','sion') or field in ('strength','budget_ticks')
  candidates=[]
  for factor in [.5,.25,.125]:
   x=1+(value-1)*factor if kind=='ratio' else max(lower,value*factor)
   if integer:x=float(max(lower,np.floor(x)))
   if x<value and x not in candidates:candidates.append(x)
  result.update(parameter=field,parameter_kind=kind,baseline_value=value,minimum_legal_value=lower,integer_parameter=integer,initial_candidates=candidates,parameter_owner=type(target).__module__+'.'+type(target).__name__,embed_source=inspect.getsourcefile(type(target)),input_sha256=A.fingerprint(c['raw']),input_shape=list(c['raw'].shape),coordinate=c['_coordinate'],input_scope=r['checks'][0].get('input_scope','original_registered_subset'),baseline_parameters=parameters(o))
  if not candidates:result.update(status='legal_minimum',reason='已位于固定数值表示下该参数的最小正刻度，无更低合法候选。')
  else:
   # One replay with existing credential: proves the exporter/input recipe matches
   # the persisted successful baseline before any lower-budget comparisons.
   rec=r['checks'][0];key,payload=bytes.fromhex(rec['key_hex']),bytes.fromhex(rec['payload_hex']);start=time.monotonic();proposal,side,diag=o.embed(c['x'],key,payload);elapsed=time.monotonic()-start
   baseline=np.load(ROOT/rec['saved_product'],allow_pickle=False)['values'];matching=[]
   for policy in ['preserve_integer','preserve','full_integer','full','historical_projected']:
    try:
     saved=export(c,proposal,policy)
     if np.array_equal(saved,baseline):matching.append(policy)
    except (ValueError,AttributeError,TypeError):pass
   if not matching:raise ValueError('Baseline replay differs from saved original; search blocked to avoid changing representation or configuration')
   # The original field constraints and quantization remain frozen. Prefer its
   # unprojected exporter only if it exactly reproduces the registered baseline.
   preferred=preferred_export(r['configuration_source'],c['_spec'].get('mode',''))
   if preferred not in matching:raise ValueError('Declared baseline export does not match: '+preferred)
   policy=preferred;d=decode(o,c,restored(c,baseline),side,key,payload)
   if not qualified(dict(decoded=d,**b.distortion(c['_metric_context'],baseline,reference=c['raw']))):raise ValueError('Baseline replay did not recover')
   result.update(status='searchable',export_policy=policy,matching_export_policies=matching,baseline_replay_embed_seconds=elapsed,baseline_replay_exact=True,baseline_proposal_sha256=A.fingerprint(proposal),baseline_output_sha256=A.fingerprint(baseline),baseline_decoded=d,reason='源码读取路径已核查；搜索首个候选时再核对参数是否实际改变提议或保存结果。')
 except Exception as e:result.update(status='audit_error',error=repr(e),traceback=traceback.format_exc())
 finally:signal.alarm(0)
 result['audit_seconds']=time.monotonic()-t;A.write(path,result);return result

def evaluate(row,a,value,i,dest):
 path=dest/'record.json'
 if path.exists():return A.read(path)
 signal.signal(signal.SIGALRM,v1.time_limit);signal.alarm(180);t=time.monotonic();rec=dict(dataset=row['dataset'],method=row['method'],parameter=a['parameter'],parameter_value=value,repeat=i)
 try:
  base=read_entry(row);assert A.sha(v1.output(row)/'summary.json')==a['baseline_sha256'];c,o=build(row,base);assert A.fingerprint(c['raw'])==a['input_sha256']
  before=parameters(o);set_value(o,row['method'],value);after=parameters(o)
  source=base['checks'][i];key,payload=bytes.fromhex(source['key_hex']),bytes.fromhex(source['payload_hex'])
  begin=time.monotonic();p,side,diag=o.embed(c['x'],key,payload);embed_seconds=time.monotonic()-begin
  saved=export(c,p,a['export_policy']);dest.mkdir(parents=True,exist_ok=True)
  begin=time.monotonic();np.savez_compressed(dest/'candidate.npz',values=saved);A.write(dest/'side.json',side);saved=np.load(dest/'candidate.npz',allow_pickle=False)['values'];side=A.read(dest/'side.json');io_seconds=time.monotonic()-begin
  begin=time.monotonic();d=decode(o,c,restored(c,saved),side,key,payload);extract_seconds=time.monotonic()-begin
  assert d['message_bits']==a['message_bits'];metrics=b.distortion(c['_metric_context'],saved,reference=c['raw'])
  historical=np.load(ROOT/source['saved_product'],allow_pickle=False)['values']
  rec.update(status='evaluated',decoded=d,**metrics,parameters_before=before,parameters_after=after,diagnostics=diag,embed_seconds=embed_seconds,io_seconds=io_seconds,extract_seconds=extract_seconds,proposal_sha256=A.fingerprint(p),output_sha256=A.fingerprint(saved),same_output_as_baseline=bool(np.array_equal(saved,historical)),same_proposal_as_baseline=(A.fingerprint(p)==a['baseline_proposal_sha256'] if i==0 else None),key_hex=key.hex(),payload_hex=payload.hex(),saved_product=str((dest/'candidate.npz').relative_to(ROOT)),side_file=str((dest/'side.json').relative_to(ROOT)),artifact_sha256={f:A.sha(dest/f) for f in ['candidate.npz','side.json']},side_bytes=(dest/'side.json').stat().st_size)
 except Exception as e:rec.update(status='error',error=repr(e),traceback=traceback.format_exc())
 finally:signal.alarm(0)
 rec['total_seconds']=time.monotonic()-t;A.write(path,rec);return rec

def search_one(row):
 root=folder(row);a=A.read(root/'audit.json');path=root/'search.json'
 if path.exists():return A.read(path)
 if a['status']!='searchable':return a
 trials=[];values=a['initial_candidates'].copy();complete=[];baseline=a['baseline_value'];number=0
 while number<len(values) and number<4:
  value=values[number];records=[]
  for i in range(3):
   r=evaluate(row,a,value,i,root/f'candidate{number}'/f'r{i}');records.append(r)
   if not qualified(r):break
  passed=len(records)==3 and all(qualified(r) for r in records)
  t=dict(value=value,passed=passed,checks=records);trials.append(t)
  if passed:complete.append(t)
  number+=1
  if number==3:
   best=min([baseline]+[t['value'] for t in complete]);below=[t['value'] for t in trials if not t['passed'] and t['value']<best]
   if below:
    mid=(max(below)+best)/2
    if a['integer_parameter']:mid=float(np.floor(mid))
    if max(below)<mid<best and mid not in values:values.append(mid)
 selected=min(complete,key=lambda t:t['value']) if complete else None
 r=dict(dataset=row['dataset'],method=row['method'],status='lower_budget_found' if selected else 'baseline_retained',parameter=a['parameter'],baseline_value=baseline,selected_value=selected['value'] if selected else baseline,message_bits=a['message_bits'],trials=trials,selected_checks=selected['checks'] if selected else [],baseline_summary=a['baseline_summary'],baseline_sha256=a['baseline_sha256'],search_scope='minimum fully passing value within tested grid, conditional on frozen inputs/credentials/export; no global or monotonic claim',new_candidates=len(trials),new_embedding_calls=sum(len(t['checks']) for t in trials),parameter_observed_effect=any(not r.get('same_proposal_as_baseline',True) for t in trials for r in t['checks'] if r['repeat']==0 and r['status']=='evaluated'))
 A.write(path,r);return r

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','search']);p.add_argument('--workers',type=int,default=10);p.add_argument('--methods',nargs='+');args=p.parse_args()
 rows=[r for r in b.rows() if not args.methods or r['method'] in args.methods]
 if args.stage=='audit' and not (CFG/'protocol.json').exists():
  A.write(CFG/'protocol.json',dict(scope='all638; only529 compatible successful configurations eligible',max_new_parameter_candidates_per_pair=4,coarse_factors=[.5,.25,.125],refinement='one midpoint between lowest passing tested value and nearest lower failed value, if available',credentials='reuse exact three registered validation keys/messages, no new selection',frozen=['input IDs and order','fields and subsets','payload length/content per repeat','keys/random seeds','precision/dtype/export','encoding/ECC','grouping/windows/intervals','iteration limits','trained weights/fits','detector rules and side-information type'],recompute='native per-embedding side information such as learned Shehab threshold follows unchanged rule',failure_policy='stop remaining credentials for that candidate, continue other predetermined lower candidates; timeout is incomplete, not BER failure',controls='one baseline embedding replay per proposed search pair; compare exact saved values, no changes to original artifacts',no_task_attack_training=True))
 fn=audit_one if args.stage=='audit' else search_one
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  for f in as_completed([pool.submit(fn,r) for r in rows]):
   try:r=f.result();print(json.dumps({k:r.get(k) for k in ['dataset','method','status','parameter','baseline_value','selected_value','error']},ensure_ascii=False),flush=True)
   except Exception as e:print('WORKER_ERROR',repr(e),flush=True)
if __name__=='__main__':main()
