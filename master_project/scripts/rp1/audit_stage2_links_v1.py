"""Read-only source/artifact audit. Never imports experiment runners or extraction code."""
from pathlib import Path
import csv,json,hashlib,math,collections,html
import numpy as np
from openpyxl import Workbook,load_workbook
R=Path(__file__).resolve().parents[2]
S=R/'reports/rp1_research_framework_stage1_v1'
O=R/'reports/rp1_stage2_link_audit_v1';O.mkdir(exist_ok=True)
cache={};jcache={};checks=[];hashrows=[];gaps=[]
def rel(p):return str(Path(p).relative_to(R))
def sha(p):
 p=Path(p);p=p if p.is_absolute() else R/p
 k=rel(p)
 if k not in cache:
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
  cache[k]=h.hexdigest()
 return cache[k]
def rd(p):
 p=Path(p);p=p if p.is_absolute() else R/p;k=rel(p)
 if k not in jcache:sha(p);jcache[k]=json.loads(p.read_text(encoding='utf-8-sig'))
 return jcache[k]
def rows(name):
 p=S/(name+'.csv');sha(p)
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(kind,ident,ok,detail=''):
 checks.append({'检查':kind,'对象':ident,'通过':bool(ok),'说明':detail})
def close(a,b):
 try:return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)
 except:return a==b
def verify_hash(f,h,origin):
 p=Path(f);p=p if p.is_absolute() else R/p
 ok=p.is_file() and sha(p)==h
 hashrows.append({'文件':str(p.relative_to(R)),'登记SHA256':h,'当前SHA256':sha(p) if p.is_file() else '', '通过':ok,'登记来源':origin})
 check('冻结文件哈希',str(p),ok,origin)
def walk(v):
 if isinstance(v,dict):
  yield v
  for x in v.values():yield from walk(x)
 elif isinstance(v,list):
  for x in v:yield from walk(x)
def pathhashes(v,origin):
 for d in walk(v):
  for f,h in d.items():
   if isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h) and (f.startswith('reports/') or f.startswith('configs/') or f.startswith('scripts/') or f.startswith('src/')):
    verify_hash(f,h,origin)
def resolve(r,field='保护记录'):
 p=R/r[field]
 if p.is_dir():p=p/('protection.json' if field=='保护记录' and (p/'protection.json').exists() else 'result.json')
 if p.suffix=='.csv' and r['算法']=='SCPW':
  d={'Dry Bean':'dry_bean','HTRU2':'htru2'}[r['数据集']]
  p=p.parent/d/r['实现版本']/('a'+r['强度α'])/r['用途阶段']/'result.json'
 v=rd(p)
 if isinstance(v,dict) and v.get('protection_source'):
  p=R/v['protection_source']/'baseline/result.json';v=rd(p)
 if isinstance(v,dict) and 'recovery' in v:return p,v
 cand=[d for d in walk(v) if isinstance(d.get('recovery'),dict) and d.get('method')==r['实现版本'] and close(d.get('alpha'),r['强度α']) and (not d.get('stage') or d['stage']==r['用途阶段']) and (not d.get('region') or d['region']==r['区域'])]
 ds={'Dry Bean':'dry_bean','HTRU2':'htru2'}
 if r['数据集'] in ds:cand=[d for d in cand if d.get('dataset',ds[r['数据集']])==ds[r['数据集']]]
 if len(cand)!=1:raise ValueError((str(p),r['实现版本'],len(cand)))
 v=cand[0]
 # Resolve summary rows back to their saved condition files.
 opts=list(p.parent.glob('**/'+r['实现版本']+'/a'+r['强度α']+'/result.json'))
 if r['算法']=='SCPW':opts=[]
 opts=[f for f in opts if (not r['区域'] or r['区域'] in f.parts)]
 if len(opts)==1:
  local=rd(opts[0])
  if local.get('recovery')==v.get('recovery'):p=opts[0];v=local
 return p,v
P=rows('修改型保护条件索引');U=rows('用途与保护关联');C=rows('攻击载体索引');A=rows('攻击结果引用')
pi={p['保护行ID']:p for p in P};ci={c['攻击载体ID']:c for c in C};resolved={};failures=[]
for r in P:
 try:
  p,v=resolve(r);resolved[r['保护行ID']]=(p,v);rec=v['recovery']
  check('保护BER与源记录',r['保护行ID'],close(rec['ber'],r['无攻击BER']))
  check('原始消息长度',r['保护行ID'],int(rec['information_bits'])==int(r['原始信息位数']))
  check('BER分母与错误数',r['保护行ID'],close(rec['errors']/rec['information_bits'],rec['ber']))
  pathhashes(v,rel(p))
  ch=v.get('input_checks',v.get('budget',{}))
  for k in ['constraints_pass','budget_pass','nrmse_budget_pass','per_cell_budget_pass']:
   if k in ch:check('载体约束/'+k,r['保护行ID'],ch[k])
  if r['保护检查结果']=='通过':check('用途准入BER',r['保护行ID'],rec['ber']==0)
 except Exception as e:
  gaps.append({'对象':r['保护行ID'],'缺口':'保护源记录解析','说明':str(e)})
  continue
 if r['保护检查结果']=='通过':continue
 ev=v.get('embedding',{});evidence=[rel(p)+'#/recovery'];facts=[];cause='原因待核查';standing='仅确认误码事实'
 for n in ['embedding_diagnostics.json','diagnostics.json']:
  f=p.parent/n
  if f.exists():
   q=rd(f);ev={**ev,**q};evidence.append(rel(f))
 if ev.get('uncovered_message_positions',0)>0:
  facts.append('未覆盖消息位置='+str(ev['uncovered_message_positions']))
  cause='嵌入消息位置覆盖不足';standing='已确认覆盖缺口；未必解释全部误码'
 if ev.get('eligible_values')==0:
  facts.append('符合嵌入条件的数值数=0');cause='当前配置无符合条件的嵌入值';standing='已确认直接原因'
 if ev.get('covered_bits') is not None and ev['covered_bits']<rec['information_bits']:
  facts.append('覆盖消息位='+str(ev['covered_bits']));cause='消息位覆盖不足';standing='已确认覆盖缺口；未必解释全部误码'
 if ev.get('skipped_subsets',0)>0:
  facts.append('跳过子集='+str(ev['skipped_subsets']));cause='存在未完成嵌入的子集';standing='已确认现象；各子集与误码的对应待核查'
 n=p.parent/'native_extraction.json'
 if n.exists():
  nv=rd(n);evidence.append(rel(n))
  if v.get('native_extraction_sha256'):verify_hash(rel(n),v['native_extraction_sha256'],rel(p))
  before=nv.get('bits');after=nv.get('paper_bits')
  expected=[(b>>shift)&1 for b in hashlib.sha256(b'K1-utility-20261114/message').digest()[:rec['information_bits']//8] for shift in range(7,-1,-1)]
  if before is not None and after is not None and len(before)==len(after)==len(expected) and before==expected and after==rec['extracted_bits'] and after!=before:
   cause='原生恢复后处理改变已正确恢复的信息位';standing='已确认发生环节；不等同于原论文算法普遍缺陷'
   facts.append('后处理前消息与原消息相同，后处理后改变'+str(sum(a!=b for a,b in zip(before,after)))+'位')
 if r['保护检查结果']=='原生嵌入未完成':
  cause='原生嵌入未完成，BER为零仍未通过完整性要求';standing='已确认原记录状态'
  facts.append('不与BER非零合并计数')
 failures.append({**{k:r[k] for k in ['保护行ID','保护条件ID','数据集','用途阶段','区域','算法','实现版本','强度α']},'状态':r['保护检查结果'],'错误位数':rec['errors'],'信息位数':rec['information_bits'],'无攻击BER':rec['ber'],'擦除计误码位数':rec.get('erasures_counted_as_errors',''),'已定位现象或原因':cause,'确定程度':standing,'直接证据':'；'.join(facts),'来源':' | '.join(evidence),'用途处理':'不纳入正式用途评分；历史评分仅归档','尚需说明':'适配与原方法的对应、数值处理及具体触发机制不能由BER单独确定'})
print('Protection resolved',len(resolved),'gaps',gaps,flush=True)
# Frozen attack input references: includes task config, data version and receiver dependencies.
for folder in ['rp1_six_numeric_robustness_20261122_v1','rp1_six_structural_robustness_20261122_v1']:
 for j in rd('reports/'+folder+'/jobs.json'):
  for f,h in j['input_hashes'].items():verify_hash(f,h,folder+'/'+j['id'])
  c=ci[j['id']];verify_hash(c['含水印数据文件'],j['carrier_sha256'],folder+'/'+j['id']+'/carrier')
print('Attack input hashes checked',len(cache),flush=True)
# Compare existing final information bits, not running extraction.
expected64=[(b>>shift)&1 for b in hashlib.sha256(b'K1-utility-20261114/message').digest()[:8] for shift in range(7,-1,-1)]
for a in A:
 if a['纳入当前有效BER']!='True':continue
 p=R/a['结果来源'];v=rd(p);rec=v.get('recovery')
 if rec:
  n=int(rec['information_bits']);bits=rec.get('extracted_bits')
  check('攻击BER与源记录',a['攻击条件ID'],close(rec['ber'],a['原记录BER']))
  check('攻击消息长度',a['攻击条件ID'],n==int(a['消息信息位数']))
  if bits is not None:
   errs=sum(i>=len(bits) or bits[i]!=expected64[i] for i in range(n))
   check('保存信息位独立计分',a['攻击条件ID'],errs==rec['errors'] and close(errs/n,rec['ber']))
 else:gaps.append({'对象':a['攻击条件ID'],'缺口':'攻击评分源结构','说明':rel(p)})
print('Attack scores checked',flush=True)
# Utility values and conversion references from per-condition records.
utilityaudit=[]
ets=rd('reports/rp1_tourism_ets_utility_20261119_v1/results.json')
etscfg=rd('configs/rp1/tourism_ets_utility_v1.json')
pathhashes(rd('reports/rp1_tourism_ets_utility_20261119_v1/result_manifest.json'),'Tourism result_manifest')
for u in U:
 if u['保护行ID'] not in resolved:continue
 p,v=resolved[u['保护行ID']]
 source=R/u['结果来源'];source=source/'result.json' if source.is_dir() else source
 raw=rd(source) if source.suffix=='.json' else v;ds=u['数据集'];conversion='';uv=None;perf=None;out=None;carrier=''
 if ds in ['Dry Bean','HTRU2']:
  candidates=[d for d in walk(raw) if d.get('family')==u['模型或程序'] and 'macro_f1_drop_pp' in d]
  # watermark_results excludes representation controls.
  candidates=[d for d in v.get('watermark_results',[]) if d.get('family')==u['模型或程序']] or candidates
  # Select by model identity, never by agreement with the desired metric value.
  matches=candidates
  if matches:
   uv=matches[0];perf=uv['macro_f1_drop_pp']
   out=uv.get('prediction_change_percent')
   if out is None and 'prediction_changed_count' in uv:out=100*uv['prediction_changed_count']/uv['metrics']['n']
   pred=p.parent/'watermarked'/u['模型或程序']/'paired_predictions.csv'
   if pred.exists():
    sha(pred)
    with pred.open(encoding='utf-8-sig',newline='') as f:pr=list(csv.DictReader(f))
    if pr and 'candidate_prediction' in pr[0]:
     changed=sum(x['original_prediction']!=x['candidate_prediction'] for x in pr)
     check('分类保存预测改变数',u['用途评分ID'],changed==int(u['改变数量']) and len(pr)==int(u['评分单元数']))
     out=100*changed/len(pr)
    if uv.get('prediction_file_sha256'):verify_hash(rel(pred),uv['prediction_file_sha256'],rel(source))
  conversion=(uv.get('conversion_source') if uv else None) or ('源记录conversion_metrics' if uv and uv.get('conversion_metrics') else '') or v.get('representation_reference') or ('源记录representation_results' if v.get('representation_results') else '待核对转换对照位置')
  carrier=str(p.parent/'watermarked/carrier.csv')
  h=v.get('input_checks',{}).get('csv_sha256')
  if h and Path(carrier).exists():verify_hash(carrier,h,rel(p))
 elif ds=='Tourism':
  uv=next(x for x in ets if x['method']==u['算法'] and x['stage']==u['用途阶段'])
  perf=uv['carrier']['relative_increase_percent'];out=uv['carrier']['output_rmse']
  spec=next(x for x in etscfg['methods'] if x['method']==u['算法'])
  carrier=str(R/spec['carrier']);conversion=spec['conversion']
  check('ETS用途输入哈希目录',u['用途评分ID'],Path(uv['carrier']['prediction_file']).parent.name==u['用途阶段']+'_'+sha(carrier))
  if uv['conversion'].get('prediction_file'):
   check('ETS转换输入哈希目录',u['用途评分ID'],Path(uv['conversion']['prediction_file']).parent.name==u['用途阶段']+'_'+sha(conversion))
  else:
   check('ETS复用原始转换对照',u['用途评分ID'],uv['conversion'].get('reused_original') and np.array_equal(np.load(R/conversion),np.load(R/etscfg['source_train'])))
 else:
  vv=raw if isinstance(raw,dict) and 'recovery' in raw else v
  uv=vv.get('utility');conversion='源记录conversion_utility' if vv.get('conversion_utility') else '源记录utility转换对照字段'
  if uv:
   if ds=='Electricity':perf=uv.get('rmse_relative_increase_percent');out=uv.get('prediction_output_rmse')
   elif ds=='日海温':out=uv.get('change_percent')
   else:
    perf=uv.get('rmse_relative_increase_percent');out=uv.get('output_change_rmse_C',uv.get('output_rmse_C'))
 # Unknown layouts are explicit pending, never silently certify.
 ok=uv is not None
 if perf is not None:check('用途性能源值',u['用途评分ID'],close(perf,u['性能变化']))
 if out is not None:check('用途输出源值',u['用途评分ID'],close(out,u['输出变化']))
 if not ok or (out is None and u['输出变化']!='') or (perf is None and u['性能变化']!=''):
  gaps.append({'对象':u['用途评分ID'],'缺口':'用途指标细分字段','说明':str(source)})
 cid=u['攻击载体ID'];link='非本轮攻击范围'
 if cid:
  target=R/ci[cid]['含水印数据文件']
  if carrier and Path(carrier).is_file():
   same=sha(carrier)==sha(target);check('用途与攻击载体文件一致',u['用途评分ID'],same);link='用途输入与攻击载体哈希一致' if same else '不一致'
  else:
   # Protection record is the source for both usage and attack; validate local carrier.
   targetparent=target.parent.parent if target.parent.name=='watermarked' else target.parent
   same=targetparent==p.parent
   if not same and p.name=='run_summary.json':
    same=targetparent.is_relative_to(p.parent)
   link='同一保护记录及冻结载体；用途执行读取链待补核' if same else '用途执行读取链待补核'
 utilityaudit.append({**u,'指标源记录核对':'已定位' if ok else '待补核','转换对照来源':str(conversion),'载体关联核验':link})
# Export all evidence, do not suppress unresolved checks.
def export(name,data):
 if not data:return
 keys=list(dict.fromkeys(k for r in data for k in r))
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
for name,data in [('用途保护攻击联合表',utilityaudit),('无攻击未通过条件',failures),('文件哈希核验',hashrows),('逐项核验',checks),('待核查项',gaps),('攻击结果引用',A)]:
 export(name,data)
summary={'resolved_protection_rows':len(resolved),'canonical_protection_conditions':len(set(r['保护条件ID'] for r in P)),'no_attack_nonzero_conditions':len(set(r['保护条件ID'] for r in failures if r['无攻击BER']>0)),'incomplete_embedding_conditions':len(set(r['保护条件ID'] for r in failures if r['状态']=='原生嵌入未完成')),'utility_scores':len(U),'attack_records':len(A),'valid_attack_ber_records':sum(a['纳入当前有效BER']=='True' for a in A),'checks':len(checks),'failed_checks':sum(not x['通过'] for x in checks),'gaps':len(gaps),'hashed_files':len(cache),'new_experiments':0,'repeated_extractions':0}
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
(O/'source_manifest.json').write_text(json.dumps(cache,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False),flush=True)
