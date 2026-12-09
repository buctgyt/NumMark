"""Joined utility, grouped cost, and CoverType attack results for frozen configurations."""
from pathlib import Path
import sys,csv,json,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u
A=u.A;OUT=u.OUT;REP=u.REP
def csvwrite(p,rr):
 p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rr for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rr:w.writerow({k:json.dumps(A.clean(v),ensure_ascii=False) if isinstance(v,(list,dict,tuple,np.ndarray)) else v for k,v in r.items()})
def avg(v):
 v=[x for x in v if x is not None and np.isfinite(x)];return float(np.mean(v)) if v else None
def quant(v,fn=np.median):
 v=[x for x in v if x is not None and np.isfinite(x)];return float(fn(v)) if v else None
def fmt(v):return 'NA' if v is None else f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v)
def flatten(obj,prefix=''):
 out={}
 if isinstance(obj,dict):
  for k,v in obj.items():out.update(flatten(v,prefix+'.'+str(k) if prefix else str(k)))
 elif isinstance(obj,(int,float,bool)) or obj is None:out[prefix]=obj
 return out

def main():
 uses=[A.read(p) for p in sorted((OUT/'uses').glob('*/*/record.json'))];rows=[];detail=[];stats=[];science=[];sup=[];names={r['dataset']:r['dataset_name'] for r in u.m.b.rows()}
 for r in uses:
  if r['status']!='complete':continue
  for label,_,_ in u.PAIRS:
   cs=r['checks'];vs=[c['task'][label]['primary'] for c in cs];upper=[c['upper_task'][label]['primary'] for c in cs]
   row=dict(dataset=r['dataset'],dataset_name=names[r['dataset']],method=r['method'],comparison=label,primary_metric=cs[0]['task'][label]['primary_metric'],primary_mean=avg(vs),primary_min=quant(vs,min),primary_max=quant(vs,max),upper_primary_mean=avg(upper),selected_minus_upper=avg(vs)-avg(upper) if avg(vs) is not None and avg(upper) is not None else None,message_bits=r['message_bits'],input_shape=r['input_shape'],input_sha256=r['input_sha256'],parameter=r['parameter'],parameter_value=r['parameter_value'],selection_status=r['selection_status'],BER=0,NRMSE_mean=avg([c['distortion']['total_nrmse'] for c in cs]),modified_fraction_mean=avg([c['distortion']['total_modified_fraction'] for c in cs]),side_bytes_mean=avg([c['side_bytes'] for c in cs]),original_required=r['original_required'],all_arrays_unchanged_from_upper=all(c['same_as_upper'] for c in cs),evidence=str((OUT/'uses'/r['dataset']/r['method']/'record.json').relative_to(ROOT)))
   rows.append(row)
  for c in r['checks']:
   meta=dict(dataset=r['dataset'],method=r['method'],repeat=c['repeat'],message_bits=r['message_bits'],saved_product=c['saved_product'],artifact_sha256=c['artifact_sha256'])
   for label,_,_ in u.PAIRS:detail.append(dict(meta,comparison=label,**c['task'][label],upper=c['upper_task'][label]))
   for scope,key in [('embedding_input','input_statistics'),('full_validation_numeric','validation_statistics')]:stats.extend(dict(meta,scope=scope,**v) for v in c[key])
   for path,value in flatten(c['science']).items():science.append(dict(meta,metric_path=path,value=value))
   for path,value in flatten(c['supplementary']).items():sup.append(dict(meta,metric_path=path,value=value))
 csvwrite(REP/'task_comparison.csv',rows);csvwrite(REP/'task_details.csv',detail);csvwrite(REP/'field_statistics.csv',stats);csvwrite(REP/'scientific_metrics.csv',science);csvwrite(REP/'supplementary_metrics.csv',sup)
 supplements=[A.read(p) for p in sorted((OUT/'supplement').glob('*/*/record.json'))];extra=[]
 for r in supplements:
  if r['status']!='complete':continue
  for c in r['checks']:
   for label,obj in c['comparisons'].items():
    if isinstance(obj,list):
     for v in obj:extra.append(dict(dataset=r['dataset'],method=r['method'],repeat=c['repeat'],comparison=label,**v))
    else:extra.append(dict(dataset=r['dataset'],method=r['method'],repeat=c['repeat'],comparison=label,**obj))
 csvwrite(REP/'supplementary_models_peaks_clusters.csv',extra)
 # Timings are grouped by exact native input, message and scale, not pooled globally.
 costs=[A.read(p) for p in sorted((OUT/'cost').glob('*/*/*/r*.json'))];groups=collections.defaultdict(list)
 for c in costs:groups[(c['dataset'],c['method'],c['scale_rows'])].append(c)
 cr=[]
 for (d,n,size),cc in groups.items():
  ok=[r for r in cc if r['status']=='complete'];first=cc[0]
  r=dict(dataset=d,method=n,scale_rows=size,status='complete' if len(ok)==3 else 'incomplete_or_failed',measured_repeats=len(ok),input_shape=first.get('input_shape'),message_bits=first.get('message_bits'),input_sha256=first.get('input_sha256'),indices_sha256=first.get('indices_sha256'),cpu=first['cpu'],errors=[r.get('error') for r in cc if r['status']!='complete'])
  if ok:
   r.update(input_rows=ok[0]['input_rows'],input_bytes=ok[0]['input_bytes'],ber_max=max(z['ber'] for z in ok),side_bytes=ok[0]['side_bytes'],field_constraints_all=all(z['distortion']['field_constraints_pass'] for z in ok),reused_measurements=sum('reused_from' in z for z in ok))
   for k in ['embed_seconds','extract_seconds','export_seconds','input_and_constructor_seconds','receiver_constructor_seconds','memory_serialization_roundtrip_seconds','process_peak_RSS_bytes']:
    vv=[z[k] for z in ok];r.update({k+'_median':quant(vv),k+'_min':min(vv),k+'_max':max(vv)})
  cr.append(r)
 csvwrite(REP/'cost_comparison.csv',cr)
 # Explicit decoder failures have no fabricated BER; rate is shown separately.
 rr=[A.read(p) for p in sorted((OUT/'robustness').glob('*/record.json'))];rd=[];unsupported=[];by=collections.defaultdict(list)
 for r in rr:
  for obs in r['observations']:
   meta=dict(method=r['method'],input_rows=r['input_rows'],input_sha256=r['input_sha256'],message_bits=r['message_bits']);rd.append(dict(meta,**obs));by[(r['method'],r['input_rows'],r['message_bits'],obs['configuration'],obs['attack'],obs['level'])].append(obs)
  unsupported.extend(dict(method=r['method'],input_rows=r['input_rows'],message_bits=r['message_bits'],**x) for x in r['unsupported'])
 ra=[]
 for (n,N,L,conf,attack,level),items in by.items():
  vals=[x['ber'] for x in items if x.get('ber') is not None];er=[x.get('erased_bits')/L for x in items if x.get('erased_bits') is not None];failed=sum(x.get('status')=='decoder_failure' for x in items)
  ra.append(dict(method=n,input_rows=N,message_bits=L,configuration=conf,attack=attack,level=level,observations=len(items),BER_mean=avg(vals),BER_std=float(np.std(vals)) if vals else None,BER_min=quant(vals,min),BER_max=quant(vals,max),erasure_fraction_mean=avg(er),decoder_failure_fraction=failed/len(items),BER_defined_observations=len(vals),task_macro_f1_drop_pp_seed0_mean=avg([x['paired_task']['macro_f1_drop_pp'] for x in items if 'paired_task' in x])))
 csvwrite(REP/'robustness_details.csv',rd);csvwrite(REP/'robustness_summary.csv',ra);csvwrite(REP/'robustness_unsupported.csv',unsupported)
 primary=[r for r in rows if r['comparison']=='watermark'];changed=[r for r in primary if not r['all_arrays_unchanged_from_upper']];improved=[r for r in changed if r['selected_minus_upper'] is not None and r['selected_minus_upper']< -1e-12];worse=[r for r in changed if r['selected_minus_upper'] is not None and r['selected_minus_upper']>1e-12]
 summary=dict(compatible_pairs=len(primary),uses_errors=[(r['dataset'],r['method'],r.get('error')) for r in uses if r['status']!='complete'],saved_products=sum(len(r.get('checks',[])) for r in uses),datasets=len({r['dataset'] for r in primary}),methods=len({r['method'] for r in primary}),science_pairs=sum(bool(r['checks'][0]['science']) for r in uses if r['status']=='complete'),statistic_rows=len(stats),scientific_scalar_rows=len(science),unchanged_from_upper=len(primary)-len(changed),changed_from_upper=len(changed),lower_task_loss=len(improved),higher_task_loss=len(worse),equal_task_loss=len(changed)-len(improved)-len(worse),supplement_pairs=len(supplements),supplement_errors=[(r['dataset'],r['method'],r.get('error')) for r in supplements if r['status']!='complete'],cost_cells=len(cr),cost_complete_cells=sum(r['status']=='complete' for r in cr),cost_reused_records=sum('reused_from' in r for r in costs),cost_nonzero_ber_cells=sum(r.get('ber_max',0)>0 for r in cr),cost_field_constraint_failures=sum(r.get('field_constraints_all') is False for r in cr),cost_errors=[r for r in cr if r['status']!='complete'],robust_methods=len(rr),attack_observations=sum(r['attack']!='none' for r in rd),decoder_failures=sum(r.get('status')=='decoder_failure' for r in rd),unsupported_points=sum(r['planned_points'] for r in unsupported),robust_errors=[(r['method'],r.get('error')) for r in rr if r['status']!='complete'],new_utility_embeddings=0,new_attack_embeddings=0,new_parameter_searches=0)
 u.write(REP/'summary.json',summary)
 text=['# RP1：成功恢复配置的用途、成本与鲁棒性比较','', '**本轮对象：29种消息／指纹方法，22个数据集，529个兼容组合。109个不兼容组合不改变。** 原有5种存在性检测方法和6种零水印的历史结果继续单列；本轮没有为它们构造BER。','',
 '采用有限搜索得到的最小已验证成功参数，固定消息、输入与其余参数；没有继续搜索。不同组合的扰动、消息长度和允许修改范围可能不同，本轮是各自成功配置的实际代价比较，不是共同预算下的算法优劣证明。','',
 '## 1. 完成情况','', '| 内容 | 本轮结果 |','|---|---|',f'| 主任务 | {len(primary)}个组合、{summary["saved_products"]}份已保存成品 |',f'| 统计量 | {len(stats)}条字段—范围—对照记录；包含原始、表示、总影响 |',f'| 科学计算 | {summary["science_pairs"]}个组合；12个已有科学数据集 |',f'| 补充评价 | {len(supplements)}个方法—数据集组合；固定峰程序、固定补充模型及配对重新聚类 |',f'| 成本 | {len(cr)}个方法—输入条件，{summary["cost_complete_cells"]}个完成全部计时 |',f'| 鲁棒性 | Forest CoverType，{len(rr)}种方法，{summary["attack_observations"]}条攻击记录 |','',
 '用途和攻击均直接读取成品，没有新嵌入。成本计时重放固定算法调用，使用同一个已有密钥／消息，不属于参数搜索。历史原始数据、成品和报告没有删除。','',
 '## 2. 实验二：主任务与科学计算','',
 '模型和验证目标固定；扩大过嵌入范围的配置仍使用原验证集评分。对输入表示使用“原始→无水印导出”“无水印导出→水印”“原始→水印”三种对照。无水印导出执行相同数值表示／保存规则但不嵌入；保留未修改原值的导出规则可能使无水印对照等于原始数组。', '',
 f'相对搜索前的成功配置，{summary["unchanged_from_upper"]}个组合的三份保存数组均未变化，{len(changed)}个组合至少一份变化。后者中，主指标损失降低{len(improved)}个、增大{len(worse)}个、其余{summary["equal_task_loss"]}个不变（仅以数值精度区分，不是用途容差）。参数减小不保证每项任务性能改善。', '',
 '| 数据集 | 方法 | 主指标 | 任务指标变化（现有3组密钥／消息均值） | 消息位数 |','|---|---|---|---|---:|']
 for did,name in [('D15','Shehab'),('D15','Ontology-guided'),('D03','Sion'),('D13','Sion'),('D04','Ontology-guided'),('D25','Shehab'),('D14','RCV')]:
  r=next(x for x in primary if x['dataset']==did and x['method']==name);text.append(f"| {names[did]} | {name} | {r['primary_metric']} | {fmt(r['primary_mean'])} | {r['message_bits']} |")
 text += ['', 'F1下降以百分点表示；RMSE相对增加以百分数表示；事件成员改变以百分数表示；坡度差异RMSE单位为度。这些例子是当前固定输入、模型和配置的结果，不使用人为阈值宣布数据“可用／不可用”。', '',
 '科学计算保留OISST事件／累计量、PDEBench速度与空间导数、ERA5时空差分、CAMELS窗口流量累计、PTB-XL波形／导联关系／固定QRS输出、DEM坡度／坡向，以及RNA、HAR、电力、Concrete、Gas、Beijing Air的既有指标。涉及连续CAMELS事件和重新训练的历史独立输入没有被本轮配置自动替换，旧证据继续以其原条件单列。', '',
 'Hydraulic异常评价报告实际被修改的正常／异常记录数；若正常记录没有变化，不能用误报率不变证明修改正常记录也安全。RNA重新聚类使用原5组配对初始化；Shuttle和Gas同时保留原模型与已冻结的补充模型，不重新选择模型。', '',
 '## 3. 实验一：成本','',
 'Forest CoverType承担22种方法，HAR补5种，OISST补2种；HAR、OISST各增加QIM参照，共31个固定输入条件。按数据集、输入数组哈希、规模和消息长度分组，组间不作速度总排名。不同方法内部选取字段／位置的差异保留在配置记录中。', '',
 '6种可直接扩大真实记录输入的方法另测512、2,048、8,192行：QIM、ATBaM、Li2005、Huang2009、DCT2010、Sardroudi2010。固定当前参数和消息长度，不按规模重新调参。它们的规模结果不代表其余方法，也不声称已验证GB级输入。', '',
 '每项计时3次：嵌入、提取分别报告中位数和范围；构建输入／方法、导出、内存中序列化与接收端初始化另列。CPU固定、单线程、独立进程、串行测量。进程峰值RSS包括模块与数据加载，不当作嵌入函数独立峰值；磁盘读写未计入核心时间。共享服务器的背景负载仍可能引入计时波动。', '',
 '## 4. 实验三：鲁棒性与已有参数对照','',
 '仅在Forest CoverType执行删除、更新、替换、置零及组合攻击，强度10%、30%、50%、70%、90%。每个原密钥／消息使用30个攻击随机种子，同组共享掩码，各强度使用嵌套记录集合。更新保留原ID／标签；替换使用开发集真实记录及其ID／标签；删除真正缩短输入，不填零。', '',
 '成功配置分别使用512与8,192条记录，另有32位与64位消息，分组画图。无攻击时均已核验BER=0。具备原生变长输入接口的方法直接提取；位置索引未支持删除的方法明确标NA，不将接口不足伪装成实测BER。', '',
 f'本轮记录{summary["decoder_failures"]}次明确解码失败；BER无法定义时保留NA，并报告解码失败比例。不能只对返回BER的样本平均后宣称整体鲁棒。{summary["unsupported_points"]}个计划攻击点因接口不支持未执行，详见单独清单。', '',
 '参数对照只使用本轮低参数与已有成功上界，不产生新参数。Sion、Shehab、SCPW在Forest CoverType上有不同保存成品，可直接比较扰动、任务与攻击BER。攻击后任务使用同一攻击下的无水印对照，仅计算预定攻击种子0，不混入未攻击的任务损失。', '',
 '## 5. 数据表与图片','',
 '- [任务比较主表](../reports/rp1_recovery_evaluation_v1/task_comparison.csv)',
 '- [任务逐次指标与原始分数](../reports/rp1_recovery_evaluation_v1/task_details.csv)',
 '- [逐字段统计量](../reports/rp1_recovery_evaluation_v1/field_statistics.csv)',
 '- [科学计算指标](../reports/rp1_recovery_evaluation_v1/scientific_metrics.csv)',
 '- [峰检测、补充模型与重新聚类](../reports/rp1_recovery_evaluation_v1/supplementary_models_peaks_clusters.csv)',
 '- [分组成本](../reports/rp1_recovery_evaluation_v1/cost_comparison.csv)',
 '- [攻击结果汇总](../reports/rp1_recovery_evaluation_v1/robustness_summary.csv)',
 '- [攻击接口未支持清单](../reports/rp1_recovery_evaluation_v1/robustness_unsupported.csv)',
 '- [结果验证](../results/rp1_recovery_evaluation_v1/verification.json)','']
 extra=['', '## 6. 固定配置的实测成本', '', '| 数据集 | 方法 | 输入记录数 | 消息位数 | 嵌入中位数/s | 提取中位数/s | 进程峰值RSS/MiB |', '|---|---|---:|---:|---:|---:|---:|']
 for r in cr:
  if r['scale_rows'] is None and r['status']=='complete':extra.append(f"| {names[r['dataset']]} | {r['method']} | {r['input_rows']} | {r['message_bits']} | {fmt(r['embed_seconds_median'])} | {fmt(r['extract_seconds_median'])} | {fmt(r['process_peak_RSS_bytes_median']/2**20)} |")
 extra += ['', f"规模实验中有{summary['cost_nonzero_ber_cells']}个计时条件出现非零BER，{summary['cost_field_constraint_failures']}个条件至少一次违反字段约束；这些结果保留，但不作为成功且高效的配置。{summary['cost_reused_records']}条计时复用了完全一致的已测条件。", '', '## 7. 50%攻击下的BER', '', '| 方法 | 输入行数 | 消息位数 | 删除 | 更新 | 替换 | 置零 | 组合攻击 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in rr:
  vals=[]
  for attack in ['delete','update','replace','zero','multifaceted']:
   match=next((x for x in ra if x['method']==r['method'] and x['configuration']=='selected' and x['attack']==attack and x['level']==50),None);vals.append(fmt(match['BER_mean']) if match else '接口不支持')
  extra.append(f"| {r['method']} | {r['input_rows']} | {r['message_bits']} | "+' | '.join(vals)+' |')
 extra += ['', 'BER包含未恢复位；这里只展示50%强度，完整强度曲线见下图。组合攻击50%对应删除16%、更新16%、替换18%的互不重叠记录。不同规模／消息位数不直接排名；同一输入上仍需保留实际修改范围和辅助信息差异。', '', '## 8. 实验结果图', '']
 for name,label in [('delete','删除'),('update','更新'),('replace','记录替换'),('zero','置零'),('multifaceted','组合攻击')]:extra += [f'![{label}强度与BER](../reports/rp1_recovery_evaluation_v1/figures/robustness_{name}.png)', '']
 extra += ['![解码失败比例](../reports/rp1_recovery_evaluation_v1/figures/decoder_failures.png)', '', '缺少BER的点没有被填成0或1；上图单独显示解码失败比例。曲线只连接实测强度点，没有平滑。', '', '![规模与成本](../reports/rp1_recovery_evaluation_v1/figures/cost_scale.png)', '', '规模图使用对数坐标，展示实测时间。对应BER和字段约束必须结合成本CSV查看。', '', '![已有参数与攻击恢复](../reports/rp1_recovery_evaluation_v1/figures/existing_parameter_robustness.png)', '', '最后一图仅比较已有成功上界与本轮低参数在更新攻击下的表现，不是新增参数搜索；完整攻击类型仍保存在CSV中。', '']
 text += extra
 (ROOT/'docs/RP1_Recovery_Configuration_Evaluation.md').write_text('\n'.join(text));print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
