"""Summarize numerical v2 records without suppressing failed configurations."""
import sys,json,csv
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[2])]
from scripts.rp1 import numerical_methods_v2 as run
def main():
 cfg=run.read(run.CONFIG); rows=[]
 for ds in cfg['datasets']:
  did=ds['id']
  for method in cfg['methods']:
   rr=[run.read(p) for p in (run.OUT/'execution'/did/method).rglob('record.json')]
   vv=[r for r in rr if r['phase']=='validation' and 'detection_validation' in r]
   errors=[r for r in rr if r['status'] in ('execution_error','incompatible')]
   row=dict(dataset=did,method=method,status='complete' if len(vv)==3 else errors[-1]['status'] if errors else 'pending',
    records=len(rr),development_records=sum(r['phase']=='development' for r in rr),calibration_records=sum('null_trials' in r and r['phase']=='calibration' for r in rr),
    validation_records=len(vv),detection_pass=sum(r['detection_validation']['detection_checks_pass'] for r in vv),
    field_constraints_pass=sum(r['field_constraints_pass'] for r in vv),budget_pass=sum(r['budget_pass'] for r in vv),
    reason='; '.join(sorted(set(r.get('reason','') for r in errors))),
    method_parameters=vv[0].get('method_parameters') if vv else None, capability=vv[0].get('method_capability') if vv else None,
    information_bits=vv[0]['information_bits'] if vv else None,original_required=vv[0]['original_required'] if vv else None,
    pipeline_seconds=[r['seconds'] for r in vv], side_bytes=[r['side_bytes'] for r in vv], task_metrics=[r['task_metrics'] for r in vv],
    watermark_normalized_rmse=[r['watermark_normalized_rmse'] for r in vv],
    total_normalized_rmse=[r['total_normalized_rmse'] for r in vv],
    representation_normalized_rmse=ds['phases']['validation']['representation_normalized_rmse'],
    original_task=ds['phases']['validation']['clean_task'],represented_task=ds['phases']['validation']['represented_task'],
    support_cells=ds['phases']['validation']['support_cells'],
    records_paths=[str(p.relative_to(run.ROOT)) for p in (run.OUT/'execution'/did/method).rglob('record.json')])
   rows.append(row)
 exposure_path=run.ROOT/'results/rp1_numerical_methods_v2_review/exposure.csv'
 if exposure_path.exists():
  exposures=list(csv.DictReader(exposure_path.open()))
  for row in rows:
   ee=[e for e in exposures if e['dataset']==row['dataset'] and e['method']==row['method']]
   row['review_exposure']=ee
   row['relation_constraint_failed_repeats']=sum(int(e['watermarked_std_above_range'])>0 for e in ee)
 run.write(run.OUT/'main_table.json',rows)
 with (run.OUT/'main_table.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
  for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
 from collections import Counter
 records=[run.read(p) for p in (run.OUT/'execution').rglob('record.json')]
 summary=dict(combinations=len(rows),status=dict(Counter(r['status'] for r in rows)),records=len(records),
  validation_records=sum(r['validation_records'] for r in rows),detection_pass=sum(r['detection_pass'] for r in rows),
  negative_detection_calls=sum(len(r.get('null_trials',[])) for r in records),
  datasets={did:dict(combinations=sum(r['dataset']==did for r in rows),
      completed=sum(r['dataset']==did and r['status']=='complete' for r in rows),
      validation_pass=sum(r['detection_pass'] for r in rows if r['dataset']==did),
      validation_total=sum(r['validation_records'] for r in rows if r['dataset']==did),
      all_three_detection_methods=[r['method'] for r in rows if r['dataset']==did and r['detection_pass']==3],
      all_three_detection_count=sum(r['dataset']==did and r['detection_pass']==3 for r in rows)) for did in run.base.IDS})
 run.write(run.OUT/'summary.json',summary)
 names={'D11':'Online Shoppers','D12':'Shuttle','D13':'Concrete','D14':'HAR','D15':'Hydraulic','D16':'Appliances','D17':'Superconductivity'}
 lines=['# 数值方法批量扩展：正式校准与验证','',
 '本批在七个新增数值数据集登记18种方法，共126个组合；原始任务模型不变，采用共同训练集拟合的定点表示与固定支持。数值结果按下列条件解读，不等同于全数据或原论文原生精度结果。','',
 '## 执行规模','',f"126个登记组合：{summary['status'].get('complete',0)}个完成三次验证，{summary['status'].get('incompatible',0)}个不兼容，{summary['status'].get('pending',0)}个尚未完成。共{summary['validation_records']}次验证，其中{summary['detection_pass']}次通过检测检查；负例检测调用{summary['negative_detection_calls']}次。重复与负例调用均不增加独立数据集数。" ,'',
 '## 每数据集检测结果','',
 '| 数据集 | 完整组合 | 检测通过/验证重复 | 三次均通过的方法 |',
 '|---|---:|---:|---|']
 for did,d in summary['datasets'].items(): lines.append(f"| {did} {names[did]} | {d['completed']}/18 | {d['validation_pass']}/{d['validation_total']} | {', '.join(d['all_three_detection_methods']) or '无'} |")
 lines += ['', '## 任务与字段约束', '', '| 数据集 | 指标 | 原始 | 同表示干净 | 水印结果范围 | 字段违规重复 | 额外预算通过 |',
 '|---|---|---:|---:|---:|---:|---:|']
 for did in run.base.IDS:
  sub=[r for r in rows if r['dataset']==did];key='macro_f1' if did in ('D11','D12','D14','D15') else 'rmse_Wh' if did=='D16' else 'rmse'
  vals=[m[key] for r in sub for m in r['task_metrics'] if key in m]
  if not vals:continue
  cleanv=sub[0]['original_task'].get(key);repv=sub[0]['represented_task'].get(key)
  count=sum(r['validation_records'] for r in sub)
  failures=count-sum(r['field_constraints_pass'] for r in sub);budget=sum(r['budget_pass'] for r in sub)
  lines.append(f"| {did} {names[did]} | {key} | {cleanv:.6g} | {repv:.6g} | {min(vals):.6g}—{max(vals):.6g} | {failures}/{count} | {budget}/{count} |")
 lines += ['', '任务范围包含检测失败配置，以免选择性删除低可检测性的结果。总体指标范围不能替代方法逐行对照，明细见机器主表；描述量之间的关系约束及实际受影响评分子集见[独立审查](../rp1_numerical_methods_v2_review/report.md)与[暴露分析](../rp1_numerical_methods_v2_review/exposure.csv)。']
 lines += ['', '## 检测通过矩阵', '', '| 方法 | '+' | '.join(run.base.IDS)+' |', '|---|'+'---:|'*len(run.base.IDS)]
 for method in cfg['methods']:
  cells=[]
  for did in run.base.IDS:
   r=next(r for r in rows if r['dataset']==did and r['method']==method)
   cells.append(str(r['detection_pass'])+'/3' if r['status']=='complete' else r['status'])
  lines.append('| '+method+' | '+' | '.join(cells)+' |')
 lines += ['','以上仅为检测通过次数，任务与约束结果另列。','', '## 共同条件与比较边界','',
 '训练集可评分样本拟合字段标准差。连续字段采用标准差/1000的工程定点精度，登记整数列保持单位整数格。量化误差与额外水印误差分别记录；原始模型分别评价原始、同表示干净、水印数据。该精度不是测量分辨率。单档额外水印预算相对同表示干净对照为逐字段不超过1%训练标准差，并以10 ticks为上限；原始数据到定点表示的误差另计，因此相对原始值的总误差可能超过1%，budget_pass不代表相对原始值总预算通过；整数化导致某些字段可修改预算为0。',
 '表格共同支持上限2048行；原始序列支持上限8192数值，HAR与Hydraulic保留完整窗口，Appliances选择连续时间段；所有方法共享相同支持，候选回写完整数据后评价任务。HAR验证仅修改10个窗口（完整验证2947个窗口），总体变化很小可能主要来自稀疏暴露，不能解读为全量加水印任务不受影响。支持子集影响与总体指标需同时阅读。',
 '每组合1次开发、3次校准、3次验证；每校准99、每验证199个错误密钥family（原始同表示与标记输入各一次检测）。阈值只来自校准负例与正确密钥干净对照，验证不调参。5%条件错误接受率界限仅针对固定成品和伪随机密钥模型，不能外推总体误报率。',
 '存在消息水印与存在性检测，消息长度、Original依赖与侧信息大小不同；不得直接合并排名。流水线秒数包括嵌入、保存、任务、全部负例，不是纯嵌入耗时。检测通过也不自动代表科学用途可用。',
 'RCV、Dataset-DWT不用于四个无序表格；Shehab在某些划分第一字段不足1280样本时不兼容；Hydraulic四列不满足TAB-DRW至少五列的实现条件。失败保留，不通过改阈值或选择有利验证样本消除。',
 '','## 完整结果入口','',
 '- [机器主表 JSON](main_table.json)、[CSV](main_table.csv)：126组合及任务、预算、字段约束、消息量、Original、侧信息、参数、流水线耗时。',
 '- [汇总](summary.json)、[协议](../../configs/rp1/numerical_methods_v2/protocol.json)。每条正式记录附保存成品、side、预测、校准引用及文件摘要。',
 '- [原始范围审查](../rp1_numerical_scope_v1/report.md)：本批18项不等于全部31项范围登记已完成。HGW/Medical-CP仍需泛化硬编码接口；DEM-DCT/TIN等需特定结构或独立零水印协议；TabWak/MUSE/TableMark/TimeWak采用生成协议；GADEW/Biomedical身份或核心实现仍待核。其它未接入条目以范围清单为准。',
 '', '## 独立审查结论', '',
 '342条验证的成品哈希、校准引用与阈值判定核查通过；18种方法各一条代表记录重新执行正例、同表示干净和两个错误密钥检测，七数据集各一个任务代表复算一致。复用成品进行全342条任务暴露分析，未新增嵌入实验。',
 '原生字段/整数约束违规为0，但D17有33/48条验证存在std>range描述量关系违规，不能把字段检查通过解释为所有数据约束通过。D17 QIM检测3/3，却新增71—83项关系违规，并使暴露子集RMSE上升0.0199—0.0532 K；D15 Ontology-guided检测0/3，完整评分准确率下降4.73—7.10个百分点，暴露子集下降23.53—35.29个百分点。完整逐项指标见独立审查与主表review_exposure字段。',
 '','## 执行修订记录','',
 '首次并行运行部分基础方法的capability含集合，数值计算已完成但元数据JSON写入失败。原协议、执行器与错误日志归档于provenance。修订仅将集合稳定排序后序列化并允许明确旧协议摘要恢复，未改变支持、参数、阈值规则、算法或任务；已有完整记录保持原摘要，缺失记录按新摘要补齐。两个协议由兼容性清单和源代码差异连接。']
 (run.OUT/'report.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
