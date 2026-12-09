"""Render SCPW results from completed immutable artifacts; no experiments."""
from pathlib import Path
import csv,html,json
import pandas as pd
from k1_data_adapter import ROOT,sha,write_json
C=json.loads((ROOT/'configs/rp1/k1_scpw_v8.json').read_text());OUT=ROOT/C['output']
read=lambda p:json.loads(Path(p).read_text())
LABEL={'dry_bean':'Dry Bean','htru2':'HTRU2'}

def table(rows):
 if not rows:return '<p>本批没有通过条件。</p>'
 headers=list(rows[0]);return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in headers)+'</tr>' for r in rows)+'</tbody></table></div>'

def main():
 run=read(OUT/'run_summary.json');ver=read(OUT/'verification.json');records=run['conditions']
 assert len(records)==12 and all(r['status'] in ('completed','utility_skipped') for r in records)
 checks=[];scores=[];compact=[]
 for r in sorted(records,key=lambda r:(r['dataset'],r['stage'],r['alpha'])):
  failed=len(r['embedding']['failed_primary_keys']);n=r['embedding']['selected_tuples'];ic=r['input_checks'];accepted=r['formal_comparison_eligible']
  checks.append({'数据集':LABEL[r['dataset']],'阶段':r['stage'],'强度α':r['alpha'],'无攻击BER':r['recovery']['ber'],
   '未完成嵌入记录':f'{failed}/{n}','预算':('通过' if ic.get('budget_pass',False) else '未通过'),
   'NRMSE':f'{ic["nrmse_all_fields_train_sd"]:.7g}','用途评价':('完成' if accepted else '跳过：嵌入未完成' if failed else '跳过：BER或约束未通过')})
  row={'数据集':LABEL[r['dataset']],'阶段':r['stage'],'强度α':r['alpha']}
  for v in r['watermark_results']:
   row[v['family']+'宏F1下降/百分点']=f'{v["macro_f1_drop_pp"]:+.5f}'
   scores.append({'数据集':LABEL[r['dataset']],'阶段':r['stage'],'强度α':r['alpha'],'模型':v['family'],
    '原始宏F1':v['original_macro_f1'],'水印宏F1':v['metrics']['macro_f1'],'宏F1下降/百分点':v['macro_f1_drop_pp'],
    '原始准确率':v['original_accuracy'],'水印准确率':v['metrics']['accuracy'],'准确率下降/百分点':v['accuracy_drop_pp'],
    '训练次数':v['fit_count']})
  if accepted:compact.append(row)
 previous=read(ROOT/'reports/rp1_k1_remaining_20261115_v7/report_summary.json')
 summary=dict(version='8.0',new_algorithms=1,new_conditions=12,new_native_complete=ver['native_complete'],new_ber_zero=ver['ber_zero'],
  new_budget_pass=ver['budget_pass'],new_utility_conditions=ver['eligible'],new_formal_scores=ver['formal_scores'],
  new_watermark_fits=ver['watermark_fits'],new_conversion_fits=ver['conversion_fits'],baseline_fits=0,
  evaluated_algorithms=previous['evaluated_algorithms']+1,retained_algorithms=35,pending_algorithms=previous['pending_algorithms']-1,
  modified_algorithms=previous['modified_algorithms']+1,zero_algorithms=2,
  modified_protection_conditions=previous['modified_protection_conditions']+12,
  formal_utility_conditions=previous['formal_utility_conditions']+ver['eligible'],
  formal_utility_scores=previous['formal_utility_scores']+ver['formal_scores'],
  excluded_utility_conditions=previous['excluded_utility_conditions']+12-ver['eligible'],
  zero_registration_conditions=8,protection_conditions_all=previous['protection_conditions_all']+12,
  new_nonzero_ber_conditions=12-ver['ber_zero'],new_incomplete_embedding_conditions=12-ver['native_complete'],
  source_sha256={str((OUT/r['condition']/'result.json').relative_to(ROOT)):sha(OUT/r['condition']/'result.json') for r in records})
 write_json(OUT/'report_summary.json',summary)
 for name,rows in [('SCPW_条件结果.csv',checks),('SCPW_用途评分.csv',scores)]:
  with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['无结果']);writer.writeheader();writer.writerows(rows)
 with pd.ExcelWriter(OUT/'DryBean_HTRU2_SCPW实验结果.xlsx',engine='openpyxl') as writer:
  pd.DataFrame(checks).to_excel(writer,sheet_name='全部12个条件',index=False)
  pd.DataFrame(scores).to_excel(writer,sheet_name='通过条件用途评分',index=False)
  pd.DataFrame([summary]).drop(columns=['source_sha256']).T.to_excel(writer,sheet_name='本轮与累计进度',header=False)
  for sheet in writer.book:
   sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
   for col in sheet.columns:
    length=min(34,max(12,max(len(str(cell.value or '')) for cell in col)*1.8));sheet.column_dimensions[col[0].column_letter].width=length
 body='<h1>Dry Bean、HTRU2：SCPW实验结果</h1>'
 body+=f'<p class="lead">12个条件已全部执行一次，{ver["eligible"]}个完成用途评价，形成{ver["formal_scores"]}项分类评分。无攻击BER为0的条件有{ver["ber_zero"]}个，预算通过{ver["budget_pass"]}个；原生嵌入未完成的{12-ver["native_complete"]}个条件只保留诊断结果。</p>'
 body+='<p><strong>S1：</strong>原始模型固定，用水印test评价。<strong>S2：</strong>用水印train训练一次，标签和已选模型参数固定，在干净test评价。GADEW继续暂缓。</p>'
 body+=f'<p>本轮新增水印分类训练{ver["watermark_fits"]}次、转换对照训练{ver["conversion_fits"]}次；原始模型重训0次。三个强度共用每个数据分支的一次原生密钥寻优，共4次GA搜索。</p>'
 body+='<h2>12个条件：哪些通过，哪些跳过</h2>'+table(checks)
 body+='<h2>通过条件的分类表现</h2>'+table(compact)
 body+='<p>下降值＝原始宏F1−水印宏F1，单位为百分点；负数表示本次水印结果略高。每个条件只有一次结果，不把小幅负下降解释为稳定提升。LR、HGB、SVM沿用原始基线选定的参数。</p>'
 body+='<h2>为什么BER为0，有些条件仍未评价分类表现</h2><p>SCPW要求每条选中的记录携带所属分组的目标位，再由组内投票恢复消息。本次部分记录在10000个候选上限内没有找到匹配值，完整消息仍可由其他记录投票恢复，所以出现“BER=0，但原生嵌入未完成”。这类产物未被当成完整SCPW输出开展用途评价。</p>'
 body+='<p>采样上限、精度、属性对和噪声尺度都在执行前固定。本轮没有提高上限后重跑，没有换字段、换消息或挑选随机种子，也没有把未完成的记录从计数中删除。</p>'
 body+='<h2>本轮结论</h2>'
 by_dataset={d:[r for r in records if r['dataset']==d] for d in LABEL}
 for d,rows in by_dataset.items():
  passed=[r for r in rows if r['formal_comparison_eligible']]
  desc='、'.join(f'{r["stage"]}/α={r["alpha"]:g}' for r in sorted(passed,key=lambda z:(z['stage'],z['alpha']))) or '无'
  body+=f'<p><strong>{LABEL[d]}：</strong>通过{len(passed)}/6个条件。通过配置：{desc}。其余条件的具体原因见上表。</p>'
 body+='<p>用途结论限于通过的配置。失败配置作为本次固定实现的负面结果保留；本轮结束后不再为追求全通过调整参数。下一步可回到其他核心用途任务，补齐任务覆盖。</p>'
 body+='<details><summary>属性、精度、预算与原文实现对应</summary>'+table([
  {'数据集':'Dry Bean','修改属性X':'Perimeter（周长）','参照属性Y':'EquivDiameter（等效直径）','精度':'X统一3位小数；转换对照独立记录'},
  {'数据集':'HTRU2','修改属性X':'Profile_mean','参照属性Y':'DM_mean','精度':'X使用7位小数；原值本已满足，复用原始对照'}])
 body+='<p>全部记录参与原生哈希分组，64个原始消息位，每组最多3位，末组1位。仅修改X，Y与其他特征、PK、标签保持原值。二进制仅对0/1定位，保留原生投票与平票判决。σR＝α×原始train的X标准差÷6；同时检查逐单元上限α×训练标准差与NRMSE≤α，不对完成的提案裁剪。</p>'
 body+='<p>GA使用80个体、200代，优化按组等权的好数比例。固定根密钥进入初始种群，原生GA产生实际载体密钥并保存；同数据分支的三个强度共用该密钥。优化不使用分类标签或分类成绩。C/OpenSSL加速只替代等价的哈希与位位置计算，通过原生Python逐位与目标函数核对。</p>'
 body+='<p>本版本是已登记数值选择下的原文流程实现，浮点取位和GA算子等补充选择见配置。它不替代原论文全部实验复现。有限样本统计量是否保持要看实际产物，不能由构造公式直接保证。</p></details>'
 body+='<details><summary>全部用途分数与验证证据</summary>'+table(scores)
 body+=f'<p>独立只读核验{ver["checks"]}项通过：使用原生Python从保存载体重新提取、复算BER和预算、检查每条记录目标位、核对分类混淆矩阵与保存模型。历史1091个受保护文件未变。验证没有重新嵌入、拟合或预测。</p><pre>.venv-rp1-k1/bin/python scripts/rp1/verify_k1_scpw_v8.py</pre></details>'
 body+='<h2>累计进度</h2>'
 body+=f'<p>已开展评估{summary["evaluated_algorithms"]}/35种保留算法；其中22种修改型、2种零水印。累计{summary["modified_protection_conditions"]}个修改型保护条件，{summary["formal_utility_conditions"]}个进入用途评价，共{summary["formal_utility_scores"]}项正式评分。另有8个零水印注册条件。算法覆盖数不等于总体研究实验完成率。</p>'
 body+='<nav><a href="DryBean_HTRU2_SCPW实验结果.xlsx">Excel结果</a><a href="SCPW_条件结果.csv">全部条件CSV</a><a href="SCPW_用途评分.csv">用途评分CSV</a><a href="../../configs/rp1/k1_scpw_v8.json">冻结配置</a><a href="verification.json">独立核验</a><a href="../rp1_k1_remaining_20261115_v7/DryBean_HTRU2_剩余算法整批评估结果.html">前23种算法结果</a></nav>'
 css='''@font-face{font-family:LocalCN;src:url(../rp1_metric_framework_20261112_v4/ui_font.ttf)}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#243740;font:16px/1.75 LocalCN,"Microsoft YaHei",sans-serif}main{max-width:1220px;margin:auto;padding:30px 24px}h1,h2{color:#000}h1{font-size:28px}h2{font-size:21px;margin-top:28px}.lead{font-size:19px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:#fff;margin:16px 0}th,td{border:1px solid #dae2e6;padding:10px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#e9eff3}details{margin:20px 0;padding:16px;border:1px solid #dae2e6;background:white}summary{cursor:pointer;font-weight:bold}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#226383}pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:650px){main{padding:16px 12px}h1{font-size:24px}.scroll table{min-width:850px}}'''
 page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SCPW真实数据实验结果</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>'
 (OUT/'DryBean_HTRU2_SCPW实验结果.html').write_text(page)
 print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},ensure_ascii=False))
if __name__=='__main__':main()
