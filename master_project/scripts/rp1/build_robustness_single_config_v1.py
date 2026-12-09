"""Read-only aggregation of saved attack results; no extraction or prediction."""
from collections import Counter
import html
from robustness_single_config_v1 import *

LABELS={'delete_random':'随机删除','crop_time':'时间连续截取','crop_space':'空间连续截取','noise':'高斯噪声','quantization':'量化舍入'}
STATES={'completed':'完成','unsupported':'当前接口不支持／无载体','execution_error':'提取执行异常','reused_identical_subset':'复用相同子集'}
def build(state='running'):
 rows=load(OUT/'sources.json');results=[];sources={r['id']:r for r in rows}
 for p in sorted((OUT/'conditions').glob('*/*/result.json')):
  r=load(p);r['result_path']=rel(p);results.append(r)
 counts=Counter(r['status'] for r in results);plan=load(OUT/'plan_summary.json')
 summary=dict(at=now(),state=state,**plan,recorded=len(results),counts=dict(counts),scored=sum(r['status']=='completed' for r in results),BER_zero=sum(r.get('recovery',{}).get('ber')==0 for r in results),sources_finished=len(list((OUT/'conditions').glob('*/completed.json'))))
 dump(OUT/'progress.json',summary)
 retention=[]
 for row in rows:
  if not row['eligible']:continue
  kinds={p['kind'] for p in load(OUT/'datasets'/row['dataset']/'attacks.json') if p['kind'].startswith(('delete','crop'))}
  for kind in sorted(kinds):
   actual=[r for r in results if r['source_id']==row['id'] and r['attack']==kind and r['status']=='completed']
   good=[r['actual_retained_fraction'] for r in actual if r['recovery']['ber']==0]
   retention.append(dict(source_id=row['id'],dataset=row['dataset'],method=row['method'],zero=row['zero'],information_bits=row['bits'],attack=kind,scored_points=len(actual),minimum_tested_recoverable_fraction=min([1.]+good),baseline_only=not good))
 dump(OUT/'retention_summary.json',retention)
 e=lambda x:html.escape(str(x))
 def table(headers,records):return '<table><thead><tr>'+''.join('<th>'+e(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in r)+'</tr>' for r in records)+'</tbody></table>'
 statezh={'running':'正在运行','prepared':'配置已冻结，待启动','verifying':'攻击已结束，正在核验','completed':'已完成并通过核验','completed_with_issues':'已结束，存在需核查项'}[state]
 body=f'<h1>鲁棒性实验：单配置横向比较</h1><p class="lead">{statezh}。固定每种算法的一套参数，检查删除、截取、加噪和舍入之后，还能恢复多少水印位。本轮不训练模型、不重跑下游用途。</p>'
 body+=f'<p><b>{summary["recorded"]} / {plan["planned_attack_records"]}</b> 个攻击记录已生成，其中 {summary["scored"]} 个取得 BER；{counts["unsupported"]} 个不支持，{counts["execution_error"]} 个执行异常。{plan["eligible_sources"]} 个载体通过无攻击前置检查，{plan["excluded_sources"]} 个未纳入。</p>'
 body+='<p>修改型固定 α=0.01，零水印复用已注册凭据。32 位与64 位分列；不同数据集、攻击规则及水印类型分别看结果。BER 越小，恢复越好；0 表示本条件全部信息位一致。单条件只运行一次。</p>'
 body+='<h2>本轮测什么</h2>'+table(['攻击','预设强度','实施方式'],[
 ['随机删除','删除10、30、50、70、90、95、98、99%','表格删记录；电力删时间点；海温删空间位置。相同数据集共用删除位置。'],
 ['连续截取','保留90、70、50、30、10、5、2、1%','时间居中窗口；空间居中矩形。下表显示实际保留比例。'],
 ['高斯噪声','标准差比例0.001、0.002、0.005、0.01、0.02、0.05、0.1','使用固定参照尺度；各算法共用噪声。'],
 ['量化舍入','步长比例同上','按固定步长舍入，不补偿、不裁剪。']])
 body+='<h2>已完成结果</h2><p>可以搜索数据集、算法或攻击名称。强度：随机删除为删除比例，截取为目标保留比例，加噪和舍入为标准差比例。空缺 BER 用状态说明。</p><input id="filter" placeholder="搜索结果" oninput="for(const r of document.querySelectorAll(\'#results tbody tr\'))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())">'
 body+='<div id="results">'+table(['数据集','算法','类型／位数','攻击','强度','实际保留','BER','状态'],[[r['dataset'],r['method'],('零水印' if r['zero'] else '修改型')+f'／{r["information_bits"]}',LABELS[r['attack']],r['level'],f'{100*r["actual_retained_fraction"]:.3f}%',f'{r["recovery"]["ber"]:.6f}' if 'recovery' in r else '—',STATES[r['status']]+('：'+r['reason'] if 'reason' in r else '')] for r in results])+'</div>'
 body+='<details><summary>最小可恢复保留比例（仅已测范围）</summary><p>各规则独立统计。只有100%表示目前仅无攻击基线恢复完整；接口不支持不能解释为不能恢复。运行中数值随已完成条件更新。</p>'+table(['数据集','算法','规则','已评分攻击点','最小实际保留','依据'],[[r['dataset'],r['method'],LABELS[r['attack']],r['scored_points'],f'{100*r["minimum_tested_recoverable_fraction"]:.3f}%','仅无攻击基线' if r['baseline_only'] else '已测攻击条件'] for r in retention])+'</details>'
 body+='<details><summary>固定配置的无攻击准入结果</summary>'+table(['数据集','算法','无攻击BER','本轮安排'],[[r['dataset'],r['method'],r['baseline']['ber'],'纳入' if r['eligible'] else '不纳入：'+('原生嵌入未完成' if not r['embedding_complete'] else '无攻击误码或约束未通过')] for r in rows])+'</details>'
 body+='<details><summary>规则、来源与证据</summary><p>WATERMILL、Farfoura-PEE、GAHSW、SDHSW 的当前辅助信息依赖原数组位置／形状，其删除条件列为接口不支持。其余原生提取返回的擦除直接计误码；不以原始数值回填删除位置。</p><p>海温重建只有100个观测位置，居中小矩形可能没有观测点，按无载体记录；相同子集只提取一次。空间梯度以实际保留比例解释。</p>'
 body+='<ul>'+''.join(f'<li><a href="{e(v["url"])}">论文依据</a>：{e(v["basis"])}</li>' for v in C['literature'])+'</ul><p><a href="run_manifest.json">冻结清单</a> · <a href="sources.json">载体来源</a> · <a href="progress.json">进度</a> · <a href="retention_summary.json">保留比例</a> · <a href="independent_verification.json">核验（完成后生成）</a></p></details>'
 text='<!doctype html><html lang="zh"><meta charset="utf-8"><title>鲁棒性实验</title><style>body{font:16px/1.65 "Microsoft YaHei",sans-serif;margin:32px;color:#192230}h1{font-size:28px}h2{font-size:22px}.lead{font-size:18px;background:#eef4fa;padding:18px}table{border-collapse:collapse;width:100%;font-size:14px;margin:15px 0}th,td{border:1px solid #d9dfe7;padding:9px;text-align:left;vertical-align:top}th{background:#edf2f7;position:sticky;top:0}tbody tr:nth-child(even){background:#fafbfd}details{margin:22px 0}summary{cursor:pointer;font-weight:bold}input{padding:12px;width:360px}a{color:#175f9a}</style>'+body+'</html>'
 dest=OUT/'鲁棒性实验进度与结果.html';tmp=dest.with_suffix('.tmp');tmp.write_text(text);tmp.replace(dest)
 if state.startswith('completed'):
  import openpyxl
  wb=openpyxl.Workbook();ws=wb.active;ws.title='逐条件BER';ws.append(['数据集','算法','类型','信息位数','攻击','强度','实际保留比例','BER','状态','原因','结果路径'])
  for r in results:ws.append([r['dataset'],r['method'],'零水印' if r['zero'] else '修改型',r['information_bits'],LABELS[r['attack']],r['level'],r['actual_retained_fraction'],r.get('recovery',{}).get('ber'),r['status'],r.get('reason',''),r['result_path']])
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  ws=wb.create_sheet('准入');ws.append(['数据集','算法','无攻击BER','纳入','来源'])
  for r in rows:ws.append([r['dataset'],r['method'],r['baseline']['ber'],r['eligible'],r['source']])
  ws=wb.create_sheet('最小保留比例');ws.append(['数据集','算法','攻击','已评分点','最小已测可恢复比例','仅基线'])
  for r in retention:ws.append([r['dataset'],r['method'],LABELS[r['attack']],r['scored_points'],r['minimum_tested_recoverable_fraction'],r['baseline_only']])
  wb.save(OUT/'鲁棒性实验结果.xlsx')
 return summary
if __name__=='__main__':print(build())
