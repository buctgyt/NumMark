"""Read-only aggregation of saved forecast experiments; no experiment execution."""
from pathlib import Path
import json, csv, hashlib, html, math, os
import numpy as np
from openpyxl import Workbook
R=Path(__file__).resolve().parents[2]
O=R/'reports/rp1_forecast_unified_20261117_v1'
O.mkdir(exist_ok=True)
sources={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 p=R/p; sources[str(p.relative_to(R))]=sha(p);return json.loads(p.read_text())
def save(name,obj): (O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def arr(path):
 p=R/path
 if p.is_dir():p=p/'predictions.npy'
 sources[str(p.relative_to(R))]=sha(p)
 return np.load(p)
def approx(a,b):assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-10),(a,b)
baselines={}
for task in ['electricity','tourism']:
 c=read('configs/rp1/'+task+'_four_s2_v1.json'); y=arr(c['targets_file']);pred=arr(c['clean_prediction'])
 baselines[task]=(y,float(np.sqrt(np.mean((pred-y)**2,axis=1)).mean()))
rows=[]
def add(rec,task,stage,source):
 u=rec.get('utility');checks=rec['input_checks'];recovery=rec['recovery'];ber=recovery['ber'];bits=recovery['information_bits']
 assert ber==recovery['errors']/bits
 gate=ber==0 and checks['budget_pass'] and checks['constraints_pass'] and checks.get('per_cell_pass',True)
 assert bool(u)==gate,(source,rec['label'],ber)
 y,base=baselines[task]; wm=conv=change=None
 if u:
  wp=u['watermark']['path'] if 'watermark' in u else u['prediction_path']
  cp=u['conversion']['path'] if 'conversion' in u else u['conversion_prediction']
  wm=float(np.sqrt(np.mean((arr(wp)-y)**2,axis=1)).mean());conv=float(np.sqrt(np.mean((arr(cp)-y)**2,axis=1)).mean())
  approx(wm,u['mean_series_rmse']);approx(conv,u['conversion_mean_rmse']);change=100*(wm/base-1);approx(change,u['rmse_relative_increase_percent'])
 rows.append({'数据集':task,'用途':stage,'算法':rec['label'],'实现':rec['method'],'α':rec['alpha'],'信息位数':bits,'BER':ber,'NRMSE':checks['nrmse'],'实际修改单元':checks.get('modified_cells'),'预算及约束':'通过' if checks['budget_pass'] and checks['constraints_pass'] else '未通过','用途状态':'完成' if u else 'BER非零，未开展' if ber else '约束未通过，未开展','原始RMSE':base,'转换RMSE':conv,'水印RMSE':wm,'RMSE相对增加（%）':change,'转换贡献（百分点）':100*(conv-base)/base if u else None,'嵌入后增量（百分点）':100*(wm-conv)/base if u else None,'来源':source})
def checked(folder,verification):
 p='reports/'+folder;v=read(p+'/'+verification);assert v['status']=='PASS',(p,v);return p
for task,s1,s2 in [('electricity','rp1_k2_watermark_s1_20261115_v2_gpu','rp1_k2_training_20261116_v1'),('tourism','rp1_tourism_watermark_20261116_v1','rp1_tourism_training_20261116_v1')]:
 for stage,folder in [('S1',s1),('S2',s2)]:
  p=checked(folder,'independent_verification.json' if task=='electricity' and stage=='S1' else 'verification.json')+'/run_summary.json';d=read(p);assert d['status']=='completed'
  for rec in d['conditions']:add(rec,task,stage,p)
p=checked('rp1_task_supplement_20261116_v1','delivery_verification.json')+'/run_summary.json'
for rec in read(p)['conditions']:
 if rec['task'] in baselines:add(rec,rec['task'],'S1',p)
p=checked('rp1_training_supplement_20261116_v1','delivery_verification.json')+'/run_summary.json'
for task,data in read(p)['datasets'].items():
 for rec in data['conditions']:add(rec,task,'S2',p)
for folder in ['rp1_forecast_five_20261116_v1','rp1_forecast_four_20261117_v1']:
 root=checked(folder,'delivery_verification.json');summary=read(root+'/run_summary.json');assert summary['status']=='completed'
 p=root+'/S1_summary.json'
 for rec in read(p)['conditions']:add(rec,rec['task'],'S1',p)
 p=root+'/S2_summary.json'
 for task,data in read(p)['datasets'].items():
  for rec in data['conditions']:add(rec,task,'S2',p)
rows.sort(key=lambda r:(r['数据集'],r['用途'],r['算法'],r['α']))
assert len(rows)==144 and len({(r['数据集'],r['用途'],r['算法'],r['α']) for r in rows})==144
main=[r for r in rows if r['α']==.01];assert len(main)==80
methods=sorted({r['算法'] for r in main});assert len(methods)==20
matrix=[]
for m in methods:
 row={'算法':m,'信息位数':next(r['信息位数'] for r in main if r['算法']==m)}
 for task in baselines:
  for stage in ['S1','S2']:
   r=next(r for r in main if (r['算法'],r['数据集'],r['用途'])==(m,task,stage))
   row[task+' '+stage]=f"{r['RMSE相对增加（%）']:+.4f}%" if r['用途状态']=='完成' else f"未开展（BER={r['BER']:.5g}）"
 matrix.append(row)
counts=[]
for task in baselines:
 for stage in ['S1','S2']:
  a=[r for r in main if r['数据集']==task and r['用途']==stage];b=[r for r in a if r['用途状态']=='完成'];changes=[r['RMSE相对增加（%）'] for r in b]
  counts.append({'数据集':task,'用途':stage,'已测算法':len(a),'用途已完成':len(b),'未通过':len(a)-len(b),'RMSE变化最小（%）':min(changes),'RMSE变化最大（%）':max(changes)})
gaps=[
 {'优先级':'1','需要补什么':'统一跨任务的算法覆盖与结论表','处理':'把分类、预测、重建、热浪的已有证据接到同一入口，明确各自已测算法与适用范围；先整理，不重跑。','为什么':'预测已经覆盖20种，旧三张表仍主要反映早期8种，读者会误判实际进度。'},
 {'优先级':'2','需要补什么':'热浪任务的新增算法适配判断','处理':'审查Farfoura、Sion、Shehab、HGW、SDHSW、Hu2009、Zhou2007、Sardroudi2010、SelfID；通过适配的再固定α=0.01运行。','为什么':'当前热浪同预算对照11种，预测20种，相差9种；须检查摄氏温度负值、时间结构与固定阈值，不能直接沿用正值预测载体规则。'},
 {'优先级':'3','需要补什么':'用途合格的判定证据','处理':'预测继续报告性能变化；整理热浪已保存的事件输出及严格保持判据，明确哪些条件满足既定要求。','为什么':'当前预测没有事前规定的可接受误差阈值；小幅RMSE变化不能直接命名为用途合格。Tourism原始基线弱于季节参照。'},
 {'优先级':'按研究范围决定','需要补什么':'预测模型与数据覆盖','处理':'当前两数据集均采用DeepAR，结论针对这两套固定预测任务。若要证明跨模型适用，另设一个有依据的预测模型；本轮不启动。','为什么':'两数据集补充了小时等长与月度不等长序列，但没有检验不同预测模型的差异。'},
 {'优先级':'不为数量补跑','需要补什么':'预测尚未接入的16种方法','处理':'3种零水印单列保护与辅助信息，不重复训练；3种关系依赖、9种专门对象方法先判断适配价值；GADEW按要求暂缓。','为什么':'未进入预测不等于漏跑；不满足输入语义的算法不能为凑齐名单强接。'}]
remaining=[
 {'类别':'零水印','数量':3,'算法':'CuiXu2020、Zhao2024-RSD、PhiMark','建议':'需要新增预测保护证据时再接入；数值不变，复用原始用途结果。'},
 {'类别':'关系或监督依赖','数量':3,'算法':'SCPW、GAHSW、Medical-CP','建议':'先明确真实属性关系与监督对象，当前不直接运行。'},
 {'类别':'专门对象或实现依赖','数量':9,'算法':'RCV、SensorStream、Energy-frequency-NN、Ontology-guided、ST-Mark、DEM-DCT、TIN-DEM-zero、ECGMetadata、Biomedical-SVDD','建议':'逐任务判断参考序列、流、本体、坐标、地形、医学波形等条件，不统一搬到需求预测。'},
 {'类别':'用户暂缓','数量':1,'算法':'GADEW','建议':'继续暂缓。'}]
assert all(r['BER']>0 for r in rows if r['用途状态']!='完成')
# Keep supplementary classification and MHW evidence as linked source, not pooled metrics.
read('reports/rp1_training_supplement_20261116_v1/delivery_verification.json')
coverage=R/'reports/rp1_task_supplement_20261116_v1/11种方法_同预算并列对照.xlsx'
sources[str(coverage.relative_to(R))]=sha(coverage)
summary={'status':'completed','algorithm_families':20,'all_conditions':len(rows),'all_utility':sum(r['用途状态']=='完成' for r in rows),'main_alpha':.01,'main_conditions':80,'main_utility':sum(r['用途状态']=='完成' for r in main),'counts':counts,'remaining':remaining,'next_steps':gaps,'new_experiments':0}
save('汇总统计.json',summary);save('全部条件.json',rows)
for name,data in [('预测用途_统一预算80条件.csv',main),('预测用途_全部144条件.csv',rows)]:
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
wb=Workbook();wb.remove(wb.active)
for name,data in [('20种算法总览',matrix),('完成情况',counts),('同预算80条件',main),('全部144条件',rows),('下一步补充',gaps),('预测未接入方法',remaining)]:
 ws=wb.create_sheet(name);ws.append(list(data[0]));[ws.append(list(r.values())) for r in data];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(16,max(len(str(c.value or '')) for c in col)+2))
wb.save(O/'预测实验统一汇总.xlsx')
def table(data,links=False):
 def cell(k,v):
  if v is None:return '未开展' if k in ['水印RMSE','转换RMSE','RMSE相对增加（%）','转换贡献（百分点）','嵌入后增量（百分点）'] else '未记录'
  if k=='来源':return '<a href="'+html.escape(os.path.relpath(R/v,O),quote=True)+'">来源记录</a>'
  return html.escape(f'{v:.6g}' if isinstance(v,float) else str(v))
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in data[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(k,v)+'</td>' for k,v in r.items())+'</tr>' for r in data)+'</tbody></table></div>'
lead=f"已完成20种算法在Electricity、Tourism上的两种预测用途检查。统一α=0.01，共80个条件，{summary['main_utility']}个完成用途评价，{80-summary['main_utility']}个因无攻击BER非零未进入用途评价。没有待运行条件。"
rules='S1（模型输入用途）：固定原始DeepAR，仅修改预测时读取的历史输入。S2（训练用途）：修改训练输入，保留原始监督目标；训练后用干净历史预测。两阶段载体范围不同，分别呈现结果。'
interpret='表中百分比为RMSE相对原始结果的变化：正值表示预测误差增加，负值表示本次误差下降。先对每条序列计算RMSE，再对序列等权平均；Electricity预测168小时，Tourism预测24个月。各条件只运行一次，不报告成功概率、统计显著性或稳定改善。'
limits='同一α表示同一预算上限，实际NRMSE、修改覆盖和原生载荷仍不同；SelfID为32信息位，其余为64位。Sion与Shehab保留已登记的计算预算限制。不能把两种用途的差值当作纯粹的阶段因果效应，也不把这些结果推广为所有预测模型的表现。'
htmltext='<meta charset="utf-8"><title>预测实验统一汇总</title><style>body{font:16px/1.7 sans-serif;margin:28px auto;max-width:1400px;padding:0 18px;color:#222}h1,h2{color:#000}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:16px 0}th,td{border:1px solid #ddd;padding:8px;text-align:left}th{background:#eef3f8;white-space:nowrap}tr:nth-child(even){background:#fafafa}summary{cursor:pointer;font-weight:bold}</style><h1>预测实验统一汇总</h1><p><b>'+lead+'</b></p><p>'+rules+'</p><p>建议下一步先把跨任务覆盖表同步，再处理热浪任务的9种算法覆盖差额。本轮未新增实验。</p><p><a href="预测实验统一汇总.xlsx">下载Excel</a> · <a href="预测用途_统一预算80条件.csv">80条件CSV</a> · <a href="下一步补充清单.md">下一步补充清单</a></p><h2>完成情况（α=0.01）</h2>'+table(counts)+'<h2>20种算法的结果</h2><p>'+interpret+'</p>'+table(matrix)+'<h2>接下来还缺什么</h2>'+table(gaps)+'<details><summary>评价口径与完整80条件</summary><p>'+limits+'</p><p>转换贡献=100×(转换RMSE−原始RMSE)/原始RMSE；嵌入后增量=100×(水印RMSE−转换RMSE)/原始RMSE。两项相加等于总变化，只是分数分解，不是独立的因果归因。</p><p>Tourism原始DeepAR弱于季节参照；预测任务尚无事前规定的用途合格阈值，本表报告用途影响。</p>'+table(main)+'</details><details><summary>历史其他强度与剩余方法</summary><p>包括早期α=0.001、0.05，共144个保护条件、'+str(summary['all_utility'])+'个用途评分。其他强度未纳入20种算法主对照，不追加补齐。</p>'+table(remaining)+'<a href="预测用途_全部144条件.csv">完整144条件CSV</a></details>'
(O/'预测实验统一汇总.html').write_text(htmltext)
md='# 预测实验汇总与下一步\n\n'+lead+'\n\n'+rules+'\n\n'
for g in gaps:md+='## '+g['优先级']+'：'+g['需要补什么']+'\n\n'+g['处理']+'\n\n依据：'+g['为什么']+'\n\n'
md+='已测BER非零条件是负面结果，不属于漏跑；不调整参数重跑。新增算法的其他强度、额外随机种子、零水印的重复训练均不列为补齐要求。\n\n来源：同目录全部条件.json与来源哈希.json；热浪11种覆盖依据为reports/rp1_task_supplement_20261116_v1/11种方法_同预算并列对照.xlsx；剩余16种依据为上一批执行与后续安排.md的家族分类（去除本轮已测9种）。\n'
(O/'下一步补充清单.md').write_text(md)
assert all(sha(R/p)==h for p,h in sources.items())
save('来源哈希.json',sources)
save('核验结果.json',{'status':'PASS','verification_scope':'读取已有结果，重算保存预测分数；未复现实验','source_files_unchanged':len(sources),'unique_conditions':144,'same_budget_conditions':80,'utility_scores_recomputed':summary['all_utility'],'new_training':0,'new_prediction':0,'new_embedding':0,'new_extraction':0})
print(json.dumps(summary,ensure_ascii=False,indent=2))
