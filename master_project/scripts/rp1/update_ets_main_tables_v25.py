from pathlib import Path
import json,shutil,html,re
from openpyxl import Workbook
R=Path(__file__).resolve().parents[2];old=R/'reports/rp1_three_tables_20261118_v24';O=R/'reports/rp1_three_tables_20261119_v25'
O.mkdir(exist_ok=True)
for p in old.iterdir():
 if p.is_file():shutil.copy2(p,O/p.name)
def read(p):return json.loads((R/p).read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
c=read('configs/rp1/research_three_tables_v24.json');c.update(version='v25',output=str(O.relative_to(R)))
for t in c['tasks']:
 if t['id'] not in ['TO-M','TO-T'] and 'Tourism' not in t['dataset']:continue
 s1=t['scene']=='模型输入用途'
 t.update(dataset='Tourism（月度旅游需求）',model='ETS（forecast 8.12，原生自动模型选择）',io='完整历史旅游需求 → 未来24个月需求',
 watermark='修改完整训练历史；固定原始ETS结构、参数和初始状态，只更新状态后预测，不重新训练。' if s1 else '用水印完整历史拟合ETS；随后固定所得结构、参数和初始状态，用干净历史更新状态后预测。',
 comparison_reference='末尾24个月真实需求固定；原始ETS预测为对照。',reference='最后24个月的原始真实需求',
 status='α=0.01，15种方法完成用途评价；5种无攻击BER非零排除；复用既有载体与保护证据。',
 next='主实验采用ETS；旧Tourism＋DeepAR结果保留为补充。',source='configs/rp1/tourism_ets_utility_v1.json',
 judgment='报告RMSE及预测输出变化；未设置业务误差合格线。')
c['scenarios'][1]['水印改在哪里']='用于建立模型的训练数据；依任务定义输入或观测值'
c['notes'].append('Tourism主实验改为ETS；两种用途使用同一份完整历史水印数据。原始平均RMSE=2542.9621，与论文2542.96一致；旧DeepAR单列补充。')
c['tourism_ets']='configs/rp1/tourism_ets_utility_v1.json';save(R/'configs/rp1/research_three_tables_v25.json',c)
style='<meta charset="utf-8"><style>body{max-width:1450px;margin:30px auto;padding:0 20px;font:16px/1.7 sans-serif;color:#111}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{border:1px solid #ccc;padding:10px;text-align:left}th{background:#eef3f8}summary{cursor:pointer}</style>'
def table(rows):return '<table>'+''.join('<tr>'+''.join(('<th>' if i==0 else '<td>')+html.escape(str(v))+('</th>' if i==0 else '</td>') for v in row)+'</tr>' for i,row in enumerate(rows))+'</table>'
fields=['scene','task_type','dataset','model','watermark','status']
rows=[['用途','任务类别','数据集','模型／方法','水印作用阶段','当前结果']]+[[t[k] for k in fields] for t in c['tasks']]
details=[['数据集','用途','数据特征','选择依据','评价参照','指标','配置来源']]+[[t[k] for k in ['dataset','scene','features','selection_reason','comparison_reference','metrics','source']] for t in c['tasks']]
link='../rp1_tourism_ets_utility_20261119_v1/Tourism_ETS两种水印用途实验.html'
(O/'数据集与任务表.html').write_text(style+'<h1>数据集与任务表</h1><p>按模型输入、训练与领域计算用途组织。Electricity采用DeepAR，Tourism采用已验证的ETS；旧Tourism＋DeepAR保留为补充。</p>'+table(rows)+'<details><summary>数据要求、选择依据与指标</summary>'+table(details)+'</details><p><a href="'+link+'">Tourism＋ETS完整结果</a></p>')
s=(old/'实验结果汇总表.html').read_text()
newrows=[['时间序列预测','Electricity＋DeepAR','模型输入／训练','20种修改型方法','历史72个保护条件、61项用途评分；α=0.01共32项用途评分','报告误差与输出变化；不设置事后合格线'],['时间序列预测','Tourism＋ETS','模型输入／训练','20种方法检查，15种通过','α=0.01，共30项用途评分；复用已有保护证据，无新增嵌入','输入用途RMSE变化−1.292%～+1.038%；训练用途−5.577%～+0.496%'],['补充预测结果','Tourism＋DeepAR','模型输入／训练','历史结果保留','72个历史保护条件、58项用途评分，不并入ETS','原始基线偏弱，保留为补充']]
def patch(m):
 text=html.unescape(re.sub('<[^>]+>',' ',m.group()))
 if 'Electricity、Tourism' in text and '时间序列预测' in text:return ''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in newrows)
 if 'Electricity、Tourism均为DeepAR' in text:return '<tr><td>预测用途</td><td>Electricity采用DeepAR；Tourism采用ETS；两种用途分别展示</td><td>Tourism ETS新增30项用途结果，旧DeepAR单列补充。</td></tr>'
 return m.group()
s=re.sub(r'<tr[^>]*>.*?</tr>',patch,s,flags=re.S)
s=s.replace('</h1>','</h1><p><b>Tourism主实验已更新为ETS。</b>原始平均RMSE为2542.9621，与论文2542.96一致。<a href="'+link+'">查看两种用途的完整结果</a></p>',1)
(O/'实验结果汇总表.html').write_text(s)
for p in O.glob('*.html'):
 p.write_text(p.read_text().replace('rp1_three_tables_20261118_v24','rp1_three_tables_20261119_v25'))
# Metrics stay unchanged: the estimator changes, not the scoring formula.
wb=Workbook();wb.remove(wb.active)
for title,rs in [('数据集与任务',rows),('任务详细规则',details),('指标体系',[['评价方面','指标','用途','定义','解释']]+c['metrics']),('补充指标',[['补充项']]+[[str(x)] for x in c['supplemental']]),('预测结果更新',[['任务','数据集与模型','用途','覆盖','结果规模','结论']]+newrows)]:
 ws=wb.create_sheet(title)
 for row in rs:ws.append(row)
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=30
# Preserve all original result tables in the workbook, including non-forecast tasks.
ws=wb.create_sheet('完整结果汇总')
for tr in re.findall(r'<tr[^>]*>.*?</tr>',s,flags=re.S):
 cells=re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>',tr,flags=re.S)
 if cells:ws.append([html.unescape(re.sub('<[^>]+>',' ',v)).strip() for v in cells])
wb.save(O/'三张表_统一工作簿.xlsx')
ptr=read('configs/rp1/research_tables_current.json');save(O/'上一版入口.json',ptr)
for k in ['entry','workbook']:ptr[k]=ptr[k].replace(str(old.relative_to(R)),str(O.relative_to(R)))
ptr['tables']={k:v.replace(str(old.relative_to(R)),str(O.relative_to(R))) for k,v in ptr['tables'].items()}
ptr.update(version='v25',content='configs/rp1/research_three_tables_v25.json',builder=str(Path(__file__).relative_to(R)),experiment_execution='只读同步Tourism ETS已完成结果；无新实验',forecast_coverage_note='Electricity DeepAR主实验保留；Tourism ETS主实验30项，旧Tourism DeepAR补充58项；不重复计复用保护条件。')
save(R/'configs/rp1/research_tables_current.json',ptr)
(O/'交付入口.html').write_text(style+'<h1>三张研究主表</h1><p>Tourism采用ETS作为主实验，DeepAR保留为补充。</p>'+''.join('<p><a href="'+name+'.html">'+name+'</a></p>' for name in ['数据集与任务表','评价指标体系表','实验结果汇总表'])+'<p><a href="三张表_统一工作簿.xlsx">下载工作簿</a></p>')
print(O)
# Preserve the full evidence workbook; update the current task views and label history.
archive=json.loads((old/'三表内容与汇总.json').read_text());archive['version']='v25';sheets=archive['sheets']
sheets['任务安排']=[dict(zip(rows[0],r)) for r in rows[1:]]
sheets['任务配置与参照']=[dict(zip(details[0],r)) for r in details[1:]]
keys=['任务','数据','用途','算法覆盖','完成结果','解释'];coverage=[]
for row in sheets['任务覆盖总览']:
 if row['任务']=='时间序列预测':coverage.extend(dict(zip(keys,r)) for r in newrows)
 else:coverage.append(row)
sheets['任务覆盖总览']=coverage
for row in sheets['研究结果']:
 if any('预测用途'==str(v) for v in row.values()):
  ks=list(row);row[ks[1]]='Electricity DeepAR保留；Tourism ETS新增30项用途结果';row[ks[2]]='Tourism原始ETS与论文报告一致；两种用途分别评分，旧DeepAR仅作补充。'
for name in ['预测全部144条件','预测统一预算80条件']:
 data=sheets.pop(name)
 for row in data:row['模型']='DeepAR';row['证据地位']='补充' if row['数据集']=='tourism' else '主实验'
 sheets['历史DeepAR'+('144条件' if '144' in name else '80条件')]=data
ets=read('reports/rp1_tourism_ets_utility_20261119_v1/用途结果.json');sheets['Tourism ETS主实验30项']=ets
save(O/'三表内容与汇总.json',archive)
wb=Workbook();wb.remove(wb.active)
for name,data in sheets.items():
 ws=wb.create_sheet(name[:31])
 if not data:continue
 headers=list(dict.fromkeys(k for r in data for k in r));ws.append(headers)
 for r in data:ws.append([json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(dict,list)) else r.get(k) for k in headers])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
wb.save(O/'三张表_统一工作簿.xlsx')
assert len(sheets)==32 and len(sheets['Tourism ETS主实验30项'])==30
save(O/'verification.json',{'status':'PASS','version':'v25','new_experiments':0,'ETS_utility_conditions':30,'historical_sheets_preserved':31,'total_sheets':32,'metrics_unchanged':c['metrics']==read('configs/rp1/research_three_tables_v24.json')['metrics'],'Tourism_DeepAR':'supplementary','Electricity':'DeepAR retained'})
