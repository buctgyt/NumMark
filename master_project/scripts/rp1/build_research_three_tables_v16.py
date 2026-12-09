"""Versioned project overview from completed results only."""
from pathlib import Path
import json,copy,html,os,sys,hashlib
from openpyxl import Workbook
R=Path(__file__).resolve().parents[2];version=sys.argv[1] if len(sys.argv)>1 else 'v16';O=R/('reports/rp1_three_tables_20261117_'+version);O.mkdir(exist_ok=True)
def load(p):return json.loads((R/p).read_text())
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
old=load('reports/rp1_three_tables_20261116_v15/三表内容与汇总.json');S=copy.deepcopy(old['sheets']);C=load('configs/rp1/research_three_tables_v15.json');C['version']=version;C['output']=str(O.relative_to(R))
f=load('reports/rp1_forecast_unified_20261117_v1/汇总统计.json');assert load('reports/rp1_forecast_unified_20261117_v1/核验结果.json')['status']=='PASS'
fr=load('reports/rp1_forecast_unified_20261117_v1/全部条件.json');supp=load('reports/rp1_task_supplement_20261116_v1/run_summary.json');m=[r for r in supp['conditions'] if r['task']=='mhw'];assert len(m)==12
latest=R/'reports/rp1_mhw_nine_20261117_v1/run_summary.json';new=load(str(latest.relative_to(R))) if latest.exists() else None
nrows=new['conditions'] if new else [];nu=sum(bool(r['utility']) for r in nrows);mhwprotect=108+len(nrows);mhwu=100+nu
coverage=[{'任务':'分类','数据':'Dry Bean、HTRU2','用途':'模型输入／训练','算法覆盖':'25种家族：22种修改型、3种零水印；Farfoura新旧版本分别保留','完成结果':'579项修改型分类评分（含Farfoura新版本3项）；12个零水印注册条件','解释':'270项预测类别完全一致；按模型、版本和条件分别判断。'}, {'任务':'时间序列预测','数据':'Electricity、Tourism','用途':'模型输入／训练','算法覆盖':'20种修改型，两数据集两种用途均已检查','完成结果':'144个保护条件、119项用途评分；主对照α=0.01：80条件、61项评分','解释':'19个同预算条件BER非零，保留负面结果；无预测用途合格线。'}, {'任务':'海温场重建','数据':'NOAA OI SST V2周海温','用途':'模型输入','算法覆盖':'8种修改型','完成结果':'24个保护条件、22项用途评分','解释':'100个观测位置重建海温场；固定原始POD基底，未开展水印训练用途。'}, {'任务':'海洋热浪识别','数据':'NOAA OISST v2.1日海温，4区域','用途':'领域计算','算法覆盖':str(11+(len({r['label'] for r in nrows})))+'种修改型','完成结果':f'{mhwprotect}个保护条件、{mhwu}项用途评分','解释':'固定1982—2011气候参照，修改2012—2021海温；评分2013—2020成员日。'}]
for t in C['tasks']:
 if t['id'] in ['EL-M','EL-T','TO-M','TO-T']:
  task='electricity' if t['id'].startswith('EL') else 'tourism';stage='S1' if t['id'].endswith('M') else 'S2';rr=[r for r in fr if r['数据集']==task and r['用途']==stage];passed=sum(r['用途状态']=='完成' for r in rr);main=[r for r in rr if r['α']==.01]
  t['status']=f"20种算法，{len(rr)}保护条件、{passed}用途评分；α=0.01时{sum(r['用途状态']=='完成' for r in main)}/20进入用途。";t['next']='已有结果统一对照；DeepAR单模型结论，不扩展为跨模型结论。'
 if t['scene']=='领域计算用途':t['status']=f'{11+len({r["label"] for r in nrows})}种算法；{mhwprotect}保护条件、{mhwu}项用途评分。';t['next']='整理严格热浪成员日保持证据。' if new else '新增9种已获用户授权，正在适配准备，尚未计入完成数。'
S['任务安排']=[{'用途场景':t['scene'],'任务类别':t['task_type'],'数据集':t['dataset'],'输入 → 输出':t['io'],'水印作用阶段':t['watermark'],'模型或程序':t['model'],'状态':t['status']} for t in C['tasks']]
S['任务配置与参照']=[{'数据集':t['dataset'],'用途':t['scene'],'结构':t['structure'],'数值特征':t['features'],'选取理由':t['selection_reason'],'模型或程序':t['model'],'参照':t['comparison_reference'],'指标':t['metrics'],'来源':t['source']} for t in C['tasks']]
for k in ['预测用途原分数','预测用途汇总','预测用途并列对照','96项预测条件明细']:S.pop(k,None)
S['预测全部144条件']=fr;S['预测统一预算80条件']=[r for r in fr if r['α']==.01];S['任务覆盖总览']=coverage
S['热浪新增三算法12条件']=[{'区域':r['region'],'算法':r['label'],'α':r['alpha'],'BER':r['recovery']['ber'],'改变格点日':r['utility']['changed_grid_days'] if r['utility'] else '未开展','改变率（%）':r['utility']['change_percent'] if r['utility'] else '未开展'} for r in m]
S['研究结果']=[r for r in S['研究结果'] if not any(x in r['评价部分'] for x in ['Electricity','Tourism','热浪识别用途'])]
S['研究结果'] += [{'评价部分':'预测用途','已有结果':'20种算法；144保护条件、119用途评分；主表α=0.01共80条件、61用途评分','结论':'Electricity、Tourism均为DeepAR；分别报告两种用途的RMSE变化。'}, {'评价部分':'热浪识别用途','已有结果':f'{mhwprotect}个保护条件、{mhwu}项用途评分','结论':'严格成员日保持依据完整评分范围的整数改变数，不按显示为0.000%的值判断。'}]
if new:
 S['热浪新增九算法条件']=[{'区域':r['region'],'算法':r['label'],'α':r['alpha'],'BER':r['recovery']['ber'],'状态':'用途完成' if r['utility'] else '未进入用途','改变格点日':r['utility']['changed_grid_days'] if r['utility'] else '未开展'} for r in nrows]
 evidence=load('reports/rp1_mhw_nine_20261117_v1/用途保持证据.json');S['热浪完整用途判定']=evidence['rows'];S['热浪保持汇总']=[evidence['summary']];S['研究结果'][-1]['结论']=f"{evidence['summary']['满足成员日保持']}项满足严格成员日保持；仅指热浪成员日，不代表连续强度全部不变。"
for metric in C['metrics']:
 if metric[1].startswith(('U06','U11b')):metric[3]+=' 当前预测覆盖20种算法，只有BER=0且预算及约束通过的条件评分。'
S['主指标']=[dict(zip(['研究归属／评价方面','指标','要回答的问题','怎样得到结果','怎样读结果'],r)) for r in C['metrics']]
def table(rows):
 keys=list(rows[0]);return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'未记录')))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'
def link(p,label):return '<a href="'+html.escape(os.path.relpath(R/p,O),quote=True)+'">'+label+'</a>'
titles=['交付入口','数据集与任务表','评价指标体系表','实验结果汇总表']
def page(title,lead,body):
 (O/(title+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>'+title+'</title><style>body{font:16px/1.7 sans-serif;margin:28px auto;max-width:1400px;padding:0 20px}h1,h2{color:#000}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}th{background:#edf3f8}.scroll{overflow:auto}nav{display:flex;gap:24px}summary{cursor:pointer}</style><nav>'+''.join('<a href="'+t+'.html">'+t+'</a>' for t in titles)+'</nav><h1>'+title+'</h1><p>'+lead+'</p>'+body+'</html>')
page('数据集与任务表','按实际用途组织；分类、预测、重建和事件识别描述任务类型，数据结构另列。',table(S['任务安排'])+'<details><summary>数据特征、选取理由与参照</summary>'+table(S['任务配置与参照'])+'</details>')
page('评价指标体系表','研究内容一评价保护，研究内容二评价用途；研究内容三为系统实现。指标数量不变。',table(S['主指标'])+'<h2>补充指标与记录</h2>'+table(S['补充指标'])+'<h2>怎样判断用途保持</h2>'+table(S['用途判定规则'])+'<p>预测与重建报告性能变化，未设置事后合格线。分类与热浪按指定离散输出是否逐项一致判断。</p>')
page('实验结果汇总表','先看任务覆盖，再看已有研究结果。不同任务的评分和历史版本分别记录，不合并成一个性能排名。',table(coverage)+'<h2>保护与用途结论</h2>'+table(S['研究结果'])+'<p>'+link('reports/rp1_forecast_unified_20261117_v1/预测实验统一汇总.html','20种算法预测专表')+'</p>'+('<p>'+link('reports/rp1_mhw_nine_20261117_v1/热浪新增算法与用途保持.html','热浪完整结果与保持证据')+'</p>' if new else '<p>热浪新增9种算法已授权，尚未计入上述完成数。</p>'))
page('交付入口','最新预测结果已同步；本页给出全项目已完成覆盖。'+('热浪新增批次及保持判定已同步。' if new else '下一步执行热浪新增批次。'),table(coverage)+'<p><a href="三张表_统一工作簿.xlsx">完整工作簿</a> · '+link('reports/rp1_forecast_unified_20261117_v1/预测实验统一汇总.html','预测专表')+'</p>')
wb=Workbook();wb.remove(wb.active)
for name,rr in S.items():
 if not rr:continue
 ws=wb.create_sheet(name);keys=list(dict.fromkeys(k for r in rr for k in r));ws.append(keys)
 for r in rr:ws.append([r.get(k,'未记录') if not isinstance(r.get(k), (dict,list)) else json.dumps(r[k],ensure_ascii=False) for k in keys])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(60,max(18,max(len(str(c.value or '')) for c in col)+2))
wb.save(O/'三张表_统一工作簿.xlsx');dump(O/'三表内容与汇总.json',{'version':version,'sheets':S,'rules':old['rules'],'new_experiments_by_builder':0});dump(R/('configs/rp1/research_three_tables_'+version+'.json'),C)
for k in ['579项分类判定','96项热浪判定','重建用途原分数','零水印原证据']:assert S[k]==old['sheets'][k]
dump(O/'verification.json',{'status':'PASS','historical_detail_sheets_preserved':4,'forecast_conditions':144,'forecast_scores':119,'mhw_conditions':mhwprotect,'mhw_scores':mhwu,'new_experiments_by_builder':0})
p=R/'configs/rp1/research_tables_current.json';current=json.loads(p.read_text());dump(O/'previous_current.json',current);current.update(version=version,content=str((R/('configs/rp1/research_three_tables_'+version+'.json')).relative_to(R)),builder='scripts/rp1/build_research_three_tables_v16.py',entry=str((O/'交付入口.html').relative_to(R)),tables={t:str((O/(t+'.html')).relative_to(R)) for t in titles[1:]},workbook=str((O/'三张表_统一工作簿.xlsx').relative_to(R)),experiment_execution='三表生成器只读汇总；新热浪实验由独立授权入口执行。',forecast_coverage_note='三张表已同步20种算法预测覆盖。');dump(p,current)
print('TABLES_PASS',version,mhwprotect,mhwu)
