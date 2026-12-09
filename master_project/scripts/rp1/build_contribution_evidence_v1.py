"""Read saved results only; descriptive evidence, no experiment execution."""
from pathlib import Path
import json,csv,hashlib,itertools,math,os
from html import escape
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_contribution_evidence_20261116_v1';O.mkdir(exist_ok=True)
H={}
def source(p):
 p=R/p;H[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def read(p):return json.loads(source(p).read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
roots=['rp1_k2_watermark_s1_20261115_v2_gpu','rp1_k2_training_20261116_v1','rp1_tourism_watermark_20261116_v1','rp1_tourism_training_20261116_v1']
names=['Electricity／模型输入','Electricity／训练','Tourism／模型输入','Tourism／训练']
D=read('reports/rp1_three_tables_20261116_v15/三表内容与汇总.json');rows=[]
for name,root in zip(names,roots):
 for r in read('reports/'+root+'/run_summary.json')['conditions']:
  if not r['utility']:continue
  u=r['utility'];v=next(x for x in D['sheets']['96项预测条件明细'] if x['用途']==name and x['算法']==r['label'] and x['强度α']==r['alpha'])
  rows.append({'用途':name,'算法':r['label'],'强度α':r['alpha'],'实际NRMSE':r['input_checks']['nrmse'],'RMSE变化（%）':u['rmse_relative_increase_percent'],'转换变化（%）':v['转换变化（%）'],'水印相对转换增量（原始RMSE百分比）':v['水印相对转换增量（原始RMSE百分比）'],'输出变化RMSE':u['prediction_output_rmse'],'来源':'reports/'+root+'/run_summary.json'})
assert len(rows)==87
# All within-dataset, within-stage, within-alpha pairs; not independent observations.
pairs=[];blocks=[]
for name in names:
 for alpha in [.001,.01,.05]:
  rr=sorted([r for r in rows if r['用途']==name and r['强度α']==alpha],key=lambda x:x['实际NRMSE'])
  pp=[]
  for a,b in itertools.combinations(rr,2):
   if math.isclose(a['实际NRMSE'],b['实际NRMSE'],rel_tol=0,abs_tol=1e-12):continue
   gap=a['RMSE变化（%）']-b['RMSE变化（%）']
   rec={'用途':name,'强度α':alpha,'较小失真算法':a['算法'],'较大失真算法':b['算法'],'较小NRMSE':a['实际NRMSE'],'较大NRMSE':b['实际NRMSE'],'较小失真对应RMSE变化（%）':a['RMSE变化（%）'],'较大失真对应RMSE变化（%）':b['RMSE变化（%）'],'误差变化差（百分点）':gap,'排序反向':gap>1e-10,'较小失真算法转换变化（%）':a['转换变化（%）'],'较大失真算法转换变化（%）':b['转换变化（%）'],'来源':a['来源']}
   pp.append(rec)
  pairs+=pp;inv=[p for p in pp if p['排序反向']]
  blocks.append({'用途':name,'强度α':alpha,'纳入算法数':len(rr),'失真不等的算法对':len(pp),'排序反向的算法对':len(inv)})
examples=[]
for name in names:
 inv=[p for p in pairs if p['用途']==name and p['排序反向']]
 if inv:examples.append(max(inv,key=lambda p:p['误差变化差（百分点）']))
# All paired stages, preserving their distinct carrier extents.
stages=[]
for ds in ['Electricity','Tourism']:
 for a in [r for r in rows if r['用途']==ds+'／模型输入']:
  matches=[b for b in rows if b['用途']==ds+'／训练' and b['算法']==a['算法'] and b['强度α']==a['强度α']]
  if not matches:continue
  b=matches[0];stages.append({'数据集':ds,'算法':a['算法'],'强度α':a['强度α'],'输入用途RMSE变化（%）':a['RMSE变化（%）'],'训练用途RMSE变化（%）':b['RMSE变化（%）'],'变化方向不同':a['RMSE变化（%）']*b['RMSE变化（%）']<0,'输入用途NRMSE':a['实际NRMSE'],'训练用途NRMSE':b['实际NRMSE'],'输入用途转换变化（%）':a['转换变化（%）'],'训练用途转换变化（%）':b['转换变化（%）'],'输入用途水印相对转换增量':a['水印相对转换增量（原始RMSE百分比）'],'训练用途水印相对转换增量':b['水印相对转换增量（原始RMSE百分比）'],'输入用途来源':a['来源'],'训练用途来源':b['来源']})
stage_summary=[]
for ds in ['Electricity','Tourism']:
 rr=[r for r in stages if r['数据集']==ds]
 stage_summary.append({'数据集':ds,'两种用途均通过的配置':len(rr),'误差变化方向不同的配置':sum(r['变化方向不同'] for r in rr),'输入用途修改范围':'末751小时' if ds=='Electricity' else '末52个月','训练用途修改范围':'完整26136小时前缀' if ds=='Electricity' else '各序列完整67—309个月前缀','解释':'比较两套实际使用流程；不能单独归因于作用阶段。'})
# Check all exact-score/changed-label cases against saved per-sample predictions.
cls=D['sheets']['579项分类判定'];exact=[r for r in cls if abs(r['宏F1下降（百分点）'])<1e-12 and r['分类标签改变数']>0];verified=[]
def f1(y,p):
 labels=sorted(set(y));scores=[]
 for c in labels:
  tp=sum(a==c and b==c for a,b in zip(y,p));fp=sum(a!=c and b==c for a,b in zip(y,p));fn=sum(a==c and b!=c for a,b in zip(y,p));scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
 return sum(scores)/len(scores)
for r in exact:
 pp=list(csv.DictReader(source(r['逐样本证据']).open()));y=[int(x['true_code']) for x in pp];a=[int(x['original_prediction']) for x in pp];b=[int(x['candidate_prediction']) for x in pp];n=sum(x!=z for x,z in zip(a,b));delta=100*(f1(y,a)-f1(y,b))
 assert n==r['分类标签改变数'] and len(pp)==r['评价样本数'] and abs(delta-r['宏F1下降（百分点）'])<1e-10
 verified.append({'数据集':r['数据集'],'用途场景':r['用途场景'],'算法':r['算法'],'实现版本':r['实现版本'],'强度α':r['强度α'],'模型':r['模型'],'宏F1下降（百分点）':delta,'标签改变数':n,'评价样本数':len(pp),'逐样本证据':r['逐样本证据']})
assert verified
refs=[
 {'文献':'Šarčević & Mayer，2019，An Evaluation on Robustness and Utility of Fingerprinting Schemes','已有工作':'联合评价指纹鲁棒性、统计变化和分类F1/准确率。','本研究定位':'扩展用途流程和任务覆盖；不宣称首次评价机器学习用途。','链接':'https://www.ifs.tuwien.ac.at/~mayer/publications/pdf/sar_cdmake2019_fingerprinting.pdf'},
 {'文献':'TabularMark，2024','已有工作':'评价水印数据训练机器学习模型后的分类表现。','本研究定位':'训练用途已有先例；贡献应落实为跨用途的共同协议和实证比较。','链接':'https://arxiv.org/html/2406.14841v1'},
 {'文献':'dbMark，2017','已有工作':'数据库水印自动评测和横向比较平台。','本研究定位':'具体新增能力是任务化用途评价、作用阶段及转换对照；平台本身不是首次。','链接':'baselines_paper/benchmark/The dbMark.pdf'},
 {'文献':'Right-Protected Data Publishing with Provable Distance-Based Mining，2014','已有工作':'给出最近邻、最小生成树保持要求和强度条件。','本研究定位':'本轮得到固定样本的输出检查，不能改称理论保证或普遍适用性保证。','链接':'https://web.mit.edu/szoumpou/www/watermarking.pdf'},
 {'文献':'WaterBench，ACL 2024','已有工作':'校准水印强度后联合评价质量与检测；设计任务覆盖。','本研究定位':'参考协议设计思路；本项目相同预算不等于相同保护强度。','链接':'https://aclanthology.org/2024.acl-long.83/'}]
claims=[
 {'贡献方向':'评价协议','建议表述':'建立面向可恢复消息的数值数据水印评价协议，区分模型输入、训练和领域计算用途，明确修改对象、固定参照、保护准入及转换对照。','证据':'96个预测保护条件及87项用途评分；现有分类、重建和领域计算任务。','判断':'已有可执行协议和结果；创新性表述以文献中的具体覆盖差异为依据，不称首次。'},
 {'贡献方向':'基准与系统','建议表述':'构建具有固定任务配置、算法适配接口、原始结果和追溯记录的数值数据水印评价基准。','证据':'三张总表、独立评分和源文件哈希；明确原生实现与数值适配版本。','判断':'可作为资源和系统贡献；未公开发布前不称公开基准，已测范围不等于全部数值用途。'},
 {'贡献方向':'实证发现','建议表述':'在已测条件下，实际输入失真与预测误差变化存在排序不一致；两套使用流程出现不同的变化方向；宏F1不变时仍可能改变个别分类输出。','证据':'本报告三组完整对照及逐样本核验。','判断':'可写为限定于已测条件的实证发现；不用单次结果推断稳定改善、显著性或普遍因果规律。'}]
notes={'selection':'先穷举同数据集、同用途、同α且BER=0的算法对，再按误差变化差选取每组最大反例用于展示；全部算法对保留。1e-12用于失真并列判定，1e-10用于分数排序数值容差，均不是用途合格线。','interpretation':'NRMSE为各批次既定评分范围的记录值，只在同一用途内部排序。两阶段输入范围与训练流程同时变化。算法对共享算法和数据，不能作为独立重复样本；不计算显著性或成功概率。','metric':'RMSE变化为有符号性能变化，越大表示误差越高；反向排序比较该值，不比较其绝对值。原始、转换、水印分数均来自保存结果。','coverage':'本轮穷举证据限定四组预测；分类只核验579项既有记录中宏F1不变且标签改变的全部案例。结论中的领域用途来自既有任务记录，本轮没有新增领域分析。'}
sheets={'预测87项明细':rows,'失真排序分组':blocks,'全部失真排序算法对':pairs,'失真排序展示案例':examples,'用途阶段汇总':stage_summary,'用途阶段全部配对':stages,'总分不变输出改变':verified,'文献对照':refs,'贡献建议':claims}
for name,rr in sheets.items():
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
wb=Workbook();wb.remove(wb.active)
for name,rr in sheets.items():
 ws=wb.create_sheet(name);ws.append(list(rr[0]));
 for r in rr:ws.append(list(r.values()))
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:
  ws.column_dimensions[col[0].column_letter].width=28
  for c in col:c.alignment=Alignment(wrap_text=True,vertical='top');c.font=Font(name='微软雅黑',size=11,bold=c.row==1)
wb.save(O/'已有结果证据整理.xlsx')
CSS='body{font:16px/1.7 "Microsoft YaHei",sans-serif;background:#f5f7fa;color:#24313d;margin:0}main{max-width:1250px;margin:auto;padding:24px}section,header,details{background:white;padding:20px;margin-bottom:18px;border:1px solid #dce3e9;border-radius:8px}h1,h2{color:#111}h1{font-size:26px}h2{font-size:21px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dce3e9;padding:9px;text-align:left;vertical-align:top}th{background:#eef3f7}.scroll{overflow:auto}a{color:#165c89}summary{cursor:pointer;font-weight:bold}'
def tab(rr):
 def cell(k,v):
  s=f'{v:.6f}' if isinstance(v,float) else str(v)
  if k in ['链接','来源','逐样本证据','输入用途来源','训练用途来源']:
   href=s if s.startswith('http') else os.path.relpath(R/s,O);return '<a href="'+escape(href,quote=True)+'">查看来源</a>'
  return escape(s)
 return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(k)+'</th>' for k in rr[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+cell(k,v)+'</td>' for k,v in r.items())+'</tr>' for r in rr)+'</table></div>'
def section(t,s):return '<section><h2>'+t+'</h2>'+s+'</section>'
def p(s):return '<p>'+escape(s)+'</p>'
inv=sum(r['排序反向'] for r in pairs)
lead=f'完成Tourism训练用途收口；四组预测共96个保护条件、87项用途评分。现有结果支持三条具体发现：失真排序不能直接代替用途排序，两套使用流程会出现不同结果，总分保持不等于逐条输出保持。本轮没有新增训练、预测、嵌入、提取或攻击。'
body=section('1．输入失真不能直接代替用途评价',p(f'在12个同数据集、同用途、同预算分组内，共有{len(pairs)}对实际失真不等的算法，其中{inv}对出现“失真更小、预测误差反而更高”的排序。算法对相互重叠，这些数量描述本批结果，不是独立试验次数。')+tab(blocks)+p('下表按每种用途的最大误差变化差展示一个反例。全部配对在工作簿和展开项中保留；展示规则为事后选择，不代表平均效果。')+tab([{k:r[k] for k in ['用途','强度α','较小失真算法','较大失真算法','较小NRMSE','较大NRMSE','较小失真对应RMSE变化（%）','较大失真对应RMSE变化（%）']} for r in examples])+p(notes['metric'])+p('这证明本批NRMSE排序不足以直接给出用途排序，并不证明失真与用途毫无关系。'))
body+=section('2．不同使用流程需要分别评价',tab(stage_summary)+p('下面列出全部共同通过条件；正值为误差增加，负值为误差降低。阶段间的NRMSE计算范围不同，不能用跨阶段NRMSE相近来宣称同等扰动。')+'<details><summary>查看全部阶段配对及转换对照</summary>'+tab(stages)+'</details>')
body+=section('3．总分不变时，具体输出仍可能改变',p(f'579项既有分类记录中，找到{len(verified)}项宏F1不变但预测类别改变的案例。已逐项重读保存的预测文件，重新核算宏F1和改变条数。')+tab(verified)+p('因此同时报告任务性能与输出保持有直接证据。逐条标签相同只证明该评价样本上的分类决策保持，不证明所有未来数据满足用途要求。'))
body+=section('论文贡献怎么写',tab(claims))+section('已有研究与本研究的关系',tab(refs)+p('仅存在性检测的方法不进入当前BER实验，但仍纳入相关工作，不能据实验排除而忽略其已有贡献。'))
body+=section('接下来优先做什么',p('用本页三组证据撰写评价方法与实验分析章节：先交代协议和比较条件，再给出实证发现。保留完整结果，正文选择有来源的代表案例。目前不需要增加任务、指标或重复试验。')+p('预测用途尚无应用方给定的误差合格线，现有结果支持影响分析；Tourism原始基线弱于季节参照，不能用分数变化小直接宣布满足实际需求。'))
body+='<details><summary>完整87项预测、全部失真配对与分析规则</summary>'+''.join(p(v) for v in notes.values())+tab(rows)+tab(pairs)+'</details>'
html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>已有结果的证据整理</title><style>'+CSS+'</style><main><header><h1>已有结果的证据整理</h1>'+p(lead)+'<p><a href="../rp1_three_tables_20261116_v15/交付入口.html">更新后的三张总表</a> · <a href="已有结果证据整理.xlsx">完整证据工作簿</a></p></header>'+body+'</main></html>'
(O/'已有结果的证据整理.html').write_text(html)
save(O/'evidence.json',{'sheets':sheets,'analysis_rules':notes})
for name,h in H.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h
save(O/'verification.json',{'status':'PASS','forecast_scores':len(rows),'within_group_pairs':len(pairs),'inversions':inv,'stage_pairs':len(stages),'classification_cases_recomputed':len(verified),'source_files_unchanged':len(H),'new_experiments':0,'new_training':0,'new_predictions':0})
source('scripts/rp1/build_contribution_evidence_v1.py');save(O/'source_manifest.json',H)
print(json.dumps(json.loads((O/'verification.json').read_text()),ensure_ascii=False));print(json.dumps(stage_summary,ensure_ascii=False));print(json.dumps(examples,ensure_ascii=False))
