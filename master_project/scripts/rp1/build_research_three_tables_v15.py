"""Read-only result closure: published forecast arrays, no experiment calls."""
from pathlib import Path
import json,csv,hashlib,copy,math,os
from html import escape as E
import numpy as np
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_three_tables_20261116_v15';O.mkdir(exist_ok=True)
H={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source(p):
 p=R/p;H[str(p.relative_to(R))]=sha(p);return p
def read(p):return json.loads(source(p).read_text())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def array(p):return np.load(source(p))
old=read('reports/rp1_three_tables_20261115_v13/三表内容与汇总.json');S=copy.deepcopy(old['sheets'])
C=read('configs/rp1/research_three_tables_v13.json');C['version']='v15';C['output']=str(O.relative_to(R))
roots=['rp1_k2_watermark_s1_20261115_v2_gpu','rp1_k2_training_20261116_v1','rp1_tourism_watermark_20261116_v1','rp1_tourism_training_20261116_v1']
names=['Electricity／模型输入','Electricity／训练','Tourism／模型输入','Tourism／训练'];allrows=[];summaries=[];groups=[];checked=0
for k,(root,name) in enumerate(zip(roots,names)):
 base='reports/'+root;data=read(base+'/run_summary.json');assert data['status']=='completed'
 if (R/base/'verification.json').exists():read(base+'/verification.json')
 else:read(base+'/independent_verification.json')
 truth=array('data/rp1_k2_electricity_v1/targets.npy') if k<2 else array('reports/rp1_tourism_baseline_20261115_v1/observed/scores_and_predictions.npz')['targets']
 rr=[]
 for r in data['conditions']:
  u=r['utility'];ber=r['recovery']['ber'];assert len(r['recovery']['extracted_bits'])==64
  assert r['recovery']['errors']/64==ber
  row={'用途':name,'算法':r['label'],'强度α':r['alpha'],'无攻击BER':ber,'状态':'纳入用途' if u else 'BER非零，不纳入用途','原始对照RMSE':'不适用','转换对照RMSE':'不适用','水印结果RMSE':'不适用','RMSE相对增加（%）':'不适用','转换变化（%）':'不适用','水印相对转换增量（原始RMSE百分比）':'不适用','输出变化RMSE':'不适用','来源':base+'/run_summary.json'}
  if u:
   assert ber==0
   if k in (1,3):predpath=u['watermark']['path'];convpath=u['conversion']['path'];clean=u['clean_mean_series_rmse']
   else:predpath=u['prediction_path']+'/predictions.npy';convpath=u['conversion_prediction']+'/predictions.npy';clean=u['clean_control_mean_rmse']
   pred=array(predpath);conv=array(convpath);assert pred.shape==conv.shape==truth.shape
   score=float(np.sqrt(np.mean((pred-truth)**2,axis=1)).mean());cs=float(np.sqrt(np.mean((conv-truth)**2,axis=1)).mean())
   assert math.isclose(score,u['mean_series_rmse'],rel_tol=1e-12)
   assert math.isclose(cs,u['conversion_mean_rmse'],rel_tol=1e-12)
   assert math.isclose(100*(score/clean-1),u['rmse_relative_increase_percent'],abs_tol=1e-10)
   cleanpath=('reports/rp1_k2_watermark_s1_20261115_v2_gpu/clean_control/predictions.npy' if k<2 else 'reports/rp1_tourism_watermark_20261116_v1/clean_control_v2/predictions.npy')
   cleanpred=array(cleanpath);assert math.isclose(float(np.sqrt(np.mean((cleanpred-truth)**2,axis=1)).mean()),clean,rel_tol=1e-12)
   row.update({'原始对照RMSE':clean,'转换对照RMSE':cs,'水印结果RMSE':score,'RMSE相对增加（%）':u['rmse_relative_increase_percent'],'转换变化（%）':100*(cs/clean-1),'水印相对转换增量（原始RMSE百分比）':100*(score-cs)/clean,'输出变化RMSE':u['prediction_output_rmse'],'预测文件':predpath})
   checked+=1
  else:assert ber>0;row['预测文件']='未运行'
  rr.append(row)
 groups.append(rr);allrows+=rr
 vals=[r['RMSE相对增加（%）'] for r in rr if r['状态']=='纳入用途']
 summaries.append({'用途':name,'保护条件':24,'完成用途':len(vals),'未纳入':24-len(vals),'RMSE变化范围（%）':f'{min(vals):+.6f} ～ {max(vals):+.6f}','误差增大／降低／不变':f'{sum(v>0 for v in vals)}／{sum(v<0 for v in vals)}／{sum(v==0 for v in vals)}'})
assert checked==87 and len(allrows)==96
aligned=[]
for r in groups[0]:
 row={'算法':r['算法'],'强度α':r['强度α']}
 for name,g in zip(names,groups):
  v=next(x for x in g if x['算法']==r['算法'] and x['强度α']==r['强度α']);row[name+'：RMSE变化（%）']=v['RMSE相对增加（%）'] if v['状态']=='纳入用途' else 'BER非零，不纳入'
 aligned.append(row)
for t in C['tasks']:
 if t['id']=='EL-T':
  t.update(watermark='修改完整训练前缀；历史输入和训练时逐步读取的输入使用水印值，监督目标保持原始值。重新训练后在干净历史上预测。',status='已完成：24个保护条件，23项用途评分；31次训练含去重转换对照。',next='与模型输入用途并列解释，载体范围单列。',source='configs/rp1/k2_training_execution_v1.json',selection_reason='补充时间序列训练用途，检验输入改动对模型建立的影响。',comparison_reference='原始监督和末尾168小时目标固定；同一干净输入上比较原始模型与水印训练模型。',features='321条序列；完整训练前缀26136小时；模型历史窗口751小时')
base=copy.deepcopy(next(t for t in C['tasks'] if t['id']=='EL-M'))
base.update(id='TO-M',legacy='Tourism / S1',task='旅游需求预测',dataset='Monash Tourism Monthly',features='366条月度序列，原始长度91—333月，训练长度67—309月；无缺失',io='历史旅游需求与时间特征 → 未来24个月需求',coverage='月度、短序列、长度不等，与小时长序列互补',watermark='只修改各序列训练前缀末52个月；原始模型固定，预测时保留完整历史及时间特征；未来24个月目标不变。',reference='末尾24个月的原始真实需求',status='已完成：24个保护条件，20项用途评分；新增训练0次。',source='configs/rp1/tourism_watermark_s1_v1.json',selection_reason='补充月度、短且不等长的时间序列，检查预测输入用途结论的适用范围。',comparison_reference='固定原始DeepAR及推理对照；真实未来需求用于评分。',next='训练用途尚未开展；若补充，检验训练用途发现是否适用于月度不等长序列。')
C['tasks'].insert(3,base)
pending=copy.deepcopy(base);pending.update(id='TO-T',legacy='Tourism / S2',scene='训练用途',watermark='待实施：修改训练输入，原始监督目标与干净评价输入固定；尚无水印训练。',status='未开展；本轮仅整理结果，不启动。',source='configs/rp1/tourism_baseline_v1.json',metrics='U11b 重训练后RMSE相对增加；U07 输出变化RMSE',selection_reason='待补覆盖：月度不等长序列的训练用途。',comparison_reference='尚无水印训练结果；原始模型及原始未来目标已保存。')
C['tasks'].insert(-1,pending)
base['next']='与训练用途并列分析，分别登记载体范围。'
pending.update(watermark='修改完整训练历史中的输入；监督目标保持原始值。水印数据用于重新训练，随后在干净历史上预测未来24个月。',status='已完成：24个保护条件，22项用途评分；30次训练含共用转换对照。',source='configs/rp1/tourism_training_execution_v1.json',selection_reason='补充月度、短且不等长序列的训练用途。',comparison_reference='固定原始监督、干净评价历史与未来24个月真实值；比较原始模型与水印训练模型。',next='与模型输入用途并列分析，载体规模不同，不作为纯阶段效应。')

for m in C['metrics']:
 if m[1].startswith('U06'):m[3]='预测任务先逐序列计算RMSE，再对序列等权平均；100×（水印平均RMSE÷原始平均RMSE−1）。重建按固定未观测海点范围计算。'
 if m[1].startswith('U11b'):m[3]='两个模型在同一干净评价集上逐序列计算RMSE并等权平均；100×（水印训练模型平均RMSE÷原始模型平均RMSE−1）。Electricity、Tourism均已完成。'
 if m[1].startswith('U07'):m[3]='同位置输出作差。预测任务先对每条序列求输出差RMSE，再等权平均；重建沿用固定评分范围。'
S['主指标']=[dict(zip(['研究归属／评价方面','指标','要回答的问题','怎样得到结果','怎样读结果'],r)) for r in C['metrics']]
S['用途判定规则'][-1]['同时报告']='U06、U07；训练预测U11b，Electricity、Tourism均已完成'
S['任务安排']=[{'用途场景':t['scene'],'任务类别／数据集':t['task_type']+'／'+t['dataset'],'输入 → 输出':t['io'],'水印作用阶段':t['watermark'],'状态':t['status']} for t in C['tasks']]
S['任务配置与参照']=[{'数据集':t['dataset'],'用途场景':t['scene'],'数据结构':t['structure'],'数值特征与覆盖':t['features'],'选取理由':t['selection_reason'],'模型或程序':t['model'],'评价参照':t['comparison_reference'],'指标':t['metrics'],'来源':t['source']} for t in C['tasks']]
S['研究结果']=[r for r in S['研究结果'] if r['评价部分']!='电力预测用途']
for x in summaries:S['研究结果'].insert(5,{'评价部分':x['用途'],'已有结果':f"24个保护条件，{x['完成用途']}项用途评分；RMSE变化{x['RMSE变化范围（%）']}",'结论':'比较固定条件下的用途影响；未设置预测用途合格线。'})
S['预测用途汇总']=summaries;S['预测用途并列对照']=aligned;S['96项预测条件明细']=allrows
save(R/'configs/rp1/research_three_tables_v15.json',C)
CSS='body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#24313d;background:#f5f7fa;margin:0}main{max-width:1300px;margin:auto;padding:24px}section,header,details{background:white;padding:20px;margin:0 0 18px;border:1px solid #dce3e9;border-radius:8px}h1,h2{color:#111}h1{font-size:26px}h2{font-size:20px}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#165c89}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dce3e9;padding:9px;text-align:left;vertical-align:top;white-space:pre-line}th{background:#eef3f7}tr:nth-child(even){background:#fafbfd}.scroll{overflow:auto}summary{cursor:pointer;font-weight:bold}.one{max-width:1050px}@media print{body{background:white}nav{display:none}section{break-inside:avoid}main{padding:0}}'
titles=['交付入口','数据集与任务表','评价指标体系表','实验结果汇总表','预测用途对照','研究结论一页版','评价方法说明']
def link(path,label):return '<a href="'+E(os.path.relpath(R/path,O),quote=True)+'">'+E(label)+'</a>'
def fmt(x):return f'{x:.6f}' if isinstance(x,float) else str(x)
def table(rr):
 keys=list(rr[0]);return '<div class="scroll"><table><tr>'+''.join('<th>'+E(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+(link(str(r[k]),str(r[k])) if k in ['来源','预测文件'] and r[k]!='未运行' else E(fmt(r[k])))+'</td>' for k in keys)+'</tr>' for r in rr)+'</table></div>'
def sec(title,body):return '<section><h2>'+E(title)+'</h2>'+body+'</section>'
def para(t):return '<p>'+E(t)+'</p>'
def detail(t,body):return '<details><summary>'+E(t)+'</summary>'+body+'</details>'
def page(title,lead,body):
 nav='<nav>'+''.join('<a href="'+t+'.html">'+t+'</a>' for t in titles if t!=title)+'</nav>'
 (O/(title+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+CSS+'</style><main><header>'+nav+'<h1>'+title+'</h1>'+para(lead)+para('v15｜只整理已有结果，无新增实验、训练或预测。')+'</header>'+body+'</main></html>')
method='预测性能统一采用逐序列RMSE的等权平均，再计算相对变化。正值表示误差增大，负值表示误差降低；数值保留未舍入原分数，页面显示六位小数。每条件只执行一次，不用重复种子估计均值或成功率。'
limits='Electricity模型输入用途修改末751小时，训练用途修改完整26136小时训练前缀；Tourism模型输入用途修改末52个月，训练用途修改每条序列完整67—309个月前缀。相同算法名和α不代表相同载体规模、累计扰动或模型。四列用于并列观察，不作纯作用阶段的因果比较或跨数据集总体排名。'
controls='原始对照、精度转换对照、水印结果分别列出。水印相对转换增量＝100×（水印RMSE−转换RMSE）÷原始RMSE；这是已有分数的差值分解，不是新增评价指标，也不单独证明某个机制的因果作用。'
conclusion='四组预测用途均出现误差增加和降低。Tourism训练用途22项中RMSE相对变化为−5.463916%至+13.625472%，存在比其模型输入用途更大的变化。模型训练与载体范围同时改变，该结果描述两套使用流程的差异，不单独归因于训练阶段。'
page('预测用途对照','同一算法与强度并列展示四组已完成结果；先看保护门槛，再看预测变化。',sec('结果概览',table(summaries))+sec('24组并列结果',table(aligned))+sec('比较规则',para(method)+para(limits)+para(controls))+detail('96个保护条件、87项用途评分与转换对照',table(allrows)))
page('数据集与任务表','按模型输入、训练、领域计算三种用途组织；任务类别、数据和水印作用阶段分别列明。',''.join(sec(scene,table([r for r in S['任务安排'] if r['用途场景']==scene])) for scene in ['模型输入用途','训练用途','领域计算用途'])+detail('数据特征、选取理由、模型与评价参照',table(S['任务配置与参照'])))
page('评价指标体系表','保留15项主指标、4项补充记录；更新预测聚合口径与已完成任务，不增加指标。',sec('评价指标体系表',table(S['主指标']))+sec('补充指标与记录',table(S['补充指标']))+sec('预测指标如何使用',para(method)+para('Electricity原生点预测取中位数后取整；Tourism取原生中位数、不取整。保留各任务作者流程。'))+detail('用途判定规则',table(S['用途判定规则'])))
page('实验结果汇总表','最新纳入Tourism训练用途，Electricity与Tourism的两种用途均有结果。原分类、重建、领域计算、鲁棒性和容量结果保持原值。',sec('总体进展',table(S['研究结果']))+sec('预测用途新增汇总',table(summaries))+para(link.__name__ if False else '逐条件对照见“预测用途对照”，全部明细见统一工作簿。'))
page('研究结论一页版','本轮预测结果已收口：96个保护条件、87项用途评分；Tourism训练用途已完成并核验。',sec('已经得到什么',table(summaries)+para(conclusion))+sec('怎样解释',para('无攻击BER=0并通过约束，只说明该条件可进入用途评价；不等于预测用途合格。9个未纳入条件均保留BER与原因，不填零分。')+para('预测误差降低是单次固定条件结果，不能表述为稳定改善。Tourism原始DeepAR的平均RMSE约3148.76，弱于12月季节参照2575.66；该案例用于比较固定模型所受影响，不证明满足实际预测要求。'))+sec('下一步的明确取舍',para('下一步使用已有数据整理失真排序、使用阶段和输出保持证据，按文献对照确定贡献表述。不增加任务类型、指标或实验。')))
page('评价方法说明','从实际用途选择数据与任务，用保护门槛筛选条件，再评价性能和输出变化。',sec('执行顺序',para('固定数据、消息、密钥、算法参数和预算 → 嵌入或登记 → 保存重读与原生提取 → BER和约束检查 → 通过后进行用途评价 → 对照原始与转换结果。'))+sec('三个用途场景',table(C['scenarios']))+sec('评分与结论',para(method)+para(limits)+para(controls)+table(S['用途判定规则'])))
page('交付入口','本轮整理已完成。先看一页结论，再查看三张总表；预测结果可按算法与强度逐项追溯。',sec('本轮交付','<ul>'+''.join('<li><a href="'+t+'.html">'+t+'</a></li>' for t in titles[1:])+'<li><a href="三张表_统一工作簿.xlsx">统一工作簿（全部明细）</a></li></ul>')+sec('本轮证据整理','<p><a href="../rp1_contribution_evidence_20261116_v1/已有结果的证据整理.html">失真、使用阶段与输出保持：证据及贡献建议</a></p>')+sec('新增结果',table(summaries))+sec('完成范围',para('87份保存预测重新核算RMSE及转换对照；96个保护条件逐项检查BER。旧v13及实验源文件保留。本轮没有嵌入、提取、训练、预测或攻击。')))
wb=Workbook();wb.remove(wb.active)
for name,rr in S.items():
 ws=wb.create_sheet(name);keys=list(rr[0]);ws.append(keys)
 for r in rr:ws.append([r[k] for k in keys])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in range(1,len(keys)+1):ws.column_dimensions[get_column_letter(col)].width=30 if len(keys)<10 else 23
 for row in ws:
  ws.row_dimensions[row[0].row].height=min(409,18*max(sum(max(1,math.ceil(sum(2 if ord(ch)>127 else 1 for ch in part)/max(12,ws.column_dimensions[cell.column_letter].width-2))) for part in str(cell.value).split('\n')) for cell in row)+12)
  for cell in row:
   cell.alignment=Alignment(wrap_text=True,vertical='top');cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1)
   if cell.row==1:cell.fill=PatternFill('solid',fgColor='EAF0F5')
   if isinstance(cell.value,float):cell.number_format='0.000000'
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rr)
wb.save(O/'三张表_统一工作簿.xlsx')
save(O/'三表内容与汇总.json',{'version':'v15','sheets':S,'rules':old['rules'],'new_experiments':0,'new_training':0,'new_predictions':0})
for p,h in H.items():assert sha(R/p)==h
for name in ['579项分类判定','96项热浪判定','重建用途原分数','零水印原证据']:assert S[name]==old['sheets'][name]
assert len(load_workbook(O/'三张表_统一工作簿.xlsx',read_only=True).sheetnames)==len(S)
save(O/'verification.json',{'status':'PASS','saved_prediction_and_conversion_scores_checked':checked,'protection_conditions':96,'unchanged_historical_detail_sheets':4,'source_files_unchanged':len(H),'new_experiments':0})
save(O/'source_manifest.json',H)
source('scripts/rp1/build_research_three_tables_v15.py')
save(O/'delivery_manifest.json',{'source_files':H,'outputs':{str(f.relative_to(R)):sha(f) for f in O.iterdir() if f.is_file()}})
print('PASS',checked,'scores;',len(H),'source files;',len(S),'sheets')
