"""Publish saved-result calculations and a separately labelled future work plan."""
from pathlib import Path
import json,csv,collections,html,hashlib,math
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_metric_completion_20261123_v2'
def read(p):return json.loads((R/p).read_text())
def load(n):return json.loads((O/n).read_text())
def rows(p):return list(csv.DictReader((R/p).open(encoding='utf-8-sig')))
def save(n,x):(O/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(n,rr):
 if not rr:return
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def table(rr,cols=None):
 if not rr:return '<p>无。</p>'
 cols=cols or list(rr[0]);s='<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in cols)+'</tr></thead><tbody>'
 for r in rr:
  s+='<tr>'+''.join('<td>'+html.escape('—' if r.get(k) is None else format(r[k],'.7g') if isinstance(r[k],float) else str(r.get(k,'')))+'</td>' for k in cols)+'</tr>'
 return s+'</tbody></table></div>'
def page(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>body{max-width:1200px;margin:36px auto;padding:0 24px;font:16px/1.8 "Noto Sans CJK SC","Microsoft Yahei",sans-serif;color:#202832}h1{font-size:26px}h2{font-size:21px;margin-top:32px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d7dce2;padding:8px 11px;text-align:left;vertical-align:top}th{background:#eef2f6;white-space:nowrap}.scroll{overflow-x:auto}a{color:#145ba0}code{font-size:13px}summary{cursor:pointer} .note{background:#f1f6fa;padding:16px}</style><h1>'+title+'</h1>'+body+'</html>'
x=load('inputs.json');n=load('classification.json');a=load('attack_summary.json');ret=load('retention.json');gap=rows(str((O/'提取接口与攻击结果缺口.csv').relative_to(R)));u=rows('reports/rp1_stage2_link_audit_v1/用途保护攻击联合表.csv');um={r['用途评分ID']:r for r in u}
old=read('reports/rp1_saved_metric_analysis_20261117_v1/analysis.json');zero=[r for r in old['inputs'] if r['zero']];assert len(zero)==21 and all(r['modified_cells']==0 for r in zero)
current_zero=read('reports/rp1_results_parameters_20261122_v1/汇总数据.json')['零水印注册'];assert len(current_zero)==21
csvout('无失真水印_已有数值不变结果.csv',[dict(登记条件=r['condition'],数据集={'dry_bean':'Dry Bean','htru2':'HTRU2','electricity':'Electricity','tourism':'Tourism','weekly':'周海温','daily':'日海温'}[r['task']],用途=r['stage'],区域=r['region'],水印算法=r['label'],实现版本=r['method'],无攻击BER=r['BER'],原始信息位数=r['information_bits'],NRMSE=r['U01_nrmse_field_equal'],归一化均值变化=r['U02_mean_change'],归一化方差变化=r['U03_variance_change'],实际修改比例百分比=r['U04_modified_percent_field_equal'],来源=r['source']) for r in zero])
csvout('输入指标_全部正式配置.csv',[dict(保护条件ID=r['condition_id'],数据集=r['dataset'],用途=r['stage'],区域=r['region'],水印算法=r['algorithm'],实现版本=r['method'],强度α=r['alpha'],原始信息位数=r['information_bits'],NRMSE字段等权=r['NRMSE'],归一化均值变化=r['normalized_mean_change'],归一化方差变化=r['normalized_variance_change'],实际修改比例百分比=r['modified_percent'],修改单元数=r['modified_cells'],总单元数=r['total_cells'],字段数=r['fields'],原记录NRMSE=r['historical_NRMSE'],计算状态=r['status'],含水印数据=r['carrier'],来源=r['source']) for r in x])
dslist=['Dry Bean','HTRU2','Electricity','Tourism','周海温','日海温'];coverage=[]
for ds in dslist:
 xx=[r for r in x if r['dataset']==ds];nn=[r for r in n if r['数据集']==ds];aa=[r for r in a if r['数据集']==ds];tt=[r for r in ret if r['数据集']==ds]
 coverage.append(dict(数据集=ds,正式载体配置=len(xx),输入指标=f"{len(xx)}/{len(xx)}",NFR=f"{len(nn)}/{len(nn)}" if nn else '不适用：非分类用途',完整攻击集合mBER=f"{sum(r['mBER'] is not None for r in aa)}/{len(aa)}",截取方式下的最小保留比例=f"{sum(r['状态']=='已完成汇总' for r in tt)}/{len(tt)}",容量状态='S1、α=0.01已有专项；其余条件待安排' if ds=='HTRU2' else '待专项实验'))
csvout('指标完成情况.csv',coverage)
# Join by the verified protection ID, never by a display label or a guessed alpha.
xm={r['condition_id']:r for r in x};nm={r['用途评分ID']:r for r in n};am={r['载体编号']:r for r in a};tm=collections.defaultdict(list)
for r in ret:tm[r['载体编号']].append(r)
joined=[]
for r in u:
 z=xm[r['保护条件ID']];ar=am.get(r['攻击载体ID']);tr=tm.get(r['攻击载体ID'],[])
 joined.append(dict(**r,输入NRMSE字段等权=z['NRMSE'],归一化均值变化=z['normalized_mean_change'],归一化方差变化=z['normalized_variance_change'],实际修改比例百分比=z['modified_percent'],NFR百分比=nm[r['用途评分ID']]['NFR百分比'] if r['用途评分ID'] in nm else None,mBER=ar['mBER'] if ar else None,mBER范围=ar['攻击集合'] if ar else '',攻击汇总状态=ar['状态'] if ar else '该配置未登记本批攻击',最小保留比例=json.dumps({v['截取方式']:v['最小可恢复实际保留比例'] for v in tr},ensure_ascii=False)))
csvout('补齐指标后的用途保护联合表.csv',joined)
# Negative flips that are hidden by an unchanged or improved aggregate macro F1.
evidence=[]
for r in n:
 orig=um[r['用途评分ID']]
 if float(orig['性能变化'])<=0 and r['由对变错数']>0:
  evidence.append(dict(**r,宏F1下降百分点=float(orig['性能变化'])))
csvout('宏F1未下降但存在负向翻转的配置.csv',evidence)
# Group missing interfaces without turning errors into bit errors.
groups=collections.defaultdict(list)
for r in gap:groups[(r['水印算法'],r['状态'],r['原因'])].append(r)
gap_summary=[dict(水印算法=k[0],状态=k[1],原因=k[2],涉及数据集='、'.join(dict.fromkeys(r['数据集'] for r in rr)),缺失攻击条件数=len(rr)) for k,rr in groups.items()];csvout('接口缺口汇总.csv',gap_summary)
cap=read('configs/rp1/htru2_capacity_v1.json');histcap=read('reports/rp1_htru2_capacity_20261115_v1/display_summary.json')['summary'];variable={m['method'].split('-')[0] for m in cap['methods'] if m['length_support']=='variable'};variable.update(['Li-T','Li2005','Farfoura'])
plans=[]
for r in x:
 if r['alpha']!=.01:continue
 ds=r['dataset'];alg=r['algorithm'];reused=ds=='HTRU2' and r['stage']=='S1'
 if reused:status='复用既有HTRU2容量专项；不重跑'
 elif alg in variable:status='候选：核对该任务适配的变长接口后登记'
 else:status='先保留已验证消息长度；变长能力待核对'
 priority='已有' if reused else '第一批' if ds=='Dry Bean' and r['stage']=='S1' else '第二批'
 plans.append(dict(批次=priority,数据集=ds,用途=r['stage'],区域=r['region'],水印算法=alg,实现版本=r['method'],参照配置=r['condition_id'],状态=status,失真预算=0.01,已验证信息位数=r['information_bits'],候选长度='8、16、32、64、128、256、512、1024' if alg in variable else '尚未登记变长网格',原结果=r['source'],原载体=r['carrier'],说明='HTRU2同名机制的变长验证不自动证明该任务适配支持变长；先检查分组、数组和原生信息位接口。'))
csvout('容量实验候选配置清单.csv',plans)
interface_plan=[
 dict(优先级='P0',范围='容量接口',水印算法='ATBaM、NSHGW、Dataset-DWT',原因='已进入预测或重建用途候选；现有任务适配存在固定64位结构。',下一步='对照已保存实现及原生流程，检查消息长度、分组、恢复数组和辅助信息；只将有明确机制依据的长度参数化。',验收='原64位配置保持等价；新增长度的最终信息位与评分分离；仅机制合成检查后登记新条件。'),
 dict(优先级='P0',范围='删除与截取接口',水印算法='NSHGW、Dataset-DWT',原因='这两种算法影响现有用途候选，但缺少完整结构攻击评价。',下一步='检查剩余数据携带的原坐标能否定位原分组、窗口及预测邻域；分别判断可提取信息位、擦除位和不适用条件。',验收='提取端不读取被删除数值或真实消息，不按剩余数据重分组；如需新增辅助信息，作为新登记配置评估。'),
 dict(优先级='P1',范围='删除与截取接口',水印算法='QIM',原因='现有删除后重新分组结果只能作为历史诊断。',下一步='明确原分组是否可由既有公开模式和稳定ID重建；如需另存删前ID集合，登记额外辅助信息。',验收='保持原生归一化距离汇聚；新增接口不覆盖历史诊断，不将变更接收条件后的结果混入旧表。'),
 dict(优先级='P1',范围='数值攻击接口',水印算法='SCPW（HTRU2 S2）',原因='高斯噪声与量化存在主键类型异常。',下一步='核对原主键数值与字符串转换路径，在新接口版本中做类型等价检查。',验收='只修接口表示，不改变主键身份、密钥或嵌入产物；历史失败不自动重试。'),
 dict(优先级='P2',范围='删除与截取接口',水印算法='SDHSW、WATERMILL、GAHSW、Medical-CP',原因='尚有结构依赖或辅助信息索引缺口。',下一步='在明确业务攻击要求或进入候选后，逐项核对原索引映射；优先复用公开坐标和原生辅助信息。',验收='无法在原条件下成立的接口标为不支持；Medical-CP保留原值等价辅助信息说明。')]
csvout('接口补齐工作清单.csv',interface_plan)
plan=dict(status='planned_not_executed',first_batch='Dry Bean S1、α=0.01，优先已在HTRU2验证变长机制且本数据无攻击合格的配置；HTRU2 S1专项直接复用。',second_batch='Dry Bean与HTRU2的S2、Electricity的S1/S2、Tourism共享历史载体、周海温及日海温各已登记区域；先补候选算法与参照算法，不扩展其他强度。',fixed_settings='逐配置冻结数据版本、载体字段、参照尺度、NRMSE预算0.01、逐单元上限、消息前缀、密钥、种子及原生辅助信息；不同任务不照搬HTRU2字段约束。',message_rule=cap['message'],length_grid=cap['length_grid'],rules=['现有相同条件的32/64位结果核对后复用；数据、阶段、字段、消息、密钥、版本和预算必须一致。','每一新长度条件执行一次；保存重读后原生提取，按原始信息位评分。','无攻击BER=0、预算及字段约束通过；适用时原生嵌入全部完成，才判定该长度合格。','不在第一个失败长度停止；不因失败改参数、换种子或重复执行。','最大合格长度只覆盖已测网格；最高档通过写“至少L位”；固定接口只写已验证长度。','容量阶段不训练或预测；先建立容量依据，后续按用途要求决定是否评价新候选配置的用途。','零水印单列登记消息长度及辅助信息开销，不与失真水印的嵌入容量合并排名。','GADEW继续暂缓；分类之外不启动SCPW或GAHSW。'],interfaces=interface_plan,source_candidates='容量实验候选配置清单.csv',new_experiments=0)
save('后续工作安排.json',plan)
follow='<p>先复用HTRU2已有容量结果，将Dry Bean的模型输入用途作为下一批；同时核对ATBaM、NSHGW和Dataset-DWT的变长接口。这三种算法关系到当前预测或重建用途的候选选择。</p><p>第二批再覆盖其他已登记用途和海温区域。容量测试先固定α=0.01及相应预算，暂不增加强度网格。Tourism的两种用途共用含水印历史数据，容量条件按同一载体登记一次。</p><h2>容量实验的登记和验收</h2><p>'+html.escape(plan['fixed_settings'])+'</p><ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in plan['rules'])+'</ul><p>拟用长度为8、16、32、64、128、256、512、1024位。网格是待登记的实验安排，不代表这些条件已经完成。当前固定接口不能直接去掉长度检查：必须同时核对分组、恢复数组和原生信息位。</p><h2>必要的接口补齐</h2>'+table(interface_plan)+'<p>删除和截取接口可以与容量准备并行核对；容量实验本身不必等待全部攻击接口。无法保持原生机制的配置，保留“不支持”结论。</p><p><a href="容量实验候选配置清单.csv">容量候选配置及原结果路径</a> · <a href="后续工作安排.json">结构化工作安排</a></p>'
(O/'容量实验与接口补齐安排.html').write_text(page('容量实验与接口补齐安排',follow))
example=next(r for r in evidence if r['用途评分ID']=='U0005')
body='<p>已有结果中的输入指标、分类负向翻转率及攻击汇总已补齐，并按原保护条件编号接回用途结果。接下来应开展容量专项，并优先处理影响现有候选选择的提取接口。</p><p>本轮只读取保存的含水印数据、预测和攻击结果。原水印嵌入、训练、预测及攻击均未重新执行。当前正式用途条件的均值和方差变化已计算完成；分类NFR以全部固定评价记录为分母。</p><h2>各数据集的完成情况</h2>'+table(coverage)+'<p>mBER的分母是已登记攻击载体数；最小保留比例的分母是载体与截取方式的组合数，海温的时间截取与空间截取分别统计。两列包含单列展示的无失真水印；正式载体配置列仅计失真水印用途配置，计数对象不同。输入指标包括逐字段MSE、NRMSE、均值变化、方差变化和实际修改比例。</p><h2>补算结果对研究结论的补充</h2><p>Dry Bean的Li-T在α=0.001、训练用途、HGB下，宏F1提高约0.0490个百分点，但仍有13条原本正确的记录变为错误，NFR为0.4778%；另有14条由错误变为正确。总体性能的改善可以与具体判断受损同时发生。两类变化应分别呈现，不能用宏F1未下降代替输出保持。</p><p>本轮结果用于补全已有配置的选择依据，未据此改动此前的候选规则。新NFR要求如果成为筛选条件，应明确是否要求原有正确判断全部保留，再在同一数据、用途和模型内筛选。</p><h2>攻击汇总的使用范围</h2><p>mBER先计算每类攻击的平均BER，再对各类攻击等权平均。分类与预测各用四类攻击，海温另将时间截取和空间截取分开，共五类。本批攻击覆盖α=0.01的187个失真水印载体和20个无失真水印登记载体；其他嵌入强度未因此新增攻击结果。任一登记档位没有有效BER时，不报告完整mBER；逐类有效结果仍保留。不同攻击集合的mBER不合并排名。</p><p>最小可恢复数据保留比例使用实际保留单元数。结果仅表示已测截取网格中的最小值：最低档仍完整恢复时，真实恢复边界尚未探明；部分配置出现恢复非单调现象，不能按插值或单调搜索推断未测档位。</p><p>接口不支持与执行异常均单列。原生提取成功返回后，未恢复的信息位继续按既定规则计入BER。CuiXu2020的特征退化结果保留为诊断，不参与推荐。</p><h2>尚未完成的工作</h2><p>有效消息容量仍以HTRU2既有专项为主，其余数据和用途需要新长度条件。删除、截取的缺口主要涉及NSHGW、Dataset-DWT、QIM等算法；SCPW的部分数值攻击还存在主键类型异常。具体次序见<a href="容量实验与接口补齐安排.html">容量实验与接口补齐安排</a>。</p><h2>结果文件</h2><ul>'
for f in ['已有结果补算与后续安排.xlsx','补齐指标后的用途保护联合表.csv','输入指标_全部正式配置.csv','输入指标_逐字段.csv','分类NFR_全部正式评分.csv','宏F1未下降但存在负向翻转的配置.csv','多攻击平均误码率.csv','各类攻击平均误码率.csv','最小可恢复数据保留比例.csv','无失真水印_已有数值不变结果.csv','接口缺口汇总.csv','提取接口与攻击结果缺口.csv','verification.json']:
 body+='<li><a href="'+f+'">'+f+'</a></li>'
body+='</ul><details><summary>核验计数与复用范围</summary><p>408个正式用途载体：复用187个同定义输入结果，补算221个；552项分类评分：核对192项已有NFR，补算360项。791项正式用途评分已完成按编号关联。攻击引用7560项，其中6510项有当前有效BER；160/207个载体可形成完整mBER，224/288个载体与截取方式组合可形成完整网格汇总。21个无失真水印登记结果复用既有数值不变证据，未增加用途计算。上述统计用于核验覆盖，不代替算法适用性结论。</p></details>'
(O/'已有结果补算与汇总.html').write_text(page('已有结果补算与汇总',body))
save('summary.json',dict(formal_carriers=len(x),input_reused=sum(r['reuse_condition'] is not None for r in x),input_computed=sum(r['reuse_condition'] is None for r in x),classification_scores=len(n),classification_new=sum(r['计算状态']=='从保存预测补算' for r in n),utility_join_rows=len(joined),mber_complete=sum(r['mBER'] is not None for r in a),mber_registered=len(a),retention_complete=sum(r['状态']=='已完成汇总' for r in ret),retention_registered=len(ret),zero_reused=len(zero),new_experiments=0,coverage=coverage))
# Record additional sources consulted during publication.
manifest=load('source_manifest.json')
for p in ['configs/rp1/htru2_capacity_v1.json','reports/rp1_htru2_capacity_20261115_v1/display_summary.json','reports/rp1_results_parameters_20261122_v1/汇总数据.json','scripts/rp1/robustness_structural_adapter_v1.py','scripts/rp1/task_supplement_adapter_v1.py']:
 manifest[p]=hashlib.sha256((R/p).read_bytes()).hexdigest()
save('source_manifest.json',manifest)
print('PUBLISHED',O,flush=True)
