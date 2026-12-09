"""Readable research answers and bounded interpretation of saved exploratory analyses."""
from pathlib import Path
import csv,json,hashlib,collections,html,math
from openpyxl import load_workbook
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_rq123_analysis_v1'
def rows(n):
 with (O/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def savecsv(n,rs):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def table(rs):
 if not rs:return '<p>无。</p>'
 def fmt(v):
  if v is None or v=='':return '—'
  if isinstance(v,float):return f'{v:.6g}'
  return str(v)
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rs[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(v))+'</td>' for v in x.values())+'</tr>' for x in rs)+'</table></div>'
def figure(n,caption):return '<figure><img src="'+n+'.png"><figcaption>'+caption+' <a href="'+n+'.svg">SVG</a> · <a href="'+n+'.pdf">PDF</a></figcaption></figure>'
stat=json.loads((O/'analysis_summary.json').read_text())
r1=rows('RQ1指标与输出');ranks=rows('RQ1同预算排序');r2=rows('RQ2用途配对汇总');pairs=rows('RQ2全部用途配对');points=rows('RQ3逐强度联合结果');trades=rows('RQ3同条件配置对照')
cases=[]
for x in rows('RQ1性能不变案例'):
 p=R/x['结果来源'];f=p.parent/'watermarked'/x['模型或程序']/'paired_predictions.csv'
 with f.open() as h:pr=list(csv.DictReader(h))
 orig=collections.Counter((r['true_code'],r['original_prediction']) for r in pr);marked=collections.Counter((r['true_code'],r['candidate_prediction']) for r in pr)
 assert orig==marked
 changed=[r for r in pr if r['original_prediction']!=r['candidate_prediction']]
 cases.append({'用途ID':x['用途评分ID'],'数据集':x['数据集'],'算法':x['算法'],'用途阶段':x['用途阶段'],'强度α':x['强度α'],'模型':x['模型或程序'],'宏F1下降_百分点':float(x['性能变化']),'标签改变数':len(changed),'评价样本数':len(pr),'类别改变率_%':100*len(changed)/len(pr),'混淆矩阵是否相同':True,'解释':'各真实类别内正反方向的标签改变在计数上抵消，混淆矩阵和宏F1不变；改变的具体样本不同。','保存预测':str(f.relative_to(R)),'预测文件SHA256':hashlib.sha256(f.read_bytes()).hexdigest()})
savecsv('RQ1案例逐样本解释',cases)
ranksummary=[]
for ds in dict.fromkeys(x['数据集'] for x in ranks):
 v=[x for x in ranks if x['数据集']==ds];rr=[float(x['NRMSE与输出变化Spearman']) for x in v if x['NRMSE与输出变化Spearman']]
 ranksummary.append({'数据集':ds,'同预算比较组':len(v),'出现排序反例的组数':sum(int(x['较低失真反而输出变化较大对数'])>0 for x in v),'可计算秩相关的组数':len(rr),'Spearman最小值':min(rr) if rr else None,'Spearman最大值':max(rr) if rr else None})
savecsv('RQ1分数据集排序概览',ranksummary)
tour=[p for p in pairs if p['数据集']=='Tourism'];assert len(tour)==15
tourshow=[{'算法':p['算法'],'S1_RMSE变化_%':float(p['S1性能变化']),'S2_RMSE变化_%':float(p['S2性能变化']),'方向相反':p['性能方向相反'],'S1输出RMSE':float(p['S1输出变化']),'S2输出RMSE':float(p['S2输出变化'])} for p in tour]
demo=[x for x in points if x['数据集']=='Tourism' and x['用途阶段']=='S1' and x['攻击']=='noise' and float(x['强度'])==.01 and x['算法'] in ['Hu2009','Gort2017','NSHGW']]
demoshow=[{'算法':x['算法'],'信息位数':x['消息信息位数'],'嵌入NRMSE':float(x['嵌入NRMSE']),'高斯噪声BER_β0.01':float(x['攻击BER']),'攻击前输出RMSE':float(x['输出变化']),'攻击前任务RMSE变化_%':float(x['性能变化']),'用途ID':x['用途评分ID'],'攻击ID':x['攻击条件ID']} for x in demo]
savecsv('RQ3说明性案例',demoshow)
answers=[
 {'问题':'RQ1：指标能否充分反映任务输出变化？','当前回答':'数值失真对部分任务的输出变化具有较强排序解释力，但不能替代用途评价；任务性能不变也不保证具体输出不变。','主要证据':'59个同预算组中47组存在排序反例；HTRU2有3项宏F1及混淆矩阵不变、具体标签却改变的结果。','反向或限制':'周海温和日海温的多数组内秩相关较高；不能概括为失真与用途无关。标签变化不自动表示任务性能受损。','对评价方法的支持':'分别报告数据失真、任务性能变化与任务输出保持。'},
 {'问题':'RQ2：影响如何随用途场景变化？','当前回答':'同一份含水印数据在不同用途下可以得到方向不同的任务性能评价，输出变化幅度也可能不同。','主要证据':'Tourism全部15组同载体对照中7组RMSE变化方向相反；15组S2输出变化均大于S1。','反向或限制':'其余8组没有方向相反；不能推广为所有数据S2更敏感。分类和电力的S1/S2载体范围不同，单独报告。','对评价方法的支持':'必须明确模型是否固定、修改训练数据还是评价输入，以及训练后在哪份数据上评分。'},
 {'问题':'RQ3：消息恢复与用途保持呈现怎样的权衡？','当前回答':'已测配置既出现较低BER与较大输出变化，也出现两者同时较低的对照；恒定输出的BER须结合具体提取位解释，不支持普遍、单调的损失关系。','主要证据':'逐攻击类型及强度比较；738个可比较组中580组出现取舍对照，524组出现同向优势对照，两类可在同组并存。','反向或限制':'这些是配置间观察性关系，不是修改幅度的因果效应；不同原生机制、实际失真、覆盖和接收端信息仍不同。','对评价方法的支持':'按明确条件联合展示BER与用途结果，避免用单一指标或跨攻击总分做总体排名。'}
]
savecsv('研究问题回答与证据',answers)
contributions=[
 {'拟贡献':'面向不同数据用途的数值水印联合评价方法','本轮已获得的支持':'RQ1表明多个指标提供不同信息；RQ2给出同载体不同用途的实证差异；RQ3显示需要逐条件联合解释保护和用途。','当前不能声称':'这些常识性评价原则本身即为创新，或首次研究下游用途。','后续定位':'结合相关工作逐项说明本项目具体增加的评价设计与覆盖。'},
 {'拟贡献':'可复用的多数据集评价任务集合','本轮已获得的支持':'六套数据、791项用途评分及完整攻击索引可以按固定标识追溯；输出单位、用途场景和不适用项单列。','当前不能声称':'新采集数据集，或不同适配均为原论文完整复现。','后续定位':'完善任务描述及复用入口；参数选择依据暂缓。'},
 {'拟贡献':'限定条件下的实证发现','本轮已获得的支持':'三个宏F1不变案例、Tourism完整15组对照、各攻击强度下保护与用途关系已形成证据。','当前不能声称':'普遍规律、因果效应、统计显著性或未经文献核查的新颖性。','后续定位':'可写入结果与讨论，贡献措辞保留数据、用途和实现范围。'}
]
savecsv('研究贡献证据更新',contributions)
title='RQ1—RQ3分析结果与研究结论'
body='<html lang="zh-CN"><meta charset="utf-8"><title>'+title+'</title><style>body{font:16px/1.75 "Microsoft YaHei",sans-serif;margin:32px;color:#222}h1,h2{color:#000}p{max-width:1150px}table{border-collapse:collapse;min-width:700px;width:100%;margin:16px 0}th,td{border:1px solid #ccc;padding:9px;text-align:left;vertical-align:top}th{background:#edf2f6}.scroll{overflow:auto}img{width:100%;max-width:1400px}figure{margin:20px 0}figcaption{color:#555}details{margin:18px 0}.lead{background:#edf4fa;padding:18px}</style><h1>'+title+'</h1><p class="lead">已完成核验后联合表的探索性分析。现有结果支持同时考察数据失真、任务性能和任务输出，并明确水印数据的用途阶段。保护与用途之间同时存在取舍和同向优势，尚不能概括为统一的单调规律。建议把这些有范围的发现写入结果与讨论，再结合相关工作确定贡献措辞；参数选择依据继续暂缓。</p><p><a href="RQ1_RQ3完整分析.xlsx">完整Excel分析表</a> · <a href="verification.json">分析核验</a> · <a href="../rp1_stage2_link_audit_v1/结果关联核验与无攻击误码说明.html">前置核验与无攻击误码说明</a></p>'+table(answers)
body+='<h2>分析范围与方法</h2><p>输入为791项正式修改型用途评分；其中788项有已登记嵌入NRMSE，HTRU2 Farfoura的一组3项评分未登记该字段，保留用途结果但不补猜失真。330项用途评分与187份修改型含水印数据关联，展开得到9812条攻击—用途记录，涉及5805个唯一修改型攻击条件；同一攻击因多个模型或Tourism两种用途被引用，不增加实验数。其余705个有效BER属于零水印，仍保留在完整曲线索引中，未参与修改型用途对照。</p><p>以数据集、用途、区域、模型和失真预算相同的组分析失真排序；使用Spearman秩相关描述配置关系，不做显著性检验。RQ3另固定消息信息位数、攻击类型和强度。同组各算法的覆盖、实测失真和接收端辅助信息仍可能不同，因此比较对象是已测配置，不是相同保护资源下的算法优劣。数值零容差为1e-12，仅用于浮点比较；输出变化非零按保存值判断，不能当作业务不合格阈值。</p>'
body+='<h2>RQ1：失真、任务性能和任务输出各自说明什么？</h2><p>三个维度不能互相替代。较低失真并不保证每次都对应较小输出变化：59个至少含两个配置的同预算组中，47组存在排序反例。不过，多数海温组的秩相关较高，说明失真仍有解释价值，不能将结果写成“数值失真没有用”。分组结果如下；配置对和比较组都不是独立重复试验。</p>'+table(ranksummary)
body+='<p>任务性能与任务输出也回答不同问题。Dry Bean有95/267项、HTRU2有63/285项评分在宏F1未下降时仍有标签变化。其中HTRU2的3项结果连混淆矩阵都相同：不同样本上的正反方向改变在类别计数中抵消，宏F1保持不变。这个现象解释了单看总体性能为什么会遗漏具体输出变化，但没有证明改变后的预测更差。</p>'+table([{k:x[k] for k in ['用途ID','算法','用途阶段','强度α','模型','宏F1下降_百分点','标签改变数','评价样本数','类别改变率_%','混淆矩阵是否相同']} for x in cases])+figure('RQ1_classification_performance_output','图1：全部分类用途评分，横轴为宏F1下降（百分点），负值表示改善；纵轴为预测标签改变率。重叠点不代表重复随机试验。')
body+='<details><summary>展开：六套数据的完整性能—输出计数</summary>'+table(r1)+'</details><p>日海温没有独立事件真值，本轮只能解释事件成员保持，不能从格点日改变率判断识别准确率下降。现有改变率为0.00367%—3.48793%；是否具有业务重要性仍需具体使用标准。预测输出RMSE和重建输出RMSE保留原始单位，不跨数据集直接比较数值大小。</p>'
body+='<h2>RQ2：同一含水印数据的用途变化会改变评价吗？</h2><p>Tourism提供最直接的对照：两种用途共用一份完整含水印历史。S1保持原始ETS结构、平滑参数和初始状态固定，用含水印历史更新状态；S2用含水印历史重新拟合，再用干净历史更新状态并预测。两者比较的是这两套明确的使用方式。</p><p>全部15组对照中，7组的RMSE变化方向相反；另外8组方向一致。15组S2的预测输出变化均大于S1，但较大的输出变化不意味着预测误差必然更大。例如Li-T在S1的RMSE相对变化为−0.4275%，S2为+0.4964%；QIM两种用途的RMSE均改善，S2输出变化仍更大。</p>'+figure('RQ2_tourism_all_pairs','图2：Tourism全部15组用途对照。任务RMSE变化为负表示改善；输出RMSE衡量与原始预测的差异，不衡量相对真值的准确性。')+table(tourshow)+'<p>分类和电力的配对结果作为补充，而不是同载体的阶段效应证据。分类S1修改评价数据、S2修改训练数据；电力的修改历史范围和适配也不同。以下保留全部312组配对，没有因为方向相同而删除。</p>'+table(r2)+'<p>另有49项S1/S2用途记录没有配对，其中30项是仅有S1的周海温，其余19项因对侧未纳入正式用途范围等原因保留为单侧记录。日海温118项S3不参与S1/S2配对。</p>'
body+='<h2>RQ3：消息恢复与用途保持呈现怎样的权衡？</h2><p>必须按攻击类型和强度回答。738个具备至少两个配置的比较组中，580组存在“较低BER、较大输出变化”的对照，524组存在“较低BER、较小输出变化”的对照；两类可以在同组出现，计数互不排斥。这说明当前结果不支持把保护与用途的关系写成普遍的单调取舍。</p><p>以下选取Tourism S1、64位消息、α=0.01、高斯噪声β=0.01作为说明性案例，所有强度和其余方法完整保存在Excel中，不把该强度当作标准或最优值。Gort2017相较NSHGW表现为较低BER与较大输出变化；Gort2017相较Hu2009则同时具有较低BER和较小输出变化。三者实际嵌入失真不同，因此不能从此表得出总体算法排名。</p>'+table(demoshow)+figure('RQ3_tourism_complete_numeric_attacks','图3：Tourism全部15种已通过配置的数值攻击强度序列。SelfID为32位，其余为64位；图用于展示，各位数分组比较。格内数值为单条件BER，不是恢复概率。')
body+='<p>删除、截取和数值攻击的全部有效记录均进入逐强度联合表；不支持、执行异常及历史诊断保留在原攻击清单中，未填为零。比较配置集合会随有效覆盖变化，不能把不同强度下的汇总变化全部归因于攻击强度。本轮关联的是攻击后的BER与攻击前的用途表现，没有攻击后用途结果。</p><p>因此，当前可以描述不同已测配置的保护—用途表现；尚不能回答“增加修改幅度或覆盖，因果上换来了多少保护能力”，也不能确定最佳参数或普遍最优方法。</p>'
diag=json.loads((O/'attack_bits_diagnostic_verification.json').read_text())
body+='<h2>RQ3补充：较低BER是否一定代表恢复能力更强？</h2><p>不能仅凭数值作这一解释。逐项检查6510条保存的攻击提取结果，输出形态计数如下。同一载体的多个强度属于不同已测条件，这些计数不是发生概率，也不用于修改评分或准入规则。</p>'+table([{'保存输出形态':k,'已测条件数':v} for k,v in diag['output_states'].items()])+'<p>例如Tourism Dataset-DWT的高斯噪声β=0.01条件输出64个零；固定64位消息中有24个1，因此BER为24/64=0.375。该结果没有恢复出消息中的任何1，不能因为BER低于另一配置就判定其恢复能力更强。完整强度序列中的恒定输出均单列保存，原BER不变。前面的配置对数只描述BER与输出变化的数值关系，不能提升为保护能力排序。这也说明本文消息恢复结论限于固定消息和当前提取结果。</p>'
body+='<h2>对研究贡献的支持与尚未完成的部分</h2>'+table(contributions)+'<p>本轮给出了评价设计增加信息的具体证据，但不自动证明新颖性。112个无攻击误码条件及8个嵌入未完成条件已在前置报告说明，未纳入这些用途结论；这是一项明确的适用范围限制。零水印引用原始用途证据，不能因为不修改数值而自动判定其所有保护性质更优。</p><p>本轮未新增嵌入、提取、训练、预测或攻击；未改动历史结果、已提交DSIT稿件或PPT。所有发现属于基于既有结果的探索性分析，不追认为实验前假设。参数选择依据仍按用户要求暂缓。</p></html>'
(O/(title+'.html')).write_text(body)
# Add readable interpretation sheets, keeping complete numerical evidence.
wb=load_workbook(O/'RQ1_RQ3完整分析.xlsx')
for name,rs in [('研究问题回答与证据',answers),('研究贡献证据更新',contributions),('RQ1案例逐样本解释',cases),('RQ1分数据集排序概览',ranksummary),('RQ3说明性案例',demoshow),('RQ3保存提取位诊断',rows('RQ3保存提取位诊断')),('RQ3提取位诊断汇总',rows('RQ3保存提取位诊断汇总'))]:
 if name in wb:del wb[name]
 ws=wb.create_sheet(name);ks=list(rs[0]);ws.append(ks)
 for r in rs:ws.append([r.get(k) for k in ks])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(16,len(str(col[0].value))*2))
wb.save(O/'RQ1_RQ3完整分析.xlsx')
manifest=json.loads((O/'source_manifest.json').read_text())
for x in cases:manifest[x['保存预测']]=x['预测文件SHA256']
for f in ['scripts/rp1/analyze_rq123_v1.py','scripts/rp1/report_rq123_v1.py']:manifest[f]=hashlib.sha256((R/f).read_bytes()).hexdigest()
(O/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(R/'configs/rp1/research_rq_analysis_current.json').write_text(json.dumps({'entry':str((O/(title+'.html')).relative_to(R)),'workbook':str((O/'RQ1_RQ3完整分析.xlsx').relative_to(R)),'scope':'核验后结果的探索性分析，无新实验；参数选择依据暂缓'},ensure_ascii=False,indent=2))
print('Report and interpretation sheets saved.')
