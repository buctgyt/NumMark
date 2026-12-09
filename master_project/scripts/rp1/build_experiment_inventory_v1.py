"""Read-only inventory and selectable result materials; no report editing or experiments."""
from pathlib import Path
import json,csv,hashlib,html,shutil,re,zipfile
from collections import Counter
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_experiment_inventory_20261123_v1';S={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def track(p):
 p=R/p;S[str(p.relative_to(R))]=sha(p);return p
def read(p):return json.loads(track(p).read_text())
def rows(p):return list(csv.DictReader(track(p).open(encoding='utf-8-sig')))
def save(n,d):(O/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def csvout(n,rr):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def table(rr,cols=None):
 cols=cols or list(rr[0]);s='<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in cols)+'</tr></thead><tbody>'
 for r in rr:
  s+='<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in cols)+'</tr>'
 return s+'</tbody></table></div>'
def page(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>body{max-width:1240px;margin:32px auto;padding:0 24px;font:16px/1.8 "Noto Sans CJK SC","Microsoft Yahei",sans-serif;color:#202833}h1{font-size:27px}h2{font-size:21px;margin-top:32px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d6dde5;padding:9px;vertical-align:top;text-align:left}th{background:#eef3f7}.scroll{overflow-x:auto}a{color:#145f9b}summary{cursor:pointer}input{font:inherit;padding:8px;width:95%;margin:12px 0}</style><h1>'+title+'</h1>'+body+'</html>'
reportfiles=[p for p in (R/'reports/midterm_20261123_v13').rglob('*') if p.is_file()];report_hash={str(p.relative_to(R)):sha(p) for p in reportfiles}
base=read('reports/rp1_results_parameters_20261122_v1/汇总数据.json');completed=read('reports/rp1_metric_completion_20261123_v2/summary.json');read('reports/rp1_metric_completion_20261123_v2/verification.json');dcheck=read('reports/rp1_drybean_capacity_20261123_v1/verification.json');dsummary=read('reports/rp1_drybean_capacity_20261123_v1/display_summary.json');hcap=read('configs/rp1/htru2_capacity_current.json');read('reports/rp1_htru2_capacity_20261115_v1/verification.json');interface=read('reports/rp1_priority_interfaces_20261123_v1/interface_audit.json');read('configs/rp1/research_stage2_audit_current.json');read('configs/rp1/scpw_gahsw_task_scope_20261117.json')
gaps=rows('reports/rp1_metric_completion_20261123_v2/提取接口与攻击结果缺口.csv');attacks=rows('reports/rp1_stage2_link_audit_v1/攻击结果引用.csv');utility=rows('reports/rp1_metric_completion_20261123_v2/补齐指标后的用途保护联合表.csv');numeric=read('reports/rp1_six_numeric_robustness_20261122_v1/batch_completed.json');struct=read('reports/rp1_six_structural_robustness_20261122_v1/batch_completed.json')
for p in ['reports/rp1_six_numeric_robustness_20261122_v1/verification.json','reports/rp1_six_structural_robustness_20261122_v1/verification.json','reports/rp1_method_selection_v1/verification.json','reports/rp1_rq123_analysis_v1/verification.json']:read(p)
assert len(utility)==791 and len(gaps)==1050 and len(attacks)==7560;assert len(base['修改型保护条件'])==548;assert read('reports/rp1_stage2_link_audit_v1/verification.json')['canonical_protection_conditions']==528;assert sum(r['纳入当前有效BER']=='True' for r in attacks)==6510
coverage=[]
for r in completed['coverage']:
 ds=r['数据集'];g=[v for v in gaps if v['数据集']==ds];n=sum(v['攻击类型'] in ['noise','quantization'] for v in g);s=len(g)-n
 cap='S1、α=0.01：9种算法已做变长；S2及其余算法未展开' if ds=='Dry Bean' else 'S1、α=0.01：11种变长已测，11种仅固定长度；S2未展开' if ds=='HTRU2' else '未开展容量专项'
 coverage.append(dict(数据集=ds,现有用途实验='当前正式配置已完成',输入指标及适用用途指标='已完成计算与汇总',噪声与量化='已有结果完成；SCPW S2仍有14项接口异常' if n else '本批登记条件已有有效BER',删除与截取='已有有效结果已汇总；仍有接口或历史诊断缺口',有效消息容量=cap,新增长度的用途评价='未开展' if ds in ['Dry Bean','HTRU2'] else '待容量实验后选择候选',数值攻击缺口数=n,结构攻击缺口数=s))
csvout('分数据集完成情况.csv',coverage)
unfinished=[]
def add(id,kind,scope,state,missing,action,priority,source):unfinished.append(dict(编号=id,工作类别=kind,范围=scope,当前状态=state,未完成内容=missing,建议处理=action,优先级=priority,证据来源=source))
add('E01','容量实验','Electricity：S1、S2','尚未开展','固定预算下的变长消息恢复；两用途载体范围分别登记。','先核对现有候选的变长接口，再登记新长度；不得沿用分类数据的容量结果。','下一批优先','configs/rp1/capacity_current.json')
add('E02','容量实验','Tourism：ETS完整历史，两用途共用载体','尚未开展','完整历史载体的变长消息恢复。','容量按共享载体登记一次；S1/S2用途评分仍分别评价。','下一批优先','configs/rp1/capacity_current.json')
add('E03','容量实验','周海温：稀疏观测重建S1','尚未开展','既定观测位置和时间范围内的变长消息恢复。','优先候选NSHGW、Dataset-DWT及必要参照；保留原时空结构。','后续覆盖','configs/rp1/capacity_current.json')
add('E04','容量实验','日海温：四个已登记海区S3','尚未开展','各区域各配置的变长消息恢复。','各海区分别登记，不能以一个区域的容量代替其他区域。','后续覆盖','configs/rp1/capacity_current.json')
add('E05','容量实验','Dry Bean、HTRU2：训练用途S2','尚未开展','训练载体的容量；现有容量仅覆盖S1。','在需要给训练用途提供长度选择依据时补做，S1结果不直接迁移。','按选择目标推进','configs/rp1/capacity_current.json')
add('E06','容量接口与覆盖','分类S1尚未变长的算法；HTRU2的ATBaM等','部分接口仅固定长度','Dry Bean首批9种之外尚未展开；HTRU2部分算法仅验证固定长度。','优先需要进入候选选择的算法；固定长度不等于容量上限。已做变长但失败的算法不归入此缺口。','选择候选后补齐','configs/rp1/htru2_capacity_current.json')
add('E07','结构攻击接口与实验','NSHGW、Dataset-DWT：预测和海温适配','新接口仅通过合成检查','逐数据集公开坐标、候选掩码和参数登记；真实删除及截取评价。','先核对接收端可获得的信息；需要新增辅助信息的按新条件登记，保留旧诊断。','影响候选选择，优先','reports/rp1_priority_interfaces_20261123_v1/interface_audit.json')
add('E08','结构攻击接口与实验','QIM、SDHSW、WATERMILL、GAHSW、Medical-CP的已登记缺口','接口不支持或旧结果不可纳入','原分组、原索引或原生辅助信息无法直接用于紧凑接收。','按当前缺口逐条件处理；无法保持原生机制的明确不支持，不强行补齐。','按候选需要处理','reports/rp1_metric_completion_20261123_v2/提取接口与攻击结果缺口.csv')
add('E09','数值攻击接口异常','HTRU2：SCPW S2','14项异常保留','七档高斯噪声与七档量化未取得有效BER，原因是主键类型异常。','单独核对类型映射；不自动重试或覆盖已启动条件。','局部缺口','reports/rp1_six_numeric_robustness_20261122_v1/batch_completed.json')
add('E10','新增消息长度的用途评价','Dry Bean、HTRU2容量专项的新长度','尚未开展','新长度是否保持分类性能和具体预测。','先确定拟推荐的算法及消息长度，再对这些候选评价；不要求每一容量档位都训练模型。','形成联合推荐前需要','configs/rp1/drybean_capacity_v1.json')
add('E11','新增消息长度的攻击评价','容量专项的新长度','尚未开展，按需求扩展','原有32/64位的鲁棒性结果不能直接用于新长度。','仅当推荐需要附带抗攻击要求时，为候选新长度登记攻击条件。','条件性工作','configs/rp1/drybean_capacity_v1.json')
add('E12','参数选择研究','量化步长、修改幅度、覆盖及算法特有参数','按用户要求暂缓','已有固定参数与部分强度比较，尚未形成系统的参数选择依据。','后续先明确选择目标和预算，再安排参数比较；当前不宣称参数最优。','暂缓','configs/rp1/research_stage2_audit_current.json')
add('E13','可选扩展','其他强度的攻击、更长消息与更细截取档位','不属于当前登记批次欠项','当前攻击主批次为α=0.01；容量及保留比例只限已测网格。','有具体论证需要才增加；达到网格边界不自动要求继续扩网格。','暂不扩展','configs/rp1/saved_metric_completion_v2.json')
add('E14','可选的攻击后用途评价','受攻击的含水印数据','当前联合分析未覆盖','当前关联的是攻击后BER与攻击前载体的用途表现，尚未评价攻击后任务输出。','只有要论证受攻击后仍可用于任务时才登记；不将现有联合分析表述为攻击后用途保持。','按论证目标决定','reports/rp1_stage2_link_audit_v1/verification.json')
csvout('未完成工作清单.csv',unfinished)
# Material inventory: entries are selectable, not a report outline.
materials=[]
def item(id,topic,finding,scope,boundary,source,file,kind='已完成结果'):
 p=track(file);materials.append(dict(材料编号=id,结果主题=topic,可说明的内容=finding,适用条件=scope,解释范围=boundary,材料状态=kind,汇报选择='待定',可用材料=source,数据文件=file,备注=''))
item('R01','数据与任务的总体覆盖','已完成当前保护检查及通过条件的用途评价，便于交代评价范围。','分类、预测、重建和事件识别；Tourism采用ETS。','失败或嵌入未完成配置不进入正式用途比较。','reports/rp1_results_parameters_20261122_v1/汇总数据.json','reports/rp1_stage2_link_audit_v1/评价覆盖表.csv')
item('R02','无攻击恢复失败与配置排除','可说明哪些配置不满足完整消息恢复或嵌入完整性要求。','固定数据、算法、强度和用途阶段。','失败是已完成的负面结果；不推断整种算法无效，不追查未证实的机制。','reports/rp1_stage2_link_audit_v1/结果关联核验与无攻击误码说明.html','reports/rp1_stage2_link_audit_v1/无攻击未通过条件.csv')
item('R03','数值失真与任务输出变化','较低数值失真不能直接替代用途评价；已有同预算对照。','按数据、用途、模型或程序分组。','不同任务关系不同；不概括为失真与用途无关。','reports/rp1_rq123_analysis_v1/RQ1—RQ3分析结果与研究结论.html','reports/rp1_rq123_analysis_v1/RQ1指标与输出.csv')
item('R04','总体性能与具体判断变化','存在宏F1未下降但部分记录由对变错的结果，NFR已补齐。','Dry Bean与HTRU2，固定模型及用途条件。','标签变化与性能损失分开解释；NFR分母为全部评价记录。','reports/rp1_metric_completion_20261123_v2/已有结果补算与汇总.html','reports/rp1_metric_completion_20261123_v2/宏F1未下降但存在负向翻转的配置.csv')
item('R05','同一载体的两种用途','Tourism的同一份含水印历史，在固定模型输入和模型训练下可出现不同影响。','ETS完整历史，S1/S2共享载体。','分类和Electricity的S1/S2载体不同，不能当作同载体实验。','reports/rp1_rq123_analysis_v1/RQ1—RQ3分析结果与研究结论.html','reports/rp1_rq123_analysis_v1/RQ2全部用途配对.csv')
item('R06','消息恢复与用途保持的关系','可按指定攻击条件，将攻击后BER与攻击前载体的用途表现关联。','相同数据、用途、消息长度及攻击条件内。','用途指标来自攻击前载体；不说明攻击后用途保持，也不主张普遍或单调的权衡规律。','reports/rp1_rq123_analysis_v1/RQ1—RQ3分析结果与研究结论.html','reports/rp1_rq123_analysis_v1/RQ3逐强度联合结果.csv')
item('R07','水印算法选择依据','已有用途优先及加入指定攻击要求后的候选和排除结果。','仅限已测配置及明示筛选条件。','不推断参数最优；容量新长度尚未加入原用途推荐。','reports/rp1_method_selection_v1/六数据集水印方法选择.html','reports/rp1_method_selection_v1/全部配置选择依据.csv')
item('R08','分类型攻击与平均误码率','有效攻击结果已汇总，完整攻击集合才计算mBER。','α=0.01失真水印载体及单列无失真水印。','缺口不填零；不同攻击集合不合并排名。','reports/rp1_metric_completion_20261123_v2/已有结果补算与汇总.html','reports/rp1_metric_completion_20261123_v2/多攻击平均误码率.csv')
item('R09','最小可恢复数据保留比例','可说明各配置从已测记录、时间或空间片段恢复消息的能力。','固定截取方式，按实际保留单元计比例。','只限已测网格；最低档通过不表示已找到真实恢复边界。','reports/rp1_metric_completion_20261123_v2/已有结果补算与汇总.html','reports/rp1_metric_completion_20261123_v2/最小可恢复数据保留比例.csv')
item('R10','Dry Bean容量与HTRU2对照','提供固定预算下的消息长度筛选依据，部分算法在两数据集的结果不同。','S1、α=B=0.01；ATBaM保留方形消息。','固定接口不等于容量上限；新长度的用途和攻击性能未评价。','reports/rp1_drybean_capacity_20261123_v1/DryBean容量实验结果.html','reports/rp1_drybean_capacity_20261123_v1/DryBean_HTRU2容量对照.csv')
item('R11','无失真水印的独立结果','数值保持不变，复用对应原始用途结果；登记与攻击结果单列。','已有登记条件。','CuiXu2020退化结果为诊断；不与失真水印混合进行用途排名。','reports/rp1_metric_completion_20261123_v2/已有结果补算与汇总.html','reports/rp1_metric_completion_20261123_v2/无失真水印_已有数值不变结果.csv')
item('R12','完整指标与逐配置证据','可供查阅全部正式用途配置及其输入、用途和关联保护指标。','791项正式用途评分，按原条件编号关联。','这是配套数据，不预设整表写入正文。','reports/rp1_metric_completion_20261123_v2/已有结果补算与汇总.html','reports/rp1_metric_completion_20261123_v2/补齐指标后的用途保护联合表.csv')
item('R13','提取接口补齐进展','ATBaM已用于Dry Bean容量；NSHGW、Dataset-DWT新面板接口完成合成检查。','分清真实实验与接口验证。','合成验证不能算作真实数据的容量或攻击完成。','reports/rp1_priority_interfaces_20261123_v1/优先接口核对与补齐.html','reports/rp1_priority_interfaces_20261123_v1/接口核对清单.csv','接口验证，部分尚无真实实验')
csvout('已完成结果与待选材料.csv',materials)
# Copy concise evidence tables into a standalone collection; keep original files untouched.
pack=O/'配套结果表';pack.mkdir(exist_ok=True);copies=[]
for r in materials:
 src=R/r['数据文件'];dest=pack/(r['材料编号']+'_'+src.name);shutil.copy2(src,dest);copies.append(dict(材料编号=r['材料编号'],原文件=r['数据文件'],整理副本=str(dest.relative_to(O)),SHA256=sha(src)))
for file in ['reports/rp1_drybean_capacity_20261123_v1/逐长度结果.csv','reports/rp1_drybean_capacity_20261123_v1/DryBean容量汇总.csv','reports/rp1_metric_completion_20261123_v2/各类攻击平均误码率.csv','reports/rp1_metric_completion_20261123_v2/分类NFR_全部正式评分.csv','reports/rp1_metric_completion_20261123_v2/输入指标_全部正式配置.csv']:
 src=track(file);dest=pack/src.name;shutil.copy2(src,dest);copies.append(dict(材料编号='配套明细',原文件=file,整理副本=str(dest.relative_to(O)),SHA256=sha(src)))
save('文件来源.json',copies)
# Every material remains undecided. The user controls inclusion in the report.
w=Workbook();w.remove(w.active)
for name,data in [('完成情况',coverage),('未完成工作',unfinished),('待选汇报材料',materials),('攻击缺口明细',gaps),('容量结果',dsummary['summary'])]:
 sh=w.create_sheet(name);keys=list(data[0]);sh.append(keys)
 for row in data:sh.append([row.get(k) for k in keys])
 sh.freeze_panes='A2';sh.auto_filter.ref=sh.dimensions
 for j,key in enumerate(keys,1):sh.column_dimensions[get_column_letter(j)].width=46 if any(x in key for x in ['内容','范围','来源','材料','建议','状态','说明','接口','容量','缺口']) else 24
 for cell in sh[1]:cell.font=Font(name='微软雅黑',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='234b63');cell.alignment=Alignment(wrap_text=True)
 for row in sh.iter_rows(min_row=2):
  for cell in row:cell.font=Font(name='微软雅黑',size=10);cell.alignment=Alignment(vertical='top',wrap_text=True)
  sh.row_dimensions[row[0].row].height=64 if name!='攻击缺口明细' else 36
 if name=='待选汇报材料':
  col=get_column_letter(keys.index('汇报选择')+1);dv=DataValidation(type='list',formula1='"待定,拟入正文,拟入附录,仅备查,暂不采用"');sh.add_data_validation(dv);dv.add(f'{col}2:{col}{len(data)+1}')
  sourcecol=keys.index('可用材料')+1
  for i,r in enumerate(data,2):sh.cell(i,sourcecol).hyperlink=str(R/r['可用材料']);sh.cell(i,sourcecol).style='Hyperlink'
w.save(O/'实验台账与待选汇报材料.xlsx')
body='<p>当前已登记配置的用途实验和已有结果补算已完成；后续主要是补充容量覆盖、处理攻击接口缺口，以及对拟推荐的新消息长度开展用途评价。参数选择研究仍暂缓。本轮只整理台账和备选材料，中期报告正文保持原样。</p><p>已有失败结果单独保留：无攻击BER非零或嵌入未完成的配置不进入用途评价；它们不属于等待补跑的用途条件。容量实验某一长度出现误码，同样属于已完成的负面结果。</p><h2>按数据集查看当前状态</h2>'+table(coverage,['数据集','现有用途实验','输入指标及适用用途指标','噪声与量化','有效消息容量'])+'<p>删除和截取在各数据集均已有有效结果，仍有部分接口或历史诊断缺口。最小保留比例和mBER的可计算部分已汇总，剩余部分依赖有效攻击结果，并非只缺一次统计计算。</p><h2>未完成工作及处理顺序</h2>'+table(unfinished,['编号','工作类别','范围','当前状态','未完成内容','建议处理','优先级'])+'<p>近期可先完成预测与海温候选算法的容量登记，并继续核对NSHGW、Dataset-DWT的真实接收条件。待明确需要推荐的算法及消息长度后，再评价这些新配置的用途；不必为每个容量档位训练模型。</p><h2>已完成结果：先作为待选材料保存</h2><p>每项材料按“能说明什么、适用条件、解释范围、来源”整理，汇报选择全部标为“待定”。可在Excel中选择“拟入正文、拟入附录、仅备查、暂不采用”，本次没有替你决定哪些进入报告。</p><p><a href="实验台账与待选汇报材料.xlsx">下载Excel台账与待选材料</a> · <a href="已完成结果与待选材料.csv">材料索引CSV</a> · <a href="未完成工作清单.csv">未完成工作CSV</a> · <a href="实验结果整理包.zip">配套结果表整理包</a></p><input id="filter" placeholder="搜索数据集、结果主题或材料编号"><div id="materials">'
for r in materials:
 source=R/r['可用材料'];href='../../'+r['可用材料'];local=next(v['整理副本'] for v in copies if v['材料编号']==r['材料编号'])
 body+='<section data-item><h3>'+html.escape(r['材料编号']+' '+r['结果主题'])+'</h3><p>'+html.escape(r['可说明的内容'])+'</p><p>条件：'+html.escape(r['适用条件'])+' 范围：'+html.escape(r['解释范围'])+'</p><p>汇报选择：待定。<a href="'+href+'">原分析材料</a> · <a href="'+local+'">已整理结果表</a></p></section>'
body+='</div><h2>不作为当前欠项的内容</h2><p>旧Tourism＋DeepAR保留补充地位；GADEW继续暂缓；SCPW和GAHSW在预测及海温中的扩展按既有决定不开展。未准入算法和仅存在性检测接口不为凑齐覆盖而强行加入。其他强度、网格外容量和更细截取档位属于可选扩展，不据此计算一个笼统的“总体完成率”。系统功能与性能验收不在本次保护、用途实验台账的核对范围内。</p><details><summary>核验计数与状态说明</summary><p>当前原用途保护条件528个，其中408个进入用途评价，对应791项正式用途评分。112个无攻击误码条件及8个嵌入未完成条件单列。攻击引用7560项中6510项有有效BER；1050项缺口包括915项接口不支持、103项历史重分组诊断、18项历史不可用和14项SCPW接口异常。不是1050次必须重跑的实验。160/207个载体可汇总完整mBER，224/288个载体—截取方式组合可汇总完整网格最小保留比例。</p><p>Dry Bean容量状态以最新首批为准：9种变长算法；HTRU2保留原专项：11种变长、11种固定接口。旧补算汇总中“Dry Bean容量待专项实验”属于历史状态，此台账已更正展示，原冻结文件不改写。</p></details><script>document.getElementById("filter").addEventListener("input",function(){let q=this.value.toLowerCase();document.querySelectorAll("[data-item]").forEach(e=>e.hidden=!e.textContent.toLowerCase().includes(q));});</script>'
(O/'实验完成情况与待选结果.html').write_text(page('实验完成情况、未完成工作与待选结果',body))
# All original source paths are traceable; no current execution registry is changed.
for row in materials:track(row['可用材料'])
for row in unfinished:track(row['证据来源'])
for p,digest in report_hash.items():assert sha(R/p)==digest,p
for p,digest in S.items():assert sha(R/p)==digest,p
for row in copies:assert sha(O/row['整理副本'])==row['SHA256']
assert all(r['汇报选择']=='待定' for r in materials)
wb=load_workbook(O/'实验台账与待选汇报材料.xlsx',read_only=True);assert wb['待选汇报材料'].max_row==len(materials)+1
save('source_manifest.json',S);save('verification.json',dict(status='PASS',source_files_unchanged=len(S),midterm_files_unchanged=len(report_hash),material_entries=len(materials),unfinished_work_entries=len(unfinished),attack_gap_rows=len(gaps),new_experiments=0,report_modified=False,selection='全部待定',counts=dict(utility_scores=791,formal_carriers=408,numeric_errors=14,structural_gaps=1036),material_copies_verified=len(copies)))
with zipfile.ZipFile(O/'实验结果整理包.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.rglob('*'):
  if p.is_file() and p.suffix in ['.csv','.xlsx','.json']:z.write(p,p.relative_to(O))
# Exclude external-original links from the portable package; all evidence CSV copies are included.
save('整理说明.json',dict(报告写入='本轮不修改中期报告；汇报选择由用户后续决定',范围='当前已登记保护与用途实验；最新Dry Bean容量及接口合成检查',阅读入口=str(O/'实验完成情况与待选结果.html'),执行='本轮没有训练、嵌入、提取、攻击或新指标计算',参数研究='继续暂缓',状态优先级='完成记录和核验结果优先于旧阅读入口的启动状态'))
print(json.dumps(read(str((O/'verification.json').relative_to(R))),ensure_ascii=False),flush=True)
