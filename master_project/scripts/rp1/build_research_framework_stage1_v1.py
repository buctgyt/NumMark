"""Read-only research framework and candidate evidence links; no experiment calls."""
from pathlib import Path
from decimal import Decimal
import csv,json,hashlib,html,collections
from openpyxl import Workbook,load_workbook
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_research_framework_stage1_v1';O.mkdir(exist_ok=True)
P=R/'reports/rp1_results_parameters_20261122_v1';sources={}
def readbytes(p):
 p=Path(p);b=p.read_bytes();sources[str(p.relative_to(R))]=hashlib.sha256(b).hexdigest();return b

def js(p):return json.loads(readbytes(p))
def rows(p):return list(csv.DictReader(readbytes(p).decode('utf-8-sig').splitlines()))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def outcsv(name,rs):
 if not rs:return
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def table(rs):
 if not rs:return '<p>无。</p>'
 def cell(x):
  s='' if x is None else str(x)
  if s.startswith(('https://','http://')):return '<a href="'+html.escape(s,quote=True)+'">来源</a>'
  return html.escape(s)
 return '<table><thead><tr>'+''.join('<th>'+cell(k)+'</th>' for k in rs[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(v)+'</td>' for v in r.values())+'</tr>' for r in rs)+'</tbody></table>'
framework=[
 {'编号':'RQ1','研究问题':'数值失真和任务性能指标，在多大程度上能够反映水印引起的任务输出变化？','对应研究内容':'研究内容二：数据用途评价；同时使用研究内容一的失真记录','评价设计':'分别比较嵌入NRMSE与用途变化、任务性能与任务输出；保留数据性质保持作为独立维度，不用波形误差充作下游用途证据。','分析单元':'固定数据集、区域、用途阶段和模型/程序内的一项水印配置；多个模型结果不是重复试验。','主要对照':'A：只报告失真；B：增加宏F1或RMSE；C：再增加类别、预测数值、重建场或事件成员变化。三个视角使用同一批保存结果。','所需证据':'保护条件、用途评分、原始与水印预测、整数改变计数、转换对照；先核对评分范围与数据版本。','预定分析':'完整列出符合条件的配置；分别报告一致与不一致的数量、分母、幅度和具体案例；相对关系只在同质条件内作描述。','已有线索':'HTRU2 QIM α=0.001 S1 HGB宏F1变化为0但2/3580条预测改变；须回到保存预测检查原因。','反向结果如何处理':'如果多数条件一致或变化很小，应如实说明；不能将任何非零输出差异自动解释为严重损害。','拟支持贡献':'C1评价方法的多维用途评价设计；C3关于指标解释范围的实证认识。','当前边界':'属于基于现有结果组织的探索性分析；不用事后业务阈值制造合格/不合格结论。'},
 {'编号':'RQ2','研究问题':'水印对下游任务的影响，如何随数据用途场景而变化？','对应研究内容':'研究内容二：数据用途评价','评价设计':'S1固定原模型、参数与预处理，读取含水印评价输入；S2用含水印训练数据拟合模型，在干净评价输入上评分；S3用固定领域程序和历史参照处理含水印观测。','分析单元':'同数据集、同算法实现或有明确机制对应的实现、同强度的用途配对；单列实际含水印数据是否相同。','主要对照':'以Tourism ETS同一份完整历史的S1/S2为重点；分类S1/S2和Electricity历史范围不同，只作带范围说明的对照；海温S3是领域任务证据，不伪造与S1/S2的配对。','所需证据':'模型/程序配置、修改范围、训练和评价数据版本、载体文件哈希、模型参数是否固定、用途结果与转换对照。','预定分析':'先列全部可配对方法的变化方向与幅度，再解释一致、相反及不同幅度的情况；ETS区分固定参数状态更新与重新拟合。','已有线索':'Tourism已有15种方法30项用途评分；此前只读分析发现7种方法的RMSE变化方向相反，需在完整配对表中保留全部15种。','反向结果如何处理':'用途结果一致也是正式结果；不预设训练用途一定更敏感。','拟支持贡献':'C1用途场景区分的价值；C2任务集合；C3用途依赖的实证认识。','当前边界':'分类S1/S2修改不同数据，不能将全部差异归因于用途阶段；多个固定配置不能当作多次随机试验。'},
 {'编号':'RQ3','研究问题':'在明确条件下，消息恢复能力与数据用途保持呈现怎样的权衡？','对应研究内容':'研究内容一：数据保护评价；研究内容二：数据用途评价','评价设计':'明确条件包括数据版本、载体范围、消息长度、失真预算、辅助信息与提取流程。将同一份含水印数据的无攻击检查、实际失真、各类攻击BER和攻击前用途结果关联；32/64信息位、零水印、接收端依赖分别说明。','分析单元':'一个含水印数据版本及其配置；同一数据的多个攻击和多个用途评分分别存储，不因展开表格增加实验数。','主要对照':'固定数据集、作用阶段、区域和攻击语义比较已测配置；α相同仅表示登记预算相同，不宣称等失真或等保护强度。','所需证据':'消息长度、载体与辅助信息、输入哈希、嵌入NRMSE、候选/修改单元数、逐攻击强度BER、实际保留比例、原生最终位及用途记录。','预定分析':'先按攻击类型展示完整曲线与范围；网格缺项不填0，不跨不等价攻击直接计算总mBER；联合展示已测配置的保护与用途表现。','已有线索':'两批共6510项当前有效BER；187份修改型数据和20份零水印登记；主要攻击条件α=0.01。','反向结果如何处理':'允许某些配置同时改善或同时变差，不预设必然存在单调权衡；异常与不支持不能解释为算法误码。','拟支持贡献':'C1保护—用途联合评价；C3固定条件下的适用范围与权衡认识。','当前边界':'当前不足以识别增加修改幅度或覆盖比例的因果效果；多强度攻击或覆盖敏感性须另定受控方案，不在本阶段启动。'}]
contributions=[
 {'编号':'C1','拟贡献':'面向不同数据用途的数值水印保护与用途联合评价方法','已有实现':'比较条件登记、用途场景区分、无攻击恢复与约束前置检查、原生提取与独立评分、性能与输出分别评价。','价值验证':'用相同保存结果对照不同评价视角，说明新增维度改变了什么判断或增加了什么信息。','尚需完成':'与领域相关工作逐项比较；保护与用途关联和RQ1—RQ3分析；不把常规正确性检查单独夸大为创新。','状态':'方法已实现；综合价值与新颖性尚待论证。'},
 {'编号':'C2','拟贡献':'覆盖多种数值数据用途的可复用评价任务集合','已有实现':'六套公开数据、分类/预测/重建/事件识别任务、固定划分、原始基线和已登记水印适配。','价值验证':'说明每类任务服务哪个问题；给出版本、划分、输入范围、指标、基线与可运行入口。','尚需完成':'统一任务说明与覆盖缺口；科学计算用途和表格/时序用途的区别；缺失范围明确列出。','状态':'任务与产物已有；统一交付说明待整理。不称新采集数据集。'},
 {'编号':'C3','拟贡献':'关于数值失真、消息恢复和用途变化关系的实证认识','已有实现':'用途结果及两批鲁棒性结果已保存并核验，存在可分析线索。','价值验证':'完整分析有效范围内所有条件，报告现象数量、幅度、机制解释及反向结果。','尚需完成':'完成探索性分析后才能确定具体结论，不能预写普遍规律。','状态':'候选贡献；具体结论尚未定稿。'},
 {'编号':'S','拟贡献':'系统设计与实现对上述研究的支撑','已有实现':'准入登记、固定配置、执行记录、结果核验及报告工具。','价值验证':'演示从条件登记到结果追溯的流程，并按需要与已有工具比较功能。','尚需完成':'核对现有界面/服务与研究脚本的连接；未经检查不称完整产品已交付。','状态':'研究内容三保留；是否单列学术贡献取决于对照证据。'}]
literature=[
 {'工作':'WaterBench（ACL 2024）','类型':'文本水印benchmark','已核实设计':'校准水印强度后固定参数，联合评价检测与生成表现；按输入输出长度组织任务。','可借鉴':'先明确比较条件，再讨论保护与用途的关系。','不能直接移植':'检测强度校准不等于本项目固定α；检测阈值不等于业务质量接受标准。','本项目需证明的差异':'数值数据载体约束、消息恢复、不同数据用途及具体输出保持。','核验范围':'本轮ACL官方摘要；前轮已阅PDF对应方法段。不是完整复现核验。','来源':'https://aclanthology.org/2024.acl-long.83/'},
 {'工作':'HELM','类型':'通用模型评价benchmark','已核实设计':'场景与指标分类、多指标同场景评价、控制适配方式、显式报告覆盖不足。','可借鉴':'组织问题和评价维度，解释单一指标遗漏的信息。','不能直接移植':'其任务分类和数值不能充作数值水印的领域证据。','本项目需证明的差异':'数值水印用途场景及保护条件对评价解释的具体作用。','核验范围':'Stanford CRFM作者说明；未据此宣称各方法公式全面核查。','来源':'https://crfm.stanford.edu/2022/11/17/helm.html'},
 {'工作':'WILDS（ICML 2021）','类型':'分布变化benchmark','已核实设计':'围绕真实分布变化组织数据、划分与统一基线。','可借鉴':'数据和任务选择应对应明确问题，划分和对照是评价设计的一部分。','不能直接移植':'本项目不是分布泛化benchmark，不增加无关的域泛化研究问题。','本项目需证明的差异':'用途阶段、数据结构和领域计算任务各自提供什么评价证据。','核验范围':'PMLR官方摘要。','来源':'https://proceedings.mlr.press/v139/koh21a.html'},
 {'工作':'Monash Forecasting Archive（NeurIPS 2021）','类型':'预测数据与基线资源','已核实设计':'整理多来源时序数据，提供统一格式、数据特征和基线结果。','可借鉴':'公开数据的规范组织及可复用评价资源也可形成贡献。','不能直接移植':'使用其数据不等于拥有新数据集贡献；继承的划分与参数需注明来源。','本项目需证明的差异':'在既有预测数据上明确水印干预及保护—用途评价规则。','核验范围':'官方项目说明。','来源':'https://forecastingdata.org/'},
 {'工作':'TabularMark（CCS 2024）','类型':'领域相关水印方法，不是本项目BER准入成员','已核实设计':'考虑含水印表格数据训练下游模型的用途，并采用统计检测。','可借鉴':'训练用途已经存在相关工作，必须进行具体差异比较。','不能直接移植':'不能声称本项目首次考虑下游用途；检测接口不作为消息恢复BER接口。','本项目需证明的差异':'多用途场景、任务输出评价、科学计算及跨方法可比条件是否有实质增量。','核验范围':'作者arXiv摘要；细粒度任务、输出指标及对照覆盖仍待全文逐项核查。','来源':'https://arxiv.org/abs/2406.14841'},
 {'工作':'dbMark（RCIS 2017）','类型':'领域相关评价系统','已核实设计':'现有DSIT稿引用了该关系数据库水印benchmark；本轮DOI全文入口未能读取。','可借鉴':'应作为最接近的系统与评价设计对照之一。','不能直接移植':'全文未取得时，不能填“未考虑用途”等否定判断，也不能据此声称本项目首次。','本项目需证明的差异':'算法准入、辅助信息、任务用途、评分与执行能力逐项待核。','核验范围':'当前稿题录与官方学位论文目录提供线索；会议正文待取得。','来源':'https://doi.org/10.1109/RCIS.2017.7956526'}]
issues=[
 {'问题':'三项研究内容是否改变','处理':'保持数据保护评价、数据用途评价、系统设计与实现；用途场景仅是实验组织方式。','负责人':'现有约定直接沿用'},
 {'问题':'研究问题与贡献的关系','处理':'RQ指导评价和分析，贡献由方法增量和完整证据共同支撑；C1—C3是拟贡献。','负责人':'我整理，用户可审阅措辞'},
 {'问题':'两轮研究问题表述不一致','处理':'统一RQ1—RQ3；性能与输出差异归RQ1；修改幅度与覆盖分析归RQ3。','负责人':'本轮已统一'},
 {'问题':'初步分析是否合理','处理':'合理，标为探索性；不追认为实验前假设，不只挑选正面例子。','负责人':'我执行'},
 {'问题':'评价是否需要业务阈值','处理':'影响大小和条件差异可直接评价；业务合格另需接受标准。实验有效性前置条件仍保留。','负责人':'沿用规则'},
 {'问题':'六数据是否都考虑保护和用途','处理':'全部进入覆盖表；不适用与接口缺口明确列出；保护检查未过不进行正式用途评价。','负责人':'我核对'},
 {'问题':'无攻击条件下BER非零','处理':'单列报告具体条件、错误位数/消息位数、BER及证据来源；原因分已确认与待核查，检查嵌入完成状态、保存精度、原生提取和适配前提，不预设为原算法缺陷。按现有规则不纳入正式用途评价，已产生用途结果仅归档；保留失败条件以说明筛选范围。BER=0但嵌入未完成单独列出；接口异常不能记作BER非零。只读核查已有产物，不改参或重跑替换。','负责人':'纳入今天结果分析与说明'},
 {'问题':'参数选择依据','处理':'区分原文规定、预算推导、实现需要与项目预设；当前α=0.01主要攻击结果不能证明最优。','负责人':'按用户要求暂缓，本轮保留已登记参数与比较限制'},
 {'问题':'术语可读性','处理':'沿用术语表并按humanizer-zh润色；候选单元、修改单元与有效提取证据不得混称。','负责人':'我维护'},
 {'问题':'数据集贡献','处理':'先论证任务集合和复用价值；不将六套公开数据写成新采集数据集。','负责人':'我整理差异证据'},
 {'问题':'总体结果与insight','处理':'先报告覆盖和总体状态，再按RQ分析，最后给出有适用范围的结论。','负责人':'第二、三阶段'},
 {'问题':'接口异常和缺项','处理':'14个执行异常、915个不支持、103个历史重分组诊断、18个历史无有效结果分别保留。','负责人':'不自动重试；后续另列修正方案'},
 {'问题':'容量与最小可恢复保留比例','处理':'保留已有定义与产物；不把本批固定长度BER或粗网格最小已测保留比例等同于最大容量或理论极限。','负责人':'第二阶段核对范围'},
 {'问题':'单次执行','处理':'不加重复种子或重复条件；多个模型和强度不能当作独立重复样本。','负责人':'沿用用户约定'},
 {'问题':'提交稿及展示更新','处理':'本轮独立生成研究框架与关联准备；DSIT正式稿、历史报告与PPT不改写。','负责人':'后续按交付任务安排'},
 {'问题':'交付时间和用途','处理':'以今天交付成果为目标，参数选择部分暂缓；具体交付用途不作为继续工作的阻塞项。','负责人':'按用户最新要求执行'}]
steps=[
 {'步骤':'1 当前','工作':'形成研究框架首版与文献差异表','交付':'本页、RQ对照表、拟贡献表、文献表及问题处理清单','验收':'每个RQ均有比较对象、证据、反向结果处理及结论边界；全文未核验项明确标注。'},
 {'步骤':'2 已准备','工作':'建立保护、用途、载体和攻击记录的关联索引','交付':'791条用途—保护索引；330条用途—攻击载体关联；20条零水印单列索引；7560条攻击引用','验收':'唯一键无冲突、Tourism不重复计攻击、异常和缺项不进入有效BER。此处是条件级关联，不替代逐产物审查。'},
 {'步骤':'3 下一步','工作':'核对底层产物、转换对照与无攻击误码记录，生成联合总表','交付':'来源和哈希确认后的正式关联；无攻击误码说明；覆盖矩阵（参数选择依据暂缓）','验收':'同数据版本、消息、密钥来源、适配及作用阶段可追溯；旧文档“攻击集中HTRU2”改为新范围说明。'},
 {'步骤':'4 随后','工作':'按RQ1—RQ3完成探索性分析','交付':'每个问题的总体结果、完整对照、案例、反向结果和局限','验收':'不跨不等价任务/攻击汇总；不设事后业务阈值；不把相关性写成因果。'},
 {'步骤':'5 证据评估后','工作':'决定是否需要最小补充实验与贡献定稿','交付':'缺口对应的固定实验方案；可成立的贡献表述','验收':'新实验须单独登记；不自动重跑异常；对覆盖和修改幅度分别控制。'},
 {'步骤':'6 最后','工作':'同步论文、主表、PPT和系统展示','交付':'研究问题、方法、结果、结论一致的交付版本','验收':'先总后分；已提交稿另行处理；不以实验数量代替贡献论证。'}]
# Register current sources without changing any frozen evidence.
for p in [R/'papers/dsit2026/manuscript_zh.md',R/'configs/rp1/research_tables_current.json',R/'configs/rp1/research_terminology_v1.json',R/'configs/rp1/utility_preservation_rules_v1.json',R/'configs/rp1/metric_test_rules_v4_1.json',P/'通用参数依据.csv',P/'逐算法参数依据.csv',P/'任务配置.csv']:
 readbytes(p)
protection=rows(P/'修改型保护条件.csv');utility=rows(P/'修改型用途评分.csv');zeros=rows(P/'零水印注册.csv')
carriers=rows(R/'reports/rp1_six_dataset_robustness_protocol_20261122_v1/载体清单.csv');ci={c['载体编号']:c for c in carriers}
fields=['数据集','用途阶段','区域','实现版本','强度α']
def key(r):return tuple(str(Decimal(r[k]).normalize()) if k=='强度α' else r[k] for k in fields)
pi={key(r):(f'P{i:04d}',r) for i,r in enumerate(protection,1)};assert len(pi)==len(protection)
# Canonical protection ID collapses only Tourism's intentionally shared carrier.
canon={};prows=[]
for r in protection:
 k=key(r);ck=tuple('S1/S2共用' if i==1 and r['数据集']=='Tourism' else t for i,t in enumerate(k))
 cid=canon.setdefault(ck,f'PC{len(canon)+1:04d}')
 prows.append({'保护行ID':pi[k][0],'保护条件ID':cid,**r})
canonical_by_row={r['保护行ID']:r['保护条件ID'] for r in prows}
ujoin=[];bridge=[];zerojoin=[]
for i,u in enumerate(utility,1):
 pid,p=pi[key(u)];assert p['保护检查结果']=='通过'
 cs=[c for c in carriers if c['类型']=='修改型' and c['数据集']==u['数据集'] and c['区域']==u['区域'] and c['实现版本']==u['实现版本'] and Decimal(c['强度α'])==Decimal(u['强度α']) and (u['数据集']=='Tourism' or c['用途阶段']==u['用途阶段'])]
 assert len(cs)<=1
 uid=f'U{i:04d}';c=cs[0] if cs else None
 row={'用途评分ID':uid,'保护行ID':pid,'保护条件ID':canonical_by_row[pid],**u,'消息信息位数':p['原始信息位数'],'嵌入NRMSE':p['NRMSE'],'保护记录':p['保护记录'],'攻击载体ID':c['载体编号'] if c else '', '关联状态':'条件标识匹配；待逐产物及转换对照审查' if c else '有用途及保护结果；不属于本轮攻击载体范围'}
 ujoin.append(row)
 if c:
  bridge.append({'用途评分ID':uid,'保护条件ID':canonical_by_row[pid],'攻击载体ID':c['载体编号'],'数据集':u['数据集'],'用途阶段':u['用途阶段'],'区域':u['区域'],'算法':u['算法'],'实现版本':u['实现版本'],'模型或程序':u['模型或程序'],'强度α':u['强度α'],'消息信息位数':p['原始信息位数'],'嵌入NRMSE':p['NRMSE'],'用途记录':u['结果来源'],'保护记录':p['保护记录'],'含水印数据目录':c['产物目录'],'关联层级':'条件级候选关联','第二阶段检查':'核对用途执行所读数组与载体哈希、固定消息/密钥来源、转换对照和评价范围'})
for c in carriers:
 if c['类型']!='零水印':continue
 zs=[(i,z) for i,z in enumerate(zeros,1) if z['数据集']==c['数据集'] and z['算法']==c['算法'] and z['用途阶段']==c['用途阶段'] and c['产物目录'].endswith('/'+z['注册条件'])]
 assert len(zs)==1,(c['载体编号'],len(zs));i,z=zs[0]
 zerojoin.append({'零水印记录ID':f'Z{i:03d}','攻击载体ID':c['载体编号'],**z,'含水印数据目录':c['产物目录'],'用途处理':'数据未变，引用原始用途证据；不产生新增修改型用途评分','第二阶段检查':'凭据、原始数组一致性与原基线引用；CuiXu2020特征退化单列诊断'})
attacks=[];groups=collections.defaultdict(collections.Counter);manifests={};batches={}
for batch,folder in [('数值攻击','rp1_six_numeric_robustness_20261122_v1'),('结构攻击','rp1_six_structural_robustness_20261122_v1')]:
 q=R/'reports'/folder;ver=js(q/'verification.json');assert ver['status']=='passed';done=js(q/'batch_completed.json');batches[batch]=done['counts']
 jobs=js(q/'jobs.json');manifests[batch]={j['id']:j for j in jobs}
 rr=js(q/'results_index.json')
 for x in rr:
  c=ci[x['carrier_id']];valid=x['status'] in ['reused','completed'] and x.get('ber') is not None
  groups[x['carrier_id']][x['status']]+=1
  attacks.append({'批次':batch,'攻击条件ID':x['id'],'攻击载体ID':x['carrier_id'],'数据集':c['数据集'],'用途阶段':c['用途阶段'],'区域':c['区域'],'水印类型':c['类型'],'算法':c['算法'],'实现版本':c['实现版本'],'消息信息位数':c['信息位数'],'攻击':x['attack'],'强度':x.get('beta',x.get('level')),'实际保留比例':x.get('actual_retained_fraction',''),'状态':x['status'],'原记录BER':x.get('ber'),'纳入当前有效BER':valid,'原因':x.get('reason',''),'结果来源':x.get('result_path') or x.get('source') or str((q/'jobs.json').relative_to(R)),'计数规则':'按攻击条件ID去重；不要按模型或Tourism用途展开重复计数'})
carrierlinks=[]
for c in carriers:
 cid=c['载体编号'];j=manifests['数值攻击'][cid];k=manifests['结构攻击'][cid]
 assert j['carrier_sha256']==k['carrier_sha256'] and j['bits']==k['bits']
 refs=[b['用途评分ID'] for b in bridge if b['攻击载体ID']==cid]
 if c['类型']=='修改型':assert refs,cid
 carrierlinks.append({'攻击载体ID':cid,'数据集':c['数据集'],'用途阶段':c['用途阶段'],'区域':c['区域'],'水印类型':c['类型'],'算法':c['算法'],'实现版本':c['实现版本'],'强度α':c['强度α'],'消息信息位数':c['信息位数'],'含水印数据文件':c['已定位载体文件'].split(' | ')[0],'登记载体SHA256':j['carrier_sha256'],'用途评分ID':' | '.join(refs),'关联用途评分数':len(refs),'有效BER条件数':groups[cid]['reused']+groups[cid]['completed'],'全部攻击条件数':sum(groups[cid].values()),'攻击状态':json.dumps(dict(groups[cid]),ensure_ascii=False),'关联核验范围':'两批登记哈希一致；未据此宣称用途原始产物已全部核验'})
assert len(ujoin)==791 and len(bridge)==330 and len(zerojoin)==20 and len(attacks)==7560
assert len({a['攻击条件ID'] for a in attacks})==7560
assert sum(a['纳入当前有效BER'] for a in attacks)==6510
assert len({b['攻击载体ID'] for b in bridge})==187
assert sum(b['数据集']=='Tourism' for b in bridge)==30
assert len({b['攻击载体ID'] for b in bridge if b['数据集']=='Tourism'})==15
coverage=[]
for d in ['Dry Bean','HTRU2','Electricity','Tourism','周海温','日海温']:
 us=[u for u in ujoin if u['数据集']==d];bs=[b for b in bridge if b['数据集']==d];aa=[a for a in attacks if a['数据集']==d]
 coverage.append({'数据集':d,'已有修改型用途评分':len(us),'可关联本轮攻击的用途评分':len(bs),'修改型攻击载体份数':len({b['攻击载体ID'] for b in bs}),'零水印攻击登记数':sum(z['数据集']==d for z in zerojoin),'目标攻击条件':len(aa),'当前有效BER条件':sum(a['纳入当前有效BER'] for a in aa),'尚待逐产物检查':'全部候选关联；本阶段不重复提取或预测'})
contract=[
 {'对象':'用途评分','唯一标识':'U编号；数据集/区域/用途阶段/具体实现/α/模型或程序','计数':'791条来自当前既有汇总，不等于全项目所有历史用途评分','规则':'保留宏F1与RMSE的原符号、单位和分母；预测/重建的输出变化不跨单位合并。'},
 {'对象':'保护记录','唯一标识':'P行编号及PC保护条件编号','计数':'Tourism S1/S2共用保护数据时去重；其他阶段分别保留','规则':'无攻击BER、字段预算和嵌入完整性前置条件不改变；失败保护条件留在覆盖表。'},
 {'对象':'攻击结果','唯一标识':'原R条件编号和C载体编号；同时保留批次','计数':'7560目标；6510当前有效BER；330用途关联不扩增攻击数','规则':'仅completed/reused且有BER进入当前有效分数；其他状态保留原值作追溯，不计入正式平均。'},
 {'对象':'Tourism配对','唯一标识':'同一载体哈希/算法实现/α，S1与S2分别保留用途结果','计数':'15份修改型数据对应30条用途评分；攻击只计一次','规则':'采用ETS完整历史；旧DeepAR短历史不混入主结果。'},
 {'对象':'零水印','唯一标识':'注册条件与C载体编号','计数':'本批20份；旧表21份中Tourism旧S1不纳入本批','规则':'不按α占位重复注册；原始用途引用单列，不并入修改型用途排名。'},
 {'对象':'第二阶段证据核查','唯一标识':'实际载体哈希/消息长度与凭据/源配置/接收端依赖/用途任务配置','计数':'当前只完成条件级匹配和两批登记载体哈希对照','规则':'逐产物检查完成前，不把候选关联称为全部联合结果已验证；不复算提取、训练或预测。'},
 {'对象':'参数与汇总','唯一标识':'具体实现/强度/消息长度/候选与修改范围/辅助信息','计数':'固定α不代表等实测失真；多强度不是重复试验','规则':'缺网格不均摊，不跨不同攻击语义算统一mBER；不从现有固定覆盖数据推断覆盖因果效果。'}]
summary={'status':'stage1_delivered_stage2_candidate_links_prepared','research_parts':['研究内容一：数据保护评价','研究内容二：数据用途评价','研究内容三：系统设计与实现'],'research_questions':framework,'contributions':contributions,'literature':literature,'issues':issues,'plan':steps,'counts':{'protection_rows':len(protection),'canonical_protection_conditions':len(canon),'utility_rows':len(utility),'utility_attack_links':len(bridge),'modified_attack_carriers':187,'zero_attack_registrations':20,'attack_records':len(attacks),'valid_ber_records':6510},'confirmation_needed':[],'delivery_target':'今天交付，参数选择部分暂缓','not_requiring_reconfirmation':['三项研究内容与六套数据沿用既有约定','本轮只读整理已授权','文献全文及证据核查由助手继续完成，不要求用户替代核验'],'scope':'研究框架首版和条件级关联准备；不是新颖性最终认证、不是第二阶段正式联合分析；无新实验。','new_experiments':0}
dump(O/'research_framework.json',summary)
tables={'研究问题与评价设计':framework,'拟贡献与验证要求':contributions,'相关工作与差异核查':literature,'连续问题处理清单':issues,'后续规划':steps,'关联规则':contract,'结果关联覆盖':coverage,'修改型保护条件索引':prows,'用途与保护关联':ujoin,'用途与攻击载体关联':bridge,'零水印单列关联':zerojoin,'攻击载体索引':carrierlinks,'攻击结果引用':attacks}
for name,rs in tables.items():outcsv(name,rs)
wb=Workbook();wb.remove(wb.active)
for name,rs in tables.items():
 ws=wb.create_sheet(name[:31]);ws.append(list(rs[0]));[ws.append(list(r.values())) for r in rs];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for c in ws[1]:c.font=__import__('openpyxl').styles.Font(bold=True)
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(16,len(str(col[0].value))*2+2))
wb.save(O/'研究框架与结果关联准备.xlsx')
style='<style>body{font:16px/1.75 "Microsoft YaHei",sans-serif;margin:30px;color:#202020}h1,h2{color:#000}p{max-width:1100px}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border:1px solid #ccc;padding:9px;text-align:left;vertical-align:top}th{background:#f1f4f7}a{color:#175b9e}.lead{background:#edf4fa;padding:16px}details{margin:16px 0}summary{font-weight:bold;cursor:pointer}</style>'
body='<html lang="zh-CN"><meta charset="utf-8"><title>第一阶段研究框架与结果关联准备</title>'+style+'<h1>第一阶段研究框架与结果关联准备</h1><p class="lead">本轮完成研究框架首版，并建立第二阶段使用的条件级关联索引。保留三项研究内容、六套数据和既定实验规则；下一步核对底层产物及转换对照，再开展保护—用途联合分析。当前不是新颖性最终认证，也没有开展新实验。</p><p>研究问题规定要回答什么；评价方法规定如何得到可信答案；实验发现经范围分析和相关工作比较后，才可能构成实证贡献。C1—C3均为拟贡献，不能提前写成已证明的创新。</p><p><a href="研究框架与结果关联准备.xlsx">下载Excel（全部13张表）</a> · <a href="verification.json">本轮核验</a> · <a href="research_framework.json">结构化研究框架</a></p><h2>需要用户确认什么</h2><p>以今天交付成果为目标，参数选择部分按用户要求暂缓。当前没有必须等待用户确认的事项；继续完成结果关联、三个研究问题的分析及贡献表述。已登记参数仍用于限定比较范围。</p><h2>研究问题—评价设计—拟贡献</h2>'+table([{k:r[k] for k in ['编号','研究问题','评价设计','拟支持贡献','当前边界']} for r in framework])+'<details><summary>展开：每项问题的比较单元、证据与分析方式</summary>'+table(framework)+'</details><h2>拟贡献及待验证部分</h2>'+table(contributions)+'<h2>相关工作对照</h2><p>本表只记录已查阅来源支持的内容；未查到不等于没有。dbMark会议正文尚待取得，TabularMark的细粒度覆盖仍需全文核查，不据此声称本项目首次评价下游用途。</p>'+table(literature)+'<h2>第二阶段关联准备</h2><p>791条修改型用途评分均可匹配保护条件；330条用途评分对应本批187份修改型含水印数据，另有20份零水印登记单列。两批共7560个目标攻击条件，其中6510个有当前有效BER。Tourism的15份修改型数据连接两种用途共30条评分，攻击结果不重复计数。其余461条用途评分仍保留，不能因没有本批攻击配对而丢弃。</p>'+table(coverage)+'<details><summary>展开：关联键与第二阶段核查要求</summary>'+table(contract)+'</details><h2>后续规划</h2>'+table(steps)+'<details><summary>展开：前面连续问题的逐项处理</summary>'+table(issues)+'</details><p>表达按项目术语表和humanizer-zh要求整理。本文中的“准备”“线索”“拟贡献”均保留其确定程度。无新增嵌入、提取、注册、训练或预测；不修改已提交DSIT稿、旧报告或PPT。</p></html>'
(O/'第一阶段研究框架与关联准备.html').write_text(body)
readbytes(Path(__file__))
dump(O/'source_manifest.json',{'files':sources,'scope':'本轮读取的汇总、配置、源码与稿件；不声称重新核验所有底层实验产物。'})
# Independent serialization checks and source immutability, without rerunning experiments.
book=load_workbook(O/'研究框架与结果关联准备.xlsx',read_only=True,data_only=True)
assert len(book.sheetnames)==13
for n,rs in tables.items():assert book[n[:31]].max_row==len(rs)+1
assert {r['用途评分ID'] for r in bridge}.issubset({r['用途评分ID'] for r in ujoin})
assert {r['攻击载体ID'] for r in bridge}=={r['攻击载体ID'] for r in carrierlinks if r['水印类型']=='修改型'}
for p,h in sources.items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
outputs={str(p.relative_to(O)):hashlib.sha256(p.read_bytes()).hexdigest() for p in O.iterdir() if p.is_file() and p.name not in ['verification.json']}
dump(O/'verification.json',{'status':'passed','checks':['全部用途评分定位保护条件且保护检查通过','候选关联无重复匹配','Tourism两用途共用载体去重','零水印登记单列','两批载体登记哈希及消息长度一致','7560攻击ID唯一且6510有效BER状态计数一致','Excel13表行数与CSV/内存表一致','本轮来源哈希未变'],'counts':summary['counts'],'protected_source_files':len(sources),'outputs_sha256':outputs,'new_embedding':0,'new_extraction':0,'new_training':0,'new_prediction':0,'limitation':'通过的是本轮框架与条件级关联准备检查，不是逐底层产物或全文新颖性核验。'})
dump(R/'configs/rp1/research_framework_current.json',{'version':'stage1-v1','entry':str((O/'第一阶段研究框架与关联准备.html').relative_to(R)),'framework':str((O/'research_framework.json').relative_to(R)),'workbook':str((O/'研究框架与结果关联准备.xlsx').relative_to(R)),'verification':str((O/'verification.json').relative_to(R)),'builder':str(Path(__file__).relative_to(R)),'scope':'独立研究规划入口；不替换当前实验准入、执行入口、研究主表或投稿稿件。'})
print(json.dumps(summary['counts'],ensure_ascii=False));print('PASS:13 worksheets; no experiments; stage1 framework and stage2 candidate links saved')
