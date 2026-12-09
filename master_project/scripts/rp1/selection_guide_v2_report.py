"""Readable guide and complete audit tables from v2 evidence."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'reports/rp1_selection_guide_v2'
def rows(n):return list(csv.DictReader((R/n).open(encoding='utf-8-sig')))
def fmt(v):
 try:return f'{float(v):.5g}'
 except (ValueError,TypeError):return '未测'
def mdtable(headers,rr):
 def clean(x):return str(x).replace('|','／').replace('\n',' ')
 return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(clean(x) for x in r)+' |\n' for r in rr)
def link(path):return '['+Path(path).name+'](../'+path.replace(' ','%20')+')' if path else '见来源URL与核查范围'

def build():
 s=json.loads((R/'summary.json').read_text());audit=rows('method_function_audit.csv');cost=rows('cost_summary.csv');short=rows('dataset_shortlists.csv');native=rows('robustness_native.csv');combos=rows('all_method_dataset_evidence.csv')
 tables='# RP1：全方法功能核查与三个核心实验证据表\n\n日期：2026-11-01。40项登记实现、22个数据集。核查的是原文目标、当前接口和已保存证据之间的对应，不是40篇论文的逐式完全复现审查。\n\n'
 tables+='## 1. 功能核查口径\n\n所有登记方法都有检测或核验过程。“支持独立指定消息”是额外能力，不是检测能力的反义词。历史information_bits=0表示该接口没有独立消息载荷，不表示没有水印位，更不是零水印。数据是否修改、是否可恢复原值、是否访问原始信息、是否使用秘密凭据分别登记。\n\n'
 tables+='原文研究对象、当前适配和验证范围不得互相替代。具备函数不等于该配置成功；原论文包含追踪、可逆、加密或第三方协议也不代表当前实现已验证这些能力。\n\n'
 tables+='## 2. 全部40项功能与适配边界\n\n'
 tables+=mdtable(['方法','原文目标','当前实现','接收端所需信息','关键边界'],[[x['method'],x['original_function'],x['current_function'],x['receiver_requirements'],x['implementation_limits']] for x in audit])
 tables+='\n## 3. 文献与代码依据\n\n本轮重新核对原文题名/摘要、部分算法段落、当前实现接口和保存记录；未重新阅读的全文内容明确沿用既有登记。NSHGW、B2Mark、PKF等使用出版社或作者来源；BC2009指ICISS的Generic论文，不是同作者同年ICSOFT的重排论文。\n\n'
 tables+=mdtable(['方法','论文或来源','本轮核查范围','实现文件'],[[x['method'],link(x['paper']) if x['paper'] else ('['+x['original_title']+']('+x['primary_url']+')' if x['primary_url'] else x['original_title']),x['source_review_scope'],link(x['code'])] for x in audit])
 tables+='\n## 4. 三个核心实验的覆盖\n\n“主任务核验条件满足的数据集数”只统计当前输入上保存凭据均通过历史规则；不代表泛化率，也未消除已有正确性问题。零水印数量不含编码退化组合。科学指标数量是结果条目，不是独立实验次数。\n\n'
 tables+=mdtable(['方法','主任务已评价数据集／零水印已评价数据集','核验条件满足的数据集','成本','重复攻击','补充用途模块'],[[x['method'],x['evaluated_primary_datasets'] if x['modifies_data']=='True' else x['zero_evaluated_datasets'],x['native_threshold_pass_all_datasets'] if x['modifies_data']=='True' else '独立核验协议',x['cost_status'],x['repeated_attack_status'],'、'.join(json.loads(x['use_modules']))] for x in audit])
 tables+='\n## 5. 全方法成本表\n\n以下是Forest CoverType独立成本实验的最大已完成规模。时间为保存计时的中位数，单位ms；有失真方法为嵌入/检测，零水印为注册/核验。**组内比较，组间分别报告**；组ID保留输入、原始信息访问类别、消息量和预算，原生冗余、辅助信息和处理上限仍需查看。不能将这些时间赋给主任务表的另一个配置。\n\n'
 tables+=mdtable(['方法','规模（行）','嵌入／注册ms','检测／核验ms','嵌入增长倍数','成本条件组','记录'],[[x['method'],x.get('last_rows') or '未测',fmt(x.get('embed_or_register_ms')),fmt(x.get('detect_or_verify_ms')),fmt(x.get('embed_growth')),x.get('cost_group') or '未测',link(x.get('source_record',''))] for x in cost])
 tables+='\n多数方法起点为1024行、终点65536行；Shehab从2048行起，1024行容量不足。增长倍数分母见cost_summary.csv。当前7项无正式规模测量，不能借其他方法耗时填补。注册/检测的核心时间不包含全部读取、初始化、训练、传输和持久化开销；cost_profiles.csv保留初始化和已测辅助成本。\n\n'
 tables+='## 6. 22个数据集的候选范围\n\n以下为中档假设容差下的已有输入筛选；核验场景不强制指定消息，消息场景要求64位完整恢复。F1下降≤0.1个百分点，RMSE相对增加≤1%，MHW成员变化≤0.1%，DHW变化RMSE≤0.01℃·周，坡度变化RMSE≤0.5°。不同任务单位不可合并总分。这些是示例要求，不是领域可用标准。\n\n'
 tables+=mdtable(['数据集','需求','满足数值条件的候选数','条件组数','未带已有正确性问题的候选'],[[x['dataset']+' '+x['name'],'核验' if x['goal']=='native_verification' else '64位消息',x['observed_candidates'],x['comparison_groups'],'、'.join(json.loads(x['without_known_correctness_concern'])) or '无'] for x in short])
 tables+='\n候选名字的并列不表示同组；组内名单、失配原因和全部未评价格见[scenario_candidates.csv](../reports/rp1_selection_guide_v2/scenario_candidates.csv)。对仅一个方法的组不宣称其战胜其他方法。\n'
 tables+='\n## 7. 历史检查未全部通过的含义\n\n本版用原记录detection_checks_pass区分待核查候选，不将不同历史协议的检查结果当成统一错误率。检查未通过可能来自未加水印输入被接受、其他内容被接受、条件误接受上界未满足原要求，或者某些指纹实现未完整恢复消息等。最后一种与“只需核验”场景不完全相同，因此不能把这些标记全部称为已证实的误检测。逐份记录的historical_checks字段保留具体依据，便于进一步区分；本轮未新增负例。\n'
 (ROOT/'docs/RP1_All_Method_Function_Audit_v2.md').write_text(tables)

 guide='''# RP1 水印方法选择指南 v2

日期：2026-11-01。阅读对象：需要给现有数值表、数值序列或数值网格增加水印，或进行零水印注册核验的使用者。

**本指南回答：给定功能、数据约束、接收端信息和数据用途，已有实验支持哪些候选，各有什么代价与反例。它不提供脱离条件的全方法排名，也不保证对新数据成功。**

完整40项功能、来源、成本和22个数据集候选范围见[全方法功能与实验依据表](RP1_All_Method_Function_Audit_v2.md)。第一版独立验证保留于[验证报告](RP1_Selection_Guide_Validation_v1.md)，第二版不回改其预测和反例。

## 1. 先明确核验目标，不把AK排除在检测方法之外

AK依据密钥和记录标识确定标记位置与预期比特，读取数据中的标记位并比较，达到阈值就完成水印检测。它不需要完整恢复一段额外指定的64位消息。Li2005原文则明确以支持任意比特串为对AK的扩展。两者都能检测水印；差别在是否承载独立指定消息。[AK原文，3.3节、图3](https://www.vldb.org/conf/2002/S05P03.pdf)；[Li2005原文摘要](../baselines_paper/Fingerprinting%20Relational%20Databases%20Schemes%20and%20Specialties.pdf)。

| 用户要求 | 对方法的要求 | 本指南使用的结果 |
|---|---|---|
| 根据持有的凭据核验水印 | 有对应检测器和已冻结判定规则；原始信息要求可满足 | 原生分数、阈值及判定；仅同检测器协议解释分数 |
| 恢复指定编号或二值图案 | 另需支持指定消息，消息长度、编码和误码要求匹配 | 消息BER；完整恢复才要求BER=0 |
| 标识接收者 | 另需接收者编码和身份区分机制 | 不能用普通消息提取结果替代多人追踪或抗合谋证据 |
| 发布数值不能改变 | 使用不修改输入的零水印方案，接受外部登记信息 | 输入不变、原值核验、内容区分、证书及特征碰撞 |
| 保持数据用途 | 指定模型/计算、评分范围和容差 | 下游任务、统计量及科学计算的实际变化 |

这是一组可以组合的需求，不是相互排斥的方法分类。历史字段information_bits=0只表示没有独立消息接口，不代表“不能检测”或“零水印”。比特图案作为消息的关系数据方法仍属于数值数据水印。

当前查询的“完整消息”条件检查信息位数、BER、字段预算和用途变化，同时显示原生核验结果；BER=0本身不替代完整身份认证协议。若用户同时要求原生核验通过，应再检查native_accept_all，不将消息恢复自动等同于可信所有权证明。

## 2. 选择步骤

1. **先按不可妥协条件筛选。** 数据是否允许修改；接收端能否取得原始数据、原始统计量、稳定ID、位置对应或共享模型；是否明确要求指定消息。
2. **查看同输入下的核验和用途结果。** 保留字段/预算检查。任务容差未给定时列出变化和多个假设要求，不自行断言可用。
3. **在相同条件组内比较代价。** 数值扰动与用途变化形成候选集合；有额外辅助信息的方法分开。原生分数不跨方法排序；消息量/编码冗余继续显示。
4. **按实际后续操作查看鲁棒性。** 仅使用相同攻击定义和接收条件的结果。攻击前未满足规则的配置保留为失败记录，不伪造攻击曲线。
5. **核对成本是否属于同一规模与配置。** 未测时间、原始数据存储、共享模型或辅助信息不按零计算。独立成本结果用于评估代价，不能直接拼接成一个“全部条件都满足”的推荐。
6. **在新输入上核验最终成品。** 已有候选是试用范围，最终是否符合要求以保存后数据和所需任务结果为准。

本版提供的是“候选＋代价＋反例”。数值条件满足但历史检查未全部通过的配置单列为待核查候选。这包括误接受问题，也包括某些协议要求完整指纹消息却未满足的情况，不能全部解释成误检测。具体依据见[核查附录](RP1_All_Method_Function_Audit_v2.md#7-历史检查未全部通过的含义)，不新增负例实验。

## 3. 实验一如何影响选择

### 3.1 功能与信息要求

| 方法或方法组 | 使用时需要注意的条件 | 对选择的影响 |
|---|---|---|
| AK | 密钥模式检测；当前依赖稳定ID；不要求指定消息 | 所有权核验候选范围应包含AK；不能因没有消息BER排除 |
| B2Mark | 论文有买方追踪；当前只实现数值检测，且使用ID派生坐标 | 不能据当前实现推荐完整买方追踪或继承原文全部无主键性质 |
| PKF | 原文是无主键统计检测；当前使用同字段配对分块 | 不把当前配对限制写成原论文限制；未知重排表现不作保证 |
| WATERMILL、Li2005 | 当前分别为配对消息核心、64位指纹核心 | 尚不足以承诺完整抗合谋追踪服务 |
| Medical-CP、ECGMetadata、Huang2009 | 分别需要原值等价信息、原始幅值统计、4个原始中心向量 | 与完全不访问原始信息的方法分组；辅助文件非空不是唯一成本 |
| DEM-DCT、TabularMark | 检测需要对齐原始数据 | 接收端没有原始数据时不能选择当前实现 |
| HGW、NSHGW、GAHSW、SDHSW、Farfoura | 原论文含可逆机制，但统一预算处理后未系统验证原值恢复 | 不把“论文可逆”当作当前成品可无损还原的保证 |
| SelfID、ST-Mark | 当前使用公开标识或参考信息 | 可讨论来源标识/参考核验，不能冒充秘密凭据所有权协议 |
| Energy-frequency-NN | 需要共享模型与预处理 | 推理耗时不代表训练与模型共享总成本 |

### 3.2 已有数据为什么会改变候选

在Forest主任务历史配置中，AK的平均标记位不匹配比例为26.1719%，但所有保存凭据仍通过其冻结检测规则。这是“标记位匹配统计允许部分损坏”的实例；它不是任意64位消息BER，不能与QIM的消息BER直接排名。该配置还带有历史正确性问题，检测通过不等于已解决所有核验风险。

同一批Forest结果中，QIM的平均消息BER为0.5208%，最大为1.5625%，满足原核验规则，但不满足“所有凭据完整恢复64位消息”。因此用户是否需要完整消息，确实会改变选择。

以上两例来自[原始记录核对表](../reports/rp1_selection_guide_v2/native_verification_records.csv)，不是第一版新输入验证的QIM/2参数结果，不能混用。

### 3.3 成本不是越低越好，还要看处理范围

在Forest的65,536行成本实验中，HGW核心嵌入约42.69ms、检测约32.82ms；NSHGW约5547.90ms和76.92ms。两者都处理64信息位，但原生处理范围与辅助信息不同。HGW有16,384数值位置上限，不能据耗时增长较慢宣称其对全部输入的计算复杂度更优。

AK从1,024行到65,536行，嵌入耗时增长约63.00倍，检测约66.03倍；ATBaM约60.82倍和62.61倍。Gort在最大规模约4914.74ms/4050.68ms，增长约62.45倍/61.47倍。它们反映当前实现的规模代价，不是跨功能的统一优劣次序。

完整33项已测方法及7项未测方法见[全方法成本表](RP1_All_Method_Function_Audit_v2.md#5-全方法成本表)。有失真与零水印、消息量及原始信息访问不同的组分别报告。成本实验中检测阈值沿用历史阈值，未针对每个规模重新校准，不能凭计时实验推断该规模下的核验可靠性。

## 4. 实验二如何影响选择

### 4.1 主任务容差示例

| 场景 | 示例要求 | 已有结果支持的判断 |
|---|---|---|
| Hydraulic固定分类模型 | F1下降不超过0.1个百分点 | HGW、AK当前配置的F1下降为0；QIM虽BER=0，最坏F1下降约5.8721个百分点，应排除这个QIM配置；不排除其他QIM参数 |
| OISST事件计算 | MHW成员变化不超过0.1% | AK当前最坏变化约0.23635%，核验通过也未满足此用途要求；HGW/NSHGW等可继续比较 |
| Forest核验、不要求完整指定消息 | F1下降不超过0.1个百分点，不提供原始信息，要求秘密凭据 | 查询返回13个已观测候选，分属2组；含已有正确性问题的项单列，不作为可靠性保证 |
| Forest完整64位消息 | 同上，另要求BER=0 | 当前主任务配置中，仅Gort与ATBaM在无需原始信息的范围内满足所设要求；这是该批配置结果，不是其他方法永远不适用 |

F1容差以百分点计；RMSE容差以相对增加百分比计；事件和坡度保持本来的单位。允许性能改善不代表预测标签完全不变，更不把偶然改善解释为水印提升了模型。

### 4.2 科学计算不能被任务分数代替

本版关联已有科学指标明细，同时标注是否来自完全相同的嵌入记录。相同数据集名称不足以合并结果；不同区域、时间段、模型和评分位置分别保留。

- OISST：同时查看MHW成员、类别和DHW变化，单独的成员保持不证明累计量保持。
- PTB-XL、HAR、Gas等：分类指标之外查看波形、差分、通道关系或特征响应；标签未变不能替代这些指标。
- PDEBench、DEM、CAMELS等：按已有重建、地形、连续事件的单位和评分位置解释变化，不能由全局NRMSE替代。
- RNA-Seq、Household Power、Concrete、Beijing Air等：复用已经定义的表达结构、累计量、响应关系或时间指标，不把未验证的领域阈值作为“可用”标准。

[科学指标索引](../reports/rp1_selection_guide_v2/scientific_evidence_index.csv)保留实际数值与原有范围，[补充用途索引](../reports/rp1_selection_guide_v2/supplementary_use_index.csv)保留重新训练、聚类、异常检测及其他独立评价。未确认同一成品的科学指标不继承主任务BER。需要这些指标作为硬要求时，必须逐项对应；查询不会默认为满足。

## 5. 实验三如何影响选择

### 5.1 AK已经有鲁棒性结果，不因缺少消息BER而删除

本轮从已有Forest重复攻击记录恢复AK的原生检测曲线：同一份512行水印成品、一组攻击前合格凭据、5类攻击、5档强度、每档30个攻击随机种子，共750条已存记录。无新增嵌入或攻击。

图中纵轴为AK原生检测分数，虚线为冻结阈值2.2981；阴影为已有随机攻击结果的10%—90%分位范围，不是置信区间。分数只用于解释AK，不与其他方法原生分数比较。

![AK原生检测曲线](../reports/rp1_selection_guide_v2/ak_native_robustness.png)

'''
 guide+=mdtable(['操作','50%强度平均分数','90%强度平均分数','90%时超过阈值的比例'],[[a,fmt(next(x['native_score_mean'] for x in native if x['method']=='AK' and x['attack']==a and x['level']=='50')),fmt(next(x['native_score_mean'] for x in native if x['method']=='AK' and x['attack']==a and x['level']=='90')),fmt(next(x['positive_detection_percent'] for x in native if x['method']=='AK' and x['attack']==a and x['level']=='90'))+'%'] for a in ['delete','update','replace','zero']])
 guide+='''
删除保留剩余记录ID；更新用真实开发集记录的可修改数值替换、保留原ID；替换连同ID和标签替换为开发记录；置零将选中记录的10个可修改数值字段设零。强度按原始记录数计。复合攻击的比例组合另见原协议，不与上述单类攻击百分比混同。

这些是**条件于攻击前合格凭据和固定输入**的结果。AK另外两组凭据没有进入这批重复攻击，不能将表中的百分比当作任意新数据成功率。B2Mark、PKF、TabularMark、MomentCorr没有进入这批合格重复攻击集合，原因不能简写成“BER不适用所以无需鲁棒性”。

### 5.2 参数选择继续保留用途和攻击的联合条件

第一版独立验证发现：Forest保持结构或重排行时，推荐ATBaM/1的其中一份新输入有1位错误；QIM/2在该小范围反而更可靠。重写ID时QIM/2表现较好，但这个结论不能转移到记录重排。OISST中HGW/A的两个新输入保持MHW成员，DHW变化RMSE约0.00020025与0.00032612℃·周。

这些反例继续保留：[第一版独立验证](RP1_Selection_Guide_Validation_v1.md)。[代表参数攻击结果](../reports/rp1_metrics_presentation_v2/representative_attacks.csv)中的参数、验证输入、攻击和F1变化一起读取；不能把默认参数的计时或另一批攻击结果拼进来。

## 6. 数据不允许修改时的独立选择

| 目标 | 候选范围 | 选择限制 |
|---|---|---|
| 检查登记内容是否变化 | Camara2014、KhanHusain2013、DCT2018、BC2009-int64 | 分别核对矩阵/频数/DCT符号/最高位特征；存在碰撞，不能保证任意单元改动都被发现 |
| 核验来源或外部水印消息 | CuiXu2020、Zhao2024-RSD | 外部消息不是数据内嵌容量；内容区分、证书大小和证书包含的原值信息必须一起看 |

BC2009-int64在8个数据集的编码退化仍保留，不因原值匹配就恢复为可推荐配置。Zhao的证书含接近原数值的字符序列，不满足“接收端不得接触原始信息”时不能选择。零水印不新增鲁棒性实验；输入不变也不意味着完整性或来源核验天然可靠。完整132个登记组合见[零水印场景表](../reports/rp1_selection_guide_v2/zero_scenarios.csv)。

## 7. 如何直接查询已有结果

```bash
.venv/bin/python scripts/rp1/select_watermark_v2.py \\
  --request configs/rp1/selection_guide_v2/examples/forest_native.json
```

示例包括Forest核验、完整64位消息、OISST事件、Hydraulic任务、两类零水印，以及要求成本的情况。输出包括全部方法的候选/排除/证据不足原因、比较组、核验要求、任务变化、辅助信息和来源。带历史正确性问题的候选与其他候选分别输出。

查询覆盖全部22个数据集的已登记结果，但不等于每个方法都已在所有数据集上评价。成本、攻击或科学指标未与所选成品匹配时返回证据不足，不能默认满足。零水印只输出分目标证据，不凭原值匹配自动推荐。

## 8. 本版得到什么，仍缺什么

'''
 guide+=f"本版完成40项实现功能核查、880个登记组合的状态整理、639个主任务组合的1,917份核验记录核对；汇总33项方法的231个成本配置（230个完成）、14项方法的21,900条已有重复攻击记录。恢复AK的750条原生攻击检测记录，无新增嵌入、解码、训练或攻击。\n\n"
 guide+='''在中档假设用途要求下，341个组合满足核验、约束和主任务数值条件，其中242个没有上述历史正确性问题，99个仍带问题。要求64位完整消息时为221个。两集合并非严格包含：消息量不同、声明校验规则不同都会改变筛选。仅比较总数不能证明某功能更好或指南更准确。

**本版已改进方法选择的范围和解释，但尚未证明全方法第二版指南优于简单策略。** 当前筛选使用已有结果评价同一批输入，是回顾性分析。第一版两数据集的独立验证不能被扩写成第二版全部40方法、22数据集的泛化证据。

接下来优先补会改变具体选择的证据：

1. 对已经选定的场景，固定候选及规则，用未参与规则制定的输入检验“固定方法”“只选低扰动”“先核验再选低扰动”和本指南；拒绝推荐、历史正确性问题及未覆盖输入一起报告。
2. 若目标是完整消息，优先验证ATBaM消息分组覆盖与预算可行性检查能否提前发现已知反例；这只改进候选预检，不回改第一版结果。
3. 若成本是硬条件，只对入选配置在共同输入规模下补计时；若后续操作是硬条件，只补对应Forest操作和参数。其余7项成本覆盖不是必须先补完才能使用指南。
4. 具体科学场景需要多个输出同时保持时，先补齐同成品指标对应，优先读取现有成品计算；不为增加表格行数重做嵌入。

没有新增数据集、没有扩大方法数，也没有将查询评价重新纳入主实验。所有数值可由本轮脚本从保存结果复算。
'''
 (ROOT/'docs/RP1_Watermark_Selection_Guide_v2.md').write_text(guide)
 # Standard static scientific plot; no smoothing or monotonic fitting.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(8,4.5))
 for a in ['delete','update','replace','zero']:
  rr=sorted([x for x in native if x['method']=='AK' and x['attack']==a],key=lambda x:float(x['level']))
  xx=[float(x['level']) for x in rr];yy=[float(x['native_score_mean']) for x in rr]
  line=ax.plot(xx,yy,'o-',label=a)[0];ax.fill_between(xx,[float(x['native_score_q10']) for x in rr],[float(x['native_score_q90']) for x in rr],color=line.get_color(),alpha=.10)
 ax.axhline(2.29809703885628,color='black',ls='--',label='Frozen threshold')
 ax.set(xlabel='Attack strength (% of original records)',ylabel='AK native detection score',xticks=[10,30,50,70,90])
 ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
 fig.savefig(R/'ak_native_robustness.png',dpi=170);fig.savefig(R/'ak_native_robustness.pdf');plt.close(fig)
 (R/'README.md').write_text('''# 第二版选择指南结果\n\n- [直接阅读指南](../../docs/RP1_Watermark_Selection_Guide_v2.md)\n- [40方法功能、来源、成本及22数据集表](../../docs/RP1_All_Method_Function_Audit_v2.md)\n- `all_method_dataset_evidence.csv`：880组合状态，保留未知与失败。\n- `native_verification_records.csv`：1,917份保存记录的分数、阈值和消息指标；AK标记位不匹配率不是消息BER。\n- `scenario_candidates.csv`：两种需求、三档示例容差；回顾性筛选，不是独立验证。\n- `cost_profiles.csv` / `cost_summary.csv`：231项独立规模配置；未跨配置拼接。\n- `robustness_native.csv`：14方法300个已有攻击点，含AK原生分数；条件于原攻击前筛选。\n- `scientific_evidence_index.csv` / `supplementary_use_index.csv`：已有科学及补充任务结果，不自动继承主任务水印结果。\n- `zero_scenarios.csv`：132组合零水印目标与已有核验记录。\n- `source_manifest.json`：所读输入的SHA256；`verification.json`为复核记录。\n\n复算：`.venv/bin/python scripts/rp1/selection_guide_v2.py`；文档与绘图使用已有matplotlib环境：`MPLCONFIGDIR=/tmp/rp1_selection_v2_mpl /home/gaoyutao/miniconda3/envs/llm/bin/python scripts/rp1/selection_guide_v2_report.py`；最后执行`.venv/bin/python scripts/rp1/verify_selection_guide_v2.py`。三个脚本均不新增嵌入、检测、训练或攻击。\n''')
 print('wrote guide, audit, figures')
if __name__=='__main__':build()
