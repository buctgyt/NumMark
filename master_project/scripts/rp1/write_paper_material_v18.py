"""Paper argument map, scoped boundaries, and structured follow-up documents."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_paper_evidence_v18'
def rows(p):return list(csv.DictReader(p.open()))
def writecsv(name,rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def md(headers,rr):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
        ['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rr])
claims=[
dict(id='C1',role='评价框架，放方法部分',wording='按数据、用途和功能/信息条件，联结同成品检测与科学结果，报告满足、失败与依据不足。',
 evidence='tables/T1_method_scope.csv;tables/T2_all23_observed.csv;tables/S3_all_conditions.csv',
 reasoning='同一方法对不同用途可有不同判断；单一检出率或误差量不能替代已登记联合要求。',
 counterargument='把不同功能、载荷或信息访问的方法混排会制造虚假优劣。',
 response='公开功能分组、固定消息、Original和标签依赖、实际成本与预算；不发布跨组总分。',
 bounds='研究场景判定，不是已证明最优评价框架或业务标准。',gaps='G3;G6',section='Methods: conditional evaluation protocol'),
dict(id='C2',role='实证结果1',wording='在已测日输入与配置下，AK、NSHGW、SDHSW同时存在保持案例和重复反例；HGW此配置未满足所列严格保持要求。',
 evidence='tables/T2_all23_observed.csv;tables/T2b_repeats.csv;figures/F1_conditional_repeats.pdf',
 reasoning='全23方法小规模测试给覆盖；4方法每年30次补充重复揭示条件稳定性及原6/6推断的局限。',
 counterargument='重复仅改变密钥/消息，不能代表更多真实输入或模型训练种子。',
 response='每年分别给n和原置信区间；不将新旧重复合并，不因预算不同推总体排名。',
 bounds='条件于已测输入、配置、任务定义、原生保存精度；不是算法普遍不可用。',gaps='G4',section='Results 1: observed suitability and repetition'),
dict(id='C3',role='实证结果2',wording='小幅数值修改可通过事件阈值和84日累积入口改变科学状态；影响取决于时间位置。',
 evidence='cases/full_context_timelines.csv;cases/all96_controls.csv;cases/key_dates.csv;figures/F2_complete_window_cases.pdf',
 reasoning='真实保存成品和恢复/平移对照连接点修改、完整窗口与状态；同时呈现保持和局部修复不足。',
 counterargument='一个点的跨阈值不能解释整个成品的全部影响，平移后检测失效不能当新有效水印。',
 response='只作机制案例；DHW为多日修改合成；展示恢复后其他位置仍新增变化和未改变样本。',
 bounds='已有局部机制与固定输入反事实，不证明生态损害或所有0.01℃扰动有害。',gaps='G4',section='Results 2: threshold and temporal mechanisms'),
dict(id='C4',role='实证结果3',wording='固定重建的输出变化随已测配置/观测/评分条件而异；小输出差异仍不能补偿检测失败。',
 evidence='tables/T3_reconstruction.csv;tables/S2_reconstruction_tolerance.csv;supplement_preflight.json',
 reasoning='并列输出RMS、共同参照RMSE变化、检测/输入结果及评分支持；PKF例说明必要条件不同。',
 counterargument='评分支持和面积权重不同，不能把差异全归因于模型或掩膜。',
 response='仅陈述条件结果；27格点共同隐藏交集不是全海域证据；更强归因另安排G2。',
 bounds='固定模型重建；非ENSO或MHW预报，不使用无来源业务容差。',gaps='G2;G3;G4',section='Results 3: fixed reconstruction response'),
dict(id='C5',role='实证结果4',wording='生成科学距离包含有限表波动；部分固定配置相对同一独立参照仍有额外分布差异。',
 evidence='tables/T4_generation.csv;tables/S4_generational_sample_size.csv;../../results/rp1_generation_controls_v17/figures/mhw_controls.pdf',
 reasoning='U/M/C配对和子表敏感性区分比较对象；两类距离、检测失败与生成器质量并列。',
 counterargument='非负距离可能仅反映有限样本；单训练种子不能代表方法总体；区间跨0不是等价。',
 response='主量为D(M,C)-D(U,C)，保留原D(U,M)；逐项区间不作多配置同时保证；生成器质量独立解释。',
 bounds='固定模型/日历/4地点，原生512或128行；无科学等价或跨领域结论。',gaps='G1;G4;G6',section='Results 4: generated distribution controls'),
dict(id='C6',role='覆盖事实，放实验范围和局限',wording='33项文献候选中23观测方法进入主比较，4生成与TIN独立；5项仍待核心机制依据。',
 evidence='tables/S5_literature33.csv;tables/T1_method_scope.csv',
 reasoning='实现状态、比较身份和检测/科学通过状态不同，数量不能替代覆盖论证。',
 counterargument='33不是穷尽性样本，合理适配与原论文有差异。',
 response='公开来源/适配差异，不以占位实现计数，不把原论文完美复现作为机械门槛。',
 bounds='不称33种完成baseline，不以数量证明学术新颖性或跨领域覆盖。',gaps='G5;G6',section='Experiment scope and limitations')]
writecsv('claim_evidence.csv',claims)
boundaries=[
dict(id='B1',dimension='数据范围',supported='已测日OISST v2.1、周OI.v2与规则网格/完整序列',conditional='时间/空间坐标、单位、原生精度、缺测与参考均固定',not_supported='跨领域或任意数值结构通用',evidence='tables/T1_method_scope.csv;tables/S3_all_conditions.csv',gap='G6'),
dict(id='B2',dimension='任务范围',supported='日MHW成员/类别、DHW状态/连续量、周固定重建',conditional='不同保持要求单独判定；类别改变不自动等于严重损害',not_supported='ENSO指数预测或MHW未来预报已验证',evidence='tables/T2_all23_observed.csv;tables/T3_reconstruction.csv',gap='G6'),
dict(id='B3',dimension='检测与载荷',supported='登记存在性/可变消息/固定消息/身份选择各自结果',conditional='Physics固定100位不等于100自由信息位；TableMark16/15身份约4/3.907选择比特',not_supported='正例检出等于声明者可靠区分，或不同功能可混排',evidence='tables/T1_method_scope.csv;tables/T4_generation.csv',gap='G4'),
dict(id='B4',dimension='信息访问与预算',supported='Original、等价辅助信息、任务标签及共享模型分组',conditional='B1/B2/B3是RMS和最大扰动上限，不是完全相等实际失真；实际成本缺失显式保留',not_supported='越小预算即所有用途更优，或辅助信息缺失按0计',evidence='tables/S3_all_conditions.csv',gap='G3'),
dict(id='B5',dimension='重复与统计单位',supported='每年30次指定配置重复、生成表三元组与固定身份内重复',conditional='输入、训练种子、生成表、地点不能互当独立重复；逐项区间',not_supported='零失败概率为0，跨年份或多配置同时保证',evidence='tables/T2b_repeats.csv;tables/T4_generation.csv',gap='G4'),
dict(id='B6',dimension='机制解释',supported='完整窗口阈值/累积/时间位置案例及保持反例',conditional='恢复干预和时移是机制对照；所有96项对照保留',not_supported='新科学保护算法或生态因果损害结论',evidence='cases/all96_controls.csv;cases/full_context_timelines.csv',gap='G4'),
dict(id='B7',dimension='生成质量',supported='同一独立参照下的额外距离及表大小敏感性',conditional='自然波动、科学保持和生成器偏差分别报告',not_supported='区间跨0即等价，或生成数据可替代真实数据',evidence='tables/T4_generation.csv;tables/S4_generational_sample_size.csv',gap='G1;G4'),
dict(id='B8',dimension='重建比较',supported='原评分支持下的连续变化及假设容差',conditional='共同隐藏交集仅27格点；输出变化与RMSE变化不是同一量',not_supported='模型优劣排序、纯掩膜归因或业务阈值认证',evidence='tables/T3_reconstruction.csv;supplement_preflight.json',gap='G2'),
dict(id='B9',dimension='业务/部署与方法覆盖',supported='研究场景条件结论；23+4+1+5范围登记',conditional='失败与未实现均保留；用户未提供业务需求不阻塞研究',not_supported='部署后攻击鲁棒性、33方法完成或实际业务通用可用',evidence='tables/S5_literature33.csv',gap='G5;G6')]
writecsv('tables/T5_applicability_boundaries.csv',boundaries)
(OUT/'claim_evidence.md').write_text('# 六条主张的论文分工与证据\n\n'+md(['编号／位置','可写结论','主要反论点','限定与回应','后续'],[[r['id']+'／'+r['role'],r['wording'],r['counterargument'],r['response'],r['gaps']] for r in claims])+'\n\nC1是方法框架，C6是覆盖事实；二者不因单独编号而成为独立实证发现。C2—C5组成四节结果。所有主张须与适配身份和已测条件同时呈现。\n')
(OUT/'tables/T5_applicability_boundaries.md').write_text('# T5 适用边界\n\n'+md(['维度','已有支持','条件','不支持的外推','补充项'],[[r['dimension'],r['supported'],r['conditional'],r['not_supported'],r['gap']] for r in boundaries])+'\n')
scope=rows(OUT/'tables/T1_method_scope.csv')
(OUT/'tables/T1_method_scope.md').write_text('# T1 功能、信息访问和成本\n\n'+md(['方法','功能/访问组','登记位数','Original','等价辅助信息','标签知情','日辅助字节范围','周辅助字节范围'],[[r['method'],r['comparison_group'],r['information_bits'],r['Original_required'],r['Original_equivalent_side'],r['label_informed'],r['daily_side_bytes_min']+'—'+r['daily_side_bytes_max'],r['weekly_side_bytes_min']+'—'+r['weekly_side_bytes_max']] for r in scope])+'\n\nPhysics固定100位是一个受支持固定消息，不是100位自由选择容量；0位表示存在性功能。模型文件与Original成本见CSV原列和S3，不能只用表中辅助字节衡量总成本。适配方法完整实现ID保存在CSV，简称只用于显示。\n')
plan=json.loads((OUT/'supplement_plan.json').read_text())
parts=['# 按证据缺口安排的补充验证\n','状态：计划与输入预检；本轮未运行这些补充实验。现有C1—C6按限定表述即可组织论文，不以未取得业务阈值为整体阻塞。\n',
md(['项','优先级','主张','触发条件','状态'],[[r['id'],r['priority'],r['claims'],r['trigger'],r['status']] for r in plan['plans']])]
for r in plan['plans']:
    parts+=['\n## '+r['id']+'：'+r['question']+'\n']+[f"- **{name}：**{r[key]}" for key,name in [('trigger','何时需要'),('design','设计'),('primary','主指标'),('controls','对照与混杂'),('sample_rule','样本与计数'),('inputs','可用输入'),('outputs','预期产出'),('stopping','停止规则'),('resource','计算资源'),('requirement_source','判定依据'),('user_confirmation','需确认范围')]]
parts+=['\n共同隐藏格点预检：三掩膜交集27，随机11/23交集1720，两随机掩膜与Nino3.4块交集分别108和112。仅检查输入集合，尚未计算共同支持上的输出结果。第一批建议G1与G2；G3为来源补齐，无法补齐时保留不足；G4/G6只在确实扩大论文主张时启动。\n']
(OUT/'supplement_plan.md').write_text('\n'.join(parts))
preserved=[r for r in rows(ROOT/'results/rp1_boundary_validation_v14/all_trials.csv') if r['batch']=='v13' and r['dataset']=='daily_2024' and r['point']=='nshgw_0' and r['repeat']=='0'][0]
writecsv('cases/preserved_case.csv',[dict(preserved,selection='Fixed earliest2024 NSHGW repeat,not method-level frequency evidence')])
(OUT/'cases/README.md').write_text("""# 机制案例与保持案例

以下案例来自既有成品。数值复算使用2023—2025连续1096日，评分2024；图中窗口只在计算后裁剪。原MHW/DHW变化位置已与保存的科学变化数组逐位置核对。本轮没有新嵌入、训练或检测。

## K1：小修改跨过MHW阈值

HGW 2024 r000，格点598（南纬17.625°，东经146.625°），2024-01-02：29.57999934→29.58999934℃，固定阈值29.58080579℃，完整事件成员由0变1。恢复全部189处逐点阈值跨越后，该成品239处MHW成员变化降至0，仍检出水印。DHW4/8变化252/314却仍存在，说明一种任务的修复不自动保证另一种任务。

## K2：DHW入口与完整84日累积

同成品格点650（南纬16.625°，东经146.875°），2024-01-08海温29.52999934→29.53999934℃，跨过MMM+1=29.53001104℃，有效热量项增加约1.00998830℃。2月5日DHW由3.96996155变为4.13424559℃·周，2月25日由7.87564238变为8.06421214℃·周。

后两个差值是84日内多次修改的累积结果，不能全部归因于1月8日单点。恢复原改变输出所依赖的窗口后，这两个日期回到Original；整份成品却仍有另一处DHW8变化（DHW4为0、DHW8为1）。保留这一反例，不把局部恢复写成全局科学保持。

## K3：数值扰动统计相同，时间位置不同

同一HGW来源成品的±91日平移严格保持每格点有符号扰动分布、RMS、最大幅度和修改数量。原MHW变化239，−91日对照为69，+91日为161；DHW4/8原252/314，对照分别284/298和10/19。两份移动后水印均未检出，只能用于机制解释，不能进入有效baseline排名。完整96项均见[对照表](all96_controls.csv)。

## K4：保持案例也必须按用途解释

NSHGW 2024 r000（64登记信息位）检测／负例／输入条件满足，MHW成员与DHW4/8均不变，输入RMS约0.000279℃、最大变化约0.01℃，成品相关辅助信息3584字节。该成品却有1处MHW类别变化。它支持“指定成员／状态用途保持”，不支持“全部科学结果完全不变”。新重复已发现更多反例，不能从该案例估计方法成功率。来源见[preserved_case.csv](preserved_case.csv)。

## 选择、反例与图表

K1/K2沿用v14已登记的同一HGW真实案例点；K3保留该成品全部四种干预；K4固定使用2024 NSHGW最早重复。均为解释性个案，选择发生在看到旧结果之后，不作随机样本或先验发现声明。

[关键日期](key_dates.csv)、[完整时间序列](full_context_timelines.csv)、[完整事件目录](full_context_events.json)、[全部23方法138份阈值追踪](all23_threshold_trace.csv)共同支撑案例。

![完整窗口机制图](../figures/F2_complete_window_cases.png)

图F2：A/B显示MHW阈值与完整事件成员；C/D显示有效热量入口与84日累积。蓝色背景是2月5日的完整84日输入窗口。恢复对照不是新增算法，也不证明生态损害。
""")
(OUT/'figure_captions.md').write_text("""# 图注与复用身份

**F1：固定输入条件下的用途保持及重复反例。** 每方法每年30次新密钥／消息重复，旧v13各3次不合并。横轴为同时满足检测、登记负例拒绝、输入约束及指定科学保持的比例；误差线沿用逐项95% Clopper–Pearson区间。AK只有存在性功能，NSHGW/SDHSW/HGW为64登记信息位；前三者B1、HGW为B2，辅助信息不同，不作总体排名。图文件：[PNG](figures/F1_conditional_repeats.png)、[PDF](figures/F1_conditional_repeats.pdf)。

**F2：同一HGW成品的阈值、累积窗口与恢复对照。** 详见[案例说明](cases/README.md)，所有计算使用2023—2025完整上下文。DHW后续变化由窗口内多日修改共同产生，不能归于一个入口点。图文件：[PNG](figures/F2_complete_window_cases.png)、[PDF](figures/F2_complete_window_cases.pdf)。

**F3：生成数据相对独立未标记参照的距离。** 直接复用[v17 PNG](../../results/rp1_generation_controls_v17/figures/mhw_controls.png)／[PDF](../../results/rp1_generation_controls_v17/figures/mhw_controls.pdf)，不计新增实验。图中为先前展示配置的两个热带地点；完整72条用途分组在T4。D(M,C)−D(U,C)的逐项配对区间非因果分解、非同时保证、非等价检验。TimeWak每联合表128行、其他方法512行，检测功能不同，不据图排总体优劣。

所有图表的英文标签用于排版；研究正文采用中文。目标会议/期刊未指定，当前不宣称满足特定投稿版式或审稿标准。
""")
(OUT/'table_notes.md').write_text("""# 论文表格安排与表注

| 表 | 论文位置 | 回答的问题 | 关键表注 |
|---|---|---|---|
| [T1](tables/T1_method_scope.md) | 实验设置 | 比较对象及信息条件是否清楚？ | 完整23种，适配ID在CSV；固定消息、任意载荷、存在性分开，模型/Original成本另列 |
| [T2](tables/T2_all23_observed.md) | 结果1 | 全部23种在规定科学用途下如何？ | 138日测试成品和81周测试成品分别计数；周联合门槛不等于科学用途通过 |
| [T2b](tables/T2b_repeats.csv) | 结果1/F1 | 更多随机重复是否改变结论？ | 8行，每行30次，按年份/配置分别给区间；仅4种增加重复，不能说其余19种已同等验证 |
| [T3](tables/T3_reconstruction.csv) | 结果3 | 固定重建输出如何变化？ | 124分组对应484测试/补充结果；开发528条保留在源1012行中，不进入主结论；科学默认通过线未指定 |
| [T4](tables/T4_generation.csv) | 结果4/F3 | 自然波动与额外差异如何区分？ | 72用途行，36分组；逐地点不增加TimeWak独立检测分母，15身份版是子集 |
| [T5](tables/T5_applicability_boundaries.md) | 讨论 | 哪些结论能写、哪些不能外推？ | 覆盖数据、任务、检测、访问、重复、机制、生成质量、重建和业务范围 |

B1=(全阵列RMS≤0.001℃，最大变化≤0.01℃)，B2=(≤0.01℃，≤0.05℃)，B3=(≤0.05℃，≤0.1℃)。都是研究比较上限，不是科学可接受阈值，不保证实际扰动相同。精确计算与原生精度以v13协议为准。

补充表S1保留日分年46行；S2保留96组重建假设容差；S3保留173组完整信息/预算/成本条件；S4保留180组年度指标子表敏感性；S5保留33项文献状态。缺失字段不能改为0。

检测条件中的“登记负例拒绝”只描述已运行负例，不是所有攻击/声明者的保证。重建输出RMS与相对共同Original参照的RMSE变化分别解释；原评分支持不同，不作纯模型排名。

原v17两处派生说明问题已列入[勘误](errata.csv)：输入依据不足40份=28开发+12测试；5种适配方法的嵌套重复字段漏联结8行。原实验数据、原计数和冻结交付均不改，新表用完整实现ID正确联结。
""")
(OUT/'README.md').write_text("""# RP1论文证据材料 v18

本轮将既有六条主张组织成论文主表、机制案例、适用边界及补充验证计划；没有新增独立科学实验。

从[论文结构、结果表述与下一步](../../docs/RP1_Paper_Results_and_Validation_Plan_v18.0.md)开始。

- [主张—证据—反论点](claim_evidence.md)；[机器表](claim_evidence.csv)。
- [表格安排](table_notes.md)，T1全方法功能、T2全方法用途、T2b重复、T3重建、T4生成、T5适用边界。
- [机制与保持案例](cases/README.md)，含两格点1096日完整上下文及全部96项既有干预。
- [图注与PNG/PDF](figure_captions.md)。
- [补充验证计划](supplement_plan.md)、[机器计划](supplement_plan.json)、[共同支持集预检](supplement_preflight.json)；计划未执行。
- [勘误](errata.csv)、[源文件清单](source_manifest.json)、[计数](summary.json)、[核验](verification.json)、[交付清单](delivery_manifest.json)。

C1为评价框架，C6为覆盖事实，C2—C5为四节实证结果；不自动称六项创新。当前材料未按特定会议格式排版，不代表投稿或跨领域适用性认证。系统工作不在本轮范围内。
""")
print('WROTE argument, boundaries, cases and plan documents')
