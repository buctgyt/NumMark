"""Build research reports from verified v17 tables; no scientific recomputation."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_generation_controls_v17'
def rows(p):return list(csv.DictReader(p.open()))
def fmt(v):return f'{float(v):.3f}'
def md(headers,rs):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
      ['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rs])
def save(p,text):p.write_text(text,encoding='utf-8')
def main():
    data=rows(OUT/'control_summary.csv');sample=rows(OUT/'sample_size_summary.csv')
    chosen={'MUSE':'m4','TableMark':'gap1','TabWak':'clone2','TimeWak':'h8'}
    select=[r for r in data if r['site'] in ['2','3'] and r['setting']==chosen[r['method']] and r['variant']!='restricted15' and r['task']=='MHW_distribution_days']
    tab=md(['配置／地点','n','旧 U–M 距离均值','独立 U–C 均值','独立 M–C 均值','配对额外差异及95%区间'],[
      [f"{r['method']} {r['setting']}／{r['site']}",r['n_tables'],fmt(r['UM_shared_mean']),fmt(r['UU_independent_mean']),fmt(r['MU_independent_mean']),
       f"{fmt(r['excess_mean'])} [{fmt(r['excess_CI95_low'])}, {fmt(r['excess_CI95_high'])}]"] for r in select])
    ss=md(['地点2配置','完整表／子表行数','未标记年度MHW天数W1：完整表→子表','额外差异：完整表→子表'],[
       [m+' '+setting, f"{next(r['rows_per_table'] for r in sample if r['method']==m and r['site']=='2' and r['setting']==setting and r['variant']!='restricted15' and r['metric']=='MHW_days' and r['size']=='full')} / "+
        f"{next(r['rows_per_table'] for r in sample if r['method']==m and r['site']=='2' and r['setting']==setting and r['variant']!='restricted15' and r['metric']=='MHW_days' and r['size']=='quarter')}",
        ' → '.join(fmt(next(r['UU_independent_mean'] for r in sample if r['method']==m and r['site']=='2' and r['setting']==setting and r['variant']!='restricted15' and r['metric']=='MHW_days' and r['size']==size)) for size in ['full','quarter']),
        ' → '.join(fmt(next(r['excess_mean'] for r in sample if r['method']==m and r['site']=='2' and r['setting']==setting and r['variant']!='restricted15' and r['metric']=='MHW_days' and r['size']==size)) for size in ['full','quarter'])]
        for m,setting in chosen.items()])
    report=f"""# 四项生成适配：未标记对照与样本量敏感性 v17

日期：2026-10-20（Asia/Shanghai）。完成用户指定第1项。第3项的全方法结论见[benchmark综合报告](benchmark/report.md)。

**新增4712份未加水印对照，覆盖v16全部4712对既有成品；新增加水印嵌入0次、训练0次。** 结果区分了有限表样本波动和相对独立参照的额外差异。地点2的MUSE m4额外MHW差异接近0但不证明等价；TabWak clone2和TimeWak h8在所展示地点仍有额外差异；TableMark随地点不同。旧检测、用途容差及失败记录均未修改。

## 设计与比较对象

旧未标记表记为U，旧加水印表记为M，新独立未标记表记为C。同一个C同时作为U与M的参照：

- 保留原来的D(U,M)，即旧生成配对下的科学结果差异。
- 新增D(U,C)，刻画同一固定生成器、同样表大小的独立未标记波动。
- 新增D(M,C)，与D(U,C)逐表配对，报告平均差D(M,C)−D(U,C)。

原U、M具有原实验的随机数配对结构；因此不能把D(U,M)−D(U,C)直接当作“扣除噪声后的水印影响”。额外差异为负或区间跨0，都不构成无影响、科学等价或有益的证明。对有符号均值，(M−C)+(C−U)=M−U，新增C没有产生额外的独立M−U均值证据。

[冻结协议](../../configs/rp1/generation_controls_v17/protocol.json)先于新增生成运行保存，[选择清单](selection.json)纳入所有成功和失败对。MUSE2400、TableMark512、TabWak1200、TimeWak600；TimeWak每份表有4地点，总计6512组地点三元组。地点2／3分别位于南纬17.625°东经147.625°、北纬17.875°东经294.125°；仅两热带地点计算DHW。全部480日序列保留2025年评分、84日前序及31日后序，沿用v16固定气候基准、MHW与OISST适配DHW规则。

MUSE／TableMark／TabWak每表512条序列；TimeWak每表128条四变量序列。TableMark的C采用与U相同的固定簇直方图，再独立条件采样，不混入自由混合负例。神经模型各仍只有一个训练种子；新随机生成不是新模型、新真实年份或跨领域验证。

## MHW：自然波动与额外差异同时报告

下表沿用v16展示的m4／gap1／clone2／h8配置，完整36统计分组、72条用途对照均见[完整表](control_summary.csv)，没有按区间是否跨0筛选。单位为天；“MHW分布距离”取年度MHW天数W1与逐日发生比例L1的较大值，**不是某一个事件边界移动天数**。各表先计算配对差值，再取平均和区间。

{tab}

95%区间为1000次配对三元组bootstrap的逐项描述区间；TableMark固定身份登记表，按身份内4次样本重抽。未做多重比较同时保证，未实施等价检验，不据区间机械作科学可用判定。各方法原生表大小和检测功能不同，不据本表排总体名次。

- **MUSE m4地点2／3：**两地MHW额外距离均接近0且区间跨0；当前证据支持“旧距离中存在不可忽略的有限表波动”，不足以断言水印完全无影响。仍保留v16的1天MHW情景0/300，以及生成质量的独立缺口。
- **TabWak clone2地点2／3：**额外MHW距离分别约2.211与1.543天，所报告逐项区间均为正。年度天数W1和逐日发生比例是不同量，不能用前者较小来掩盖后者。地点2的DHW状态额外距离约0.716天，峰值约0.055℃·周；其检测证据不足仍保留。
- **TableMark gap1：**地点2原16身份MHW额外距离约−0.002天、区间跨0；地点3约0.298天，区间[0.180,0.419]。受限15身份是原表子集，不是新样本；地点3相应约0.316天。科学增量较小也不能修复原16身份的未标记误认问题。
- **TimeWak h8：**四地点联合MHW额外距离0.953天，[0.803,1.115]；两热带地点联合DHW状态0.930天，[0.651,1.232]，峰值0.103℃·周，[0.080,0.127]。联合要求先逐表取最大值，仍只有300份表，不把4地点算作1200次独立重复。h16相应为2.786天、2.740天及0.285℃·周；只是两个已测配置的条件差异，不能推广为一般参数规律。见[联合表](TimeWak_joint_controls.csv)。

![MHW distances and paired excess](figures/mhw_controls.png)

## 表大小敏感性

每份原生表同时计算完整样本及随机四分之一行子样本：U/M使用同一行索引，C独立选行；TimeWak四地点共享行索引。以下只比较年度MHW天数W1，不能与上一表的复合MHW距离混用。

{ss}

四个示例中，子表的未标记W1均上升，说明原生行数会影响有限样本距离。TimeWak的128行与其他方法512行不能直接当作相同统计精度。此处是既有表内抽样敏感性，**不是在小表大小下重新生成、嵌入和检测**；TableMark子表也不再保证完整表的固定直方图。完整180条结果见[子表分析](sample_size_summary.csv)。

## 仍需分开的三类证据

1. **科学结果差异：**D(U,M)及以上独立参照差值分别回答配对结果保持与分布比较问题，不互相替换。
2. **生成器自身质量：**沿用[v16质量背景](../rp1_generation_usefulness_v16/quality_context.csv)的40份真实年度记录。MUSE／TableMark／TabWak地点2的日变化RMS约0.063—0.064℃，背景2012—2020年度约0.180—0.257℃、2025约0.150℃；TimeWak h8约0.321℃。气候时期和样本单位不同，这些是诊断线索，不能当作iid真值或接受阈值。新增C不会修复生成器的时间结构偏差。
3. **用途接受要求：**自然波动不是业务容差。v16假设容差、旧联合满足计数原样保留在[576条容差对照](tolerance_controls.csv)。例如TimeWak h8四地点1天／5天MHW情景仍0/300，20天仍300/300；不能因本轮U–C距离较大就宣布旧失败“通过”。

检测功能与成本沿用[v15能力表](../rp1_detection_audit_v15/capabilities.csv)：MUSE／TabWak／TimeWak是密钥模式存在性检测，不支持任意消息恢复；TableMark为16或15登记身份选择，约4或3.907选择比特，非自由16位载荷。模型、归一化、模板及登记表分别登记。新增C用于科学控制，**未作为一轮新的检测误认率试验**。旧阈值、检测失败和误认率上界不变。

## 复核与文件

- 四项[复核汇总](verification.json)：4712组全量记录、6512组地点科学向量与来源联结检查；44份新C重新生成并逐值核对，另44对旧U/M重放科学计算。未重新宣称一轮检测验证。
- 全部新C保存后读回并记录原生数组哈希；保留44份首尾原生C，其余由固定模型、密钥域和清单复算。所有紧凑科学数组保存。
- [测试记录](test_results.txt)5项通过，覆盖参照耦合、均值恒等式、子样本单位、非热带DHW缺省和随机域隔离。
- [14048条逐用途来源](triplet_requirements.csv)、[504条指标分布](metric_distance_summary.csv)、[统计摘要](summary.json)、[交付清单](delivery_manifest.json)。
- 启动时既有系统导航变化触发一次完整性检查中止；随后四个依赖启动因协议尚未生成而退出，均未生成对照。修订仅允许已识别导航差异后再冻结，日志保存在[startup_failures](startup_failures/status.json)。旧科学资产未更改。

下一步优先把生成器时间结构质量与水印增量作为两条独立证据线，按明确要支持的结论选择补充验证。本轮不在测试结果上调整阈值／参数，不自动追加训练或系统开发。
"""
    save(OUT/'report.md',report)
    mains=rows(OUT/'benchmark/main23_summary.csv');rep=rows(ROOT/'results/rp1_boundary_validation_v14/repeat_summary.csv')
    table=md(['方法','比较条件组','v13日MHW／n','v13日DHW4/8／n','v13周检测联合／n','v14补充','已见限制'],[
      [r['method'],r['comparison_group'],f"{r['MHW_member_joint']}/{r['daily_v13_n']}",f"{r['DHW48_joint']}/{r['daily_v13_n']}",
       f"{r['weekly2022_gate']}/{r['weekly2022_v13_n']}",r['v14_additional_n'],r['observed_boundaries']] for r in mains])
    repeat_table=md(['方法','年份','n','检测／负例／输入联合','MHW成员联合','DHW4/8联合','信息位'],[
      [r['method'],r['dataset'][-4:],r['n'],r['gate'],r['MHW_joint'],r['DHW48_joint'],r['information_bits']] for r in rep if r['dataset'].startswith('daily')])
    report=f"""# RP1现有证据综合：条件化结论与待验证范围 v17

日期：2026-10-20（Asia/Shanghai）。完成用户指定第3项，**只整理既有观测实验，不新增观测嵌入、固定重建或水印方法实现**。第1项新增生成对照见[独立报告](../report.md)。

当前可以形成的研究结论是：**水印可检测、数值改动小、满足指定科学用途要求，是三个需要分别验证的条件；方法选择要绑定输入数据、配置、检测功能、信息访问与用途要求。** 部分配置有保持案例，重复后也有反例；失效既可能来自检测或产品约束，也可能来自事件阈值、时间窗口或固定模型响应。生成数据还须独立检查生成器本身的质量。

## 证据范围与身份

本表索引涵盖v13/v14共763份不同观测成品：510日尺度、253周尺度；其中264份开发数据成品、219份冻结配置后的测试成品、280份补充验证成品。已有1012条固定模型重建结果、3052条逐用途记录。**开发记录不混入测试成功率；复用记录不算新实验。** 2022有历史RP2接触，2019有既有使用记录，均不称全局从未接触的盲测。

33项文献候选分为23种观测主比较、4种独立生成适配、1种TIN、5项核心机制证据待查；28项有运行证据不等于28种同协议观测baseline。五项仍为GADEW、Biomedical learning-based wavelet、DEM-DCT、MIC remote-sensing、Near-lossless remote-sensing，未用占位算法冒充实现。见[33项状态](literature33_status.csv)。

| 研究问题 | 已支持的结论 | 不能由此推出 |
|---|---|---|
| EQ1：怎样有依据地比较 | 检测、科学定义、保持要求、假设容差与信息访问可逐成品关联 | 有计算结果就等于业务可用 |
| EQ2：小修改如何影响科学结果 | 阈值入口与时间位置可改变MHW/DHW；相同扰动统计量不保证相同任务结果 | 所有0.01℃变化都有严重后果 |
| EQ3：哪些配置有条件适用 | 存在满足登记要求的成品，也存在检测／科学保持失败和依据不足 | 某方法整体永久适用／不可用，或跨领域通用 |

## 23种方法全部保留

下表日结果为v13冻结选择后的2024／2025两年各3次；周结果为2022各配置3次，一种方法可能有多个配置。**周检测联合包含检测、登记负例拒绝和输入约束，不是科学用途总体通过。** v14补充另列，不用旧6/6掩盖新增反例。严格保持是登记的研究要求，不是要求baseline完美复现原论文；实现适配与论文差异继续公开。

{table}

该表用于定位已有证据，不是跨条件排行榜。更多配置／成本与预算见[173条比较条件](comparison_conditions.csv)：存在性、消息、公开几何参考、任务标签知情、Original等价辅助信息分开；信息位／编码位、B1/B2/B3、辅助信息、共享模型等分别保存。v14旧联结表中部分模型成本与负例类型字段缺失，输出明确记录missing数量，**不补成0或按方法名称推定**。同一冻结配置的详细实现仍回指v13配置来源。

[692条分组用途汇总](grouped_use_summary.csv)保留阶段、输入、配置、用途、检测、已登记联合要求、失败原因与输入依据不足计数；[3052条明细索引](use_evidence_index.csv)直接回到原成品与原CSV行。失败原因可重叠，不将原因计数相加解释为独立失败数量。全部1012条连续重建记录的默认科学联合判定仍为空，未把“未指定阈值”转为失败或通过。

## 重复实验修正了哪些结论

{repeat_table}

这里AK只检测存在性，0信息位；其余三个配置均64信息位。AK／NSHGW／SDHSW满足B1，HGW满足B2。每行分母30，置信区间沿用[v14原表](../../rp1_boundary_validation_v14/repeat_summary.csv)，不合并输入年份。

AK原v13的6/6保持仅描述原成品；新增30次／年的结果排除了“稳定全保持”的推断。NSHGW／SDHSW保留实际满足案例，HGW也只判定此日尺度配置在所测严格场景失败。即使某条件30/30成功，固定输入下零失败的单侧95%失败率上界仍约9.50%，不能写成普遍保证。

## 小修改的机制与反例

既有24份来源成品的96项干预给出具体解释：

- 8份MHW成员改变成品，在恢复逐点阈值跨越后均恢复成员集合；另16份本已保持。该24份对照仍可检测，是机制证据，不是新算法。
- 9份DHW4/8改变成品，恢复对应84日依赖窗口后原变化位置全部恢复，但3份在其他位置新增变化，局部修复不保证全序列保持。
- ±91日平移保持每格点有符号扰动分布、RMS、最大幅度及修改数；48项中23项改变MHW变化数量、23项改变DHW变化数量。平移后水印均未检出，只作科学机制对照。
- HGW的具体点：2024-01-08，南纬16.625°东经146.875°，保存值29.52999934→29.53999934℃，跨过MMM+1=29.53001104℃入口，有效累积热量项0→约1.00998830℃。它解释阈值放大可能性，不证明该点造成生态损害。

来源：[点记录](../../rp1_boundary_validation_v14/mechanism_point_cases.csv)、[96项干预](../../rp1_boundary_validation_v14/controls_comparison.csv)、[全部23方法追踪](../../rp1_boundary_validation_v14/mechanism_trace_all23.csv)。

## 固定重建：连续变化与假设容差

[300条分组重建汇总](reconstruction_summary.csv)覆盖1012条原结果，分别保存输出RMS、最大变化、分位数和相对共同参照的RMSE变化；评分支持集不同的模型不直接排优劣。2019补充中，DatasetDWT、QIM、ST-Mark各10/10满足检测／负例／输入要求，PKF为0/10。四者LSTM最大输出RMS分别约0.000632、0.001799、0.002019、0.002950℃；PKF输出变化较小也不能补偿检测失败。

[96条重建容差汇总](reconstruction_tolerance_summary.csv)复用v14已有960条情景判定，原六档容差不变；原2022误差依据不完整的233个值与40份输入约束依据不足成品仍保留，2019补充不能回填其结论。实际业务用途未评价不妨碍研究场景的结论；也不能据这些固定模型重建结果宣称已验证ENSO预测或MHW预报。

## 四种生成适配：新增对照如何改变解释

[本轮完整对照](../report.md)覆盖4712个既有U/M对、同数新增C。MUSE m4地点2的MHW额外距离0.038天，逐项95%区间[−0.052,0.141]；TabWak clone2为2.211天，[2.046,2.399]；TimeWak h8为0.922天，[0.762,1.096]。TableMark gap1地点2约−0.002天、地点3约0.298天，不能统一归为无影响。

这支持分开报告有限表波动与额外差异，同时保留生成器质量、检测功能／负例和旧容差结果。MUSE／TabWak／TimeWak是密钥模式检测，TableMark是登记身份选择；不能将它们与23种观测方法的任意消息任务混排。TIN仍有不同坐标尺度下的指纹碰撞边界，五项待查机制未因此得到实现。

## 与六项方针对齐

| 方针 | 本轮落实 | 尚未覆盖 |
|---|---|---|
| 1 评价用途适用性 | 逐用途关联检测、科学要求、条件和失败／缺口 | 无来源的业务接受标准仍未指定 |
| 2 明确数据范围 | 区分观测网格、生成序列、TIN；只限已测海温条件 | 跨领域数据与科学任务未验证 |
| 3 深化三维评价 | 全23种检测/MHW/DHW/固定重建索引；生成分布对照 | 新预测任务、更多模型训练条件未完成 |
| 4 对照解释边界 | 复用阈值/时间机制，新增4712份未标记参照和子表敏感性 | 未穷尽所有配置和干预 |
| 5 文献和需求支撑 | 保留33项原来源/适配身份及5项机制缺口 | 本轮未新增文献核查；系统需求按用户暂缓 |
| 6 公平可复核协议 | 先冻结、后运行；开发/测试分开；信息/预算/成本分组；全量保留 | 单神经训练种子、少量真实输入；无攻击与多配置同时保证 |

## 后续优先级

1. **围绕以上六条可支持结论组织论文主表、机制案例和边界图。** [主张登记](claims.csv)已逐条绑定证据、限制与缺口，可直接作为论文结果部分提纲；无需先寻找一个通用“科学数据可用”阈值。
2. **针对生成器时间结构质量制定独立开发验证。** 如果要主张合成序列能替代真实科学数据，需先明确日变化、持续时间和时间相关性应保持什么，再确定新训练种子／新真实年份的数量；不得在本批测试上调参后重复宣称验证。
3. **五项待查方法按核心公式证据推进。** 有依据再实现；无需为凑足33种而模糊机制。攻击鲁棒性与跨领域验证只在对应论文主张需要时单列协议。

本轮完成的是指定范围的对照与现有证据综合，不代表所有方法、参数、年份或业务用途均已验证。系统暂不推进。
"""
    save(OUT/'benchmark/report.md',report)
    print('WROTE two reports',flush=True)
if __name__=='__main__':main()
