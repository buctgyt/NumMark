"""Readable batch report and current navigation from verified numerical results."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as run
from scripts.rp1.review_covertype_expansion_v1 import csvread,csvwrite
from watermark.benchmark import li2005_numeric_v1 as li
read,write,sha=run.read,run.write,run.sha

def text(path,s):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(s.strip()+'\n')
def values(row,key):return json.loads(row[key])
def span(v):return f'{min(v):.5g}–{max(v):.5g}'

def main():
    report=run.REPORT;summary=read(run.OUT/'summary.json');verification=read(run.OUT/'verification.json')
    rows=csvread(report/'grouped_main_table.csv');zrows=csvread(report/'zero_grouped_main_table.csv')
    cover=[r for r in rows if r['dataset']=='D24'];lis=[r for r in rows if r['method']==li.NAME]
    table='\n'.join(f"| {r['method']} | {r['support_samples']} | {r['information_bits']} | {r['detection_pass']}/3 | {r['payload_recovered']+'/3' if r['information_bits']!='0' else '不适用'} | {r['precision2_presence_separated']}/3 | {values(r,'support_class_flips')} | {span(values(r,'watermark_normalized_rmse'))} |" for r in cover)
    lt='\n'.join(f"| {r['dataset_name']} | {r['detection_pass']}/3 | {r['payload_recovered']}/3 | {r['paper_exact_fingerprint_pass']}/3 | {r['precision2_payload_recovered']}/3 |" for r in lis)
    zt='\n'.join(f"| {r['dataset']} | {r['method']} | {r['self_accepted']}/3 | {r['different_content_accepted']}/3 | {r['one_cell_change_missed']}/3 | {r['collision_missed']}/3 | {r['wrong_key_accepted']+'/27' if r['method']!='CanonicalHash' else '不适用'} |" for r in zrows)
    baseline=read(run.cover.DATA/'baseline.json')['tasks']['validation']['metrics']
    body=f'''
# Forest CoverType接入、经典方法补齐与统一评价

实验更新：2026-10-23。范围更新：2026-10-24，用户决定Hamadou2011不作为baseline，已撤出当前候选与全文补取待办，仅保留历史文献记录。本报告统计实际完成结果；历史冻结文件保持原样。

已完成 **Forest CoverType接入、3项经典方法可运行适配、21个新增直接嵌入组合与9个新增零水印组合**。Kamran2013完成公式级负对照，尚未完成整体适配；Hamadou2011已按用户决定退出baseline候选。两者不计入已实现数量。

| 规模 | 本轮之前 | 本轮之后 |
|---|---:|---:|
| 独立数据源 | 20 | 21 |
| 直接嵌入方法 | 25 | 26：新增Li2005 |
| 零水印文献适配 | 3 | 5：新增BC2009、DCT2018 |
| 直接嵌入已评价组合，含失败 | 383 | 404 |
| 直接嵌入结构不兼容组合 | 117 | 124 |
| 新方法尚未评价的组合 | — | 18：Li2005的其余数据源 |
| 直接嵌入覆盖矩阵 | 500 | 546＝404已评价＋124不兼容＋18未评价 |
| 零水印已评价组合，独立计数 | 12 | 21，覆盖5个数据源 |

CanonicalHash是参照；Li2003 M虚拟主键是配置变体；Li2003 T核心是获取Li2005全文前的机制对照。均不额外增加当前baseline数量。

优先阅读：[本轮分组主表](grouped_main_table.csv)、[546组合总表](current_main_table.csv)、[零水印主表](zero_grouped_main_table.csv)、[方法身份与机制核查](literature_audit.md)。逐次输出见[验证明细](validation_details.csv)。

## 数据接入与共同条件

官方来源：[UCI CoverType](https://archive.ics.uci.edu/dataset/31/covertype)，DOI 10.24432/C50K5N。下载并预检全部581,012条记录；保留54个输入字段与7类标签。完整特征无重复组，训练/开发/校准/验证无组重叠，划分数量为348,607 / 87,152 / 58,102 / 87,151。

44个类别指示字段、标签、行ID和划分不可修改。10个定量字段保留整数精度、单位和有效范围；垂直水文距离允许负值，阴影指数约束为0–255。数据与模型见[data/derived/covertype_v1/D24](../../data/derived/covertype_v1/D24/metadata.json)。

固定分类模型使用全部54个字段。只在训练集上拟合标准化与多类逻辑回归；同一目标继续优化至收敛后冻结。完整验证集准确率 **{baseline['accuracy']:.4%}**，宏平均F1 **{baseline['macro_f1']:.4f}**，多数类准确率48.76%。这是固定分类任务基线，不是最优森林分类器；第5类召回率约0.63%，因此不能只看整体准确率，也不能由此声称具有独立地区泛化能力。

水印比较采用同一批512条记录及另512条独立内容负例。**全量数据用于预检、划分和分类训练，不代表每种方法都对58万条记录完成了嵌入。** 18种方法在512行条件下评价；Shehab的64位配置要求至少1280个选择值，另外完成2048行配置。其512行容量失败保留在[记录](../../results/rp1_covertype_expansion_v1/errors/D24/Shehab.json)，2048行结果单独分组。

| 字段 | 统一配置允许的最大变化，原单位 |
|---|---:|
| Elevation | 2 m |
| Aspect | 1° |
| Slope | 0° |
| Horizontal_Distance_To_Hydrology | 2 m |
| Vertical_Distance_To_Hydrology | 0 m |
| Horizontal_Distance_To_Roadways | 10 m |
| Hillshade_9am / Noon / 3pm | 0 |
| Horizontal_Distance_To_Fire_Points | 10 m |

预算规则为min(10个精度单位, floor(训练标准差×1%/精度单位))。这是方法比较的工程预算，不是林业领域的可用性容差。五个字段因整数精度而没有修改空间；不为取得检测成功而自动放宽。

每个配置开发1次、校准3次、验证3次。阈值由校准阶段未嵌入、不同内容和错误密钥/接收方负例确定；验证阶段不调阈值。每次验证有59个错误凭据族，零错误时单侧95%上界约4.95%；它是当前数据与随机凭据条件下的结果，不是总体FPR、跨地区保证或多个方法的同时保证。

## CoverType直接嵌入主表

“检测通过”同时检查正例、两类内容负例以及错误凭据族上界；完整消息恢复另列。存在检测方法的消息恢复不适用。“2q分离”只表示原阈值下处理后正例与同处理未水印对照分离，尚不含处理后的完整错密钥FPR保证。

| 方法 | 记录数 | 消息位数 | 检测通过 | 完整消息 | 2q分离 | 直接评价位置分类改变数，3次 | 水印NRMSE范围 |
|---|---:|---:|---:|---:|---:|---|---|
{table}

所有正式配置均通过本轮字段约束和嵌入预算检查。NRMSE用训练集逐字段标准差归一化，不替代各字段物理误差。完整验证集指标、直接修改范围内的分类指标、各类召回率、消息量、原始数据访问要求、辅助信息字节数及各阶段成本均保存在主表与逐次记录中。耗时来自本机并行运行，不据此宣称跨硬件速度排名。

QIM三次存在检测通过、两次完整消息恢复，但512个评价位置分别有2、4、5个分类结果改变。Medical-CP当前三个重复检测和消息均通过、分类结果未改变；这只支持该固定模型及这批记录的结果保持，不能推广为所有森林用途均可用。部分方法数值误差很小，检测仍不稳定或失败。

RCV、Dataset-DWT、Energy-frequency-NN、SensorStream缺少真实时间结构；ECGMetadata缺少ECG输入；ST-Mark缺少真实时空坐标；DEM-DCT缺少实际高程网格。它们在CoverType上登记为不兼容，没有把无序表格强行当作序列或图像。

## Li2005：存在检测与接收方识别分别评价

用户提供的完整论文已通过结构预检。实现第2节和图1/2：五个独立伪随机输出分别决定记录、字段、最低位、掩码和指纹位；SHA256(key||buyer)生成64位接收方指纹，严格多数投票解码。HMAC-SHA256计数器替代论文未指定的密码学序列生成器；公共行ID、整数表示与预算投影均明确登记。不声称实现第5节抗合谋码。

| 数据 | 通用检测协议通过 | 完整64位恢复 | 原文完整指纹判据＋精确匹配负例 | 2q后完整恢复 |
|---|---:|---:|---:|---:|
{lt}

CoverType上可以检测到部分指纹信号，但没有一次完整恢复，因而不能认定已可靠识别接收方。Wine上通用部分匹配分数的错凭据检查未通过，完整指纹判据则通过2/3；这两个判定解决不同问题，不互相替代。Superconductivity本轮三个重复完整指纹验证通过。三者的最低位指纹在2q处理后均不能完整恢复，这是适用边界。

Li2003 M变体另见[组件对照](component_diagnostics.csv)，只评价无主键同步机制的配置影响，不把T核心、M变体和Li2005重复算成三个独立baseline。

## 零水印：基本核验、负例与完整性

新增BC2009和DCT2018分别在CoverType、Wine、Superconductivity完成登记和验证；原有Camara、Khan–Husain、Cui–Xu同步接入CoverType。全部使用512行输入，修改值数量为0，直接复用原始任务结果。本轮没有零水印鲁棒性曲线或精度处理实验。

下表“错误接受／漏检”越少越好。九次错密钥/每个登记仅用于诊断，不构成低FPR证明；Khan的HMAC认证也不等于内容特征具有区分能力。CanonicalHash不使用密钥，其错密钥列不具有方法判定意义。

| 数据 | 方法 | 原数据接受 | 不同内容错误接受 | 单值变化漏检 | 特征碰撞漏检 | 错密钥接受 |
|---|---|---:|---:|---:|---:|---:|
{zt}

BC2009采用明确的signed-int64最高位编码：在Wine和Superconductivity的非负字段上，符号特征区分能力不足；这属于**该数值编码适配**的失败，不推断其所有原论文编码均失败。DCT2018可拒绝本批不同内容，但会漏掉本批单值变化和正比例缩放。后者仅作为“内容改变但符号特征不变”的完整性反例，不作为鲁棒成功指标。Camara和Khan的既有特征碰撞仍保留。

证书SHA256固定在实验登记表中，以区分证书篡改和内容特征碰撞。当前是本地登记模拟，没有实际可信第三方服务，也没有法律权属证明。Cui保留来源核验身份，但本轮仅做基本核验；其校准结果详见零水印主表，不能因原数据能自匹配就宣称鲁棒有效。

## 经典候选的真实完成状态

| 候选 | 本轮结果 | 还缺什么 |
|---|---|---|
| Li2005 | 正式适配＋3数据集同协议比较；原始全文核对完成 | 扩展兼容数据；若要支持抗合谋结论，需另外实现抗合谋码并实验 |
| Li2003虚拟主键 | 完整M配置的嵌入、解码与3数据集组件对照 | 其他变体未认领；不增加独立baseline计数 |
| BC2009 | 数值编码适配＋3数据集基本/完整性比较，保留失败 | 原文完整位串序列化规范仍不明确；当前采用的int64编码不能冒充原论文全部实现 |
| DCT2018 | 正式适配＋论文数值例验证＋3数据集比较 | 当前完整性漏检是已测边界；未声称密码学安全 |
| Kamran2013 | 在真实CoverType高程上完成公式级负对照 | 正负rho携带位信息的解码依赖、多位映射及最终约束优化仍待澄清；不计完整适配 |
| Hamadou2011 | 历史题录与范围核查保留 | 2026-10-24用户决定不作为baseline；停止全文补取，不再列为当前缺口 |

Kamran公式审查按原文(15)–(18)与tau条件，测试两个合法修正值。已嵌入、未嵌入、不同正值数据均得到100%位匹配，说明该公式配置不能凭匹配证明数据含有水印。[数值证据](../../results/rp1_covertype_expansion_v1/mechanism_audit/kamran2013.json)。这是已定位的机制问题，不是完整复现后的全面结论，也没有用通用hash替代原方法。

对Rani–Halder综述15项实测方法，当前有5项对应可运行适配、1项组件配置已验证、1项按数值范围排除、1项由用户撤出候选、7项仍待进一步机制/实现工作；DCT2018在该15项之外。[更新对照](experimental15_crosswalk_current.csv)。目前不能宣称已经全面覆盖这篇论文的全部实测机制。

## 工作量、复算与复用

- 正式直接嵌入21组合×7次＝147条记录；另42条为Li2003 T/M机制对照；共189条。首次开发时4条因旧元数据set无法写JSON而补跑，未计成新增独立记录，序列化修复单独登记。
- 直接嵌入正式验证63条，组件/旧核心诊断18条；81份既有成品各做一次2q处理，不再次嵌入。
- 零水印54次文献方法登记＋18次CanonicalHash参照＝72次；共1008次基本核验/负例/完整性挑战，原始任务复用。
- 复用既有20数据源的500条主表记录、模型和原始结果；仅新增CoverType固定分类模型，另拟合Medical-CP所需训练参数。没有重跑已有方法在旧数据上的全矩阵。
- [复核](../../results/rp1_covertype_expansion_v1/verification.json)通过：189条记录文件校验、81份任务重放、405次检测复算、72次零水印自匹配/不同内容复算；保护字段与输入文件哈希一致。

执行配置：[主协议](../../configs/rp1/covertype_expansion_v1/protocol.json)、[Shehab容量配置](../../configs/rp1/covertype_expansion_v1/capacity2048.json)、[Li2005全文配置](../../configs/rp1/covertype_expansion_v1/li2005.json)。结果按数据/方法/阶段/重复保存，无重复复制整份58万行数据。

## 后续只补明确缺口

1. 将Li2005、BC2009、DCT2018扩展到其余兼容数据集；当前18个Li2005未评价格不能写成不兼容。优先复用已有数据、模型和原始对照。
2. 对需要“完整接收方识别且经精度处理仍有效”的用途，当前最低位配置已给出失败边界，不重复同条件；只有改变预算/有效位策略或真实使用条件才开新配置。
3. Kamran的解码凭据问题独立登记，不阻塞批量实验；Hamadou已撤出当前baseline候选。失败配置保留，但机制未明确不能用失败记录冒充完整复现。下一批执行范围见[兼容覆盖与输入规模验证计划](../../docs/RP1_Next_Batch_Coverage_Scale_v1.md)。
'''
    text(report/'report.md',body)
    text(report/'literature_audit.md','''
# 经典候选机制合同

范围为数值关系数据，允许明确适配；不要求逐行复现原作者实现，但必须保留可辨认的原机制。下面的原始机制、工程选择与未实现功能分别登记。

| 方法 | 原始依据 | 实际机制 | 明确适配／未完成 |
|---|---|---|---|
| Li2005-adapted | 用户提供的[全文](../../Fingerprinting%20Relational%20Databases%20Schemes%20and%20Specialties.pdf)，第2节、图1/2；DOI 10.1109/TDSC.2005.12 | S1–S5选择，指纹掩码异或，严格多数投票，完整指纹匹配 | HMAC-SHA256计数器、64位指纹、公共持久行ID、整数格点；不实现第5节抗合谋码 |
| Li-M-VPK-component | [Li2003原文](sources/li2003vpk.pdf)，第3.3节；DOI 10.1145/947380.947398 | 取去掉低位后的属性哈希，组合两个最小哈希形成虚拟主键，并选择最小哈希字段嵌入 | signed整数高位、SHA256、最低1位；重复值可造成重复虚拟键；作为组件配置，不重复计方法 |
| BC2009-int64-adapted | [原作者上传版本](https://www.researchgate.net/publication/257821937_generic_DFWTRB)、[作者机构记录](https://iris.unive.it/handle/10278/21857)；DOI 10.1007/978-3-642-10772-6_19 | 原文算法2的密钥分组、无放回字段选择、MSB二进制特征 | 完整PDF未成功下载；已核对公开索引中的算法2。原文数值位串规范不明确；显式使用训练精度下signed-int64 MSB、剩余字段数取模、完整特征比较。保留该表示的退化失败，不声称完整原文复现 |
| DCT2018-adapted | [完整原文](sources/dct2018.pdf)，第3节及表2/4；DOI 10.5505/pajes.2018.22120 | 按密钥/主键分组，半字段数行分块，DCT系数符号，外部证书 | SHA256、稳定ID排序、正交DCT-II、零系数归1、短末块不补齐。表2/4数值例已检验。原文加密未具体化，本实现外部冻结证书，不宣称保密性 |
| Kamran2013 | [作者上传接受稿](https://www.researchgate.net/publication/255723603_A_Robust_Distortion_Minimizing_Technique_for_Watermarking_Relational_Databases_Using_Once-for-All_Usability_Constraints)，第4.4节(15)–(18)；正式DOI 10.1109/TKDE.2012.227 | 按正负rho比例修改、gamma=val−tau解码 | 原文明确解码使用带符号rho；公式级诊断在其他正数据上仍完全匹配。整体多位映射/约束优化尚未闭合，不计可运行baseline；接受稿页脚DOI与最终题录不同，按最终题录识别 |
| Hamadou2011（已撤出候选） | DOI 10.4156/jdcta.vol5.issue5.21；目标综述[68] | 历史脆弱零水印、虚拟字段排序线索 | 2026-10-24用户决定不作为baseline，停止全文补取；题录保留，不计当前待办。并非判定原文不属于数值水印 |

Li2003第2节的T核心与Li2005第2节有实质差别：前者用H1/H2，后者明确使用独立S1–S5。因此新取到Li2005全文后，保留T核心为历史机制对照，另外实现并验证Li2005；当前计数只认Li2005一项新增直接嵌入方法。

单值变化、正比例缩放或矩阵转置只用于检查完整性特征是否碰撞，不是本轮零水印鲁棒评价。登记不修改输入，任务原始输出直接复用。方法失败不能推出整个文献族失败；工程表示变化可能决定结果。

PDF结构预检：[Li2003](sources/li2003vpk.preflight.json)、[DCT2018](sources/dct2018.preflight.json)、[Li2005](sources/li2005.preflight.json)。算法模块、输入文件和配置哈希均保留在冻结协议及追加配置中。
''')
    cross=csvread(ROOT/'reports/rp1_rani2022_coverage_audit_v1/experimental15_crosswalk.csv')
    for r in cross:
        ref=r['paper_ref']
        if ref=='48':r.update(current_coverage='implemented_adaptation',current_method=li.NAME,evidence_level='user_provided_fulltext_verified_section2_fig1_fig2',notes='three datasets; exact recipient matching separate from generic calibrated score; no section5 collusion-code claim')
        elif ref=='64':r.update(current_coverage='implemented_declared_encoding_adaptation',current_method=run.classic.BC,evidence_level='primary_indexed_algorithm2_plus_declared_numeric_encoding',notes='signed-int64 MSB feature profile tested on3datasets; degeneracy retained; full original serialization unresolved')
        elif ref=='22':r.update(current_coverage='component_profile_evaluated',current_method=run.VARIANT,evidence_level='fulltext_section3_3',notes='M variant combined with fingerprint core;3dataset diagnostic;not independent baseline count')
        elif ref=='40':r.update(current_coverage='mechanism_audit_full_adapter_pending',evidence_level='author_accepted_manuscript_equations15_18',notes='real-data equation profile accepts unmarked and different positive data; credentials and full mapping unresolved')
        elif ref=='68':r.update(scope_decision='withdrawn_by_user',current_coverage='withdrawn_not_a_baseline',priority='inactive',notes='2026-10-24 user removed this candidate; no further full-text search or baseline implementation planned; historical citation retained, not a numeric-scope exclusion')
    csvwrite(report/'experimental15_crosswalk_current.csv',cross)
    scope=read(ROOT/'configs/rp1/numerical_scope_v3/method_scope.json');scope['schema_version']='numerical-scope-v4'
    scope['new_batch_implementation_allowlist']=scope['new_batch_implementation_allowlist']+[li.NAME]
    scope['zero_watermark_allowlist']=run.ZERO_OLD+[run.classic.BC,run.classic.DCT]
    scope['current_counts']=summary;scope['current_method_contracts']='reports/rp1_covertype_expansion_v1/literature_audit.md'
    scope['component_profiles']=[run.VARIANT];scope['historical_core_profiles']=[run.classic.LI]
    scope['classic_pending']={'Kamran2013':'equation-level content-separation failure; full adapter pending'}
    scope['withdrawn_candidates']={'Hamadou2011':dict(decision='not_a_baseline',authority='explicit user instruction',date='2026-10-24',reason='user removes candidate with unavailable full text',active=False,retain='historical literature record only')}
    scope['comparison_policy']='direct and zero separately counted; one current Li2005 family; historical protocols preserved;512/2048 supports separate;not-evaluated is not incompatible'
    scope['zero_robustness_policy']='no new robustness sweeps; basic verification, negative controls, fragile integrity and cost only'
    scope['methods'] += [dict(method=n,decision='include',scope_group='direct_numeric_embedding' if n==li.NAME else 'zero_watermark',implementation_status='tested_three_datasets',mechanism_contract=scope['current_method_contracts']) for n in [li.NAME,run.classic.BC,run.classic.DCT]]
    write(ROOT/'configs/rp1/numerical_scope_v4/method_scope.json',scope)
    text(ROOT/'CURRENT.md','''
# 当前数值数据水印 benchmark

**2026-10-23：完成Forest CoverType接入，新增Li2005、BC2009、DCT2018适配与分组评价。**

2026-10-24范围更新：Hamadou2011退出baseline候选与待办，仅保留文献记录，当前方法数量不变。下一批：[兼容覆盖补齐＋输入规模验证](docs/RP1_Next_Batch_Coverage_Scale_v1.md)，尚未启动新实验。

[本轮完整报告](reports/rp1_covertype_expansion_v1/report.md) · [研究总览](docs/RP1_Benchmark_Overview_Current.md) · [当前架构](docs/Project_Architecture_Current_v6.md)

| 内容 | 当前状态 |
|---|---|
| 数据源 | 21个；CoverType全量581,012行已预检、划分和训练固定分类基线 |
| 直接嵌入 | 26项方法；546登记组合＝404已评价（含失败）＋124不兼容＋18尚未评价 |
| 零水印 | 5项文献适配、5数据源、21已评价组合；CanonicalHash为参照，不计文献方法 |
| CoverType实际水印评价 | 19项直接嵌入＋5项零水印；18项直接方法用512行，Shehab另用2048行；不是全量58万行逐方法嵌入 |
| 本轮新增 | 21个直接嵌入组合、9个零水印组合；3个虚拟主键配置及3个旧指纹核心配置单列诊断 |
| 校验 | 189条直接记录校验、81份任务重放、405次检测复算、72次零水印自匹配/不同内容复算通过 |
| 未完成候选 | Kamran2013已定位公式级内容区分问题，整体适配待补；Hamadou2011已撤出候选 |

读结果：

- [CoverType与新经典方法主表](reports/rp1_covertype_expansion_v1/grouped_main_table.csv)
- [546组合统一索引](reports/rp1_covertype_expansion_v1/current_main_table.csv) · [方法×数据覆盖](docs/RP1_Method_Dataset_Coverage_Current.csv)
- [零水印分组主表](reports/rp1_covertype_expansion_v1/zero_grouped_main_table.csv) · [零水印覆盖](docs/RP1_Zero_Method_Dataset_Coverage_Current.csv)
- [方法身份/适配边界](reports/rp1_covertype_expansion_v1/literature_audit.md) · [15项综述实测方法更新对照](reports/rp1_covertype_expansion_v1/experimental15_crosswalk_current.csv)
- [逐次检测与任务变化](reports/rp1_covertype_expansion_v1/validation_details.csv) · [复核收据](results/rp1_covertype_expansion_v1/verification.json)

不同功能、消息量、辅助信息和记录数保留比较条件。部分信号检测、完整消息恢复、接收方识别与任务结果保持分别判断；不存在统一的“数值误差小即科学可用”规则。

数值范围：通用/科学数值表、真实时间序列和数值时空网格；排除图像、音频、视频、模型权重和生成数据水印。零水印本轮仅做基本核验、负例、完整性与成本，不新增鲁棒性曲线。论文和系统暂缓。

历史入口：[v10整合报告](reports/rp1_evidence_completion_v10/report.md)、[零水印v2](reports/rp1_zero_expansion_v2/report.md)、[Rani–Halder全文核查](reports/rp1_rani2022_coverage_audit_v1/report.md)。历史冻结结果不改写。
''')
    direct=', '.join(sorted(run.SCOPE+[li.NAME]))
    text(ROOT/'docs/RP1_Benchmark_Overview_Current.md',f'''
# 数值数据水印Benchmark：目标与当前进度

范围更新：2026-10-24，实验结果截至2026-10-23。Hamadou2011按用户决定退出baseline候选与待办，仅保留历史文献记录；方法数量不变。当前以实验覆盖和评价有效性为重点，论文和产品系统暂缓。

研究目标：在通用数值数据与科学数值数据上，比较方法能否检测/恢复消息、是否满足字段与扰动约束、怎样影响科学指标或固定任务，以及需要什么辅助信息与成本。允许有检测、容量、约束或任务保持失败的有效案例。没有用途容差时报告实际变化，不擅自给出普遍“科学可用”标签。

研究对象包括数值表、真实序列、数值时空网格；原论文研究对象为图像、音视频、模型权重或生成数据的水印方案退出正式范围。总体规划见[研究规划](RP1_Benchmark_Master_Plan.md)，两阶段流程见[评价方案](RP1_Evaluation_Design_v1.md)。

| 研究内容 | 当前规模/进度 | 直接证据 |
|---|---|---|
| 数据 | 21个独立来源；新增森林生态数值表CoverType | [本轮数据预检与基线](../data/derived/covertype_v1/D24/metadata.json) |
| 直接嵌入 | 26方法，404已评价组合；124不兼容、18尚未评价；合计546 | [统一索引](../reports/rp1_covertype_expansion_v1/current_main_table.csv) |
| 零水印 | 5文献适配、5数据源、21组合；登记不修改数值 | [分组主表](../reports/rp1_covertype_expansion_v1/zero_grouped_main_table.csv) |
| 新增经典方法 | Li2005、BC2009、DCT2018，均完成3数据集评价 | [身份与适配合同](../reports/rp1_covertype_expansion_v1/literature_audit.md) |
| 检测与任务 | 检测校准、内容/凭据负例、预算/字段检查、完整与直接影响范围任务变化、成本 | [逐次明细](../reports/rp1_covertype_expansion_v1/validation_details.csv) |
| 重复与复算 | 本轮21直接组合×3验证；全部基本直接验证累计1212条；重复密钥不算新数据 | [复核](../results/rp1_covertype_expansion_v1/verification.json) |
| 未完成 | Kamran2013完整适配以及先前登记的其他机制缺口；Hamadou2011已撤出候选 | [候选状态](../reports/rp1_covertype_expansion_v1/report.md) |

**26项直接方法：** {direct}。

**5项零水印：** Camara2014、Khan–Husain2013、Cui–Xu2020、BC2009-int64、DCT2018。均按实际适配身份登记。CanonicalHash是参照；Li2003 M是虚拟主键配置，Li2003 T是历史机制对照，均不重复计数。

| 数据结构 | 已接入数据源 |
|---|---|
| 数值表或明确构造的任务特征表 | Credit Default、Bike、Wine、Online Shoppers、Shuttle、Concrete、Superconductivity、RNA-Seq、Gas Sensor Drift、HIGGS、Forest CoverType |
| 数值时间序列/完整窗口 | Household Power、Beijing Air、HAR、Hydraulic、Appliances、CAMELS、PTB-XL、OISST格点日序列 |
| 数值时空网格 | PDEBench速度场、ERA5气象场 |

数据量、字段、划分、模型与来源以各数据metadata为准。部分数据为公开来源的预登记子集；同一来源的不同切片、密钥、预算、任务不重复算数据源。CoverType虽全量预检与训练，水印主比较使用512行，Shehab单列2048行；当前并非21个来源都对全部数据和全部方法执行全量嵌入。

新增结果的三个例子：CoverType的Li2005可检测部分信号但没有完整指纹恢复；QIM检测3/3、消息恢复2/3且出现少量分类改变；DCT零水印自核验通过，但完整性特征会漏掉某些数值变化。详细主表保留反例、约束、信息量和成本，不用一个总分掩盖功能差异。

对Rani–Halder2022的15项实测方法，目前5项对应可运行适配、1项组件配置已验证、1项数值范围排除、1项用户撤出候选、7项待进一步工作。当前方法总数较多，仍不能宣称完整覆盖其全部实测机制；[更新对应表](../reports/rp1_covertype_expansion_v1/experimental15_crosswalk_current.csv)逐项列明。

下一步是[兼容覆盖补齐＋输入规模验证](RP1_Next_Batch_Coverage_Scale_v1.md)：审查新三项尚未评价的54个方法—数据组合，运行兼容且有信息增量的组合；为CoverType代表方法增加真实记录数，检验512行结论是否因容量/投票次数而改变。复用模型与既有结果；BC符号编码退化和DCT正比例缩放碰撞不按每个数据集重复验证。Kamran解码问题独立登记，不阻塞本批。零水印不新增鲁棒性实验，原始值不变则复用任务输出。

入口：[本轮报告](../reports/rp1_covertype_expansion_v1/report.md)、[适用条件](RP1_Applicability_Conditions_Current.md)、[范围登记v4](../configs/rp1/numerical_scope_v4/method_scope.json)、[架构](Project_Architecture_Current_v6.md)。历史[v10结果](../reports/rp1_evidence_completion_v10/report.md)、[零水印v2](../reports/rp1_zero_expansion_v2/report.md)、[综述94条清单](../reports/rp1_rani2022_coverage_audit_v1/survey_table_inventory.csv)保留原身份。
''')
    text(ROOT/'docs/Project_Architecture_Current_v6.md','''
# 当前项目架构与入口 v6

从根目录[CURRENT.md](../CURRENT.md)查当前状态；以[当前统计](../results/rp1_covertype_expansion_v1/summary.json)及[统一结果索引](../reports/rp1_covertype_expansion_v1/current_main_table.csv)为准。历史v5架构及各批结果保留，不再作为最新数量依据。

| 目录/文件 | 作用 |
|---|---|
| src/watermark/benchmark/ | 统一表示、预算、检测与方法适配；既有legacy_adapters_v4、literature_adapters_v8及domain_methods_v5保留 |
| src/watermark/benchmark/li2005_numeric_v1.py | 原文核对后的Li2005五输出指纹适配 |
| src/watermark/benchmark/classic_numeric_v1.py | Li2003 T/M机制对照、BC2009最高位零水印、DCT2018零水印 |
| scripts/rp1/prepare_covertype_v1.py | 官方CoverType解析、保护字段、划分、固定模型；--refine继续同一训练目标至收敛 |
| scripts/rp1/covertype_expansion_v1.py | 数据/任务适配、共同控制、直接嵌入与零水印流程 |
| scripts/rp1/covertype_expansion_v1_execute.py | 旧方法set元数据JSON序列化补丁；不修改算法与阈值 |
| scripts/rp1/covertype_capacity_v1.py | Shehab独立2048行容量配置 |
| scripts/rp1/li2005_comparison_v1.py | Li2005三个数据集的校准、验证与处理对照 |
| scripts/rp1/review_covertype_expansion_v1.py | 文件/输入校验、检测与任务重放、当前总表与覆盖矩阵 |
| scripts/rp1/report_covertype_expansion_v1.py | 从已核对的结果生成报告与当前导航 |
| scripts/rp1/audit_kamran2013_core_v1.py | 真实数值上的公式级负对照；不计完整baseline |
| configs/rp1/covertype_expansion_v1/ | 原始冻结协议、序列化追加记录、Shehab容量配置、Li2005全文配置 |
| configs/rp1/numerical_scope_v4/ | 当前允许方法和独立评价分组；旧v3不覆盖 |
| data/raw/covertype_31/ | 官方ZIP与数据说明 |
| data/derived/covertype_v1/D24/ | 全量10数值字段＋44保护字段、标签、划分、固定分类模型、原始任务输出 |
| results/rp1_covertype_expansion_v1/controls/ | 每数据/阶段的原始、表示、精度处理任务控制 |
| results/rp1_covertype_expansion_v1/execution/ | 数据/方法/阶段/重复：局部水印成品、辅助信息、检测与任务结果 |
| results/rp1_covertype_expansion_v1/zero/ | 数据/方法/阶段/重复：外部证书与基本核验；无修改数据副本 |
| results/rp1_covertype_expansion_v1/mechanism_audit/ | Kamran公式级诊断数据与判定 |
| reports/rp1_covertype_expansion_v1/ | 人可读报告、主表、文献核查、原文与运行日志 |
| docs/*Coverage_Current.csv | 当前直接/零水印方法×数据覆盖，未评价与不兼容分开 |

新增数据继续复用流程：数据准备与schema/约束 → 原始任务基线 → 方法兼容性登记 → 同表示控制 → 嵌入/登记 → 独立校准 → 验证 → 任务、扰动、约束与成本 → 分组主表。只有数据适配、任务定义及方法兼容性需要针对新结构确认。

本批只保存参与比较的局部成品，不为每个方法复制58万行完整数据；零水印原值不变，复用任务结果。历史原始文件、模型、证据和源码依赖不按版本号删除。原保留策略见[v5架构](Project_Architecture_Current_v5.md)。
''')
    print('REPORTS_WRITTEN',summary)

if __name__=='__main__':main()
