"""Publish verified incremental evidence; leave historical reports immutable."""
from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import review_zero_robust_completion_v1 as rev
read,write,sha=rev.read,rev.write,rev.sha

def save(p,text):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
def joined(values):return '、'.join(map(str,sorted(set(values))))
def main():
    s=read(rev.OUT/'summary.json');tables=read(rev.OUT/'tables.json');v=read(rev.OUT/'verification.json');assert v['passed']
    z=tables['zero'];r=tables['robustness'];lookup={(a['method'],a['operation']):a for a in r}
    lines=[]
    for name in rev.h.METHODS:
        a=lookup[(name,'q2')]
        def cell(op):
            t=lookup[(name,op)]
            if not t['receiver_evaluable']:return '接口不支持'
            return str(t['processed_detection_pass'])+'/3'+('（部分不支持）' if t['receiver_unsupported'] else '')
        lines.append(f"| {name} | {a['source_support_samples']} | {a['information_bits']} | {a['clean_source_detection_pass']}/3 | "+' | '.join(cell(op) for op in rev.h.OPS)+' |')
    zero_lines=[]
    for name in rev.z.METHODS:
        rr=[a for a in z if a['method']==name]
        zero_lines.append(f"| {name} | 16 | {sum(a['exact_self_pass'] for a in rr)}/48 | {sum(a['calibrated_self_pass'] for a in rr)}/48 | {sum(a['other_content_accepted'] for a in rr)}/48 | {sum(a['changed_cell_accepted'] for a in rr)}/48 |")
    report=f'''# 剩余零水印覆盖与单数据集鲁棒性补缺

本批已完成48个零水印组合，并将一般水印的新增鲁棒性评价限制在 **D15 Hydraulic一个数据集**。全部结果经过数据/代码哈希核验、检测重放、阈值重算与固定任务复核。没有重新嵌入或训练模型。

| 交付 | 规模 | 当前状态 |
|---|---:|---|
| 数据与方法总规模 | 21数据源；26直接方法＋5零水印 | 范围未扩张 |
| 直接覆盖 | 546组合 | 422已评价（含失败）＋124结构不兼容，未评价0 |
| 零水印覆盖 | 105组合 | **98已评价＋7已知编码退化预检，未评价0** |
| 本批零水印 | 3方法×16数据源＝48组合 | 192登记记录，其中144验证；只有Cui另需48校准记录 |
| 本批一般水印鲁棒性 | 23方法×4处理×3重复＝276记录 | 252新增处理记录＋24旧处理记录复用；所有记录补齐不同内容检查或接收器边界 |
| 鲁棒性接收器状态 | {s['receiver_evaluable']}可运行＋{s['receiver_unsupported']}不支持抽样输入 | 不支持接口单列，不能算作已测得的算法检出失败 |

入口：[546组合统一主表](current_main_table.csv)、[105组合零水印总表](zero_current_main_table.csv)、[新增零水印主表](zero_main_table.csv)、[92行鲁棒性主表](robustness_main_table.csv)、[复核收据](../../results/rp1_zero_robust_completion_v1/verification.json)。重复记录与处理条件不增加方法、数据源或覆盖组合计数。

## 零水印：覆盖与基本核验

新增16数据源为D01、D03、D04、D07、D09、D11、D12、D13、D14、D15、D16、D18、D20、D21、D22、D23。此前D08、D10、D17、D19、D24的结果沿用；BC2009和DCT2018的覆盖不重跑。

Camara/Khan最多登记64条展开数值记录，Cui最多512条，保留全部已选数值字段。原始样本ID与数组坐标可回溯；具体行数、源数组形状和证书大小在主表。**覆盖一个数据源不等于对其全量数据登记**。序列和网格在此使用可逆展开的数值记录，不声称证书理解物理时间或空间含义。

| 方法 | 新增数据源 | 原始精确自核验 | 校准后自核验 | 不同内容误接受 | 单值修改漏检 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(zero_lines)}

这些次数来自每数据源3个密钥/证书，不能当作48个独立数据样本估计总体概率。原数据自核验与错误凭据、不同内容、单值完整性是不同检查；没有零水印精度/抽样鲁棒性实验。

- **Camara**：本批48次自核验全部通过，其他内容全部拒绝；6次单值修改仍接受，发生在D11三次、D12/D16/D21各一次。行列式与主子式特征并非完整数值编码，原有转置碰撞证据继续保留。
- **Khan–Husain**：本批自核验、其他内容、单值修改和错误密钥均满足这些已登记检查；历史保持统计量的置换碰撞仍成立，因此不能升级为完整数据认证结论。
- **Cui–Xu**：D09和D11的校准负例达到满分，冻结阈值大于1，6次验证正例也无法通过，明确登记“无法分离”，不在验证集降低阈值。其余配置中的不同内容和错误凭据误接受分别保留；校准后42次被接受的正例，其单值修改也仍被接受。Cui本来不等同于脆弱完整性算法，单值漏检只限定其完整性能力，不与其他方法混合排名。

证书篡改均被外部冻结摘要拒绝，这依赖本地可信登记模拟，未实现真实认证机构。所有零水印输入哈希保持不变，任务直接复用原始数据的固定模型输出。Camara/Khan每次9个错误密钥仅为诊断；Cui每次39校准/59验证错误密钥与消息组，仍不代表总体误报保证。

## Hydraulic：一般水印鲁棒性

选用Hydraulic是因为已有23种兼容方法、完整60步周期和独立固定分类任务；选择依据不是检测成绩。输入为TS1–TS4四条温度数值序列。19种历史配置使用169个验证周期，SelfID、MomentCorr、SensorStream和Li2005使用64个周期。三种结构不兼容方法ST-Mark、DEM-DCT、ECGMetadata未强行接入；其他数据集的历史鲁棒性结果保留，本批没有新增运行。

四种处理预先冻结：q2、q4按原表示量化步长的2倍/4倍做最近偶数舍入；keep75、keep50按公开ID的固定哈希选择完整周期，分别保留75%/50%向下取整。q是工程表示步长，不自动等于仪器精度。处理后保存回读，不重新嵌入，不做越界修复，不再调整阈值。

| 方法 | 原周期数 | 信息位 | 原检测通过 | 2q | 4q | 保留75% | 保留50% |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

表中“通过”要求正例接受、未水印和不同内容拒绝，并满足冻结的条件错误凭据检查；**不是完整消息恢复次数**。0信息位为存在性检测；SelfID为公开标识比较，不是密钥所有权证明。信息量、参数、辅助信息大小、原数据依赖、完整消息恢复及错误凭据数量都在CSV主表。新记录59组错误凭据；复用QIM/DWT保留199组，不合并作跨方法排名。

AK与Li2005在抽样时保留公开行ID；SensorStream保留完整周期边界。其他方法按原接收器接收紧凑数组；固定位置或窗口索引不能处理时记录接口边界，不用原值填补缺失数据，也不重建水印。Medical-CP部分抽样长度能运行、部分不能，按实际记录报告，不能简单概括成整个方法不支持。

不同内容负例使用相同名义ID：64周期配置使用原v9分离的验证负例，169周期配置使用固定的、不与正例重叠的训练周期，仅作内容区分诊断。固定阈值沿用原校准；这不是跨分布或未知数据误报率估计。

## 能回答的研究问题

1. **不同处理会暴露不同条件限制。** AK和Li2005在保留50%周期后检测3/3，2q与4q均0/3；这是相同成品上比较得到的差异。只增加输入规模不能替代处理验证。
2. **检测保持不等于任务保持。** 当前QIM原预算上限10ticks配置，2q和4q检测均3/3，但2q分类相对处理后未水印对照分别改变8–10个周期，4q改变6–10个。原始嵌入已可能改变分类，因此这些数目是处理后水印额外影响，不全部归因于处理步骤。历史cap2的5/5低预算结果单独保留，未在本批重跑。
3. **存在检测与固定任务同时保持的配置。** Dataset-DWT、Energy-frequency-NN在2q/4q均检测3/3且本批分类标签不变；AK/Li2005在两档完整周期抽样均检测3/3且标签不变。仍需分别满足用途对完整消息、辅助信息和保留数据比例的要求。
4. **原配置失败与处理导致失败必须分开。** 主表同时列原检测次数；原始即0/3的方法不能因处理后0/3就被解释成处理导致崩溃。接口不支持也单独计数。
5. **零水印不修改数据，也仍需核验内容区分能力。** 本批已实证自核验通过与单值修改漏检、错误凭据接受可以同时出现；不应将“原任务完全不变”当作水印功能有效的充分条件。

任务同时保留处理后水印、处理后未水印和原表示对照。在抽样时，只评分相同保留周期的真实目标；精度处理另保留整个验证阶段指标。不同操作反复使用同一批周期，分类变化计数不应相加成独立受影响样本量。消息或密钥重复只有3次，结论限定在本批支持范围、预算、固定模型和四种操作，不能推广为所有科学用途或所有攻击下可用。

## 实现、复核与复用

- [零水印协议](../../configs/rp1/zero_completion_v3/protocol.json)、[单数据集鲁棒性协议](../../configs/rp1/hydraulic_robustness_v1/protocol.json)在正式执行前冻结，包含数据、模型、代码与来源成品哈希。
- 原69份直接成品检测重放通过；本批核验192条零水印登记与276条处理记录。复核包括144条零水印验证、抽样错误凭据、所有可运行接收器检测，以及每方法/操作一次固定任务模型重放和所有重复的指标重算，详见收据。
- 调度器的工作进程回收停滞已通过恢复原任务解决；AK包装复制导致递归错误已用显式包装构造修复，未改算法、参数和阈值。原错误日志保留，[执行修复收据](../../results/rp1_zero_robust_completion_v1/execution_resolution.json)登记所有恢复状态。
- 没有新增嵌入或训练，没有为零水印生成数据副本。24条原处理成品直接引用，历史数据与报告不改写。

本轮规定的剩余覆盖已闭合。下一步若继续实验，应先按新增主表选定需要支持的具体结论：例如对Hydraulic已有成功配置验证一项真实工作流，或补充特定方法的接收器对齐；不默认扩展到全部数据集或再跑全部组合。论文和系统仍暂缓。
'''
    save(rev.REPORT/'report.md',report)
    resolution=dict(unresolved_execution_errors=0,verification_passed=True,
        original_robust_error_log='results/rp1_hydraulic_robustness_v1/errors.json',
        original_error='AK NumericalMethod shallow-copy wrapper recursion',
        receiver_fix='scripts/rp1/hydraulic_receiver_addendum_v1.py',affected_records=6,
        zero_scheduler='original recycling pool stalled; resume without max_tasks_per_child reused completed pairs',
        zero_executor='scripts/rp1/zero_completion_v3_execute.py',records_complete=dict(zero=192,robustness=276))
    err=read(ROOT/resolution['original_robust_error_log']);assert len(err)==1 and err[0]['method']=='AK'
    write(rev.OUT/'execution_resolution.json',resolution)
    scopepath=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json';scope=read(scopepath)
    if 'previous_counts_coverage_scale_v1' not in scope:scope['previous_counts_coverage_scale_v1']=scope['current_counts']
    scope['current_counts']=s;scope['current_evidence']=rel(rev.REPORT/'report.md')
    scope['robustness_completion_policy']='New processing only D15 Hydraulic;23 compatible methods;26 total includes3 structural exclusions; no new zero robustness'
    write(scopepath,scope)
    current='''# 当前数值数据水印 benchmark

**已完成：剩余零水印覆盖＋一般水印单数据集鲁棒性补缺。**

[本轮综合报告](reports/rp1_zero_robust_completion_v1/report.md) · [研究总览](docs/RP1_Benchmark_Overview_Current.md) · [当前架构](docs/Project_Architecture_Current_v6.md) · [适用条件](docs/RP1_Applicability_Conditions_Current.md)

| 内容 | 当前状态 |
|---|---|
| 数据与方法 | 21数值数据源；26项直接嵌入＋5项零水印 |
| 直接覆盖 | 546组合＝422已评价（含失败）＋124结构不兼容；未评价0 |
| 零水印覆盖 | 105组合＝98已评价（含失败）＋7已知编码退化预检；未评价0 |
| 本轮零水印 | 剩余3方法×16数据源＝48组合；192登记/校准/验证记录；不做鲁棒性 |
| 本轮一般水印鲁棒性 | 只用Hydraulic；23兼容方法×4处理×3重复＝276记录，24条旧处理结果复用 |
| 处理条件 | 2q、4q精度处理；保留75%、50%完整采样周期；原成品和原检测阈值不变 |
| 验证与复用 | 检测、阈值、数据与任务复核通过；无新增嵌入、无模型重训 |
| 保留边界 | ST-Mark、DEM-DCT、ECGMetadata不兼容Hydraulic；Kamran2013整体适配待补；Hamadou2011已撤出 |

- [546组合统一主表](reports/rp1_zero_robust_completion_v1/current_main_table.csv) · [直接覆盖矩阵](docs/RP1_Method_Dataset_Coverage_Current.csv)
- [105组合零水印总表](reports/rp1_zero_robust_completion_v1/zero_current_main_table.csv) · [新增48组合结果](reports/rp1_zero_robust_completion_v1/zero_main_table.csv)
- [Hydraulic鲁棒性主表](reports/rp1_zero_robust_completion_v1/robustness_main_table.csv) · [逐次结果](reports/rp1_zero_robust_completion_v1/robustness_validation_details.csv)
- [当前统计](results/rp1_zero_robust_completion_v1/summary.json) · [复核收据](results/rp1_zero_robust_completion_v1/verification.json)

本批发现：AK/Li2005能通过两档完整周期抽样，但精度降低后失败；QIM能通过精度处理检测，但当前预算仍有分类变化；Camara和Cui暴露了内容特征核验边界。完整消息、检测、任务变化和接收器不支持分别报告，不以总分认定科学可用性。

范围为通用/科学数值表、真实序列与数值时空网格，排除图像、音视频、模型权重与生成数据水印。零水印独立分组；覆盖不等于全量数据逐方法处理。论文和系统暂缓。

历史：[覆盖与规模实验](reports/rp1_coverage_scale_v1/report.md)、[CoverType初批](reports/rp1_covertype_expansion_v1/report.md)、[零水印v2](reports/rp1_zero_expansion_v2/report.md)、[综述核查](reports/rp1_rani2022_coverage_audit_v1/report.md)。历史冻结结果不改写。
'''
    save(ROOT/'CURRENT.md',current)
    path=ROOT/'docs/RP1_Benchmark_Overview_Current.md';text=path.read_text()
    start=text.index('**26项直接方法：**');end=text.index('每个数据源的实际选取范围')
    inventory=text[start:end]
    overview='''# 数值数据水印Benchmark：目标与当前进度

目标是在通用与科学数值数据上，比较检测/消息恢复、数值扰动与字段约束、科学指标或固定任务变化、辅助信息和成本，明确适用条件。失败配置仍是有效benchmark结果；未登记用途容差时报告变化，不自行判定普遍科学可用性。范围排除原论文面向图像、音视频、模型权重及生成数据的方案。

当前已完成剩余48个零水印组合与单数据集鲁棒性补缺。论文和系统暂缓。

| 内容 | 当前状态 | 证据 |
|---|---|---|
| 总规模 | 21数值数据源；26直接＋5零水印 | 下方清单 |
| 直接矩阵 | 422已评价＋124结构不兼容＝546，未评价0 | [统一主表](../reports/rp1_zero_robust_completion_v1/current_main_table.csv) |
| 零水印矩阵 | 98已评价＋7已知编码退化＝105，未评价0 | [零水印总表](../reports/rp1_zero_robust_completion_v1/zero_current_main_table.csv) |
| 本批零水印 | 3方法×16数据源；192登记记录；原值不变 | [新增主表](../reports/rp1_zero_robust_completion_v1/zero_main_table.csv) |
| 本批鲁棒性 | 仅Hydraulic；23方法×4处理×3重复；24条旧处理记录复用 | [鲁棒性主表](../reports/rp1_zero_robust_completion_v1/robustness_main_table.csv) |
| 输入规模历史 | CoverType三方法4096/16384行及旧512/2048配置 | [规模主表](../reports/rp1_coverage_scale_v1/scale_main_table.csv) |
| 复核 | 冻结文件、检测、阈值与固定任务复算通过 | [收据](../results/rp1_zero_robust_completion_v1/verification.json) |

'''+inventory+'''
每个数据源的实际字段、行数、完整窗口和展开数值记录以协议及主表为准。21数据源覆盖不代表全量数据都逐方法嵌入/登记。重复、处理和规模配置不增加方法/数据源数量。密钥重复仅描述同一划分下的稳定性。

本轮Hydraulic四种处理为2q/4q精度降低、75%/50%完整周期保留，原检测阈值和辅助信息固定。201条接收器可运行，75条为紧凑抽样输入不支持；后者不是测得的算法检出失败。ST-Mark、DEM-DCT、ECGMetadata结构不兼容本数据；其他数据的历史结果保留，没有新增运行。

AK/Li2005在抽样后可检测但不耐当前精度处理；QIM当前较大预算下精度处理检测通过仍有分类变化。零水印自核验不能替代内容区分与完整性检查；Camara单值漏检、Khan历史统计碰撞、Cui正负例不可分等边界均保留。详见[综合报告](../reports/rp1_zero_robust_completion_v1/report.md)和[适用条件](RP1_Applicability_Conditions_Current.md)。

当前协议内待评价组合已清零，7个BC编码退化仍明确为预检而非新实测。Kamran2013整体适配未完成但不阻塞本批；Hamadou2011已按用户决定撤出。

下一步只围绕主表中的明确证据缺口选择实验，不默认增加全部数据×全部方法×全部处理组合。历史低预算结果先复用；是否扩展某个接收器或真实处理流程，由待支持的用途结论决定。

入口：[当前总入口](../CURRENT.md)、[总体规划](RP1_Benchmark_Master_Plan.md)、[评价方案](RP1_Evaluation_Design_v1.md)、[当前方法范围](../configs/rp1/numerical_scope_v4/method_scope.json)、[项目架构](Project_Architecture_Current_v6.md)。
'''
    save(path,overview)
    path=ROOT/'docs/RP1_Applicability_Conditions_Current.md';old=path.read_text();history=old[old.index('| 配置 |'):]
    applicability='''# 当前适用条件简表

当前26直接方法、5零水印、21数据源；直接422实测与124不兼容分开，零水印98实测与7编码退化预检分开。以下结论限定在已验证配置内。

| 配置 | 最新证据 | 限定条件 |
|---|---|---|
| AK / Hydraulic | 保留75%与50%周期均检测3/3、分类不变；2q/4q检测0/3 | 原公开行ID随周期保留；存在性检测，不恢复外部消息 |
| Li2005 / Hydraulic | 两档周期保留均检测3/3、分类不变；2q/4q检测0/3 | 64周期原成品，完整指纹与检测分别记录 |
| QIM / Hydraulic / cap10 | 2q/4q检测各3/3；分别改变8–10/6–10个周期分类 | 检测通过不等于用途保持；原嵌入也有影响，不全归因于处理 |
| Dataset-DWT、Energy-frequency-NN / Hydraulic | 2q/4q检测各3/3、分类不变 | 紧凑周期抽样接收器不支持；Energy依赖既有共享模型 |
| SelfID / Hydraulic | 2q与保留75%检测3/3，保留50%为2/3；分类不变 | 公开候选标识核验，不是秘密密钥证明；完整消息单列 |
| Camara新增16数据源 | 自核验48/48、其他内容均拒绝；单值修改漏检6/48 | 数值记录范围有限，历史转置碰撞仍成立 |
| Khan–Husain新增16数据源 | 自核验与本批负例/单值检查通过 | 历史保统计置换碰撞仍成立，不能保证全部变更检测 |
| Cui新增16数据源 | 精确自核验48/48，独立校准后42/48；部分内容/凭据误接受 | D09/D11校准负例满分，阈值大于1；不调低验证阈值 |

[最新综合报告](../reports/rp1_zero_robust_completion_v1/report.md) · [鲁棒性主表](../reports/rp1_zero_robust_completion_v1/robustness_main_table.csv) · [新增零水印主表](../reports/rp1_zero_robust_completion_v1/zero_main_table.csv)。鲁棒性新增实验仅Hydraulic；零水印无鲁棒性实验；任务在相同保留目标上评分。原配置已失败、处理后检测失败、接收器不支持分别记录。不同消息量、原数据依赖、支持规模和负例池不能直接合并排名。

## 覆盖与规模实验的历史条件

'''+history
    save(path,applicability)
    path=ROOT/'docs/Project_Architecture_Current_v6.md';text=path.read_text()
    text=text.replace('results/rp1_coverage_scale_v1/summary.json','results/rp1_zero_robust_completion_v1/summary.json').replace('reports/rp1_coverage_scale_v1/current_main_table.csv','reports/rp1_zero_robust_completion_v1/current_main_table.csv')
    text=text.replace('更新当前入口请使用coverage_scale的tables命令。','当前入口由最新publish_zero_robust_completion_v1生成；旧生成器不应覆盖当前导航。')
    marker='<!-- zero-robust-current -->'
    if marker in text:text=text.split(marker)[0]
    text+='''
<!-- zero-robust-current -->
## 最新零水印覆盖与单数据集鲁棒性

| 位置 | 内容 |
|---|---|
| scripts/rp1/zero_completion_v3.py | 剩余48个零水印组合的原值登记/负例/单值完整性评价 |
| scripts/rp1/zero_completion_v3_execute.py | 相同冻结任务的恢复调度器；复用已完成结果 |
| scripts/rp1/hydraulic_robustness_v1.py | 仅D15的一般水印处理评价，原成品/阈值/模型复用 |
| scripts/rp1/hydraulic_receiver_addendum_v1.py | AK公开行ID接收器包装构造修复；算法不变 |
| scripts/rp1/review_zero_robust_completion_v1.py | 独立重放、哈希与阈值检查、相同目标任务复核、主表 |
| scripts/rp1/publish_zero_robust_completion_v1.py | 本轮报告与当前入口更新 |
| configs/rp1/zero_completion_v3/、hydraulic_robustness_v1/ | 冻结协议及两个实现执行追加记录 |
| results/rp1_zero_completion_v3/execution/ | 数据/方法/阶段/重复：证书与核验，不复制数据 |
| results/rp1_hydraulic_robustness_v1/processing/D15/ | 方法/操作/重复：处理成品与检测/任务结果；旧24条直接引用 |
| results/rp1_zero_robust_completion_v1/ | 当前统计、复核与执行修复收据 |
| reports/rp1_zero_robust_completion_v1/ | 当前总表、零水印总表、新增分组结果与综合报告 |

当前零水印98实测＋7预检退化，未评价0；鲁棒性只新增一个数据集。原输入、模型、历史成品和冻结代码保留。没有新嵌入或训练任务。
'''
    save(path,text)
    path=ROOT/'docs/RP1_Evaluation_Design_v1.md';text=path.read_text();start=text.index('**范围更新');end=text.index('\n\n',start)
    text=text[:start]+'''**当前范围更新：后续用户已重新开启数值零水印，现有26项直接方法＋5项零水印分别评价。生成数据、图像/音视频/模型水印仍排除，WGTD、TAB-DRW、Physics-aware不回归。零水印只做登记/基本核验、负例、完整性与成本，不新增鲁棒性实验；一般水印最新鲁棒性补缺仅在Hydraulic运行。第7节G及第12节生成数据内容仍为历史设计，零水印执行以[最新协议与报告](../reports/rp1_zero_robust_completion_v1/report.md)为准。**'''+text[end:]
    save(path,text)
    print('PUBLISHED',rel(rev.REPORT/'report.md'),flush=True)

def rel(p):return str(p.relative_to(ROOT))
if __name__=='__main__':main()
