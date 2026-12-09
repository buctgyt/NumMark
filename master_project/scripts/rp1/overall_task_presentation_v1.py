"""Readable task comparisons and condition questions, using saved results only."""
import csv
import json
from collections import defaultdict


def fmt(value):
    value = float(value)
    return '0' if value == 0 else f'{value:.7g}'


def span(values, scale=1):
    values = [float(x) * scale for x in values if x is not None]
    if not values:
        return '—'
    lo, hi = min(values), max(values)
    return fmt(lo) if lo == hi else f'{fmt(lo)} ～ {fmt(hi)}'


def table(headers, rows):
    def cell(x):
        return str(x).replace('|', '／').replace('\n', ' ')
    return ('| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---'] * len(headers)) + '|\n'
            + ''.join('| ' + ' | '.join(map(cell, r)) + ' |\n' for r in rows) + '\n')


def qualified(row):
    return row['native_accept_all'] == 'True' and row['constraints_all'] == 'True'


def task_row(r):
    return [r['method'], span(json.loads(r['represented_task'])),
            span(json.loads(r['watermarked_task'])), span(json.loads(r['loss_values'])),
            span([float(r['ber_min']), float(r['ber_max'])], 100) if r['ber_min'] else '不适用',
            '满足' if qualified(r) else '未满足']


def render_task_sections(primary, out):
    groups = defaultdict(list)
    for r in primary:
        groups[r['condition_group']].append(r)
    assert sum(len(v) > 1 for v in groups.values()) == 76
    flat = []
    appendix = '''# 全部已评价配置：无水印对照与水印后的任务结果

一行是一个方法在一个数据集上的已保存配置，范围是该配置各份凭据结果的最小值到最大值；不是跨方法范围，不是置信区间。全部639项均保留，包括未满足核验或约束的配置。其余未评价组合见总报告覆盖表。

无水印对照指经过相同数值转换与预处理、尚未嵌入水印的输入。分类变化为F1下降百分点，RMSE变化为相对增加百分比：正值为下降，负值为改善。科学变化指标保留原单位，其对照为0表示与自身的差异为0。

按既有条件组展示，组内控制输入、模型、评分范围、可处理范围、预算、功能、消息长度和原始参考访问类别。编码冗余、具体消息位模式、实际修改比例、辅助文件和参数仍可不同；这些是当前配置比较，不能解释成全部资源等价的算法排名。

“满足”只指原生正凭据核验与字段／预算条件，消息误码另列。BER不适用的方法在实验一按原生规则报告。F1不变不代表每个预测标签不变。辅助文件字节数不代表接收端全部信息开销。

'''
    for g, rr in sorted(groups.items()):
        rr = sorted(rr, key=lambda r: r['method'])
        assert all(json.loads(r['conditions']) == json.loads(rr[0]['conditions']) for r in rr)
        cond = json.loads(rr[0]['conditions'])
        appendix += f"## {rr[0]['dataset']} {rr[0]['dataset_name']}：{g}\n\n"
        appendix += (f"任务指标：{rr[0]['task_metric']}；变化单位：{rr[0]['loss_unit']}；"
                     f"信息位：{rr[0]['information_bits']}；原始参考访问：{rr[0]['reference_access']}。\n\n")
        appendix += table(['方法', '无水印对照', '水印后得分／输出差异', '任务变化', 'BER（%）', '核验与约束'], [task_row(r) for r in rr])
        appendix += table(['方法', '参数', '编码位', '辅助文件B', '实际修改比例', '评分样本数'],
                          [[r['method'], r['parameters'], r['coded_bits'], r['auxiliary_bytes'], r['modified_fraction'], r['full_scored_samples']] for r in rr])
        for r in rr:
            for i, p in enumerate(json.loads(r['source_records'])):
                appendix += f"[{r['method']}：记录{i}](../../{p}) "
            appendix += '\n\n'
            flat.append({k: r[k] for k in ['dataset', 'dataset_name', 'method', 'condition_group', 'conditions',
                         'task_metric', 'represented_task', 'watermarked_task', 'loss_values', 'loss_unit',
                         'ber_min', 'ber_max', 'native_accept_all', 'constraints_all', 'parameters',
                         'information_bits', 'coded_bits', 'auxiliary_bytes', 'modified_fraction',
                         'full_scored_samples', 'source_records']})
    (out / 'experiment2_method_results.md').write_text(appendix)
    with (out / 'experiment2_method_results.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)

    text = '''### 3.1 用实际变化描述整体结果，不以自定界限判断用途

用途主集合为362个配置：分类156个、RMSE类170个、科学输出主指标36个。它们满足原生正凭据核验与字段／预算条件；不代表消息都完整恢复，也不代表满足具体用途要求。

正文取消“描述性阈值”及其累计比例表。旧统计保留为历史补充，不参与方法排序或可用性判断。整体差异通过“方法×数据集”图展示，具体差异通过水印前后得分展示。

在当前主集合中，Hydraulic/QIM的分类下降最突出：macro-F1从1降至约0.94128—0.96500，对应下降3.50—5.87个百分点。不能把这一子集的观察扩写成“所有已测方法影响都小”：例如未通过核验的Hydraulic/Ontology-guided仍有约32.81个百分点的平均下降，完整逐配置表保留此类失败结果。

任务分数保持只是一个结果：BER、数值误差和科学计算输出仍需分别看。固定模型得分的微小改善也不解释成水印具有训练收益。

### 3.2 改为直接比较：无水印得分 → 水印后得分 → 变化量

取消原来的跨方法“对照范围／变化中位数／变化范围”概览表。完整范围改由[全部639项逐方法结果](../reports/rp1_overall_comparison_v1/experiment2_method_results.md)展示，按数据集和既有条件组分开；[CSV](../reports/rp1_overall_comparison_v1/experiment2_method_results.csv)保留参数、信息位、编码位、辅助信息、修改范围和评分范围。

下面用两个条件组说明如何读表，每组的全部已测方法均列出。范围只来自同一方法的三份已保存凭据，不再先取最大下降再跨方法求中位数。

**Hydraulic：分类任务，macro-F1越高越好。** 同组10项配置具有相同输入、模型、评分位置、预算和64位指定消息长度。编码冗余与辅助信息没有强行统一，因此只能比较这些配置的观测结果。无水印对照为相同预处理后的输入。

'''
    hydro_group = next(r['condition_group'] for r in primary if r['dataset'] == 'D15' and r['method'] == 'QIM')
    hydro = sorted(groups[hydro_group], key=lambda r: r['method'])
    text += table(['方法', '无水印F1', '水印后F1', 'F1下降（百分点）', 'BER（%）', '核验与约束'], [task_row(r) for r in hydro])
    text += '''**可以观察到的次序：** 同组满足核验与约束的9项配置中，HGW、NSHGW、Sion、WATERMILL、SDHSW、Farfoura-PEE、GAHSW、SCPW在F1保持上并列，QIM下降更大；这9项的消息BER均为0。Shehab的消息恢复失败仍展示，但不放入“有效水印下的用途排序”。不能据此说QIM在所有参数或数据上均较差，第二步已有强度调整反例。

**Bike Sharing：回归任务，RMSE越低越好。** 下列是另一共同条件组；RMSE相对增加为负表示得分改善，不表示数据更接近原值。该任务得分差异较小，应同时看差值和重复范围，不能仅按末位小数作推荐。

'''
    bike_group = next(r['condition_group'] for r in primary if r['dataset'] == 'D03' and r['method'] == 'QIM')
    bike = sorted(groups[bike_group], key=lambda r: r['method'])
    text += table(['方法', '无水印RMSE', '水印后RMSE', 'RMSE相对增加（%）', 'BER（%）', '核验与约束'], [task_row(r) for r in bike])
    text += '''例如QIM的RMSE约70.90725—70.91447，GAHSW约70.93224—70.93681，均完整恢复消息，但差值相对于约70.917的对照很小。这个数值次序不等于已经证明实际用途差异。

科学计算在3.3按各自输出和单位呈现；零水印输入不变，不与修改数据的方法竞争任务保持名次。

'''
    return text


def write_condition_analysis(root, v):
    out = root / 'reports/rp1_overall_comparison_v1'
    stage = v['stages']; rep = v['rep']; mapping = v['mapping']
    text = '''# RP1第二步：从整体差异中解释比较条件

日期：2026-11-01。依据：已有三项核心实验及保存的对照结果。本轮是描述性分析与问题筛选；没有新增嵌入、检测、训练或攻击。结论针对当前实现和参数，不预先写成用户必须采用的推荐规则。

## 1. 第一步完成到哪里，排名成立到哪里

整体展示已基本完成：40项实现、22个数据集；有失真639个实测组合与109个未评价组合分别列出；33项方法有规模成本结果；12个数据集有科学指标；Forest有14项方法的正式攻击结果，其中13项具有消息BER。未评价组合、7项成本缺测以及22份统计量明细缺失仍保留为缺口。

现有76个多方法条件组涵盖459个配置。组内可以按具体指标比较当前配置；仍有消息位模式、编码冗余、辅助文件、实际处理比例及有限选参差异。**已形成的是特定条件和指标下的观测次序，尚未形成所有baselines的稳定总排名。** 排名不是完成benchmark的唯一目标；解释次序为何改变、何时无法区分，同样是结果。

| 比较条件 | 已观察到的次序或并列 | 可以说什么 | 不能说什么 |
|---|---|---|---|
| Hydraulic共同条件组，原生核验与约束满足，BER=0 | 8项配置F1保持并列；QIM下降3.50—5.87个百分点 | 当前QIM默认配置在这个任务上的影响更大 | QIM所有参数都更差；8项并列方法可以按F1再排先后 |
| Bike Sharing共同条件组，QIM与GAHSW均BER=0 | QIM的RMSE更低，但差值很小 | 已有数值上的先后 | 得分微差已达到实际用途或统计显著性标准 |
| Forest正式攻击，50%删除／更新 | 删除：ATBaM BER4.06%低于QIM50.54%；更新：QIM6.42%低于ATBaM14.30% | 两个已测配置的相对次序随操作改变 | 所有资源等价的算法优劣；将不同攻击混成总名次 |
| 同一成本组、同一输入规模 | 可分别按嵌入与检测时间排序，原表给出实际耗时 | 某配置完成其实际处理工作的耗时 | 耗时更低就整体更好；有处理上限的方法完成了等量工作 |

攻击前平均BER也不同：上述正式Forest配置QIM约0.52%，ATBaM为0；攻击后的总误码不是新增误码。成本、主任务与正式攻击往往不是同一配置，不能拼成一条“全面领先”的记录。

## 2. 优先解释的三个问题

选择依据是差异是否会改变候选或参数选择、是否有现成对照、是否存在可检查的反例。不是先挑显著结果，也不新增一批任务来凑结论。

### P0-1：为什么有的配置任务保持，消息却恢复失败？

整体来源：Forest中HGW、NSHGW的任务得分可以保持，但消息有错误。已有A/B代表输入的分阶段结果如下；它们是独立的一批配置，不与历史主表平均。

'''
    ss = [r for r in stage if r['dataset'] == 'D24' and r['method'] in ['HGW', 'NSHGW', 'SCPW', 'QIM']]
    text += table(['方法／参数', '输入', '原生嵌入BER（%）', '舍入后BER（%）', '预算限制后BER（%）', '预算处理修改单元数'],
                  [[r['method']+'/'+r['parameter'], r['input'], fmt(100*float(r['proposal_ber'])), fmt(100*float(r['rounded_ber'])), fmt(100*float(r['saved_ber'])), r['projection_changed_cells']] for r in ss])
    text += '''**已支持的解释：** 当前HGW、NSHGW、SCPW适配在预算限制阶段修改了编码所需数值，BER在该阶段由0增加。原因已定位到具体处理步骤，不能笼统写为“数据分布不适用”。

**反例：** QIM在同批Forest输入中也经历预算处理，却仍BER=0；Hydraulic的HGW、NSHGW无需该修正且恢复完整。预算处理并非必然破坏所有方法。

**尚未支持：** 原算法所有参数都不能满足预算；或取消预算后这些方法就可供用户使用。原生结果超出预算，本身也不符合该比较条件。

**后续最小动作：** 若最终要推荐这些方法用于Forest，才需要验证原生参数能否直接满足预算。若本阶段只解释当前失败，现有阶段证据已经足够，不需重复嵌入。

### P0-2：为什么同一方法在删除和更新下的相对表现不同？

整体来源：正式Forest曲线中QIM与ATBaM的相对次序随攻击类型反转。已有代表输入上的记录操作对照进一步区分了数值改变与记录对应关系改变。

'''
    mm = [r for r in mapping if r['kind'] == 'record_operations' and (r['method'], r['parameter']) in [('QIM', '2'), ('ATBaM-adapted', '1')]]
    text += table(['方法／参数', '输入', '操作', '操作前BER（%）', '操作后BER（%）'],
                  [[r['method']+'/'+r['parameter'], r['input'], {'shuffle_rows_keep_ids':'重排记录，保留ID', 'rewrite_ids_keep_rows':'保留顺序，重写ID'}[r['operation']], fmt(100*float(r['baseline_ber'])), fmt(100*float(r['ber']))] for r in mm])
    text += '''**已支持的解释：** 当前QIM适配依赖接收数值的位置对应；当前ATBaM适配依赖记录ID。数值不变时，改变其依赖的对应关系也会破坏恢复；改变另一种关系则可以保持BER=0。

**解释限度：** 这解释了接收端对应关系这一条件的影响，并没有证明它是正式曲线差异的唯一原因。正式曲线与此处诊断的参数、凭据不同；编码冗余及攻击前BER也不同。

**后续最小动作：** 先保留“保序／保留ID”作为使用条件。已有删除诊断提供原始位置映射后BER显著降低，但这需要额外信息，不能当成原方法免费的鲁棒性提升。若不主张完全解释曲线，无需扩大攻击数据集。

### P0-3：用途劣势来自方法本身，还是当前参数？

整体来源：历史主表Hydraulic/QIM的F1下降突出。现有另外两份输入中，仅比较同一方法强度10与2：

'''
    pp = [r for r in rep if r['dataset'] == 'D15' and r['method'] == 'QIM']
    text += table(['输入', 'QIM强度', 'BER（%）', '无水印F1', '水印后F1', 'F1下降（百分点）', 'NRMSE'],
                  [[r['input'], r['parameter'], fmt(100*float(r['ber'])), fmt(r['macro_f1_before']), fmt(r['macro_f1_after']), fmt(r['f1_loss_pp']), fmt(r['nrmse'])] for r in pp])
    text += '''**已支持的解释：** 当前参数可以改变用途比较：输入A将强度10调为2，F1下降从9.5个百分点变为0，消息仍完整恢复。默认参数的劣势不能直接解释成方法固有劣势。

**反例与限度：** 输入B在两种强度下F1均为1；因此“强度10必然损害任务”不成立。强度改变同时改变扰动幅度与修改比例，尚不能把收益唯一归因于某一个因素。当前A/B本身不能估计任意新输入上的收益概率。

**后续最小动作：** 如要形成参数推荐，先与相同配置的恢复、预算和用途记录配对；Hydraulic这批配置没有同配置正式攻击证据，不能借用Forest曲线证明其鲁棒。现阶段的结论是“需要按用途选择参数”，不是“强度2普遍最优”。

## 3. 保留为辅助解释的内容

| 现象 | 已有解释与证据 | 边界 |
|---|---|---|
| 低NRMSE不一定产生更小科学输出变化 | DEM共同3,844个评分位置中，Gort的NRMSE约0.002399低于GAHSW的0.002677，但坡度变化RMSE约0.803095°高于0.701452° | 坡度依赖邻域差分，整体误差不能唯一决定差分误差；尚未隔离造成方法差异的具体空间模式 |
| MHW事件成员相同，其他科学输出仍不同 | OISST A/B中HGW与NSHGW均保持事件成员，但NSHGW事件类别改变2／1个单元日，HGW为0 | 不能把保持某个输出扩写为全部科学输出保持；没有实际用途容差结论 |
| 有的方法规模增长时耗时变化小 | HGW处理位置上限16,384个数值；64倍行数增长下嵌入时间约1.48倍 | 必须同时报告实际处理量，不能解释为处理所有数据时的常数复杂度 |
| HGW／NSHGW的低扰动与稀疏修改、辅助信息并存 | 22个共同输入中均比QIM修改更少、NRMSE更低；完整恢复配对子集分别10与14个数据集 | 这是关联，辅助信息、参数、冗余同时变化，不能认定单一原因 |

## 4. 接下来如何形成成果

先把上述三个问题写成“整体差异—条件对照—反例—使用条件”的解释：预算处理影响编码保持；接收端需要保留对应关系；方法选择与参数选择应联合进行。它们都已经有数据支撑，不必先启动新实验才能开始写分析。

需要补实验的触发条件只有：希望把当前解释扩大成更强的推荐。例如推荐某个Forest适配需要验证预算内原生参数；宣称某参数同时具有任务与鲁棒性优势需要同配置证据。没有这一主张时，不为了扩规模重复运行。最终选择建议应与支持它的具体配置对应。

本轮没有证明全局最优方法或通用可用性标准，也没有把任务分数保持替代水印恢复。

## 5. 数据来源与复核范围

- [整体比较及逐配置任务表](RP1_Three_Core_Experiments_Overall_Analysis.md)。
- [阶段BER与预算修改](../reports/rp1_core_findings_v1/budget_stages_rechecked.csv)。
- [记录操作与接收端对应诊断](../reports/rp1_core_findings_v1/receiver_ber_recalculation.csv)。
- [参数与A/B用途结果](../reports/rp1_overall_comparison_v1/representative_configurations.csv)。
- [DEM与OISST证据、跨数据集修改范围对照](RP1_Core_Findings_and_Benchmark_Value.md)。

数据来源与派生表可追溯；本轮计算仅用于展示，未新增任何实验观察。统计解释按11类风险检查：不跨组汇总名次、不把组间差异推到个体输入、明确筛选条件、不由筛选子集推因果、不将正凭据通过当总体可信概率、不将极端案例调参收益外推、保留失败和未评价、问题筛选标明为探索性、不事后调整阈值制造优劣、关联不作单因素因果、阶段先后与操作对照分别陈述。未进行显著性检验或声称显著优越。
'''
    (root / 'docs/RP1_Condition_Explanation_Analysis.md').write_text(text)
