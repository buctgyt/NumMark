"""Update navigation only after all formal results and reviews are complete."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_scientific_expansion_v3'
s=json.loads((OUT/'reports/summary.json').read_text())
a=json.loads((OUT/'review/summary.json').read_text())
assert s['new_protocol_status']=={'complete':107,'incompatible':1},s['new_protocol_status']
assert a['audit_pass'] and set(a['datasets'])=={'D14','D15','D16','D18','D19','D20'}
count=s['new_validation_records'];passed=s['new_detection_pass'];stable=s['new_detection_all_three_combinations']
summary=f'本批18项数值方法×6个数据集共108个组合：107个完成开发、3次校准和3次验证，1个因结构不兼容保留。{count}份验证中{passed}份通过检测检查，{stable}个组合三次均通过。检测通过数不等于科学用途适用数。'
links='[本批交付报告](../results/rp1_scientific_expansion_v3/report.md) · [180行当前主表](../results/rp1_scientific_expansion_v3/reports/current_main_table.csv) · [17数据源清单](../results/rp1_scientific_expansion_v3/reports/dataset_inventory.csv) · [独立复核](../results/rp1_scientific_expansion_v3/review/report.md) · [v3协议](RP1_Scientific_Expansion_Protocol_v3.md)'
master=ROOT/'docs/RP1_Benchmark_Master_Plan.md'
src=(OUT/'provenance/entry_docs_before_v3'/master.name).read_text()
head=f'''# RP1 Benchmark总体研究与实施规划

**当前范围与交付（2026-10-22，优先于下方历史批次）：**限定数值型数据水印，排除图像、音频、视频、模型水印。33项登记保留30项数值方法文献＋QIM机制参照；MIC/NearLossless退出主比较，EuroSAT停止核心扩展。新增ERA5、CAMELS-US、PTB-XL真实数值数据，复用18项方法接口，并扩大HAR、Hydraulic、Appliances的允许嵌入范围。{summary}

**直接入口：**{links}。

当前17个独立数值数据源=历史7个＋当前10个。当前主表18方法×10数据集=180个组合，169个完成、11个不兼容；保留v2/v3协议标签。历史索引234行包含新旧配置，不能当作234个独立方法—数据集组合，也不是完整18×17比较。HAR、Hydraulic、Appliances现覆盖完整可评分输入；PTB-XL验证阶段仍为预选256/2158条完整记录允许嵌入，ERA5限选定欧洲4×4区域，CAMELS限选定流域。具体实际修改比例逐方法报告。

本批为单档预算、固定任务模型推理协议；数据表示误差、额外水印误差、检测、字段约束和任务变化分开报告。D16已有8处违规来自定点表示，不能全部归为水印新增损坏。新旧批次还改变了密钥/上下文和记录映射，不能将性能差异单独归因于修改范围。下一步依据跨数据集结果选择参数或处理操作实验，不重复已完成的相同配置；生成、零水印及专用结构方法仍需分协议推进。

'''
body=src[src.index('## 历史批次记录'):]
body=body.replace('| [数值方法正式比较](../results/rp1_numerical_methods_v2/report.md) | 查新增七数据集、18方法的校准、验证、任务与约束结果 |','| [当前跨数据集正式比较](../results/rp1_scientific_expansion_v3/report.md) | 查新增科学数据、大范围评价、180行当前主表与17来源清单 |')
body=body.replace('商业分类、运营预测、海洋事件、遥感分类、物理模拟','商业分类、运营预测、海洋事件、气象/水文预测、生理数值序列分类、物理模拟')
body=body.replace('已冻结并执行12方法×3数据集共同协议；全33项／攻击协议待扩展','已冻结并执行18方法×10数据集的分版本协议；其余范围内方法及攻击协议待扩展')
body=body.replace('12项接入共同协议运行器；历史通用CLI保留5项','18项接入批量数值接口，支持表格、实体序列、时空网格及12导联数值序列；历史CLI保留')
body=body.replace('首轮完成：真实UCI＋既有OISST子集；30项配置、27份成品、3项实现不适用','试运行已推进至跨数据集正式比较；首轮UCI/OISST证据保留原协议')
body=body.replace('已有12方法固定参数主表；其余21项及攻击／曲线未完成','18方法×10数据集当前主表180组合，169完整、11不兼容；范围内其余方法、系统参数曲线及攻击尚未补齐')
body=body.replace('| 待重组 |','| 已有跨数据主表、检测图与任务变化图；旧OISST论文初稿仍需按当前范围重组 |')
master.write_text(head+body)
p=ROOT/'docs/RP1_Numerical_Expansion_Plan_v1.md'
src=(OUT/'provenance/entry_docs_before_v3'/p.name).read_text()
start=src.index('## 当前进展：');end=src.index('## 1. 范围与实际规模')
old=src[start:end].replace('## 当前进展：18项方法的正式比较已完成','## 历史v2：18项方法×7数据集')
new=f'''## 当前进展：三个科学数据集与扩大评价范围已完成

{summary}

{links}。

新增气象ERA5、水文CAMELS-US、生理数值序列PTB-XL；同时将HAR、Hydraulic、Appliances从旧稀疏修改范围扩展为完整可评分输入范围。PTB-XL共21799条波形、21388条可评分，正式验证对256/2158条完整记录允许嵌入；完整验证、共同修改范围、实际修改子集分别评分。ECG为数值采样序列，不引入图像或音频水印方案。

当前主表180个组合中169个完成、11个不兼容；234行历史索引保留v2/v3版本，17个独立数据源不等于完整18×17实验。检测失败和约束失败均保留任务结果。共同1%训练标准差预算不等于用途容差；CAMELS当前任务模型仍有指标弱于持续性基线，PTB-XL不据此主张临床有效性。

运行入口为 `scripts/rp1/scientific_expansion_v3.py`；数据准备脚本分别为 `prepare_era5_v3.py`、`prepare_camels_v3.py`、`prepare_ptbxl_v3.py`。冻结输入和代码见 `configs/rp1/scientific_expansion_v3/D*.json`。报告、独立复核与封存脚本分别为 `report_scientific_expansion_v3.py`、`verify_scientific_expansion_v3.py`、`finalize_scientific_expansion_v3.py`，均位于 `scripts/rp1/`。已有成品可直接复算，不应为获得更好结果反复重跑。

'''
src=src[:start]+new+old+src[end:]
src=src.replace('- 现有7个数值数据集，加本批7个真实新数据集，共14个已取得数据源。本批7个先在v1完成原始任务和开发接口检查，现已在v2完成上述正式水印比较。','- 历史7个数值来源＋v1/v2新增7个＋v3新增3个，共17个独立数据源；不同版本、时间分辨率及密钥重复不重复计数。')
src=src.replace('- 正式版按16—20个独立数据源规划。矩阵中的ERA5、CAMELS、PTB-XL、Sleep-EDF仅为未来候选，加入后为18个；不计为已下载或已验证。气象/水文/生理信号是后续覆盖缺口。','- 原规划16—20个独立数据源，当前已取得17个。ERA5、CAMELS-US、PTB-XL已完成本批实验；Sleep-EDF仍未接入。新增数据规模与统一方法覆盖率分别统计。')
src=src.replace('首批重点增加数值表格和真实序列，未增加新的空间网格数据。空间/时空数组覆盖暂依赖OISST和PDEBench既有子集；不能因总数增加而宣称所有结构覆盖充分。','历史v1首批增加数值表格和真实序列；当前v3已加入ERA5规则时空网格，与OISST/PDEBench既有子集共同覆盖此结构。空间范围、时间分辨率和任务仍有限，不能因数据总数增加而宣称所有结构覆盖充分。')
src=src.replace('这里的正式命令当前只覆盖两个代表机制。其余方法需新增明确适配配置和版本，不能直接将名称填入JSON就声称可执行。整数方案不能静默把连续数据粗量化；如引入固定点表示，必须另加同表示未水印对照。RCV/Dataset-DWT的现小时/日接口须改为明确采样间隔、实体与窗口内索引后再接HAR/液压/10分钟用电数据。','以上是历史v1命令，仅覆盖当时两个代表机制。当前v2/v3的18项数值适配、同表示控制以及RCV/Dataset-DWT采样间隔和实体窗口适配均已实施，入口见页首；新增方法仍须明确版本和比较条件。')
src=src.replace('本轮已完成共享字段精度/表示与序列采样适配，并形成126组合的正式矩阵。118个先前结构候选中，114个进入完整验证，4个保留容量/字段限制；另8个静态表格—时序方法组合结构不兼容。','当前已形成180组合主表：169个完整、11个不兼容；v2的126行仅作为历史版本记录。')
src=src.replace('Hydraulic任务较容易','Hydraulic原始干净任务较容易但部分水印配置出现明显性能下降')
p.write_text(src)
exposure=json.loads((OUT/'reports/exposure.json').read_text())
ptb=[r for r in exposure if r['dataset']=='D20']
ptb_full=[r['metrics']['full_phase']['watermarked']['macro_f1']-r['metrics']['full_phase']['represented']['macro_f1'] for r in ptb]
ptb_common=[r['metrics']['common_support_exposed']['watermarked']['macro_f1']-r['metrics']['common_support_exposed']['represented']['macro_f1'] for r in ptb]
report=f'''# RP1 本批交付：三个科学数据集、批量方法复用与跨数据集合并

日期：2026-10-22。用户指定的四项工作已完成。{summary}

| 交付 | 实际完成内容 | 证据 |
|---|---|---|
| 新增三个科学数据集 | ERA5：810个时空块、欧洲4×4网格、5字段，下一6小时温度预测；CAMELS-US：18个选定流域、6706个32日窗口，下一日流量预测；PTB-XL：21799条12导联数值ECG，五类多标签固定模型分类 | [ERA5](era5/report.md)、[CAMELS](camels/report.md)、[PTB-XL](ptbxl/report.md) |
| 批量复用方法接口 | 18项数值方法；6数据集共108组合，107完整、1结构不兼容；检测失败保留任务与质量评价 | [本批主表](reports/v3_main_table.csv) |
| 扩大实际评价范围 | HAR验证允许范围10→2947窗口、Hydraulic34→169周期；Appliances覆盖全部原始阶段行及2955个可评分预测起点。按全量、共同修改范围、实际修改子集分别评价 | [范围与任务结果](reports/exposure.csv) |
| 合并跨数据集结果 | 180行当前比较表、234行版本索引、17个独立数据源清单；原协议与新协议保留身份 | [当前主表](reports/current_main_table.csv)、[版本索引](reports/protocol_history_index.csv)、[数据源](reports/dataset_inventory.csv) |

PTB-XL的全量数据准备和全量任务评分，不等于全量嵌入：验证共同范围为预先固定的256/2158条完整ECG。ERA5与CAMELS也只代表登记区域、流域、时段和任务。18项方法为现有数值适配版本，不宣称逐篇完整复现。

## 结果与解释

[完整跨数据集报告](reports/report.md)集中列出检测、任务变化、实际修改范围和比较边界。主要观察：

- 任务影响依赖方法与数据：本协议中HAR macro F1最大下降约0.00890，Hydraulic最大下降约0.34057；ERA5温度RMSE变化约−0.00103至+0.00354 K，CAMELS流量RMSE变化约−0.000586至+0.00146 mm/day。这些范围包含检测失败的配置，不构成普遍用途容差。
- D16原始验证数据无字段违规，定点表示先产生8处湿度上界违规；53/54水印成品仍有违规，其中7份又新增1处。必须区分表示转换问题和水印新增问题，不能把所有失败归于算法。[逐项归因](reports/constraint_attribution.csv)
- PTB-XL完整验证集macro F1变化为{min(ptb_full):+.6f}至{max(ptb_full):+.6f}，共同256条记录上为{min(ptb_common):+.6f}至{max(ptb_common):+.6f}；两种范围并列报告，实际修改子集另列，不能只用全量分数概括局部影响。另补波形、时间差分及Einthoven导联关系诊断；这些是数值与信号质量描述，不能代替临床阈值。[ECG诊断](ptbxl/signal_diagnostics.json)
- B2Mark旧能力元数据中的development-domains文字与本批实际拟合来源不一致；本批实现实际采用训练输入域，独立审查已核对。[来源核查](review/B2Mark_domain_source_audit.json)

## 复核与复算

{a['record_count']}条执行记录完整性与检测决策检查通过；实际检测器重放覆盖{a['representative_detection_replays']}个代表记录，六个数据集均有任务重放。全部{count}份验证预测的任务指标由报告脚本复算。原始来源成员校验、冻结配置、保存成品、三类对照、辅助信息和失败均保留；18项相关测试通过。以上不等于所有负例调用都重新执行了一遍。[独立审查](review/report.md)、[报告指标复算](reports/report_verification.json)、[实验协议](../../docs/RP1_Scientific_Expansion_Protocol_v3.md)。最终文件校验见`manifest.json`和`final_audit.json`。

当前仍为单档预算、固定模型推理、无攻击实验的证据。新旧批次还改变种子/上下文和身份映射，不将变化单独归因于扩大修改范围，不跨任务做统一名次，也不把检测通过等同于科学可用。17来源包括7个历史独立协议；当前统一接口主表只涵盖10来源。

后续先补齐历史7个来源在统一接口下的兼容方法覆盖，使来源数量与统一比较覆盖对应；其余数值方法按输入结构和操作协议继续接入。参数权衡和常见数据处理实验依据本表中的具体证据缺口选择代表配置，避免重复运行已完成配置。
'''
(OUT/'report.md').write_text(report)
print('Updated research navigation and top-level delivery report')
