"""Update current navigation only after completed, verified formal report exists."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[2]

def main():
    folder=ROOT/'reports/rp1_literature_comparison_v9'
    summary=json.loads((folder/'summary.json').read_text())
    assert summary['verification']['status']=='verified_by_local_replay'
    assert summary['zero_verification']['status']=='verified_by_local_replay'
    audit=json.loads((ROOT/'results/rp1_literature_comparison_v9/support_audit.json').read_text())
    assert audit['status']=='verified' and len(audit['records'])==147
    with (folder/'formal_main_table.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    methods=sorted({r['method'] for r in rows});datasets=sorted({r['dataset'] for r in rows})
    assert len(methods)==25 and len(datasets)==20
    with (ROOT/'docs/RP1_Method_Dataset_Coverage_Current.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method']+datasets+['complete','incompatible'])
        for method in methods:
            rr=[r for r in rows if r['method']==method]
            w.writerow([method]+[next(r['status'] for r in rr if r['dataset']==d) for d in datasets]+[sum(r['status']==s for r in rr) for s in ('complete','incompatible')])
    overview='''# 数值型数据水印 Benchmark：目标、范围与当前进度

更新：2026-10-23；本页是当前导航，历史批次保持原样。

## 研究目标与范围

评测数值型水印方法在通用数值数据和科学数值数据中的适用性：能否检测、怎样改变数值属性和领域指标、怎样影响指定任务、需要哪些辅助信息与成本。项目规划见[总体研究规划](RP1_Benchmark_Master_Plan.md)；评价设计见[评估方案](RP1_Evaluation_Design_v1.md)。当前优先完成实验内容与覆盖，论文与产品系统暂缓。

包含数值表、真实时间序列、数值时空网格；排除图像、音频、视频、模型权重和生成数据水印。原论文对象严格筛选；不因方法能处理数组就自动纳入。零水印已按用户授权重新纳入，按独立目标评价。

## 当前完成情况

| 内容 | 当前状态 | 边界 |
|---|---|---|
| 数据集 | 20个独立数据源，含通用、气候海洋、水文、工业、生理、材料、生物、化学传感、粒子物理等数值数据 | 部分为公开数据的预登记子集；不宣称全领域泛化 |
| 直接嵌入方法 | 旧21项＋SelfID、MomentCorr、SensorStream、ECGMetadata，共25项 | 都是按实际实现身份登记；非全部原论文完美复现 |
| 方法×数据覆盖 | 500个登记组合；383已评价、117不兼容 | “已评价”包含检测失败；不是500个成功组合 |
| 新四项 | 49个已评价组合、147份验证；其中37组合/259次嵌入/111份验证为本轮新增 | 复用12旧组合；同数据上的不同密钥不计独立数据源 |
| 全部直接嵌入验证 | 旧1002＋新方法147＝1149份记录 | 各历史批支持范围和负例规模不同，不能据此直接统一排名 |
| 零水印 | 1项Camara2014-adapted＋1个CanonicalHash参照；独立协议已实施 | 哈希不计文献方法；稳健零水印仍缺可执行实现 |
| 零水印诊断 | 复用36登记，504次场景核验＋1062次错误密钥核验 | 新挑战在已曝光数据上，非新的盲测或注册数 |
| 复核 | 343份嵌入记录核对、147份三输入检测重算、49份成品/任务重放；147份预算/评分范围审计；零水印证书与判定复算 | 本地共享代码核验，不等同外部独立审查或科学用途认证 |

[本轮完整报告](../reports/rp1_literature_comparison_v9/report.md) · [500组合主表](../reports/rp1_literature_comparison_v9/formal_main_table.csv) · [方法×数据集矩阵](RP1_Method_Dataset_Coverage_Current.csv) · [四项方法登记](../reports/rp1_literature_comparison_v9/method_registry.json)

## 本轮方法覆盖

| 新方法 | 已评价数据集 | 功能/条件 |
|---|---|---|
| SelfID | 20个 | 32位公开标识；替代标识负例；非秘密密钥所有权证明 |
| MomentCorr | 20个 | 相关性存在检测；0位任意消息；训练表示与行序条件 |
| SensorStream | OISST、Power、Air、HAR、Hydraulic、Appliances、CAMELS、PTB-XL，8个 | 16位消息；真实时间段；有限窗口适配，无未知采样率重同步保证 |
| ECGMetadata | PTB-XL，1个 | 32位；需要原始派生beta；消息恢复与固定beta错误密钥诊断分开报告 |

全部25项直接嵌入实现：METHOD_LIST。

[49组合表](../reports/rp1_literature_comparison_v9/four_method_combinations.csv) · [147份验证细表](../reports/rp1_literature_comparison_v9/validation_records.csv) · [原始—表示—水印任务变化](../reports/rp1_literature_comparison_v9/task_metric_changes.csv)。这些表同时保留失败、消息量、辅助信息、修改数量与成本，不把扰动小直接写为用途可用。

## 数据集与结构

| 结构 | 数据源 |
|---|---|
| 数值表或明确构造的任务特征表 | Credit Default、Bike、Wine、Online Shoppers、Shuttle、Concrete、Superconductivity、RNA-Seq、Gas Sensor Drift、HIGGS |
| 数值时间序列/完整窗口 | Power、Beijing Air、HAR、Hydraulic、Appliances、CAMELS、PTB-XL、OISST格点日序列 |
| 数值时空网格 | PDEBench速度场、ERA5气象场 |

任务包括分类、固定预测、OISST的MHW/DHW计算和PDEBench固定POD重建。字段、数据来源、固定模型及数据划分沿用各数据集metadata和冻结协议；各指标保留自身单位，不用跨领域平均误差替代用途分析。

## 零水印专用协议

[协议正文](RP1_Zero_Watermark_Protocol_v1.md) · [结果表](../reports/rp1_literature_comparison_v9/zero_results.csv) · [成本表](../reports/rp1_literature_comparison_v9/zero_costs.csv) · [复核](../results/rp1_zero_evaluation_v1/verification.json)。

脆弱完整性校验要求内容变更后拒绝；鲁棒来源核验要求在预先允许的处理后仍能验证，二者不可混排名。Camara保留转置特征碰撞失败，CanonicalHash提供精确内容对照。登记前后原始值不变，不重复运行同一原始任务。当前是本地冻结登记模拟，无可信时间戳服务或法律权属证明。PhiMark待完整机制，TIN仅保留历史数值适配边界证据。

## 下一步与尚缺内容

1. 依据主表选择需要比较的匹配配置，补精度处理/抽样的检测与任务联合验证；消息量、辅助信息和修改支持不同的配置分组，不无差别重跑全部500组合。
2. ECG先明确有效密钥与beta的配对条件，再预登记独立验证；已有固定beta结果保留为条件化诊断。MomentCorr保留预算冲突和单重复通过，不用调验证阈值制造稳定成功。
3. 稳健数值零水印在获取完整机制后接入专用协议；无实现的不填成绩。实际用途容差继续区分领域定义、工程比较条件与用户需求。

## 历史结果与架构

- [v8四项首轮适配](../reports/rp1_literature_adaptation_v8/report.md)：6数据源、12组合，仅是初始范围，已在v9复用。
- [严格筛选后的旧21项结果](../reports/rp1_scope_literature_v2/retained_v5_main_table.csv)：334完成＋86不兼容；原表未覆盖。
- [历史综合研究报告](../reports/rp1_cross_dataset_synthesis_v1/report.md)、[预算/处理v6](../reports/rp1_budget_processing_v6/report.md)、[低预算/精度v7](../reports/rp1_low_budget_precision_v7/report.md)：保留各批范围，早期被排除方法不计当前正式数量。
- [当前数值范围v3](../configs/rp1/numerical_scope_v3/method_scope.json)、[原33项去留](../reports/rp1_scope_literature_v2/historical33_scope.csv)、[六候选文献核查](../reports/rp1_baseline_six_audit_v3/report.md)。GADEW/Biomedical-SVDD身份缺口以及C04/C05机制缺口仍登记，不虚增已实现数量。
- [项目架构](Project_Architecture_Current_v5.md)：历史架构说明；本轮新增入口为 scripts/rp1/literature_comparison_v9.py 与 zero_evaluation_v1.py，结果和报告同名分目录。
'''.replace('METHOD_LIST','、'.join(methods))
    (ROOT/'docs/RP1_Benchmark_Overview_Current.md').write_text(overview)
    current='''# 当前数值数据水印 benchmark 入口

**2026-10-23：新增四项已纳入正式分组比较；零水印专用评价协议已实施。**

| 项目 | 当前数量与状态 |
|---|---|
| 直接嵌入 | 25项方法、20数据源、500组合登记；383已评价（含失败）、117不兼容 |
| 新四项覆盖 | SelfID20、MomentCorr20、SensorStream8、ECGMetadata1，共49组合 |
| 本轮实际新增 | 37组合、259次嵌入、111份验证；复用其余12组合 |
| 验证记录 | 新四项共147份；加历史1002份，合计1149份，非独立样本量 |
| 零水印 | Camara2014-adapted＋CanonicalHash参照；复用36登记，504场景核验＋1062错误密钥核验 |

首看：[当前研究总览](docs/RP1_Benchmark_Overview_Current.md) · [本轮报告及逐数据集表](reports/rp1_literature_comparison_v9/report.md)。

- [500组合正式主表](reports/rp1_literature_comparison_v9/formal_main_table.csv) · [覆盖矩阵](docs/RP1_Method_Dataset_Coverage_Current.csv)
- [新四项49组合表](reports/rp1_literature_comparison_v9/four_method_combinations.csv) · [147份验证细表](reports/rp1_literature_comparison_v9/validation_records.csv) · [任务指标变化](reports/rp1_literature_comparison_v9/task_metric_changes.csv)
- [方法能力与适配登记](reports/rp1_literature_comparison_v9/method_registry.json) · [冻结协议](configs/rp1/literature_comparison_v9/protocol.json) · [本地重放](results/rp1_literature_comparison_v9/verification.json) · [预算与评分范围审计](results/rp1_literature_comparison_v9/support_audit.json)
- [零水印专用协议](docs/RP1_Zero_Watermark_Protocol_v1.md) · [零水印结果](reports/rp1_literature_comparison_v9/zero_results.csv) · [零水印复核](results/rp1_zero_evaluation_v1/verification.json)

检测功能、消息量、辅助信息、实际修改支持和历史负例规模不同，正式主表按协议分组，不能直接当统一排名。ECG仍是固定beta条件化诊断；零水印稳健组尚无本轮实现。合理失败保留，不把字段预算通过或数值变化小直接称为科学可用。

范围：真实通用/科学数值数据；排除图像、音频、视频、模型权重和生成数据水印。历史33项去留、原21项结果、v6/v7深度实验及项目架构入口见当前总览；旧冻结结果未改写。当前先做实验，论文与系统暂缓。
'''
    (ROOT/'CURRENT.md').write_text(current)
    print('CURRENT_NAVIGATION_PUBLISHED')

if __name__=='__main__':main()
