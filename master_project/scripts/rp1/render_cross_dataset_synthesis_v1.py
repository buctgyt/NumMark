#!/usr/bin/env python3
"""Render research findings and a bounded follow-up plan from existing evidence."""
from pathlib import Path
import csv,json,statistics,hashlib
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/rp1_cross_dataset_synthesis_v1"
def read(n):return json.loads((OUT/n).read_text())
def num(x):return "—" if x is None else f"{x:.6g}"
def interval(x,k):return num(x.get(k+"_min"))+" ～ "+num(x.get(k+"_max"))
def writecsv(n,rs):
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (OUT/n).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rs:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def main():
    rows=read("grouped_main_table.json");recs=read("validation_records.json");summ=read("summary.json")
    changes=read("saved_output_changes.json");audit=read("saved_output_audit.json");ds=read("dataset_summary.json")
    metrics=read("task_metric_changes.json");sens=read("tolerance_sensitivity.json")
    mp={(r["dataset"],r["method"]):r for r in rows}
    for row in rows:
        cc=[x for x in changes if x["dataset"]==row["dataset"] and x["method"]==row["method"]]
        decision=[x["changed_decision_units"] for x in cc if "changed_decision_units" in x and x["channel"] in ["task_output","MHW_membership"]]
        row["changed_decisions_min"]=min(decision) if decision else None
        row["changed_decisions_max"]=max(decision) if decision else None
        row["output_distribution_reference"]="saved_output_changes.csv; OISST channels kept separate"
        if row["status"]=="complete":
            row["constraints_interpretation"]="known added domain violations" if row["max_known_new_domain_violations"]>0 else (
                "registered field/budget and domain counts available" if row["domain_baseline_complete"] else
                "field/budget results available; domain baseline incomplete or not registered")
    writecsv("grouped_results.csv",rows)
    (OUT/"grouped_results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    groups={("conditional_wrong_key","presence"):"K-P：私钥存在性检测",
            ("conditional_wrong_key","message"):"K-M：私钥消息核验",
            ("alternative_public_reference","message"):"R-M：公开参考消息诊断",
            ("public_fixed_message_separation","message"):"F-M：公开模型固定消息区分"}
    lines=["# 分组结果主表：24方法×20数据集",
      "本表包含480个登记组合；374个完成组合每项3次验证。按数据集、检测功能、消息量和访问条件查看；不同协议不是无条件同等比较。",
      "任务变化均相对同表示未水印对照。pp=百分点；relative_pct=相对该对照RMSE的百分比变化。误差负变化仅表示当前指标减小，不表示水印提升了真实能力。",
      "nRMSE按训练标准差逐字段归一化，在允许嵌入位置上计算。不同支持范围、消息量和辅助信息须一起看。",
      "字段/预算为通过次数，未包含所有科学关系约束。关系Δ为已知新增违规数的最大值；缺少对应对照时写“未全核”，不能当成零违规。",
      "时间为3次验证全流程的中位数（秒），包括负例检测、任务和I/O；未含训练，CPU/GPU与并行条件不同。side为JSON侧信息大小，另有Original和共享模型依赖，不能据此做速度或总存储排名。",
      "原始指标、表示误差、BER范围、预测变化、训练成本、具体协议与全部来源路径见[grouped_results.csv](grouped_results.csv)。"]
    for d in ds:
        did=d["dataset"];lines += ["",f"## {did} {d['dataset_name']}", "",
            f"主指标：{d['primary_metric']}；变化单位：{d['primary_unit']}。完成{d['complete']}/24。",
            "","| 方法 / 检测组 | 位数 | 访问条件 | 检测 | 字段/预算 | 关系Δ | nRMSE中位数 | 主指标变化范围 | 时间s / side字节 |",
            "|---|---:|---|---:|---|---|---:|---|---|"]
        incompatible=[]
        for r in [x for x in rows if x["dataset"]==did]:
            if r["status"]!="complete":incompatible.append(f"{r['method']}：{r['incompatibility_reason']}");continue
            group=groups[(r["detection_condition"],r["function"])].split("：")[0]
            ac={"original numerical input required":"Original",
                "training-label-informed; original-equivalent side information":"训练标签＋Original等价侧信息",
                "declared-relation-informed; side information":"关系信息＋side",
                "secret-key + shared trained decoder":"密钥＋共享模型",
                "public shared trained decoder; one fixed message":"公开模型/固定消息",
                "public coordinate/feature reference; no secret ownership key":"公开坐标/特征参考",
                "secret-key + method-specific side information":"密钥＋side"}.get(r["information_access"],r["information_access"])
            relation=str(r["max_known_new_domain_violations"]) if r["domain_baseline_complete"] else (
                str(r["max_known_new_domain_violations"])+"（部分）" if r["max_known_new_domain_violations"] else "未全核")
            bits="固定100/可选0" if r["method"]=="Physics-aware" else str(r["selectable_message_bits"])
            lines.append(f"| {r['method']} / {group} | {bits} | {ac} | {r['detection_pass_records']}/3 | {r['field_constraints_pass_records']}/3；{r['budget_pass_records']}/3 | {relation} | {num(r['watermark_normalized_rmse_median'])} | {interval(r,'primary_change')} | {num(r['pipeline_seconds_median'])} / {num(r['side_bytes_median'])} |")
        lines += ["","当前适配不兼容：",""]+["- "+x for x in incompatible]
    (OUT/"grouped_results.md").write_text("\n".join(lines)+"\n")

    # Every planned configuration points to a concrete existing pair and its records.
    planned=[]
    for did in ["D01","D04","D15","D18"]:
        for method in ["QIM","WATERMILL","HGW"]:
            r=mp[did,method]
            for cap in [2,5,10]:
                planned.append(dict(experiment="E1_budget",dataset=did,method=method,budget_tick_cap=cap,
                   status="reuse_if_exact_protocol_identity" if cap==10 else "planned_not_run",
                   source_protocol=r["protocol_path"],source_records=r["record_paths"],
                   source_parameters=r["parameters_json"],information_bits=r["nominal_message_bits"],
                   change="retain native quantum, train SD and per-field bounds; scalar cap min(cap,floor(0.01*SD/quantum)); QIM strength=cap; WATERMILL budget_ticks=cap; HGW mechanism unchanged, only allowed cap",
                   expected_new_validation_records_upper_bound=0 if cap==10 else 3,
                   dedup="identical development candidates/side+detector parameters are one effective configuration; no duplicate validation credited"))
    processing=[("D01","QIM"),("D01","WATERMILL"),("D04","QIM"),("D04","HGW"),("D15","QIM"),("D15","Dataset-DWT")]
    for did,method in processing:
        r=mp[did,method]
        settings=[("requantize",2),("requantize",4)]
        if did!="D04":settings += [("retain_whole_records",.75),("retain_whole_records",.5)]
        for op,value in settings:
            planned.append(dict(experiment="E2_processing",dataset=did,method=method,operation=op,value=value,status="planned_not_run",
                source_protocol=r["protocol_path"],source_records=r["record_paths"],
                source_parameters=r["parameters_json"],new_embeddings=0,processed_validation_artifacts=3,
                control="apply same operation to represented unmarked control; preserve record ID/order; reference methods receive same declared ID subset",
                thresholds="original calibrated threshold frozen; rerun conditional negative diagnostics on processed data; any recalibrated protocol is separate",
                task="score same valid target positions for processed marked/control; no missing-time stitching or artificial spatial resize"))
    # E3 only activates for a predeclared claim, avoiding blanket repeat inflation.
    for did,method in [("D04","HGW"),("D15","QIM"),("D15","Dataset-DWT"),("D15","Energy-frequency-NN"),("D18","Physics-aware")]:
        r=mp[did,method]
        planned.append(dict(experiment="E3_stability_conditional",dataset=did,method=method,status="conditional_not_run",
            source_protocol=r["protocol_path"],source_records=r["record_paths"],
            trigger="only if final claim requires reproducibility across fresh keys/messages or independent training",
            repeats="non-neural:5 new keys/messages after protocol freeze; neural:2 new training initializations (3 total), each3 preregistered verification messages/inputs",
            caveat="3 or5 runs characterize tested variability, not population success probability; Physics has one fixed message and is not a private-key test",
            stop="finish fixed count including failures; do not extend until success"))
    writecsv("supplementary_experiments.csv",planned)
    (OUT/"supplementary_experiments.json").write_text(json.dumps(planned,ensure_ascii=False,indent=2)+"\n")
    plan="""# 针对性补充实验清单（未执行）

日期：2026-10-23。依据本次综合分析；不把计划数计入完成规模。E1—E3机器可读配置见[supplementary_experiments.csv](supplementary_experiments.csv)。

| 顺序 | 证据缺口 | 范围与操作 | 复用与停止条件 | 预期回答 |
|---|---|---|---|---|
| E0 数据/解释修正 | D16未水印表示已有边界违规；D17字段合规却存在关系违规 | D16先在新版本修正表示边界，用AK/QIM/HGW做对照；D17复用现成数据核对std≤range，关系指标纳入所有后续评价 | 旧结果保留；不把D16旧问题归给水印，不为了改善结果删除失败配置。此项独立于其他数据实验 | 失败来自预处理、字段约束还是科学关系约束 |
| E1 优先：预算权衡 | 单档结果不能回答是否能通过调预算兼顾检测与任务 | D01/D04/D15/D18 × QIM/WATERMILL/HGW；总修改上限2、5、10整数刻度，保留原量化单位和更严格逐字段物理上限 | 36个登记配置，其中12个10刻度配置按完整身份核对后复用；最多24个新配置、72条新验证。有效参数/成品相同则去重 | 对应配置的检测—扰动—任务曲线是否存在可选区间 |
| E2 优先：实际处理 | 当前结果限未经额外处理的成品 | 6个代表组合：D01 QIM/WATERMILL、D04 QIM/HGW、D15 QIM/Dataset-DWT；精度降至2q/4q。另对D01/D15四组合保留75%/50%完整记录或窗口 | 全部复用18份现有验证成品；形成最多60份处理后验证记录，无新增嵌入。每份有相同处理的无水印对照 | 检测是否依赖保存精度/完整数据，任务损失有多少来自处理本身 |
| E3 条件触发：稳定性 | 3次嵌入重复不能代表跨训练或新输入稳定性 | 非神经代表：OISST/HGW、Hydraulic/QIM和DWT；神经代表：Hydraulic/Energy、ERA5/Physics | 先冻结待支持主张，再采用清单中的固定新密钥或训练初始化数量；不对所有480组合重跑；失败也终止并报告 | 当前发现能否在额外独立重复中出现，局限有多大 |
| E4 条件触发：任务与评分范围 | HIGGS线性基线较弱；PTB-XL等仅部分输入允许修改；总体均值可能掩盖局部变化 | 优先重算受影响记录与完整测试集双重评分；仅当结论依赖任务敏感性时，为HIGGS/Shuttle补固定非线性对照 | 标签、划分、已保存水印输入复用；新模型仅训练/开发集选参，不用最终验证挑模型 | 小变化是否依赖模型或稀释效应 |

## E1执行要求

- 预算刻度不等于摄氏度或通用科学容差。逐字段上限取min(2/5/10, floor(0.01×训练SD/原量化单位))；预算和表示分离，原量化单位不随预算变。
- QIM用相应strength；WATERMILL用相应budget_ticks；HGW保留其1刻度核心机制，如果不同上限产生相同有效配置与成品，记为预算不活跃，不重复计算同一点。
- 保留每个来源的原始数据划分、评分位置、上下文、消息量和侧信息条件；不能把新适配接口重新编码的结果冒充旧10刻度配置。共享条件改变时必须另开比较组。
- 每个新配置独立开发与3次校准，阈值冻结后3次验证；校准99组、验证199组条件负例沿用来源协议。验证用于报告预先列出的曲线，不用于同批挑选“最佳”后声称确认成功。
- 若从曲线选择推荐配置，后续使用E3的独立验证。容量保持64信息位；容量扫描暂不同时开展，避免与预算混淆。

## E2执行要求

- 精度处理在原数值字段上进行，标签、ID、坐标、划分保持；保存回读后检测。逐字段q来自对应协议，不能对数字类别代码进行连续扰动。
- 固定原校准阈值，重新检查处理后的正确参考、无水印对照及条件负例。若想重新校准，必须把“重校准协议”单列，不能替换主要保留阈值结果。
- 子集处理保留原记录身份和顺序。Hydraulic按完整窗口抽取；不拼接缺失时间。OISST本轮只做精度处理，避免把MHW/DHW历史窗口删减与水印失效混淆。
- 处理成品与处理对照在同一评分位置计算指标；同时保留未处理对照，从而区分处理损失和水印新增影响。
- 不支持子集核验的适配应报告该限制；不重新注册或重新嵌入后宣称“水印抗删除”。

## 去重与结论规则

每项配置用数据/划分/模型/方法身份/参数/消息与密钥/支持位置/处理操作/阈值来源的联合哈希登记。完整身份一致才复用；只共用方法名不够。先检查已有成品和开发成品，重复点不额外计实验量。

补实验只为清单中的问题服务。领域/结构影响的因果解释需要控制设计，不能把HIGGS与OISST之间的差异直接归因于“物理与海洋”。没有实际用途容差时，报告变化与敏感性，不输出通用科学可用标签。

剩余7项方法属于独立覆盖任务，不以本补充清单完成为由声称其已评价；也不阻塞当前24项的研究结论整理。
"""
    (OUT/"supplementary_experiments.md").write_text(plan)

    def case(d,m,detail):
        r=mp[d,m]
        return f"| {d}/{m} | {r['detection_pass_records']}/3 | {num(r['watermark_normalized_rmse_median'])} | {detail} |"
    stable46=[r for r in rows if r.get("all3_detection_budget_fields") and r.get("all3_primary_exactly_unchanged")]
    potential = [r for r in stable46 if r.get("max_known_new_domain_violations",0)]
    text=["# 数值型水印跨数据集综合报告 v1",
      "",
      "**当前基础覆盖已形成可比较的证据，但检测成功、数值误差小、任务主指标不变是三个不同结论。** 本报告将24项方法、20个数据集、374个已完成组合的1122次正式验证统一整理，另外保留106个当前不兼容组合。",
      "",
      "## 交付与阅读顺序",
      "",
      "1. [分组结果主表](grouped_results.md) / [CSV](grouped_results.csv)：全部480组合，检测、扰动、约束、任务、成本及比较条件。",
      "2. 本文：按BQ1—BQ3组织发现、证据、反例与适用边界。",
      "3. [针对性补充实验](supplementary_experiments.md) / [配置清单](supplementary_experiments.csv)：优先预算和实际处理；未执行。",
      "",
      "## 证据范围与分析口径",
      "",
      "| 项目 | 本次结果 |",
      "|---|---:|",
      f"| 登记 / 完成 / 当前不兼容组合 | 480 / 374 / 106 |",
      f"| 3次均通过检测的组合 | {summ['all3_detection_pairs']} |",
      f"| 3次均通过检测、字段和预算检查的组合 | {summ['all3_joint_pairs']} |",
      f"| 上述组合中3次主任务指标均未变化 | {summ['all3_joint_primary_unchanged_pairs']} |",
      f"| 主指标不变但预测决策改变 | {audit['unchanged_primary_with_changed_decisions_records']}条记录，{audit['unchanged_primary_with_changed_decisions_pairs']}个配置 |",
      f"| 新嵌入 / 新训练 / 新模型推理 | 0 / 0 / 0 |",
      "",
      "148和46均不计为“科学用途适用数量”：字段检查未涵盖全部科学关系，主指标不变也不等于每个输出和辅助指标不变。3/3只表示这3次，未估计跨输入总体成功率。",
      "",
      "私钥条件负例、ST-Mark公开参考、Physics公开固定消息单列。固定100位消息只有一个可选消息，不按100位自由消息容量比较。Medical-CP虽无显式Original输入，其侧信息可等价提供部分原值；DEM-DCT/TabularMark显式需要Original。",
      "",
      "水印增量=水印输入结果−同表示未水印结果；总变化=水印输入结果−原始结果。nRMSE在允许嵌入位置按训练SD归一化，任务可能在更大集合评分；支持范围和实际修改比例均保留。不能跨数据集平均不同单位的误差。",
      "",
      "## BQ1：哪些配置检测成功，同时任务影响较小？",
      "",
      "发现：存在检测3/3通过且所选任务指标变化很小或为零的配置，也存在同样通过检测却明显改变任务的配置。以下采用具体数值描述“较小”，不把任意阈值冒充科学容差。",
      "",
      "| 配置 | 检测 | nRMSE中位数 | 任务证据（相对同表示控制，3次验证） |",
      "|---|---:|---:|---|",
      case("D01","AK","准确率与macro-F1均不变；概率排序及log-loss有微小变化。存在性功能，不能当64位消息方法。"),
      case("D04","HGW","MHW成员变化为0；DHW、部分类别或热应激状态仍可变化，不能称全部科学指标保持。"),
      case("D15","Dataset-DWT","准确率、macro-F1和预测标签均不变。"),
      case("D18","HGW",f"气温RMSE相对变化 {interval(mp['D18','HGW'],'primary_change')}%；仅当前区域和固定模型。"),
      case("D23","HGW","准确率不变；AUROC与log-loss有变化。HIGGS仅10万条子集且线性基线较弱。"),
      "",
      "反例：Hydraulic/QIM检测3/3通过，准确率仍下降3.55—5.92个百分点。OISST/DEM-DCT检测3/3通过，事件边界也改变。检测能力本身不能替代任务保持评价。",
      "",
      "### 各数据集的覆盖与主指标保持",
      "",
      "| 数据集 | 完成/24 | 检测3/3 | 检测＋字段＋预算3/3 | 同时主指标三次未变 |",
      "|---|---:|---:|---:|---:|"]
    text += [f"| {d['dataset']} {d['dataset_name']} | {d['complete']} | {d['all3_detection']} | {d['all3_detection_budget_fields']} | {d['all3_joint_and_primary_unchanged']} |" for d in ds]
    text += ["",
      "D16的联合通过数为0主要受到既有未水印表示边界问题影响，不可据此判定全部水印算法损坏该数据。",
      "",
      "## BQ2：小数值误差能否代表任务结果保持？",
      "",
      "| 证据 | 发现 | 反例/限制 |",
      "|---|---|---|",
      "| OISST / DEM-DCT | nRMSE中位数0.000684；MHW成员变化0.02910—0.03322个百分点；3次一对一事件边界分别改变21、30、22个 | 事件变化不自动等于实际业务严重损害；16位、需要Original，不与64位无Original方法无条件排名 |",
      "| Hydraulic / QIM | nRMSE中位数0.005785（训练SD归一化）；准确率下降3.55—5.92个百分点 | 不是每个低误差配置都损害任务：DWT准确率与标签不变；尚非相同RMSE的因果控制实验 |",
      "| HIGGS / Farfoura-PEE，第2次验证 | 准确率不变，但2/15000条预测类别改变；本配置检测3/3通过 | 主指标抵消不等于逐样本输出保持；该现象是描述性案例 |",
      "| RNA-Seq / QIM | 准确率三次不变，但表达量top20排序重叠率低于1 | 分类准确率不足以代表基因排序等所有用途 |",
      "",
      "因此，单一数值误差或准确率都不足以替代完整用途评价。当前案例支持“可能不一致”，不支持“数值误差与任务变化普遍无关”或“所有科学任务都比通用任务敏感”。",
      "",
      "已对1122份预测成品逐文件校验并直接重算变化分布，按原任务阈值核对标签；没有重新训练。OISST五类输出分通道计算，避免混合不同单位。[样本级输出变化](saved_output_changes.csv)包含均值、P50/P95/P99、最大值和决策改变数量。",
      "",
      "## BQ3：哪些失败与结构、精度或约束有关？",
      "",
      "| 类型 | 当前证据 | 能支持的解释 / 仍待验证 |",
      "|---|---|---|",
      "| 输入结构不匹配 | 106个当前不兼容组合：51个要求真实二维坐标；30个缺少真实时序；12个要求单标签分类；其余13个受容量、宽度、通道或窗口限制 | 是当前适配前置条件；不能为补满矩阵伪造坐标或时间 |",
      "| 正样本不能通过检测 | 617条记录正样本未被接受；另有6条接受了正确参考下未水印控制，标记可重叠 | 仅说明当前配置的失败阶段；不能全部归因于精度或消息量 |",
      "| 保存后没有修改 | 21条记录没有数值变化；ERA5/Physics三次均为0修改且固定消息区分失败 | 证明输出未留下数值修改；不能仅凭此断言是量化导致，需检查投影/回读前后 |",
      "| 字段合规但关系不合规 | Superconductivity/QIM检测3/3、字段/预算3/3，但std＞range新增83、71、75项；未水印表示为0 | 有明确材料描述量关系违规；任务RMSE小幅变化不能覆盖这项约束失败 |",
      "| 已有预处理问题 | D16共59/60条字段检查失败；未水印表示已有8处违规，另有7条水印记录各新增1处违规 | 不能把这些全部算作新增水印损害；下一批独立修正对照后确认 |",
      "| 侧信息与成本差异 | PTB-XL/GAHSW侧信息中位数39,950,825字节；QIM为3字节；Energy另有共享模型及训练时间 | 低扰动可能伴随更大辅助存储，但此处不作因果推断；Original和模型不能漏计 |",
      "",
      "关系约束没有完整对照时明确标记“未全核”，不自动计为通过。某些原始环境观测已存在关系诊断异常，也要与水印新增量分开。所有失败保留在主表中，任务结果不因检测失败被删除。",
      "",
      "## 容差敏感性：不需要先捏造“科学可用标准”",
      "",
      "对每个数据集，先要求3次检测、字段和预算均通过，再统计主指标最大绝对变化落在0、0.01、0.1、1范围内的配置。分类/事件以百分点计，RMSE以相对百分比计；两个单位不可横向合并。这是分析筛选网格，不是领域验收标准，也未包含所有科学关系约束。",
      "",
      "| 数据集/主指标 | 0 | ≤0.01 | ≤0.1 | ≤1 |",
      "|---|---:|---:|---:|---:|"]
    for did in ["D04","D15","D18","D20"]:
        v=[x for x in sens if x["dataset"]==did]
        text.append(f"| {did} / {v[0]['primary_metric']}（{v[0]['unit']}） | "+" | ".join(str(x["qualifying_pairs"]) for x in v)+" |")
    text += ["",
      "完整20数据集敏感性表见[tolerance_sensitivity.csv](tolerance_sensitivity.csv)。这些数值允许后续有实际用途要求时筛选配置；当前不赋予“可用/不可用”通用标签。",
      "",
      "## 补充实验如何收敛",
      "",
      "优先E1预算曲线与E2实际处理验证，前置处理D16对照问题；E3训练/新密钥稳定性和E4任务基线仅在相关主张需要时启动。E1最多新增24配置、72验证；E2复用现有18份验证成品，最多60份处理后记录、无需重新嵌入。详见[逐项清单](supplementary_experiments.md)。这些是计划数量，尚未执行。",
      "",
      "已有数据不重复跑同配置；同一方法不同上限若产生相同有效配置，去重而不凑曲线点数。已有结果能支持的描述性结论现在即可写入论文，不能支持的推广主张等待指定实验。",
      "",
      "## 本次纠正的整理问题与证据边界",
      "",
      "- 旧v5用途长表只有90个新增组合，本报告从原始执行记录重建全部374个完成组合的逐指标对照；未覆盖的旧行不补零。",
      "- 62个组合的旧数组按文件收集顺序排列，并非r0/r1/r2；本报告按实际record.repeat对齐，原数组及实验文件不改。见[source_order_alignment.json](source_order_alignment.json)。",
      "- Physics/Energy的历史目录ID互换沿用已登记的名称/ID勘误，算法及数值结果不变；主表保留协议和身份。",
      "- 当前20个数据集以有限子集和固定模型为主；跨数据集差异还混合支持范围、表示精度、消息量和适配差异。既有材料不支持把差异单独归因于领域。",
      "- 成本列是观察到的全流程用时，不是公平硬件基准；训练和Original等外部存储单列，未记录部分为未知，不补零。",
      "- 三次重复不足以证明低失败概率。未进行p值检验或显著性筛选；范围均为观察到的重复范围，不是总体置信区间。",
      "- 本次核对源记录和保存预测输出，未重新运行全部检测器；沿用已完成实验的检测复核证据，不能称为新的检测独立验证。",
      "",
      "## 复算与统计解释核查",
      "",
      "在项目根目录，用现有.venv执行scripts/rp1/synthesize_cross_dataset_v1.py、scripts/rp1/analyze_saved_outputs_v1.py、scripts/rp1/render_cross_dataset_synthesis_v1.py；最后运行scripts/rp1/verify_cross_dataset_synthesis_v1.py。默认仅写本报告目录，不改变冻结实验。",
      "",
      "| 检查项（11/11） | 本报告处理 |",
      "|---|---|",
      "| 分组合并反转 | 按数据集、协议、功能与信息条件分组，不用合并排名推断单组表现；未做合并相关检验 |",
      "| 群体到个体推断 | 主指标与样本级变化分别展示，不把平均不变推成逐样本不变 |",
      "| 选择偏差 | 数据子集、兼容配置和任务限制显式保留；例子为描述性选择 |",
      "| 条件选择引入偏差 | 成功筛选仅用作条件表，全部失败同时保留，不据成功子集推总体因果关系 |",
      "| 基率忽略 | 条件负例诊断不称总体FPR、PPV或真实应用鉴别率 |",
      "| 均值回归 | 未用本次选出的极端配置宣称再次验证改善；后续独立确认另列 |",
      "| 幸存者偏差 | 106不兼容与全部检测失败在主表保留 |",
      "| 多重寻找 | 不做显著性筛选；全指标长表和明确案例一起提供 |",
      "| 分析选择自由度 | 主指标和敏感性网格为事后描述，未冒充预注册确认 |",
      "| 相关与因果 | 小误差案例不直接推广为结构/领域因果效应 |",
      "| 反向因果 | 不从数据集横向差异推断因果方向；对照限同批输入修改 |",
      "",
      "## Material Passport",
      "",
      "- Origin skill：academic-research-suite；模式：既有实验结果解释与补充实验规划。",
      "- Evidence：冻结v5主表引用的全部1122条验证记录、对应预测/对照文件、各版本协议与元数据。",
      "- Verification status：ANALYZED；源记录/预测哈希与派生汇总的检查见audit.json。没有宣称本轮重新嵌入或运行全部检测器。",
      "- 下一批计划未执行；研究适用性结论限定于实际数据子集、模型、预算、消息和访问条件。"]
    (OUT/"report.md").write_text("\n".join(text)+"\n")
    # Store selected evidence rows for unambiguous case traceability.
    selected=[("D01","AK"),("D04","HGW"),("D04","DEM-DCT"),("D15","QIM"),("D15","Dataset-DWT"),("D17","QIM"),("D18","HGW"),("D23","Farfoura-PEE")]
    (OUT/"case_evidence.json").write_text(json.dumps({
        "pair_summaries":[mp[x] for x in selected],
        "validation_records":[r for r in recs if (r["dataset"],r["method"]) in selected],
        "output_changes":[r for r in changes if (r["dataset"],r["method"]) in selected],
        "task_changes":[r for r in metrics if (r["dataset"],r["method"]) in selected]},ensure_ascii=False,indent=2)+"\n")
    print("Rendered report,480-row grouped table,case evidence and",len(planned),"planned/reuse/conditional entries.")
if __name__=="__main__":main()
