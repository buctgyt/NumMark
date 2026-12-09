"""Readable group tables from frozen records; does not run new experiments."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rp1 import literature_adaptation_v8 as run

REPORT = ROOT/"reports/rp1_literature_adaptation_v8"
NAMES = {"D04": "OISST", "D08": "Wine", "D09": "Power", "D10": "Beijing Air", "D19": "CAMELS", "D20": "PTB-XL"}
METRICS = {"D04": "dhw_change_rmse_C_weeks", "D08": "rmse", "D09": "rmse", "D10": "rmse", "D19": "rmse_mm_day", "D20": "macro_auroc"}


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    summary = run.read(run.OUT/"summary.json")
    verification = run.read(run.OUT/"verification.json")
    assert verification["status"] == "verified_by_local_replay"
    rows, descriptions = [], []
    table = run.read(run.OUT/"main_table.json")
    for row in table:
        did, name = row["dataset"], row["method"]
        baseline = run.read(run.OUT/"controls"/did/"validation"/"record.json")
        metric = METRICS[did]
        rs = [run.read(run.OUT/"execution"/did/name/"validation"/f"r{k}"/"record.json") for k in range(3)]
        for r in rs:
            v = r["validation"]
            rows.append(dict(dataset=did, method=name, repeat=r["repeat"],
                detection_pass=v["detection_checks_pass"], threshold=v["threshold"], score=r["positive"]["score"],
                unmarked_score=r["unmarked"]["score"], other_data_score=r["other_data"]["score"],
                conditional_false_families=v["false_families"], negative_families=v["families"],
                conditional_false_upper95=v["conditional_upper95"], message_bits=r["information_bits"],
                payload_recovered=r["positive"]["payload_match"], message_ber=r["positive"]["message_ber"],
                field_constraints_pass=r["field_constraints_pass"], budget_pass=r["budget_pass"],
                changed_cells=r["changed_cells"], support_cells=r["support_cells"],
                normalized_rmse=r["watermark_normalized_rmse"], task_metric=metric,
                original_task_value=baseline["original_metrics"][metric],
                represented_task_value=baseline["represented_metrics"][metric], marked_task_value=r["task_metrics"][metric],
                affected_prediction_change_rmse=r["affected_prediction_change_rmse"] if did != "D04" else None,
                affected_score_count=r["affected_scored_samples"], total_score_count=r["total_scored_samples"],
                side_json_bytes=r["side_bytes"], embed_seconds=r["embed_seconds"],
                three_input_detection_seconds=r["detection_three_inputs_seconds"], task_seconds=r["task_seconds"]))
        before = baseline["represented_metrics"][metric]
        after = np.mean([r["task_metrics"][metric] for r in rs])
        descriptions.append(f"| {name} | {NAMES[did]} | {row['support_samples']} | {row['detection_pass']}/3 | "
            f"{str(row['payload_recovered'])+'/3' if row['payload_recovered'] is not None else '仅存在性'} | "
            f"{row['mean_normalized_rmse']:.5g} | {metric}: {before:.6g} → {after:.6g} | {row['mean_side_bytes']:.0f} |")
    with (REPORT/"grouped_results.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    text = """# 四项适配与数值零水印：首轮执行报告

日期：2026-10-23。

## Material Passport

- 类型：代码适配、真实数据实验与本地重放复核；技能 academic-research-suite。
- 状态：首轮12个兼容组合完成；不代表四项方法已覆盖全部20数据集。
- 授权：用户要求开启4项baseline适配并开启零水印。当前范围为数值型数据；图像、生成数据、音频、视频和模型水印继续排除。
- 验证：机制测试6组；84份嵌入记录哈希核对；36份验证检测重算；12份代表成品及任务重放；36份零水印登记记录复核。重放不计新增独立实验。

## 1. 实际完成规模

| 项目 | 数量及含义 |
|---|---|
| 新直接嵌入适配 | 4：SelfID、MomentCorr、SensorStream、ECGMetadata |
| 真实数据源 | 6：OISST、Wine、Power、Beijing Air、CAMELS、PTB-XL |
| 兼容组合 | 12：分别5、3、3、1个数据集 |
| 嵌入成品 | 84：每组合1开发＋3校准＋3验证 |
| 冻结阈值后验证 | 36，其中15通过本批条件化检测检查；不是全局成功率估计 |
| 零水印适配 | 1：Camara2014-adapted，脆弱完整性认证 |
| 零水印参照 | CanonicalHash，精确内容哈希；不计新增文献baseline |
| 零水印数据源 | 3：Wine、Beijing Air、CAMELS，均复用现有数据 |
| 登记与核验 | 36份登记：2方法/对照×3数据×2阶段×3重复；其中18份为验证阶段 |
| 稳健零水印 | PhiMark仍待完整机制材料；TIN仅保留既有边界证据，不虚增新实现 |

本批只统计范围明确的首轮适配。已有21方法×20数据集的历史主表保持不变；不能因新增4个实现就把旧表写成25×20已完成，也不把哈希对照计成一个文献方法。

## 2. 统一条件与实现差异

使用已有训练数据确定的数值表示、原始数据划分和固定任务模型。修改上限为每字段训练标准差的1%，且不超过10个表示刻度；整数、边界和保存精度继续执行。这个上限是工程比较条件，不是科学安全容差。保存后重新读回成品和辅助信息，再检测与重算任务。

支持范围预先固定：最多512条表格/流式记录、64个完整科学窗口、32份完整1000点×12导联ECG；同时最多占该阶段可选数据的一半，另一半提供等形状、不重叠的其他数据负例。Wine开发集预检发现样本不足后，在嵌入前修正了这个上限，记录见 `results/rp1_literature_adaptation_v8/preparation_fix.json`；不是按实验效果重选样本。首批按已登记顺序选取，不能据此声称随机代表整库。

校准只用校准阶段的未嵌入输入、其他数据输入和39组替代密钥/标识；阈值取最大校准负例分数的下一个浮点数。验证每份成品用59组新负例，每组同时作用于原始与水印输入。通过条件是正例接受、正确密钥原始/其他数据拒绝，并且条件化误报率的单侧95%上界≤5%。59组零误报时上界约4.95%，出现1组误报则约7.79%；3次重复均报告，不改阈值追求通过。

SelfID测试替代公开标识，不称秘密密钥版权检测。ECG测试错误κ、固定原始派生β的组合，这是明确的条件化诊断，不能当整篇论文的总体FPR。三个重复改变密钥/标识，不是三个独立数据来源。3个其他数据负例不足以估计跨数据总体误报，也没有多配置同时置信保证。

四项均为声明适配：SelfID采用已知表示的恢复配置；MomentCorr保留矩目标和相关约束但使用预登记有限优化；SensorStream保留极值标签及多重哈希，以固定点粗分组和有限搜索实现，尚不宣称未知采样率/仿射重同步；ECG实现稳健层与Hamming编码，需保存β，脆弱心拍认证层尚未实现。[逐项机制合同](../../configs/rp1/literature_adaptation_v8/method_contracts.json)列出原始来源、修改与边界。

## 3. 分组结果主表

任务列为验证阶段的同表示未嵌入结果→3份水印结果均值；各数据指标单位不同，不用于跨数据排名。检测与消息恢复分开。全部36份验证成品通过本批字段约束与修改预算检查；这不等于通过全部领域关系约束或科学用途要求。

| 方法 | 数据 | 修改支持记录/窗口 | 检测检查 | 完整消息恢复 | 归一化RMSE均值 | 任务指标：对照→水印 | side.json字节均值 |
|---|---|---:|---:|---:|---:|---|---:|
""" + "\n".join(descriptions) + """

完整逐配置表见 [grouped_results.csv](grouped_results.csv)，保留条件化误报、消息量、实际修改数、受影响评分范围和成本。side.json字节只计该文件，不包含公共表示、样本ID、训练模型或登记基础设施，不能解释为完整系统存储成本。MomentCorr的0位表示“存在性核验”，不是0位消息提取成功。

OISST使用MHW/DHW原始科学指标；执行记录中的混合输出向量RMSE仅用于数值回放，不作科学可用性指标或跨数据汇总。其他回归任务同时保留全测试指标与受影响预测变化，避免小支持范围被全量平均掩盖。PTB-XL本批只修改32/2158个验证记录；CAMELS为64/908个验证窗口，不能把全测试指标的微小变化解释成整库普遍无影响。

## 4. 本轮发现与失败位置

- **SelfID：8/15份条件化检测检查通过，14/15份完整消息恢复。** OISST/Wine/Air/CAMELS各2/3，Power为0/3。部分失败发生在负例上界，而非正例恢复；Power还存在字段预算投影与低位修改冲突。不把“正确消息能读出”写成检测协议整体通过。
- **MomentCorr：0/9份通过。** 投影前优化针对原文的相关性和矩保持目标；保存时受共同修改预算与刻度约束，实际相关性发生变化。本结果属于当前强度、支持数量和发布条件下的失败，不能写成整个算法不可用。下一步先检查初始化所需修改与预算的关系，避免直接铺满20数据集重复同类失败。
- **SensorStream：7/9份通过。** Power、CAMELS各3/3，Air为1/3；Air另外两份主要未满足验证负例上界。当前证明有序数值输入上的适配可运行，尚未证明抽样/聚合后同步鲁棒。
- **ECGMetadata：3/3份消息恢复，0/3份条件化检测检查通过。** 正例相关分数约0.92，但校准负例导致阈值约3.86。检测还需区分候选消息核验、错误κ与β配对条件；不能隐藏β或只报告消息恢复。平均side.json约618KB，对应本批32记录×12导联的原始派生统计量，明显大于4字节消息。
- **小数值误差仍可能改变科学结果。** OISST／SelfID验证r2完整恢复消息且通过检测检查，但MHW事件目录出现8个消失、4个新增及42个一一对应事件边界改变；DHW全评分RMSE变化约0.023℃·周。这是具体配置的描述性变化，不能无用途容差就判定“科学不可用”。该批只修改64个格点时间窗。

## 5. 零水印独立比较组已运行

Camara2014-adapted以行列式与对角余子式作为数值分组特征，数据本身不变。为得到确定可复算的方阵分组，本实现按密钥排序后平衡分组、每块至多4列，使用二进制浮点值的精确有理数运算；这些是已声明适配，不声称完美复现原论文。[论文原文](https://onlinelibrary.wiley.com/doi/10.1155/2014/697165)

登记记录绑定方法、数据形状、行ID集合、标识和时间字段；期待的证书哈希另行冻结。当前模拟不可篡改登记记录，不是已部署可信认证机构；固定实验时间字段不是外部可信时间证明。完整性认证与稳健归属核验分组，前者在数据修改后应报警。

下表为每种方法9次验证的“接受原登记”次数。其他数据故意复用相同ID，防止仅靠ID不同拒绝负例。

| 输入/操作 | Camara2014-adapted | CanonicalHash | 解释 |
|---|---:|---:|---|
| 原始登记数据 | 9/9 | 9/9 | 正例 |
| 仅重排行顺序，ID随行移动 | 9/9 | 9/9 | 规范化支持的等价变换 |
| 单点数值修改 | 0/9 | 0/9 | 正确报告完整性变化 |
| 不同数值、相同ID | 0/9 | 0/9 | 这组负例被拒绝，不等于总体零误报 |
| 精度舍入 | 0/9 | 0/9 | 脆弱认证按设计报告变化；不是稳健性失败排名 |
| 删除一行 | 0/9 | 0/9 | 完整性变化 |
| 修改证书标识 | 0/9 | 0/9 | 冻结登记记录拒绝证据替换 |
| 已知分组下的转置构造 | **9/9** | **0/9** | 特征碰撞，数据改变但认证特征不变 |

转置反例有明确代数依据：`det(A)=det(Aᵀ)`，删除同一行列后的每个对角余子式也相同。这是已知分组的白盒构造，不宣称攻击者在未知密钥下可直接执行；但说明这组特征不足以无条件保证数据完整性。哈希对照识别了变化，因此不是输入未改变或实验未生效。该失败保留在benchmark中。

零水印登记前后数值哈希相同，实际修改数0；复用原任务结果，不重复运行36次必然相同的任务。1个脆弱认证适配不代表已经补齐稳健零水印方向；PhiMark仍待机制核查，TIN既有碰撞结果保留为历史边界证据。

## 6. 后续重点

1. 首轮接口已跑通，下一批可按兼容性扩展这4项；扩展前优先解决MomentCorr预算投影和ECG检测信息条件，不用重复失败堆规模。
2. 对SensorStream补真实抽样/聚合及同步条件；对SelfID补精度处理与高位取值多样性诊断。参数只在开发集选择，另冻结验证数据/条件。
3. 零水印优先补一个机制完整的稳健数值方法；Camara保留为脆弱认证及碰撞案例，不能代替PhiMark或TIN的用途。
4. 旧21方法×20数据集结果保留历史协议。新4项和零水印组各自登记范围，达到共同条件后再形成扩大主表。

## 7. 代码、协议与复核

- [4项适配](../../src/watermark/benchmark/literature_adapters_v8.py) · [零水印与哈希参照](../../src/watermark/benchmark/zero_numeric_v8.py)
- [范围v3](../../configs/rp1/numerical_scope_v3/method_scope.json) · [冻结协议](../../configs/rp1/literature_adaptation_v8/protocol.json)
- [执行结果摘要](../../results/rp1_literature_adaptation_v8/summary.json) · [复核记录](../../results/rp1_literature_adaptation_v8/verification.json)
- [逐配置表](grouped_results.csv) · [零水印原始记录汇总](../../results/rp1_literature_adaptation_v8/zero_main_table.json)

命令（从项目根目录执行；TMPDIR使用项目内可写目录）：

```bash
.venv/bin/python tests/test_literature_adapters_v8.py
.venv/bin/python scripts/rp1/literature_adaptation_v8.py prepare
.venv/bin/python scripts/rp1/literature_adaptation_v8.py run --workers 3
.venv/bin/python scripts/rp1/literature_adaptation_v8.py review
.venv/bin/python scripts/rp1/verify_literature_adaptation_v8.py
.venv/bin/python scripts/rp1/report_literature_adaptation_v8.py
```

执行过程设置1800秒硬超时，三个工作进程；退出码0。复核包含本地重放与单元不变量，不冒称外部独立审查。原v5主表哈希保持不变，未删除旧数据、改写旧实验或向外部发送数据。
"""
    (REPORT/"report.md").write_text(text)
    run.write(REPORT/"summary.json", dict(summary, verification=verification))
    print(REPORT/"report.md")


if __name__ == "__main__":
    main()
