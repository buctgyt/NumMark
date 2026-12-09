"""Assemble real-data pilot results without selecting or retuning configurations."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.common import dump, json_value, sha256
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.methods import Method
from watermark.benchmark.runner import derive, detect_case, root_key, subset_for_embedding
from watermark.benchmark.tasks import Task

OUT = ROOT / "reports/rp1_uci_oisst_pilot_v1"
RESULTS = ROOT / "results/rp1_uci_oisst_pilot_v1"


def csvwrite(path, rows):
    if not rows:
        return
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distribution(values):
    a = np.asarray(values, float)
    return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())} if a.size else None


def summarize():
    summary = json.loads((RESULTS / "summary.json").read_text())
    config = json.loads((RESULTS / "config.json").read_text())
    baseline = json.loads((OUT / "baselines.json").read_text())
    audit = json.loads((OUT / "data_precheck.json").read_text())
    grouped = []
    matrix = []
    for dataset in config["datasets"]:
        for method in dict.fromkeys(p["name"] for p in dataset["methods"]):
            rows = [r for r in summary["records"] if r["dataset"] == dataset["id"] and r.get("method") == method]
            completed = [r for r in rows if r["status"].startswith("completed")]
            row = {"dataset": dataset["id"], "method": method, "planned": len(rows), "completed": len(completed),
                   "statuses": [r["status"] for r in rows], "detection_passes": sum(r["detection"]["positive"]["accepted"] for r in completed),
                   "input_valid_passes": sum(r["input_validity"]["valid"] for r in completed),
                   "budget_passes": sum(not r["budget_failures"] for r in completed),
                   "positive_input_budget_joint": sum(r["detection"]["positive"]["accepted"] and r["input_validity"]["valid"] and not r["budget_failures"] for r in completed),
                   "joint_excludes_wrong_key_control_and_task_tolerance": True,
                   "information_bits": completed[0]["information_bits"] if completed else None,
                   "original_access": completed[0]["detector_original_access"] if completed else None,
                   "side_bytes": [r["side_bytes"] for r in completed],
                   "original_array_bytes": [r["detector_original_array_bytes"] for r in completed],
                   "rmse": distribution([r["quality_embedding_rows"]["rmse"] for r in completed]),
                   "max_abs": distribution([r["quality_embedding_rows"]["max_abs"] for r in completed]),
                   "violating_values": [r["input_validity"]["violating_values"] for r in completed],
                   "wrong_key_false_families": [r["detection"]["false_families"] for r in completed],
                   "wrong_key_test_families_per_repeat": config["null_test_families"],
                   "task_auc_delta": distribution([r["task"]["delta"]["roc_auc"] for r in completed]) if dataset["id"] == "D01" else None,
                   "task_macro_f1_delta": distribution([r["task"]["delta"]["macro_f1"] for r in completed]) if dataset["id"] == "D01" else None,
                   "mhw_changed_cell_days": [r["task"]["membership_changed"] for r in completed] if dataset["id"] == "D04" else None,
                   "dhw_max_abs_change": distribution([r["task"]["dhw_change"]["max_abs"] for r in completed]) if dataset["id"] == "D04" else None,
                   "reason": "; ".join(sorted(set(r.get("reason", "") for r in rows if r.get("reason"))))}
            grouped.append(row)
            for r in rows:
                t, q = r.get("task", {}), r.get("quality_embedding_rows", {})
                d = r.get("detection", {})
                matrix.append({"dataset": r["dataset"], "configuration": r.get("configuration"), "method": method,
                    "status": r["status"], "information_bits": r.get("information_bits"),
                    "original_access": r.get("detector_original_access"), "side_bytes": r.get("side_bytes"),
                    "original_array_bytes": r.get("detector_original_array_bytes"), "detected": d.get("positive", {}).get("accepted"),
                    "message_ber": d.get("positive", {}).get("message_ber"), "threshold": d.get("threshold"),
                    "wrong_key_false_families": d.get("false_families"), "test_families": d.get("test_families"),
                    "rmse": q.get("rmse"), "max_abs": q.get("max_abs"),
                    "input_valid": r.get("input_validity", {}).get("valid"),
                    "invalid_values": r.get("input_validity", {}).get("violating_values"),
                    "budget_failures": json.dumps(r.get("budget_failures", [])),
                    "original_auc": t.get("original", {}).get("roc_auc"), "candidate_auc": t.get("candidate", {}).get("roc_auc"),
                    "auc_delta": t.get("delta", {}).get("roc_auc"), "macro_f1_delta": t.get("delta", {}).get("macro_f1"),
                    "mhw_changed_cell_days": t.get("membership_changed"), "dhw_max_abs_change": t.get("dhw_change", {}).get("max_abs"),
                    "candidate_sha256": r.get("candidate_sha256"), "reason": r.get("reason", "")})
    dump(OUT / "grouped_results.json", grouped)
    csvwrite(OUT / "all_configurations.csv", matrix)
    fields = []
    for r in summary["records"]:
        for f in r.get("field_quality", []):
            fields.append({"dataset": r["dataset"], "configuration": r["configuration"], "method": r["method"],
                           "field": f["field"], "rmse": f["rmse"], "mae": f["mae"], "max_abs": f["max_abs"],
                           "normalized_rmse": f["normalized_rmse"], "changed_fraction": f["changed_fraction"]})
    csvwrite(OUT / "field_quality.csv", fields)
    optimizer_rows = []
    for path in RESULTS.glob("*/*/*optimizer.json"):
        for i, r in enumerate(json.loads(path.read_text())):
            optimizer_rows.append({"file": str(path.relative_to(ROOT)), "index": i, **r})
    csvwrite(OUT / "optimizer_audit.csv", optimizer_rows)
    if not all(r["success"] for r in optimizer_rows):
        raise ValueError("An optimizer failed; report requires explicit failure disposition")

    # Diagnostic replay of repeat 0: same config and key, no new parameter
    # selection. This separates serialization from algorithm changes.
    diagnostics = []
    entry = config["datasets"][0]
    data = load_dataset(entry)
    task = Task(entry["task"], data)
    subset, selected = subset_for_embedding(data, task)
    payload, root_key_bytes = bytes.fromhex(config["message_hex"]), root_key(config)
    for p in entry["methods"]:
        if p.get("repeat") != 0 or p["name"] == "HGW":
            continue
        method = Method(p["name"], p["parameters"], subset, len(payload))
        key = derive(root_key_bytes, "D01/" + p["id"] + "/embed")
        raw, side, _ = method.embed(subset.values.copy(), key, payload)
        case = RESULTS / "D01" / p["id"]
        row = json.loads((case / "result.json").read_text())
        saved = data.read_candidate(RESULTS / row["candidate_file"])[selected]
        before = detect_case(method, subset.values, raw, side, key, payload)
        after = detect_case(method, subset.values, saved, side, key, payload)
        expected_saved = np.rint(raw)
        negative_payments = {str(name): int(np.count_nonzero(saved[:, j] < 0)) for j, name in enumerate(subset.metadata["column_ids"])
                             if str(name).startswith("PAY_AMT")}
        diagnostics.append({"method": p["name"], "configuration": p["id"], "diagnostic_only": True,
                            "raw_detector_score": before["score"], "saved_detector_score": after["score"],
                            "score_threshold_calibrated_on_saved_data": row["detection"]["threshold"],
                            "raw_modified_values": int(np.count_nonzero(raw != subset.values)),
                            "saved_modified_values": int(np.count_nonzero(saved != subset.values)),
                            "roundtrip_changed_values": int(np.count_nonzero(raw != saved)),
                            "saved_values_reproduced": bool(np.array_equal(expected_saved, saved)),
                            "negative_payments": negative_payments,
                            "raw_threshold_not_recalibrated": True})
    dump(OUT / "serialization_diagnostics.json", diagnostics)
    if not all(r["saved_values_reproduced"] for r in diagnostics):
        raise ValueError("Repeat-0 embedding replay differs from saved candidate")

    def fmt(value):
        return "—" if value is None else f"{value:.6g}"

    def span(value):
        return "—" if value is None else f"{fmt(value['min'])}…{fmt(value['max'])}"

    lines = ["# 真实UCI＋OISST：首轮试运行报告", "", "日期：2026-10-22（Asia/Shanghai）。状态：完成首轮真实数据试运行；不作为正式全方法排名。", "",
             "## 1. 完成了什么", "",
             "接入UCI 350全部30,000条真实记录，完成数据预检、固定分组划分和使用全部23个预测字段的无水印分类基线；与既有OISST日尺度模块共用执行、检测、回读、质量和报告流程。5项代表方法×2类数据×3次嵌入，共30项配置；HGW在通用数据上的3项实现范围不适用，其余27份成品保留检测与任务结果。", "",
             "输入来源：[UCI官方页面](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，[数据DOI](https://doi.org/10.24432/C55S3H)，许可证CC BY 4.0。原始字节、字段映射与哈希见[source.json](source.json)。OISST沿用已登记的32网格×457日数据及固定气候参考，不计作新独立数据。", "",
             "## 2. 预检与无水印基线", "",
             f"数据没有缺失值，ID唯一；发现{audit['duplicate_predictor_extra_rows']}条重复预测字段记录（不含每组首条），其中{audit['conflicting_target_groups']}组存在相同预测字段、不同目标标签。相同输入整体分组后划分，跨集合重复组为{audit['group_split_overlap']}。未在说明中列出的类别编码原样保留；负账单金额保留，不当成缺失值。", "",
             "| 集合 | 行数 | 正例数 | 正例比例 |", "|---|---:|---:|---:|"]
    for label, row in audit["splits"].items():
        lines.append(f"| {label} | {row['rows']} | {row['class_1']} | {row['positive_rate']:.4f} |")
    b = baseline["D01"]
    lines += ["", "分类使用13个可修改金额字段＋年龄＋9个保护类别／还款状态字段。类别词表和数值标准化只由训练集拟合；保存后的100维预测输入不含ID或标签。水印只作用于训练集的金额字段。T场景分别训练同一L2逻辑回归，在同一未修改测试集评分。", "",
              "| 原始数据基线 | ROC-AUC | Average precision | Macro-F1 | 准确率 | Brier |", "|---|---:|---:|---:|---:|---:|"]
    for name, scores in [("L2逻辑回归", b["task"]["original"]), ("训练集正例率常量概率", b["constant_probability_baseline"])]:
        lines.append(f"| {name} | {scores['roc_auc']:.6f} | {scores['average_precision']:.6f} | {scores['macro_f1']:.6f} | {scores['accuracy']:.6f} | {scores['brier_score']:.6f} |")
    lines += ["", "原始模型在500次迭代内未收敛，已保留失败记录；仅提高求解上限至3000，原始模型实际565次迭代收敛。目标函数、L2=1、初值、收敛容差和划分不变，未按测试性能选择模型或水印参数。候选模型及随机对照的求解状态见[optimizer_audit.csv](optimizer_audit.csv)。", "",
              "## 3. 比较条件", "",
              "UCI按源数据整数金额精度保存，工程输入预算为最大1 NT dollar；OISST按原有整数缩放保存，工程预算为最大0.03℃。它们用于检查明确的输入条件，均不是业务／科学用途的合格容差。金额各列误差与训练集标准差归一化误差另表保存，不跨数据集平均NT dollar和℃。", "",
              "UCI输入约束登记为：额度>0、已付金额≥0、金额保持整数；这是当前benchmark输入约束，未声称UCI论文提供了统一可用标准。已有负账单允许保留。超约束成品照常评价，不事后裁剪。随机扰动对照只在保存前匹配RMSE，回读后另报实际误差及约束违反。", "",
              "每配置3次不同密钥嵌入，参数固定。每次8组错误密钥校准、16组独立错误密钥验证；仍是同一输入上的条件检测，未验证总体1% FPR。CSV中的calibration记录为后续独立数据检测预留，本轮未把它们冒充检测校准样本。开发记录也未用于本轮参数搜索。", "",
              "AK／TabularMark／TAB-DRW为存在性检测；QIM与HGW为64信息位。TabularMark需要Original，HGW需要分组等辅助信息。不同功能与访问条件不能直接混排。逐配置消息量、Original大小、辅助信息、阈值、误报计数见[all_configurations.csv](all_configurations.csv)。", "",
              "## 4. 通用数据结果", "",
              "表中范围来自3次嵌入，不是置信区间。正例检出与负例误接受分别报告；零次误接受也不等于总体误报率为零。", "",
              "| 方法 | 完成 | 正例检出 | 错误密钥误接受组（每次16组） | 输入有效 | 预算通过 | ΔROC-AUC范围 | Δmacro-F1范围 | 非法数值数（逐重复） |", "|---|---:|---:|---|---:|---:|---|---|---|"]
    for r in grouped:
        if r["dataset"] == "D01":
            if not r["completed"]:
                lines.append(f"| {r['method']} | 0/3 | — | — | — | — | — | — | — |")
                continue
            lines.append(f"| {r['method']} | {r['completed']}/3 | {r['detection_passes']}/3 | {r['wrong_key_false_families']} | {r['input_valid_passes']}/3 | {r['budget_passes']}/3 | {span(r['task_auc_delta'])} | {span(r['task_macro_f1_delta'])} | {r['violating_values']} |")
    lines += ["", "HGW未完成3项表示当前SST实现未适配通用金额；不是原论文在关系数据上不适用。细小分类分数差异也可能受数值求解容差影响，当前单一划分和3次嵌入不足以判断统计显著性或实际业务影响。", "",
              "## 5. 科学数据结果", "",
              "MHW是回顾性事件识别，DHW是OISST适配热应激计算，不是预报或官方珊瑚告警。评分2014全年，保留此前92天输入；参考不随水印重拟合。", "",
              "| 方法 | 完成 | 正例检出 | 错误密钥误接受组（每次16组） | 输入有效 | 预算通过 | MHW变化cell-days（逐重复） | DHW最大变化范围（℃·周） |", "|---|---:|---:|---|---:|---:|---|---|"]
    for r in grouped:
        if r["dataset"] == "D04":
            lines.append(f"| {r['method']} | {r['completed']}/3 | {r['detection_passes']}/3 | {r['wrong_key_false_families']} | {r['input_valid_passes']}/3 | {r['budget_passes']}/3 | {r['mhw_changed_cell_days']} | {span(r['dhw_max_abs_change'])} |")
    lines += ["", "OISST无水印基线包含2,576个事件成员cell-days、85个与评分期重叠的事件，最大DHW约14.244℃·周。上述为网格单元事件，不是独立区域灾害数。", "",
              "这些重复仍使用相同32网格与同一年度；不能当成3个独立科学样本。AK修改稀疏且无自由消息，不能因任务变化小而宣布优于64位消息方法。", "",
              "部分存在性方法在验证阶段有错误密钥误接受，个别重复达到7/16组。因此正例检出不能写成‘检测有效性通过’。当前小规模校准没有提供低误报保证；后续需要重新设计并冻结检测校准，再用独立数据验证，不能用这批验证负例事后改阈值再声称通过。", "",
              "## 6. 保存精度与失败原因", "",
              "对UCI各方法第0次重复重做同参数、同密钥的嵌入，并核对整数保存后数值完全一致；不重新选择参数。原始检测分数仅用于解释保存效应，没有另行校准保存前检测阈值。各方法分数尺度不同，仅作方法内前后比较。", "",
              "| 方法 | 保存前修改值数 | 保存后修改值数 | 保存前检测分数 | 保存后检测分数 | 保存后负已付金额数 |", "|---|---:|---:|---:|---:|---:|"]
    for r in diagnostics:
        lines.append(f"| {r['method']} | {r['raw_modified_values']} | {r['saved_modified_values']} | {fmt(r['raw_detector_score'])} | {fmt(r['saved_detector_score'])} | {sum(r['negative_payments'].values())} |")
    lines += ["", "当原始已付金额为0时，向负方向扰动后可能产生-1；检测可通过但违反当前输入约束。范围内的数值也仍可能超出扰动预算；这与解析错误、未收敛和缺少适配分别记录。[serialization_diagnostics.json](serialization_diagnostics.json)给出逐字段负值计数和回读核对。", "",
              "## 7. 结论范围与下一步", "",
              "本轮完成了真实通用数据和科学数据的共同执行流程：检测成功、输入合法、误差预算和任务保持是不同问题。输出分别报告这些证据，保留失败配置，没有给出统一‘可用／不可用’或跨功能总排名。", "",
              "下一步优先解决两项实际缺口：在独立开发／校准数据上设计能够约束误接受的检测协议；在开发数据上研究金额非负约束与扰动预算，登记适配变体和参数范围。条件固定后再验证，不改写本轮失败。随后扩展其余兼容方法。EuroSAT与PDEBench仍均为候选，按用户决定在预检后再排序。", "",
              "已纳入的是新框架5项代表方法，不是33项全方法比较。UCI只有一个固定分组划分和一个模型；OISST沿用小区域和既有年度。未做新科学领域、攻击实验或真实业务容差判定。", "",
              "## 复算与索引", "",
              "- [冻结协议](../../configs/rp1/uci_oisst_pilot_v1/protocol.json)与[执行前哈希](execution_lock.json)",
              "- [预检](data_precheck.json)、[固定划分](split_manifest.csv)、[无水印基线](baselines.json)",
              "- [分组结果](grouped_results.json)、[逐配置主表](all_configurations.csv)、[分字段质量](field_quality.csv)",
              "- [原始运行结果](../../results/rp1_uci_oisst_pilot_v1/summary.json)、[输入／源码／成品哈希](../../results/rp1_uci_oisst_pilot_v1/manifest.json)",
              "- [独立完整复算](verification.json)、[交付验证](validation.json)", "",
              "```bash", ".venv/bin/python scripts/rp1/benchmark.py verify results/rp1_uci_oisst_pilot_v1 --full-detection", "```", "",
              "Material Passport：academic-research-suite执行与复核；真实数据试运行，来源与失败记录保留；实际验证状态以verification.json和validation.json为准。"]
    (OUT / "pilot_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"configurations": len(matrix), "grouped_rows": len(grouped), "optimizer_runs_checked": len(optimizer_rows),
                      "embedding_replays": len(diagnostics), "report": str(OUT / "pilot_report.md")}, ensure_ascii=False))


if __name__ == "__main__":
    summarize()
