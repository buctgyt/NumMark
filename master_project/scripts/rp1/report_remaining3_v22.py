#!/usr/bin/env python3
"""Summarize v22 without selecting configurations or changing frozen results."""
import argparse
import csv
from pathlib import Path

import numpy as np
import remaining3_v22 as v


def science_replay(dataset):
    """Replay the prespecified B3/r000 slice, including both MIC controls."""
    v.config()
    v.g.init_worker(dataset)
    s = v.g.STATE
    checked = []
    for method in v.METHODS:
        folder = v.OUT / "runs" / dataset / (method + "_B3") / "r000"
        row = v.read(folder / "metrics.json")
        if row["status"] != "computed":
            raise ValueError("Cannot verify failed run: " + str(folder))
        target = v.OUT / "science_replay" / dataset / method
        target.mkdir(parents=True, exist_ok=True)
        z = v.g.base.load_candidate(folder, s["q"])
        score = v.g.science_score(s, z, target)
        for name, value in score.items():
            assert value == row[name], (dataset, method, name, value, row[name])
        before = np.load(folder / "scientific_changes.npz")
        after = np.load(target / "scientific_changes.npz")
        assert set(before.files) == set(after.files)
        for name in before.files:
            np.testing.assert_array_equal(before[name], after[name])
        assert v.read(folder / "events.json") == v.read(target / "events.json")
        checked.append(dict(method=method, metrics=len(score), change_arrays=len(before.files)))
    v.dump(v.OUT / ("science_verification_" + dataset + ".json"),
           dict(status="PASS", dataset=dataset, selection="All five B3/r000 products",
                products=checked, independent_new_samples=0))
    print("Science replay PASS", dataset, len(checked), flush=True)


def range_of(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return [min(values), max(values)] if values else None


def aggregate(rows):
    good = [r for r in rows if r["status"] == "computed"]
    fields = ["detected", "original_accepted", "wrong_key_accepted_families",
              "negative_decoder_errors", "negative_complete", "budget_met",
              "input_constraints_met", "budget_gate", "MHW_joint", "DHW48_joint"]
    result = dict(n=len(rows), computed=len(good))
    result.update({name: sum(r[name] for r in good) for name in fields})
    for name in ("input_RMS_C", "input_max_C", "MHW_changes", "DHW_ge4_changes",
                 "DHW_ge8_changes", "DHW_MAE_C_weeks", "DHW_max_C_weeks",
                 "uncertainty_violations", "side_bytes"):
        result[name] = range_of(good, name)
    result["MHW_zero"] = sum(r["MHW_changes"] == 0 for r in good)
    result["DHW48_zero"] = sum(r["DHW_ge4_changes"] == r["DHW_ge8_changes"] == 0 for r in good)
    return result


def summary():
    cfg = v.config()
    rows = [dict(v.read(p), path=str(p.parent.relative_to(v.g.ROOT)))
            for p in sorted((v.OUT / "runs").glob("*/*/*/metrics.json"))]
    expected = {(d, m, b["id"], r) for d in cfg["datasets"] for m in v.METHODS
                for b in cfg["budgets"] for r in range(cfg["repeats"])}
    actual = {(r["dataset"], r["method_key"], r["budget"], r["repeat"]) for r in rows}
    assert actual == expected and len(rows) == len(expected) == 135
    v.write_csv(v.OUT / "use_comparison.csv", rows)
    groups = []
    for method in v.METHODS:
        for budget in cfg["budgets"]:
            selected = [r for r in rows if r["method_key"] == method and r["budget"] == budget["id"]]
            groups.append(dict(method=method, budget=budget["id"], **aggregate(selected)))
    v.write_csv(v.OUT / "grouped_comparison.csv", groups)
    per_method = {m: aggregate([r for r in rows if r["method_key"] == m]) for m in v.METHODS}
    controls = []
    for r in rows:
        if not r["method_key"].startswith("mic") or r["status"] != "computed":
            continue
        diag = v.read(v.g.ROOT / r["path"] / "diagnostics.json")
        controls.append(dict(dataset=r["dataset"], budget=r["budget"], repeat=r["repeat"],
                             method=r["method_key"], input_RMS_C=r["input_RMS_C"],
                             detected=r["detected"], classifier_changes=diag["classifier_changes"],
                             classified_records=diag["classified_records"],
                             margin_identity_error=diag["fixed_pair_margin_identity_max_error"],
                             MHW_changes=r["MHW_changes"], DHW4_changes=r["DHW_ge4_changes"],
                             DHW8_changes=r["DHW_ge8_changes"]))
    v.write_csv(v.OUT / "mic_allocation_controls.csv", controls)
    paired = []
    for d in cfg["datasets"]:
        for b in cfg["budgets"]:
            for repeat in range(3):
                rr = {r["method"]: r for r in controls
                      if r["dataset"] == d and r["budget"] == b["id"] and r["repeat"] == repeat}
                if len(rr) != 3:
                    continue
                paths = {m: v.OUT/"runs"/d/(m+"_"+b["id"])/f"r{repeat:03d}"/"metadata.json" for m in rr}
                hashes = {m: v.read(p)["packed_sha256"] for m, p in paths.items()}
                paired.append(dict(
                    dataset=d, budget=b["id"], repeat=repeat,
                    all_three_native_arrays_identical=len(set(hashes.values())) == 1,
                    mic_vs_uniform_classifier_change_difference=rr["mic"]["classifier_changes"]-rr["mic_uniform"]["classifier_changes"],
                    mic_vs_sensitive_classifier_change_difference=rr["mic"]["classifier_changes"]-rr["mic_sensitive"]["classifier_changes"],
                ))
    v.write_csv(v.OUT / "mic_matched_pairs.csv", paired)
    source = v.read(v.OUT/"source_register.json")
    with (v.g.ROOT/"results/rp1_full_task_extension_v21/literature33_status.csv").open(newline="") as f:
        literature = list(csv.DictReader(f))
    entries = {e["id"]: e for e in source["entries"]}
    for r in literature:
        r["pre_v22_status"] = r["current_status"]
        if r["id"] in entries:
            e = entries[r["id"]]
            r["current_status"] = e["status"]
            r["current_evidence"] = "results/rp1_remaining3_v22/report.md"
            r["v22_implementation"] = e["implementation"]
            r["v22_original_gap"] = e["still_unverified"]
            r["v22_main_panel_member"] = False
        else:
            r["v22_implementation"] = "Existing evidence retained; not rerun"
    assert len(literature) == 33
    v.write_csv(v.OUT/"literature33_status.csv", literature)
    result = dict(
        products=len(rows), primary_products=sum(r["primary"] for r in rows),
        control_products=sum(not r["primary"] for r in rows),
        computed=sum(r["status"] == "computed" for r in rows),
        runtime_failures=[r for r in rows if r["status"] != "computed"],
        method_summary=per_method, grouped=groups,
        mic_controls_native_identical=sum(r["all_three_native_arrays_identical"] for r in paired),
        mic_control_pairs=len(paired),
        original_source_complete_claim=False, full_task_main_panel_size=25,
        actual_use_status="not_evaluated",
    )
    v.dump(v.OUT/"summary.json", result)
    labels = dict(ga="GADEW原理原型", bio="Biomedical 2016伴随稿适配",
                  mic="MIC原理原型", mic_uniform="MIC等强度对照", mic_sensitive="MIC正向敏感度对照")
    table = [
        "| 实现 | 试验 | 检测成功 | 满足数值预算 | 满足局部输入条件 | 检测＋负例＋输入＋预算 | MHW严格保持联合 | DHW 4/8严格保持联合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, s in per_method.items():
        table.append(f"| {labels[m]} | {s['n']} | {s['detected']} | {s['budget_met']} | {s['input_constraints_met']} | {s['budget_gate']} | {s['MHW_joint']} | {s['DHW48_joint']} |")
    detailed = [
        "| 实现／预算 | 检测 | RMS范围（℃） | 最大改动范围（℃） | MHW变化数范围 | DHW≥4／≥8变化数范围 |",
        "|---|---:|---|---|---|---|",
    ]
    fmt = lambda bounds: "—" if bounds is None else f"{bounds[0]:.6g}–{bounds[1]:.6g}"
    for s in groups:
        detailed.append(f"| {labels[s['method']]}／{s['budget']} | {s['detected']}/{s['n']} | {fmt(s['input_RMS_C'])} | {fmt(s['input_max_C'])} | {fmt(s['MHW_changes'])} | {fmt(s['DHW_ge4_changes'])}／{fmt(s['DHW_ge8_changes'])} |")
    text = """# 三项实验实现与真实OISST验证 v22

本轮将剩余三条文献线索推进到可执行代码、实际日尺度水印数据、检测和MHW/DHW评价。
**其中两项仍是有明确本地定义的原理原型；Biomedical采用2016伴随稿适配。不能据此宣称三篇原论文均已完成复现，或33项已完成统一全任务比较。**
来源和未解决公式见[source_register.json](source_register.json)，计算定义见[说明文档](../../docs/RP1_Remaining_Three_Implementations_v22.0.md)。

## 数据与比较条件

- 2020、2024、2025年，每年932个已登记海洋格点；MHW评分932格点，DHW仅422个热带格点。用完整前后年上下文计算事件。
- 三项实现各3种强度、每种3个独立密钥/消息重复，合计81份主试验；MIC另有54份分配对照，共135份。相同年度/重复在不同预算间复用密钥，不把负例次数相加当独立样本量。
- 三年都是此前使用过的数据。本轮协议在运行前冻结；2007训练MIC固定分类器，2009原始数据99组密钥校准存在性阈值。不是未接触数据上的最终泛化验证。
- 原生int16保存并回读后进行检测和科学评分；不按检测或科学结果筛选成品。B1/B2/B3的RMS上限分别0.001/0.01/0.05℃，最大改动上限分别0.01/0.05/0.1℃。
- 数值预算是研究比较条件，局部输入条件沿用原项目的误差值约束；两者都不是实际用途的科学可用标准。

## 检测与用途汇总

"""
    text += "\n".join(table)
    text += """

表中均为实际次数。MHW联合要求检测、负例、输入及预算均通过，并且事件成员判定零变化；
DHW联合要求上述共同条件加4/8阈值判定均零变化。类别、事件边界和连续DHW变化另行保留，
零成员变化不等于所有事件属性相同。实际业务适用性均为“未评价”。
逐份结果见[use_comparison.csv](use_comparison.csv)，不以缺少业务容差否定所有研究比较。

"""
    text += "\n".join(detailed)
    text += """

以上变化数以“格点×日”为单位，不能解释成独立科学事件数或受损样本概率。
所有失败仍计入分母；三次重复只支持描述性稳定性检查。

## 检测负例与成本

"""
    for m, s in per_method.items():
        text += (f"- {labels[m]}：Original正确密钥接受{s['original_accepted']}次；"
                 f"错误密钥家族接受{s['wrong_key_accepted_families']}次；"
                 f"错误密钥解码错误{s['negative_decoder_errors']}次。"
                 f"每份成品检查20个错误密钥家族，每个同时检查Original和水印数据。\n")
    text += """

负例没有观察到接受不等于已证明低误认率；这里也没有攻击鲁棒性验证。
消息方法按独立解码后16位完全匹配判断，解码器不读取目标消息。MIC只判断密钥存在性，有效消息量为0。
GADEW原型需要位置/属性对辅助表；Biomedical需要128个参考位和512个编码位传递16个信息位，参考位用于接收数据上的SVDD训练。
MIC嵌入需固定分类模型和通道权重，检测不需Original或分类模型。空side.npz的22字节只是容器开销，不能据此称总成本只有22字节。

## MIC分配机制的对照

"""
    text += (f"在{len(paired)}组相同数据/密钥/幅度对照中，"
             f"{result['mic_controls_native_identical']}组三种分配的保存后数组完全相同。"
             "保存前匹配扰动能量不保证原生量化后仍能区分权重；若数组相同，不能用相同科学结果证明敏感性分配有效。\n\n")
    text += """分类器是固定的SST无监督簇，不是MHW/DHW标签。分类变化、固定簇成员下的均值位移、
固定最近/次近中心的分类间隔恒等式误差均保存于diagnostics.json。
见[mic_allocation_controls.csv](mic_allocation_controls.csv)和[配对比较](mic_matched_pairs.csv)。

## 产品、复算与尚未解决的问题

三份2025年B3/r000 NetCDF产品：

- [GADEW原型数据](runs/daily_2025/ga_B3/r000/watermarked_sst.nc)
- [Biomedical适配数据](runs/daily_2025/bio_B3/r000/watermarked_sst.nc)
- [MIC原型数据](runs/daily_2025/mic_B3/r000/watermarked_sst.nc)

每份是已选932格点的完整年度子集，保留日期、经纬度、单位和原生精度；不是全球原始文件的完整替代。
共享Original数据加每次稀疏差分可重建其余132份成品。B3只是预先指定导出配置，不代表推荐使用；
必须读取同目录metrics.json中的预算与科学结果。

完整嵌入/正例检测重放结果分别见verification_daily_2020/2024/2025.json；
科学重算覆盖每年五种实现的B3/r000，共15份，记录在science_verification_daily_*.json。
这些检查不增加独立实验。负例没有全部再运行一次。

原始GADEW的目标函数/位置登记/检测规则及MIC的通道系数/位移/检测公式仍未核全；
本地公式逐项明示，不能归给原作者。Biomedical还需核对2017目标稿与2016伴随稿的差异。
本轮尚未扩展周尺度固定POD/LSTM、攻击、独立地区或低误认率统计验证。
因此正式25方法全任务主表保持原范围，新增三项单独登记。
后续优先核实方法身份，再以当前明确版本接入固定重建；不得只为提高通过率改写原实验。
"""
    (v.OUT/"report.md").write_text(text, encoding="utf-8")
    print("Summary", len(rows), "products;", result["computed"], "computed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["summary", "science-replay"])
    parser.add_argument("--dataset", default="daily_2020")
    args = parser.parse_args()
    if args.command == "summary":
        summary()
    else:
        science_replay(args.dataset)
