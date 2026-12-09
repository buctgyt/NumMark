#!/usr/bin/env python3
"""Read-only synthesis of frozen v4/v5/v6 evidence; no embedding or inference.

Run with --output <new directory>. --verify checks source and output hashes and
independently re-counts the source verdicts. Repeated conditions never enlarge n.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V4 = "results/rp1_presence_validation_v4/report"
V5 = "results/rp1_reconstruction_validation_v5/report"
V6 = "results/rp1_message_boundary_v6/report"
S6 = "results/rp1_reconstruction_sensitivity_v6"
LABELS = {
    "MHW_MEMBERS": "逐日MHW成员保持", "MHW_STRUCTURE": "完整事件对应结构保持",
    "MHW_TIMING": "完整事件结构及起止保持", "MHW_CATEGORY": "完整事件结构及类别保持",
    "DHW_LEVELS": "日及七日热应激等级保持", "DHW_GE4": "DHW≥4集合保持",
    "DHW_GE8": "DHW≥8集合保持", "DHW_JOINT": "DHW≥4/8两集合保持",
    "RECON_OUTPUT": "固定模型输出逐值保持", "RECON_NO_INCREASE": "主评分RMSE不增加",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    assert rows
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def truth(value):
    assert value in ("True", "False"), value
    return value == "True"


def compile_evidence():
    used = set()

    def rows(rel):
        used.add(rel)
        return read_csv(ROOT / rel)

    def obj(rel):
        used.add(rel)
        return json.loads((ROOT / rel).read_text())

    methods = obj("configs/rp1/core_evaluation_v1/methods.json")["methods"]
    coverage = rows("results/rp1_core_evaluation_v1/method_coverage.csv")
    daily4 = {r["point"]: r for r in rows(f"{V4}/configuration_summary.csv")}
    daily6 = {r["point"]: r for r in rows(f"{V6}/configuration_summary.csv")}
    metrics4 = {(r["point"], r["repeat"]): r for r in rows(f"{V4}/metrics.csv")}
    metrics6 = {(r["point"], r["repeat"]): r for r in rows(f"{V6}/metrics.csv")}
    recs = rows(f"{S6}/records.csv")
    rec_index = {(r["point"], r["condition"], r["repeat"]): r for r in recs}
    assert len(rec_index) == len(recs) == 1710
    caps = {}
    for point, c in daily4.items():
        caps[("v4_daily", point)] = dict(
            method=c["method"], information_bits=0, coded_bits=0,
            detection_function="presence", detector_reads_Original=c["original_required"],
            secret_key=True, algorithm_side_bytes_min=0, algorithm_side_bytes_max=0,
            stored_side_bytes_min="not_summarized", stored_side_bytes_max="not_summarized",
            original_dependency="aligned_Original" if truth(c["original_required"]) else "none",
            positive_detected=int(c["detected"]), input_met=int(c["input_met"]),
            observed_null_families_accepted=int(c["paired_wrong_false_families"]),
            null_family_trials=59, null_scope="paired_wrong_key_family; Original and fixed-host nulls reported separately",
            host="OISSTv2.1_daily_2022; Original_2021_2023_context", parameters=c["parameters"],
            n_embeddings=59)
    for point, c in daily6.items():
        caps[("v6_daily", point)] = dict(
            method="HGW-OISST-adapted" if point == "hgw_128" else "QIM",
            information_bits=int(c["information_bits"]), coded_bits=int(c["coded_bits"]),
            detection_function="message_verification", detector_reads_Original=c["detector_reads_Original"],
            secret_key=True, algorithm_side_bytes_min=int(c["side_bytes_min"]),
            algorithm_side_bytes_max=int(c["side_bytes_max"]),
            stored_side_bytes_min=int(c["side_bytes_min"]), stored_side_bytes_max=int(c["side_bytes_max"]),
            original_dependency="none", positive_detected=int(c["detected"]), input_met=int(c["input_met"]),
            observed_null_families_accepted=int(c["null_false_families"]), null_family_trials=30,
            null_scope="configuration-specific registered Original/wrong-claim/wrong-key families",
            host="OISSTv2.1_daily_2022; Original_2021_2023_context",
            parameters="HGW profile A; 64 information bits repeated twice" if point == "hgw_128" else "QIM strength=0.006; 64 information+16 CRC; repetition=3",
            n_embeddings=30)
    for point, method in [("p016", "AK"), ("p031", "HGW-OISST-adapted"), ("gahsw_b64", "GAHSW-OISST-adapted")]:
        g = [r for r in recs if r["point"] == point and r["condition"] == "lstm_seed0"]
        assert len(g) == 30
        assert all(truth(r["observed_joint_gate"]) for r in g)
        caps[("v5_weekly", point)] = dict(
            method=method, information_bits=int(g[0]["information_bits"]), coded_bits=int(g[0]["coded_bits"]),
            detection_function="presence" if point == "p016" else "message_verification",
            detector_reads_Original=g[0]["detector_reads_Original"], secret_key=True,
            algorithm_side_bytes_min=min(int(r["algorithm_side_and_aux_bytes"]) for r in g),
            algorithm_side_bytes_max=max(int(r["algorithm_side_and_aux_bytes"]) for r in g),
            stored_side_bytes_min=min(int(r["stored_side_and_aux_bytes"]) for r in g),
            stored_side_bytes_max=max(int(r["stored_side_and_aux_bytes"]) for r in g),
            original_dependency="Original required only to materialize stored sparse delta; detector reads full host",
            positive_detected=sum(truth(r["positive_full_host"]) for r in g), input_met=30,
            observed_null_families_accepted=sum(truth(r["false_family"]) for r in g), null_family_trials=30,
            null_scope="full seven-block host; registered Original/wrong-key family",
            host="OI.v2_weekly_2014_2020;364_weeks", parameters={"p016":"AK gamma=10001 xi=1", "p031":"HGW profile B;64 information bits repeated over seven blocks", "gahsw_b64":"GAHSW64;64 information bits repeated over seven blocks"}[point],
            n_embeddings=30)

    trials = []
    daily_summaries = {}
    for batch, base, metrics in [("v4_daily", V4, metrics4), ("v6_daily", V6, metrics6)]:
        for r in rows(f"{base}/purpose_summary.csv"):
            daily_summaries[(batch,r["point"],r["purpose"])] = r
        for index, r in enumerate(rows(f"{base}/verdicts.csv")):
            m = metrics[(r["point"], r["repeat"])]
            gate = truth(m["observed_input_detection_gate"])
            science = r["science_only"] == "met"
            joint = r["verdict"] == "met"
            assert joint == (science and gate), (batch, r)
            trials.append(dict(batch=batch, point=r["point"], condition="daily_2022", repeat=r["repeat"],
                requirement=r["purpose"], scientific_met=science, observed_gate_met=gate, joint_met=joint,
                source_file=f"{base}/verdicts.csv", source_record_index=index,
                source_failure=r["failure"], actual_use_status="not_evaluated_no_sourced_requirement"))
    conditions = {(r["point"],r["condition"]):r for r in rows(f"{V5}/condition_summary.csv")}
    for index, r in enumerate(rows(f"{V5}/requirements.csv")):
        m = rec_index[(r["point"],r["condition"],r["repeat"])]
        science = truth(r["scientific_requirement_met"])
        gate = truth(m["observed_joint_gate"])
        joint = r["status"] == "met"
        assert joint == (science and gate)
        trials.append(dict(batch="v5_weekly", point=r["point"], condition=r["condition"], repeat=r["repeat"],
            requirement=r["requirement"], scientific_met=science, observed_gate_met=gate, joint_met=joint,
            source_file=f"{V5}/requirements.csv", source_record_index=index,
            source_failure=r["reasons"], actual_use_status="not_evaluated_no_sourced_requirement"))
    groups = defaultdict(list)
    for r in trials:
        groups[(r["batch"],r["point"],r["condition"],r["requirement"])].append(r)
    master = []
    for (batch,point,condition,req), g in sorted(groups.items()):
        c = caps[(batch,point)]
        assert len(set(x["repeat"] for x in g)) == len(g) == c["n_embeddings"]
        met = sum(r["joint_met"] for r in g)
        science_met = sum(r["scientific_met"] for r in g)
        if batch == "v5_weekly":
            s = conditions[(point,condition)]
            assert met == int(s[f"{req}_joint_met"])
            assert science_met == int(s["scientific_output_met" if req == "RECON_OUTPUT" else "scientific_no_increase_met"])
            upper = s[f"{req}_nonmet_upper95"]
            stats = {k:s[k] for k in ["task_RMSE_change_C_min","task_RMSE_change_C_max","output_RMS_C_min","output_RMS_C_max","output_max_C_max"]}
            scoring = "full_field_unweighted" if condition.startswith("lstm") else "hidden_cells_latitude_weighted; support varies with mask"
        else:
            s = daily_summaries[(batch,point,req)]
            assert met == int(s["met" if batch == "v4_daily" else "joint_met"])
            assert science_met == int(s["science_only_met"])
            upper = s["failure_upper95"]
            stats = {k:"not_applicable" for k in ["task_RMSE_change_C_min","task_RMSE_change_C_max","output_RMS_C_min","output_RMS_C_max","output_max_C_max"]}
            scoring = "932_MHW_cells" if req.startswith("MHW") else "422_tropical_DHW_cells"
        daily_effects = {k:"not_applicable" for k in ["MHW_changed_cell_days_min", "MHW_changed_cell_days_max", "DHW_max_abs_C_weeks_min", "DHW_max_abs_C_weeks_max"]}
        if batch != "v5_weekly":
            ms = metrics4 if batch == "v4_daily" else metrics6
            effect_rows = [v for (p, _), v in ms.items() if p == point]
            daily_effects = dict(MHW_changed_cell_days_min=min(int(v["MHW_changes"]) for v in effect_rows),
                MHW_changed_cell_days_max=max(int(v["MHW_changes"]) for v in effect_rows),
                DHW_max_abs_C_weeks_min=min(float(v["DHW_max_abs_C_weeks"]) for v in effect_rows),
                DHW_max_abs_C_weeks_max=max(float(v["DHW_max_abs_C_weeks"]) for v in effect_rows))
        master.append(dict(batch=batch, point=point, condition=condition,
            task="reconstruction" if req.startswith("RECON") else req.split("_")[0],
            requirement=req, requirement_label=LABELS[req], requirement_basis="named_research_preservation_requirement;not_operational_standard",
            **c, scoring_support=scoring, trials=len(g), science_met=science_met, joint_met=met,
            science_failed=sum(not r["scientific_met"] for r in g),
            gate_failed=sum(not r["observed_gate_met"] for r in g),
            science_and_gate_failed=sum(not r["scientific_met"] and not r["observed_gate_met"] for r in g),
            joint_failure_upper95=upper, interval="one_sided_95_exact_binomial;pointwise;fixed_host",
            observed_status="all_observed_met" if met==len(g) else "none_observed_met" if met==0 else "mixed_observed",
            actual_use_status="not_evaluated_no_sourced_requirement", **stats, **daily_effects,
            source_file=g[0]["source_file"]))
    curves = rows(f"{S6}/tolerance_curves.csv")
    examples = [r for r in curves if r["condition"] == "lstm_seed0"
                and r["metric"] in ("task_RMSE_degradation_C", "primary_and_regions_degradation_C")
                and float(r["tolerance_C"]) in (0,1e-6,1e-5,1e-4)]
    assert len(examples) == 24
    # Independently recompute every displayed tolerance count from the saved records.
    for r in examples:
        g = [x for x in recs if x["point"]==r["point"] and x["condition"]==r["condition"]]
        n = sum(truth(x["observed_joint_gate"]) and float(x[r["metric"]]) <= float(r["tolerance_C"]) for x in g)
        assert n == int(r["joint_met"])
        r["requirement_basis"] = "retrospective_hypothetical_tolerance;not_recommended"
        r["source_file"] = f"{S6}/tolerance_curves.csv"
    latest = {
        "AK":"v2:30 daily;v4:2 configs x59 daily;v5:30 weekly",
        "TabularMark":"v4:4 configs x59 daily",
        "HGW-OISST-adapted":"v2:30 daily;v5:30 weekly;v6:30 daily;new64bit messages;v6 inverse recovery30/30",
        "QIM":"v2:30 daily;v6:30 daily;new64bit messages",
        "GAHSW-OISST-adapted":"v5:30 weekly;new64bit messages",
    }
    coverage = [{**c, "latest_repeated_evidence":latest.get(c["method"], "historical_grid_and_v1_audit_only;no_v2_v4_v5_v6_fresh_embedding_batch"),
                 "scope_limit":"configuration-specific;not_all_parameters_or_arbitrary_messages;not_cross_domain"} for c in coverage]
    assert len(methods) == len(coverage) == 13
    assert len(master) == 178 and len(trials) == 6732
    used.update([
        "configs/rp1/use_case_evaluation_v3/requirements.json",
        "configs/rp1/rp1_current_baseline_scope.json",
        "results/rp1_targeted_validation_v2/report/report.md",
        "results/rp1_targeted_validation_v2/report/coverage.json",
        "results/rp1_presence_validation_v4/interpretation.md",
        "results/rp1_reconstruction_validation_v5/report/report.md",
        "results/rp1_reconstruction_validation_v5/report/capabilities.csv",
        "results/rp1_reconstruction_validation_v5/report/null_summary.json",
        "results/rp1_message_boundary_v6/interpretation.md",
        "results/rp1_message_boundary_v6/report/null_summary.json",
        "docs/RP1_Presence_Validation_Protocol_v4.0.md",
        "docs/RP1_Reconstruction_Validation_Protocol_v5.0.md",
        "docs/RP1_Message_Boundary_and_Sensitivity_Protocol_v6.0.md",
    ])
    return master, trials, examples, coverage, used


def render(master, examples, coverage):
    lookup = {(r["batch"],r["point"],r["condition"],r["requirement"]):r for r in master}
    lines = ["# RP1 三类任务统一适用性证据 v7", "",
        "日期：2026-10-18（America/New_York）。本批为既有证据整合，没有新增嵌入、训练或推理。",
        "", "以用途要求和检测功能选择配置；每个通过数只对应一项明确要求及其观测输入／检测门槛。领域定义、研究保持要求和业务验收分别登记。业务未评价不影响研究要求的满足／失败判断。",
        "", "完整主表：[178行条件证据](suitability_master.csv)；底表：[6732条用途判定](trial_evidence.csv)；[13方法覆盖](method_evidence.csv)；[核验](verification.json)。日、周成品分别报告，不生成跨成品的三任务联合通过率。",
        "", "## 每项用途保持什么", "",
        "| 用途 | 领域计算依据 | 本批指定研究要求 | 实际用途要求 |",
        "|---|---|---|---|",
        "| MHW事件目录 | [Hobday团队定义](https://www.marineheatwaves.org/mhw-overview.html)：季节q90、至少5日及短间隔合并；气候参考和本地实现固定 | 成员、事件对应结构、结构及起止、结构及类别分别保持；新增/消失/分裂/合并另记，完整事件与边界截断分开 | 未取得允许改变范围；不能把每一标签变化解释为生态损害 |",
        "| DHW热应激诊断 | [NOAA CRW方法](https://coralreefwatch.noaa.gov/product/5km/methodology.php)：HotSpot≥1℃的84日累积及等级；这里是OISST研究适配 | ≥4、≥8集合、两集合共同保持及日/七日等级分别判断；连续DHW差另报 | 未取得允许错判或连续偏差；不是官方CoralTemp产品或珊瑚损害验证 |",
        "| 固定模型重建 | [S-DEIM任务来源](https://arxiv.org/html/2601.21913v1)与本地固定LSTM/POD；同一未改目标、观测和评分条件 | 输出逐值保持、主RMSE不增加分别判断；区域/局部变化及假设容差曲线补充 | 无已确认容差；Original RMSE、种子波动和论文噪声强度均不充当允许误差 |",
        "", "上述严格保持是研究场景，baseline允许披露的合理适配，不要求重现原论文全部实验。具体算子、区域、参考期、模型及判定细节沿用[v4](../../docs/RP1_Presence_Validation_Protocol_v4.0.md)、[v5](../../docs/RP1_Reconstruction_Validation_Protocol_v5.0.md)、[v6协议](../../docs/RP1_Message_Boundary_and_Sensitivity_Protocol_v6.0.md)。",
        "", "## 日尺度主表", "",
        "同一2022年度，Original 2021/2023上下文；MHW 932格点，DHW 422热带格点。v4与v6是不同抽样批次，信息量及访问条件不同，不作配对优劣检验或合并分母。历史已接触宿主，不称未接触测试集。",
        "", "| 批次/配置 | 功能；信息/编码bit | 检出 | Original/每成品算法辅助信息 | MHW成员 | 事件结构 | DHW日/七日等级 | DHW≥4/8共同保持 |",
        "|---|---|---|---|---|---|---|---|"]
    daily_points = sorted({(r["batch"],r["point"]) for r in master if r["task"] != "reconstruction"})
    for batch, point in daily_points:
        r = lookup[(batch,point,"daily_2022","MHW_MEMBERS")]
        def count(req):
            x=lookup[(batch,point,"daily_2022",req)]
            return f'{x["joint_met"]}/{x["trials"]}'
        aux = f'{r["algorithm_side_bytes_min"]}–{r["algorithm_side_bytes_max"]} B' if r["algorithm_side_bytes_max"] else "无每成品算法辅助文件"
        access = "需Original；" if truth(r["detector_reads_Original"]) else "不需Original；"
        lines.append(f'| {batch}/{point} | {r["detection_function"]}；{r["information_bits"]}/{r["coded_bits"]} | {r["positive_detected"]}/{r["trials"]} | {access}{aux} | {count("MHW_MEMBERS")} | {count("MHW_STRUCTURE")} | {count("DHW_LEVELS")} | {count("DHW_JOINT")} |')
    lines.extend(["", "表内通过数叠加输入与观测检测门槛。TabularMark ntm_p0.02_k4_n100的DHW两阈值科学保持为57/59，联合通过53/59；4次正检失败必须单列。其余日配置正检全通过，所有日成品输入约束通过。负例范围与次数见主表，不把观测零误接受解释为总体零误报。",
        "", "完全保持失败时仍须看变化程度。以下是v6全部重复的范围；MHW每次分母340180格点日，DHW每次在422热带格点×365日计算；格点日不是独立重复。",
        "", "| 配置 | 每次改变的MHW格点日数 | 每次最大DHW绝对变化的范围（℃·周） |", "|---|---|---|"])
    for point in ["hgw_128", "nqim_0.006"]:
        r=lookup[("v6_daily", point,"daily_2022","MHW_MEMBERS")]
        lines.append(f'| {point} | {r["MHW_changed_cell_days_min"]}–{r["MHW_changed_cell_days_max"]} | {r["DHW_max_abs_C_weeks_min"]:.6g}–{r["DHW_max_abs_C_weeks_max"]:.6g} |')
    lines.extend([
        "", "v4零失败的0/59对应单侧95%上界约4.95%；v6零失败的0/30约9.50%。这些是固定宿主条件界，逐项区间不保证全部要求同时成立；同批多用途不增加独立重复。主表保留每项联合失败率上界。",
        "", "## 周尺度固定重建主表", "",
        "2014—2020共364周；AK/HGW/GAHSW各30次嵌入，19个固定条件共1710记录。每个条件分母仍30。三方法七块检测、输入门槛均30/30；Original和预定错误密钥族未误接受，30配对族的条件单侧95%上界约9.50%。检测不读Original；存储差分需Original物化完整成品，这不是检测访问需求。",
        "", "| 配置（LSTM seed0） | 信息/编码bit | 每成品算法辅助信息 | 输出逐值保持 | 主RMSE不增加 | 主RMSE变化范围℃ | 最大局部输出差℃ |",
        "|---|---|---|---|---|---|---|"])
    for point in ["p016","p031","gahsw_b64"]:
        r = lookup[("v5_weekly",point,"lstm_seed0","RECON_OUTPUT")]
        s = lookup[("v5_weekly",point,"lstm_seed0","RECON_NO_INCREASE")]
        lines.append(f'| {point} ({r["method"]}) | {r["information_bits"]}/{r["coded_bits"]} | {r["algorithm_side_bytes_min"]}–{r["algorithm_side_bytes_max"]} B | {r["joint_met"]}/30 | {s["joint_met"]}/30 | {float(r["task_RMSE_change_C_min"]):.6g} 至 {float(r["task_RMSE_change_C_max"]):.6g} | {float(r["output_max_C_max"]):.6g} |')
    lines.extend(["", "七块重复不增加独立消息位数；AK的空NPZ存储容器168 B不计为算法所需辅助信息。LSTM全场不加权评分，POD隐藏点纬度加权评分，不同POD掩膜还改变评分区域，不能把跨条件通过数反转单独归因为观测位置。完整57条件×2要求都在主表。",
        "", "## 假设容差的条件选择", "",
        "同一LSTM seed0、同一成品；每格为“仅主RMSE要求满足／主RMSE和登记区域共同满足”，分母30。容差单位℃，只用于回顾性分析，不是建议验收标准。",
        "", "| 配置 | τ=0 | τ=1e-6 | τ=1e-5 | τ=1e-4 |", "|---|---|---|---|---|"])
    for point in ["p016","p031","gahsw_b64"]:
        parts=[]
        for t in (0,1e-6,1e-5,1e-4):
            counts={r["metric"]:r["joint_met"] for r in examples if r["point"]==point and float(r["tolerance_C"])==t}
            parts.append(f'{counts["task_RMSE_degradation_C"]}/30 ／ {counts["primary_and_regions_degradation_C"]}/30')
        lines.append(f'| {point} | ' + ' | '.join(parts) + ' |')
    lines.extend(["", "[展示点及逐点双侧95%区间](tolerance_examples.csv)；[完整变化分布与曲线](../rp1_reconstruction_sensitivity_v6/report.md)。当前样本“全通过”的最小容差不是未来样本保证，也不允许据此事后选通过线。",
        "", "## 结论—证据与范围", "",
        "| 编号 | 当前可支持的结论 | 主要证据 | 不支持的外推 |", "|---|---|---|---|",
        "| C1 / EQ1、EQ3 | 输入约束和检测通过不能代替指定科学结果保持检查 | v6两配置各30/30检出，但MHW四要求均0/30；主表逐成品连接 | 这两个方法家族普遍不可用；任一变化就是严重损害 |",
        "| C2 / EQ3 | 同一配置对不同要求可有不同满足结果，存在满足情形 | v4 AK γ10001：DHW两阈值59/59、日/七日等级57/59、MHW成员54/59；v6 HGW两阈值1/30 | DHW全部连续量保持；AK优于不同功能/载荷的方法；跨日周成品联合可用 |",
        "| C3 / EQ2 | 阈值入口和时间依赖可将单日小幅修改传播到其他日期的判断 | [v2幅度/位置对照](../rp1_targeted_validation_v2/report/report.md)、[v4案例](../rp1_presence_validation_v4/interpretation.md)、[v6单日期撤销与轨迹](../rp1_message_boundary_v6/interpretation.md)；HGW Jan1跨HotSpot入口使Jan16 DHW约3.900076→4.044054；QIM有反向例 | 0.01℃是普遍失效阈值；案例频率代表总体；真实白化或生态损害 |",
        "| C4 / EQ2、EQ3 | 重建影响取决于实际读取输入、历史与评分要求，全局改善可与区域退化共存 | [v5 observed-only/hidden-only及历史项对照](../rp1_reconstruction_validation_v5/report/report.md)；同一输出区域反例；本表容差对照 | 小幅RMSE变化就是不可用；跨掩膜差异仅由观测位置造成；给定τ具有领域背书 |",
        "", "四条结论均限本地实现、已测宿主及指定条件；贡献定位与已有工作比较见[相关工作表](../../docs/RP1_Related_Work_Comparison_v7.0.md)。机制案例为回顾性选择，撤销和对照不增加新嵌入分母。",
        "", "## 方法覆盖与使用顺序", "",
        "13方法已有历史参数网格和能力登记；v2/v4/v5/v6针对性新嵌入涉及AK、TabularMark、HGW、QIM、GAHSW五种方法，不将其余八种写成已完成同等重复验证。HGW日profile A与周profile B分别登记。ST-Mark公开参考条件不能冒充秘密密钥核验。",
        "", "1. 先选数据与用途要求，再筛选检测功能、信息位、Original和辅助信息条件。",
        "2. 在同一任务、支持集与批次内阅读科学保持数、联合通过数和失败原因。",
        "3. 对未给定容差的连续影响读取分布/敏感性，实际业务状态保持未评价。",
        "4. 更广主张只按[最小补充验证清单](followup_plan.md)安排，不把已探索数据重新命名为独立确认集。",
        "", "## 复算", "",
        "```bash", ".venv/bin/python scripts/rp1/build_evidence_synthesis_v7.py --output /tmp/rp1_evidence_synthesis_v7_replay",
        ".venv/bin/python scripts/rp1/build_evidence_synthesis_v7.py --output results/rp1_evidence_synthesis_v7 --verify", "```",
        "", "第一条需不存在的新目录，第二条只读核验。统计汇总不运行神经网络。来源文件和生成文件哈希见[manifest.json](manifest.json)；[实施脚本](../../scripts/rp1/build_evidence_synthesis_v7.py)。", ""])
    return "\n".join(lines)


def verify(out):
    manifest=json.loads((out/"manifest.json").read_text())
    for rel, digest in manifest["sources"].items():
        assert sha(ROOT/rel)==digest, f"Source changed: {rel}"
    for rel, digest in manifest["outputs"].items():
        assert sha(out/rel)==digest, f"Output changed: {rel}"
    # Count directly from originals, independently of compile_evidence/group helpers.
    expected=defaultdict(Counter)
    for batch,rel in [("v4_daily",f"{V4}/verdicts.csv"),("v6_daily",f"{V6}/verdicts.csv"),("v5_weekly",f"{V5}/requirements.csv")]:
        for r in read_csv(ROOT/rel):
            weekly=batch=="v5_weekly"
            k=(batch,r["point"],r["condition"] if weekly else "daily_2022",r["requirement"] if weekly else r["purpose"])
            expected[k]["n"]+=1
            expected[k]["joint"]+=r["status" if weekly else "verdict"]=="met"
            expected[k]["science"]+=r["scientific_requirement_met"]=="True" if weekly else r["science_only"]=="met"
    master=read_csv(out/"suitability_master.csv")
    assert len(master)==len(expected)==178
    for r in master:
        e=expected[(r["batch"],r["point"],r["condition"],r["requirement"])]
        assert [int(r[k]) for k in ["trials","joint_met","science_met"]]==[e[k] for k in ["n","joint","science"]]
        assert int(r["trials"])-int(r["joint_met"])==int(r["science_failed"])+int(r["gate_failed"])-int(r["science_and_gate_failed"])
    trial=read_csv(out/"trial_evidence.csv")
    assert len(trial)==6732
    assert len({tuple(r[k] for k in ["batch","point","condition","requirement","repeat"]) for r in trial})==6732
    assert len(read_csv(out/"method_evidence.csv"))==13
    return dict(status="PASS", source_hashes=len(manifest["sources"]), output_hashes=len(manifest["outputs"]),
                independently_recounted_requirements=178, source_verdicts=6732,
                displayed_tolerance_counts=24, new_embeddings=0, neural_inference=False,
                limits="Summary/provenance validation, not another experiment or universal suitability certificate")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output),ensure_ascii=False,indent=2));return
    if args.output.exists():
        raise SystemExit("Output exists; use a new directory or --verify")
    master,trials,examples,coverage,used=compile_evidence()
    args.output.mkdir(parents=True)
    write_csv(args.output/"suitability_master.csv",master)
    write_csv(args.output/"trial_evidence.csv",trials)
    write_csv(args.output/"tolerance_examples.csv",examples)
    write_csv(args.output/"method_evidence.csv",coverage)
    (args.output/"report.md").write_text(render(master,examples,coverage))
    literature_path="configs/rp1/evidence_synthesis_v7/literature_sources.json"
    search_path="configs/rp1/evidence_synthesis_v7/search_log.json"
    literature=json.loads((ROOT/literature_path).read_text())
    assert len(literature)==14 and sum(r["role"]=="comparison" for r in literature)==11
    assert len({r["id"] for r in literature})==14
    write_csv(args.output/"literature_sources.csv",literature)
    (args.output/"search_log.json").write_bytes((ROOT/search_path).read_bytes())
    used.update([literature_path,search_path,"configs/rp1/evidence_synthesis_v7/claim_intent.json"])
    used.add(str(Path(__file__).relative_to(ROOT)))
    manifest=dict(schema_version=1,identity="retrospective_evidence_synthesis_v7",
                  sources={r:sha(ROOT/r) for r in sorted(used)},
                  outputs={p.name:sha(p) for p in sorted(args.output.iterdir()) if p.is_file()})
    dump(args.output/"manifest.json",manifest)
    result=verify(args.output)
    dump(args.output/"verification.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
