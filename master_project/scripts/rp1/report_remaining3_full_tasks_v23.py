#!/usr/bin/env python3
"""Source-linked task tables and descriptive failure analysis for v23."""
import csv
from collections import defaultdict
import remaining3_full_tasks_v23 as v

OUT, ROOT = v.OUT, v.g.ROOT
SHORT = dict(ga="GADEW原理原型",bio="Biomedical伴随稿适配",mic="MIC原理原型")
CONDITIONS = ["pod_random_20pct_seed11","pod_random_20pct_seed23","pod_block_nino34","lstm_seed0"]


def readcsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def yes(value):
    return value is True or value == "True"


def span(rows,field):
    values = [float(r[field]) for r in rows if r.get(field) not in (None,"")]
    return [min(values),max(values)] if values else None


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value,list):
        return f"{value[0]:.6g}–{value[1]:.6g}"
    return str(value)


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]+[
        "| "+" | ".join(fmt(x) for x in r)+" |" for r in rows])+"\n"


def summarize():
    v.config()
    daily = [dict(v.read(p),branch="daily",source_result=str(p.relative_to(ROOT)))
             for p in sorted((v.old.OUT/"runs").glob("*/*/*/metrics.json"))
             if v.read(p)["primary"]]
    weekly = [dict(v.read(p),source_result=str(p.relative_to(ROOT)))
              for p in sorted((OUT/"runs").glob("*/*/*/metrics.json"))]
    assert len(daily)==len(weekly)==81
    assert all(r["status"]=="computed" for r in weekly)
    identities = {e["key"]:e for e in v.read(OUT/"identity_register.json")["implementations"]}
    for row in daily+weekly:
        m = row["method_key"]
        row["identity_group"] = identities[m]["group"]
        row["original_paper_equivalent"] = False
        row["coded_bits"] = 512 if m=="bio" else v.read(ROOT/row["source_result"].replace("metrics.json","diagnostics.json"))["embedded_records"] if m=="ga" else 0
        row["reference_bits"] = 128 if m=="bio" else 0
        row["shared_embedding_model_bytes"] = (v.old.OUT/"mic_model.npz").stat().st_size if m=="mic" else 0
        row["auxiliary_information"] = {"ga":"row/pair map","bio":"128 received reference frames and decoder fit","mic":"shared frozen embedding centers and weights"}[m]
        row["frame_length"] = (64 if row["branch"]=="daily" else 32) if m=="bio" else 8
        row["actual_use_status"] = "not_evaluated"
        row["positive_decoder_status"] = v.read(ROOT/row["source_result"].replace("metrics.json","detection.json"))["positive"]["status"]
    v.write_csv(OUT/"all_trials.csv",daily+weekly)
    lookup = {(r["dataset"],r["point"],r["repeat"]):r for r in weekly}
    reconstruction = []
    for dataset in v.DATASETS:
        for row in readcsv(OUT/"reconstruction"/dataset/"metrics.csv"):
            trial = lookup[(dataset,row["point"],int(row["repeat"]))]
            for name in ("budget","method_key","identity_group","budget_gate","budget_met",
                         "input_constraints_met","information_bits","reference_bits","coded_bits",
                         "side_bytes","shared_embedding_model_bytes","actual_use_status"):
                row[name] = trial[name]
            reconstruction.append(row)
    assert len(reconstruction)==324
    v.write_csv(OUT/"reconstruction_comparison.csv",reconstruction)
    tolerance = []
    for r in reconstruction:
        for tau in (0.,1e-4,1e-3,1e-2):
            change = float(r["output_RMS_C"]) <= tau
            task = float(r["task_RMSE_change_C"]) <= tau
            tolerance.append(dict(
                dataset=r["dataset"],point=r["point"],repeat=r["repeat"],condition=r["condition"],
                method=r["method"],tau_C=tau,output_change_met=change,task_error_increase_met=task,
                output_joint=bool(r["budget_gate"] and change),task_error_joint=bool(r["budget_gate"] and task),
                threshold_source="research sensitivity scenario; not operational tolerance"))
    v.write_csv(OUT/"reconstruction_tolerance.csv",tolerance)
    groups = defaultdict(list)
    for r in daily+weekly:
        groups[(r["branch"],r["dataset"],r["method_key"],r["budget"])].append(r)
    grouped = []
    for (branch,dataset,m,budget),rows in sorted(groups.items()):
        rr = dict(branch=branch,dataset=dataset,method=rows[0]["method"],method_key=m,budget=budget,
                  n=len(rows),identity_group=rows[0]["identity_group"],information_bits=rows[0]["information_bits"],
                  reference_bits=rows[0]["reference_bits"],frame_length=rows[0]["frame_length"],
                  auxiliary_information=rows[0]["auxiliary_information"],
                  original_needed_for_detection=False,scientific_labels_used=False,actual_use_status="not_evaluated")
        for field in ("detected","budget_met","input_constraints_met","budget_gate",
                      "original_accepted","wrong_key_accepted_families","negative_decoder_errors"):
            rr[field] = sum(r[field] for r in rows)
        rr["positive_decoder_incomplete"] = sum(r["positive_decoder_status"]!="computed" for r in rows)
        for field in ("input_RMS_C","input_max_C","coded_bits","side_bytes","shared_embedding_model_bytes"):
            rr[field+"_range"] = span(rows,field)
        if branch=="daily":
            for field in ("MHW_joint","DHW48_joint"):
                rr[field] = sum(r[field] for r in rows)
            for field in ("MHW_changes","MHW_category_changes","DHW_ge4_changes","DHW_ge8_changes","DHW_max_C_weeks"):
                rr[field+"_range"] = span(rows,field)
        else:
            rec = [r for r in reconstruction if r["dataset"]==dataset and r["method_key"]==m and r["budget"]==budget]
            for condition in CONDITIONS:
                subset = [r for r in rec if r["condition"]==condition]
                assert len(subset)==3
                for field in ("output_RMS_C","task_RMSE_change_C","observed_modified_values"):
                    rr[condition+"_"+field+"_range"] = span(subset,field)
        grouped.append(rr)
    v.write_csv(OUT/"grouped_use_comparison.csv",grouped)
    status = readcsv(v.old.OUT/"literature33_status.csv")
    for row in status:
        row["pre_v23_status"] = row["current_status"]
        if row["id"] in ("N06","S05","S08"):
            m = next(m for m,e in identities.items() if e["id"]==row["id"])
            row["current_status"] = identities[m]["group"]+"; defined daily and fixed reconstruction tasks evaluated"
            row["current_evidence"] = "results/rp1_remaining3_full_tasks_v23/report.md"
            row["v23_original_equivalent"] = False
            row["v23_full_task_evaluation_complete"] = True
            row["v23_counting_group"] = identities[m]["group"]
    v.write_csv(OUT/"literature33_status.csv",status)
    aggregate = []
    for branch,data in (("daily",daily),("weekly",weekly)):
        for m in v.METHODS:
            rr = [r for r in data if r["method_key"]==m]
            aggregate.append(dict(branch=branch,method=m,n=len(rr),detected=sum(r["detected"] for r in rr),
                budget_met=sum(r["budget_met"] for r in rr),input_met=sum(r["input_constraints_met"] for r in rr),
                joint=sum(r["budget_gate"] for r in rr),input_RMS_C=span(rr,"input_RMS_C"),
                MHW_joint=sum(r["MHW_joint"] for r in rr) if branch=="daily" else None,
                DHW48_joint=sum(r["DHW48_joint"] for r in rr) if branch=="daily" else None,
                negative_accepted=sum(r["wrong_key_accepted_families"]+int(r["original_accepted"]) for r in rr),
                decoder_errors=sum(r["negative_decoder_errors"] for r in rr)))
            aggregate[-1]["positive_decoder_incomplete"] = sum(r["positive_decoder_status"]!="computed" for r in rr)
    bio = readcsv(OUT/"bio_failure_daily.csv")+readcsv(OUT/"bio_failure_weekly.csv")
    mic = readcsv(OUT/"mic_failure_daily.csv")+readcsv(OUT/"mic_failure_weekly.csv")
    propagation = readcsv(OUT/"scientific_change_propagation.csv")
    bio_decoder = v.read(OUT/"bio_decoder_diagnostic.json")
    summary = dict(
        new_weekly_products=81,reused_daily_primary_products=81,reused_daily_MIC_controls=54,
        fixed_reconstruction_rows=len(reconstruction),common_POD_rows=1215,
        tolerance_rows=len(tolerance),existing_full_task_methods=25,new_experimental_full_task_implementations=3,
        original_source_complete=False,aggregate=aggregate,
        bio_zero_margin_interventions=18,bio_paired_rows=len(bio),
        original_negative_accepts=sum(r["original_accepted"] for r in weekly),
        wrong_key_family_accepts=sum(r["wrong_key_accepted_families"] for r in weekly),
        wrong_key_decoder_errors=sum(r["negative_decoder_errors"] for r in weekly),
        bio_decoder_diagnostic=bio_decoder,
    )
    v.dump(OUT/"summary.json",summary)
    report = [
        "# 三项实现的完整任务评价与失败原因 v23\n",
        "## Material Passport\n",
        "Origin Skill: academic-research-suite；Mode: experiment execution and source-bound mechanism analysis；Date: 2026-10-20；Version: v23。验证范围见[交付核验](delivery_validation.json)。没有实际业务容差、跨领域或未见数据泛化认证。\n",
        "**本轮完成方法身份登记、三项固定重建评价和失败原因诊断。失败是benchmark结果；实现错误与环境复算问题单独记录。** 原文完整公式仍缺的两项使用明确原理原型名称；Biomedical使用2016伴随稿适配身份。任务覆盖增加不意味着原文身份被补齐。\n",
        "81份新周尺度成品、324条固定重建、1,215条共同位置POD评分；复用81份日尺度主要成品及54份MIC对照。新增18份Biomedical零间隔诊断成品，仅用于机制分析，不增加方法数或常规成功率分母。\n",
        "## 方法身份与公平比较\n",
        table(["实现","论文中可采用的身份","数据与成本边界"],[
            [SHORT["ga"],"GA/DE本地原理原型","16信息位；可变重复；位置/属性表；无需Original；精确恢复单列"],
            [SHORT["bio"],"2016伴随稿的Haar/参考位/SVDD适配","16信息位＋512编码位＋128参考位；日64点、周32点帧；接收参考位拟合"],
            [SHORT["mic"],"分类敏感通道分配本地原理原型","存在性0信息位；日2007分类器/权重迁移到周数据；另校准周阈值"]]),
        "原论文与本地定义对应关系见[identity_register.json](identity_register.json)及[实现说明](../../docs/RP1_Remaining_Three_Full_Tasks_v23.0.md)。本轮重查[GADEW出版者记录](https://www.sciencedirect.com/science/article/abs/pii/S0164121213001428)、[Biomedical 2017机构记录](https://researchprofiles.canberra.edu.au/en/publications/an-intelligent-learning-based-watermarking-scheme-for-outsourced-/)与[MIC机构记录](https://iris.polito.it/handle/11583/1413857)，没有新增三篇完整原文公式的证据。\n",
        "既有[25方法分组表](../rp1_full_task_extension_v21/main25_shared_periods.md)与本轮3项实验实现共同构成28种已做当前任务评价的实现；其中两项不能计为原论文已实现。4种生成数据方法及TIN零水印保持独立任务条件。全部33条文献状态见[登记表](literature33_status.csv)。\n",
        "## 检测和输入结果\n",
        table(["时间尺度","实现","试验数","检出","正例解码未完成","预算满足","输入条件满足","检测/负例/输入/预算联合"],[
            [r["branch"],SHORT[r["method"]],r["n"],r["detected"],r["positive_decoder_incomplete"],r["budget_met"],r["input_met"],r["joint"]] for r in aggregate]),
        "每天/每周数据各有三种预算、三个既有时期和三次密钥重复。预算是RMS≤0.001/0.01/0.05℃且最大改动≤0.01/0.05/0.1℃，不是科学安全线。所有失败配置继续评价科学任务。[逐份表](all_trials.csv)及[逐配置用途表](grouped_use_comparison.csv)保留消息量、参考位、辅助信息、预算和来源。\n",
        "周尺度输入问题分开登记：GADEW有9份修改点缺少误差依据、17份违反已知误差约束；Biomedical对应9份和27份，另3份超出登记数值范围；MIC对应12份和9份。这些集合可重叠，不能相加。缺少误差依据不等于已知科学损害，已知约束超限也只针对登记条件。\n",
        f"新周成品的Original接受{summary['original_negative_accepts']}次，错误密钥家族接受{summary['wrong_key_family_accepts']}次，错误密钥解码错误{summary['wrong_key_decoder_errors']}次。每配置repeat0检查20家族，另外两次各1家族；同一密钥跨预算复用，不将检查次数视为独立低误认率证据。解码错误保留未知状态。\n",
        "## 科学用途与固定重建\n",
        table(["日尺度实现","MHW成员严格保持联合/27","DHW4/8严格保持联合/27"],[
            [SHORT[r["method"]],r["MHW_joint"],r["DHW48_joint"]] for r in aggregate if r["branch"]=="daily"]),
        "日科学结果直接复用v22完整上下文评价；类别、事件边界、连续DHW变化仍单列。成员不变不等于全部科学属性不变。日/周是不同数据产品，不能合成同一成品的三任务成功率。\n",
        table(["周实现","POD随机11输出RMS范围℃","POD随机23输出RMS范围℃","POD块缺测输出RMS范围℃","LSTM输出RMS范围℃"],[
            [SHORT[m]]+[span([r for r in reconstruction if r["method_key"]==m and r["condition"]==c],"output_RMS_C") for c in CONDITIONS] for m in v.METHODS]),
        "固定POD使用原rank64、正则和三种缺测掩膜；LSTM使用原seed0检查点、固定传感器与连续上下文，在CUDA运行且没有训练。输出变化、任务RMSE增量和实际被修改的模型输入数分别保存于[重建表](reconstruction_comparison.csv)。输出相同可由未修改模型读取位置造成，不能当作普遍科学无影响。\n",
        "[共同POD评分](pod/scores.csv)保持v19的两两/三者隐藏位置交集；三者仅27格点，不能推广全场。全场敏感性含观测位置，与隐藏点准确率分列。全部243条POD系数及原评分复核，并检查任务误差增量=输出变化平方项＋误差交叉项。\n",
        "[容差敏感性](reconstruction_tolerance.csv)分别登记输出RMS≤τ和任务RMSE增量≤τ，τ取0、0.0001、0.001、0.01℃。后者允许误差改善；二者不混用，业务适用性仍为未评价。\n",
        "## 失败原因一：Biomedical能量次序调整与间隔参数\n",
    ]
    for branch in ("daily","weekly"):
        rr=[r for r in bio if r["dataset"].startswith(branch)]
        # Each zero-margin result is repeated across budgets, deduplicate for ranges.
        report.append(f"{branch}的9个同数据/密钥/消息对照中，将能量间隔参数置0后，原生最大改动范围仍为{fmt(span(rr,'zero_margin_max_C'))}℃，RMS范围{fmt(span(rr,'zero_margin_RMS_C'))}℃；27个预算配对中有{sum(not yes(r['zero_margin_budget_met']) for r in rr)}个仍超预算。\n")
    report.extend([
        "这说明仅减小间隔参数未必消除当前实现的超预算：原本不符合目标位的奇偶子帧需要调整能量次序，本地保留的线性能量比更新本身也产生修改。该干预固定选帧、参考位和消息，隔离间隔参数这一因素；不是原论文失败证明，也没有声称零间隔是可部署的新配置。保存前误差与保存后误差分列，避免把全部扰动归于原生量化。[日配对](bio_failure_daily.csv)、[周配对](bio_failure_weekly.csv)。\n",
        "18份零间隔成品各自最大改动另按系数逐步核算：[能量比追踪](bio_zero_margin_energy_trace.csv)。该计算检查μ、共同目标能量、系数缩放以及最终原生改动；摄氏度下接近零的近似系数能量会放大线性能量比，这是当前单位映射的边界。它不证明原EEG方案存在相同问题。\n",
        f"周尺度的27份成品中，原SVDD检测成功{bio_decoder['SVDD_success']}份，数值迭代未完成{bio_decoder['numerical_nonconvergence']}份；事后诊断的直接能量排序规则能提取全部消息的成品数为{bio_decoder['direct_energy_diagnostic_success']}。此诊断固定数据与密钥，用来区分嵌入关系和学习提取环节，不替换baseline检测器或重新计成功率。最优性残差最大值{bio_decoder['max_KKT_residual']:.6g}；详见[解码诊断](bio_decoder_diagnostic.csv)。数值未完成单列未知，不能据此称原方法机制不可检测。\n",
        "## 失败原因二：MIC量化与检测分数\n",
        "逐份检查量化后每个通道的整数改变量，并验证检测分数=原数据相关项＋新增水印相关项（用同一输出归一化分母）。这是精确数值分解，不依赖假定分数服从正态分布。阈值没有根据这些结果调整。\n",
    ])
    for branch in ("daily","weekly"):
        rr=[r for r in mic if r["dataset"].startswith(branch) and r["method"]=="mic"]
        for budget in ("B1","B2","B3"):
            subset=[r for r in rr if r["budget"]==budget]
            report.append(f"- {branch}/{budget}：检出{sum(yes(r['detected']) for r in subset)}/{len(subset)}；分数减阈值范围{fmt(span(subset,'score_margin'))}；新增水印项范围{fmt(span(subset,'watermark_term'))}；原数据相关项范围{fmt(span(subset,'background_term'))}。\n")
    report.extend([
        "\n日尺度MIC三种权重在既有27组配对中保存后完全相同；这只能说明当前权重差异未跨过原生整数改动的分界，不能证明敏感性分配有优势。弱幅度被量化消除属于保存精度边界；非零扰动仍低于阈值属于当前存在性检测强度不足。周数据含更多空间样本，检测变化还受到记录长度、方差和原数据相关项影响，不能把日/周差别全归给时间尺度。[日分解](mic_failure_daily.csv)、[周分解](mic_failure_weekly.csv)。\n",
        "## 失败原因三：稀疏修改与时间依赖\n",
        table(["实现","MHW变化总格点日","其中输入当天未修改","DHW≥4变化总格点日","其中输入当天未修改","DHW≥8变化总格点日","其中输入当天未修改"],[
            [SHORT[m]]+[sum(int(r[field]) for r in propagation if r["method"]==m) for field in
             ("MHW_changes","MHW_at_unchanged_input","DHW4_changes","DHW4_at_unchanged_input","DHW8_changes","DHW8_at_unchanged_input")] for m in v.METHODS]),
        "上述是跨已测配置累计的变化格点日，配置共享数据，不能当独立事件数或损害概率。MHW持续性与合并规则可使未改动日期的成员状态变化；DHW采用84日窗口。所有DHW变化点都检查到此前84日内至少一个被修改输入；该检查确定时间依赖一致性，没有单独证明每个输入的因果贡献。见[传播诊断](scientific_change_propagation.csv)。\n",
        "GADEW原型的可逆性是在使用辅助表恢复之后成立；科学任务评价读取的是恢复前的水印成品。因此精确恢复与水印数据的事件标签变化可以同时出现。其余科学变化也不自动等于实际用途不可用。\n",
        "## 核验、环境问题与下一步\n",
        "81份周成品逐值嵌入、保存与正例检测重放；324条固定重建全部重放；共同位置评分另核对243条POD系数。新32点适配的3项机制测试通过，其中64点调用与v22逐值一致。初次日诊断因数值库线程环境与原实验不同触发精确比较断言；保留初次日志，统一两线程后复算，无水印参数、阈值或原结果改动。该环境问题不计入方法失败。\n",
        "后续将这三项以当前名称及失败结果纳入论文补充比较即可；来源核查另行推进，取得原公式后才决定是否变更身份。若研究需要改善Biomedical预算或MIC检测，应另定新配置与对照，不覆盖本轮失败。无需先取得实际业务容差即可使用这份条件化研究结果。\n",
    ])
    (OUT/"report.md").write_text("\n".join(report),encoding="utf-8")
    print("Published task and failure report",summary,flush=True)


if __name__=="__main__":
    summarize()
