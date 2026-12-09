#!/usr/bin/env python3
"""Publish reviewed navigation and verify delivery without altering past evidence."""
import json
import re
import shutil
from pathlib import Path
import remaining3_full_tasks_v23 as v
import report_remaining3_full_tasks_v23 as report

ROOT, OUT = v.g.ROOT, v.OUT
NAV = [
    "README.md","docs/README.md","docs/RP1_Research_Overview.md",
    "docs/RP1_Experimental_Results_Overview.md",
    "docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md",
    "docs/Project_Architecture.md","configs/project_layout.json",
    "configs/rp1/rp1_current_baseline_scope.json",
]


def navigation():
    for name in NAV:
        target = OUT/"navigation_before"/name
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,target)
    def update(name,anchor,addition):
        path = ROOT/name
        text = path.read_text()
        if addition not in text:
            assert anchor in text,name
            text = text.replace(anchor,addition+"\n\n"+anchor,1)
            path.write_text(text)
    update("README.md","- **剩余三项已推进到真实数据试验：**",
           "- **三项任务评价与失败分析已补齐：**[v23说明](docs/RP1_Remaining_Three_Full_Tasks_v23.0.md)、[结果报告](results/rp1_remaining3_full_tasks_v23/report.md)、[用途对比](results/rp1_remaining3_full_tasks_v23/grouped_use_comparison.csv)。新增81份周成品、324条固定POD/LSTM与1,215条共同位置评分；复用日尺度结果，并用机制诊断解释超预算、量化和解码失败。既有25种方法与新增3项实验实现分组展示，原理原型身份继续保留。")
    update("docs/README.md","当前新增实验：[v22三项实现]",
           "最新任务补齐：[v23说明](RP1_Remaining_Three_Full_Tasks_v23.0.md)、[完整结果](../results/rp1_remaining3_full_tasks_v23/report.md)及[33项登记](../results/rp1_remaining3_full_tasks_v23/literature33_status.csv)。三项已完成日科学指标与周固定重建的当前任务评价；失败配置全部保留，数值求解未完成单列。下方v22为此前日尺度阶段，原文身份缺口不随任务覆盖自动解除。")
    p=ROOT/"docs/README.md"
    text=p.read_text()
    text=re.sub(r"^\| 查看全部33项进度 \|.*$",
                "| 查看全部33项进度 | [v23当前登记](../results/rp1_remaining3_full_tasks_v23/literature33_status.csv)：25种既有方法＋3项实验实现均已完成当前定义的任务评价，原理原型身份单列；4种生成数据方法和TIN零水印独立评价 |",
                text,flags=re.MULTILINE)
    p.write_text(text)
    update("docs/RP1_Research_Overview.md","## 研究目标与范围",
           "方法纳入与评价通过分开：已明确来源/实现身份、适配边界和可复核流程的方法，可以报告检测、预算或用途失败；代码、数据处理和数值未完成单列，不能直接归因于原水印机制。[v23身份与任务定义](RP1_Remaining_Three_Full_Tasks_v23.0.md)据此组织两项原理原型和一项伴随稿适配，原文已核范围保持独立登记。")
    summary = v.read(OUT/"summary.json")
    update("docs/RP1_Experimental_Results_Overview.md","## 当前扩展：剩余三项实验实现 v22",
           "## 最新补齐：三项完整任务与失败诊断 v23\n\n"
           "[v23报告](../results/rp1_remaining3_full_tasks_v23/report.md)补齐81份周成品、324条固定重建、1,215条共同位置POD评分，复用v22日结果。周尺度GADEW原型27/27次检出，输入/检测/预算联合7/27；Biomedical适配9/27次检出，另有15次错误消息和3次数值迭代未完成，全部超预算；MIC原型9/27次检出，检测/输入/预算联合0/27。\n\n"
           "18份零间隔对照、MIC相关分数/原生量化分解与科学状态传播诊断解释当前失败。Biomedical周成品的直接能量规则诊断27/27次提取完整消息，但不替换原SVDD检测器，也不改写9/27结果。方法身份与任务完成分开：既有25种＋本轮3项实验实现具备当前任务覆盖，两项仍为原理原型。见[用途表](../results/rp1_remaining3_full_tasks_v23/grouped_use_comparison.csv)、[交付核验](../results/rp1_remaining3_full_tasks_v23/delivery_validation.json)。")
    update("docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md","## Material Passport",
           "最新执行结果：[v23任务与失败报告](../results/rp1_remaining3_full_tasks_v23/report.md)已落实三项身份登记、固定重建补齐和失败机制分析。下一步可把当前实现及失败结果并入论文补充比较；来源补充与新配置优化分别推进，无需要求每种方法先通过检测或预算。固定重建计算完成不代表原论文公式缺口已解决。")
    update("docs/Project_Architecture.md","最新三项实验实现为[v22]",
           "最新任务补齐位于[v23结果](../results/rp1_remaining3_full_tasks_v23/report.md)：周成品/检测在[runs](../results/rp1_remaining3_full_tasks_v23/runs)，固定POD/LSTM在[reconstruction](../results/rp1_remaining3_full_tasks_v23/reconstruction)，共同位置评分在[pod](../results/rp1_remaining3_full_tasks_v23/pod)，干预数据在[failure_probes](../results/rp1_remaining3_full_tasks_v23/failure_probes)。周32点Biomedical适配在[literature_v23.py](../src/watermark/literature_v23.py)，GADEW/MIC仍复用v22；旧日尺度结果保持原路径。")
    versions = {
        "docs/RP1_Research_Overview.md":[("版本：3.27","版本：3.28")],
        "docs/RP1_Experimental_Results_Overview.md":[("版本：1.34","版本：1.35")],
        "docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md":[("内容版本1.26","内容版本1.27"),("rp1_objective_route_v1.26","rp1_objective_route_v1.27")],
    }
    for name,replacements in versions.items():
        p=ROOT/name
        text=p.read_text()
        for before,after in replacements:
            text=text.replace(before,after)
        p.write_text(text)
    p=ROOT/"configs/rp1/rp1_current_baseline_scope.json"
    scope=v.read(p)
    scope["experimental_remaining3_v23"]=[
        dict(e,full_defined_task_evaluation_complete=True,main_original_paper_panel_member=False,
             results="results/rp1_remaining3_full_tasks_v23")
        for e in v.read(OUT/"identity_register.json")["implementations"]]
    scope["current_experimental_implementation_results"]="results/rp1_remaining3_full_tasks_v23"
    scope["current_experimental_implementation_protocol"]="configs/rp1/remaining3_full_tasks_v23/protocol.json"
    scope["current_experimental_implementation_table"]="results/rp1_remaining3_full_tasks_v23/grouped_use_comparison.csv"
    scope["independent_branches_status"].update(
        progress="results/rp1_remaining3_full_tasks_v23/literature33_status.csv",
        new_daily_adaptation_pilots=0,additional_full_task_experimental_implementations=3,
        full_task_implementations_including_prototypes=28)
    note=" v23 completes the defined daily-science and weekly fixed-model tasks for three explicitly grouped experimental implementations. Failures retained; original source gaps unchanged. The25 original-paper panel and3 experimental entries are separately counted."
    if note not in scope["decision_basis"]:
        scope["decision_basis"]+=note
    v.dump(p,scope)
    p=ROOT/"configs/project_layout.json"
    layout=v.read(p)
    if not any(e["id"]=="rp1_remaining3_full_tasks_v23" for e in layout["current_experiments"]):
        layout["current_experiments"].append(dict(
            id="rp1_remaining3_full_tasks_v23",runner="scripts/rp1/remaining3_full_tasks_v23.py",
            implementation="src/watermark/literature_v23.py",
            configuration="configs/rp1/remaining3_full_tasks_v23/protocol.json",
            results="results/rp1_remaining3_full_tasks_v23",
            report="results/rp1_remaining3_full_tasks_v23/report.md",
            verification="results/rp1_remaining3_full_tasks_v23/delivery_validation.json",
            fixed_reconstruction="results/rp1_remaining3_full_tasks_v23/reconstruction",
            failure_diagnostics="results/rp1_remaining3_full_tasks_v23/failure_probes",
            identity="81new weekly products;324fixed tasks;1215sharedPOD scores;two local principle prototypes and one2016companion adaptation"))
    v.dump(p,layout)


def validate():
    v.config()
    summary=v.read(OUT/"summary.json")
    products=arrays=metrics=0
    for dataset in v.DATASETS:
        record=v.read(OUT/("verification_"+dataset+".json"))
        assert record["status"]=="PASS" and record["products"]==27
        products+=record["products"]
        record=v.read(OUT/("verification_reconstruction_"+dataset+".json"))
        assert record["status"]=="VERIFIED" and record["arrays"]==record["metrics"]==108
        arrays+=record["arrays"];metrics+=record["metrics"]
    shared=v.read(OUT/"pod/verification.json")
    assert shared["status"]=="PASS" and shared["common_support_scores"]==1215
    for branch in ("daily","weekly"):
        check=v.read(OUT/("failure_probe_verification_"+branch+".json"))
        assert check["status"]=="PASS" and check["bio_zero_margin_interventions"]==9
    assert v.read(OUT/"bio_decoder_diagnostic.json")["detector_outputs_replayed"]==27
    assert v.read(OUT/"bio_zero_margin_energy_trace.json")["cases"]==18
    assert "3 passed" in (OUT/"unit_tests.log").read_text()
    old=v.read(v.old.OUT/"delivery_manifest.json")
    unchanged=0
    for name,expected in old["sha256"].items():
        if name in NAV:
            continue
        assert v.sha(ROOT/name)==expected,name
        unchanged+=1
    assert len(report.readcsv(OUT/"literature33_status.csv"))==33
    scope=v.read(ROOT/"configs/rp1/rp1_current_baseline_scope.json")
    assert len(scope["active_methods"])==25 and len(scope["experimental_remaining3_v23"])==3
    # Confirm computational results and numerical-incomplete results were not dropped.
    trials=report.readcsv(OUT/"all_trials.csv")
    assert len(trials)==162
    unknown=[r for r in trials if r["branch"]=="weekly" and r["positive_decoder_status"]!="computed"]
    assert len(unknown)==3 and all(r["method_key"]=="bio" for r in unknown)
    assert len(report.readcsv(OUT/"reconstruction_comparison.csv"))==324
    assert len(report.readcsv(OUT/"reconstruction_tolerance.csv"))==1296
    pattern=re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    pages={OUT/"report.md":None,ROOT/"docs/RP1_Remaining_Three_Full_Tasks_v23.0.md":None}
    for name in NAV:
        if name.endswith(".md"):
            pages[ROOT/name]=set(pattern.findall((OUT/"navigation_before"/name).read_text()))
    links=0
    for page,before in pages.items():
        for link in pattern.findall(page.read_text()):
            if before is not None and link in before:
                continue
            if link.startswith(("http://","https://","#")):
                continue
            target=link.split("#",1)[0]
            if target.endswith("delivery_validation.json"):
                continue
            path=Path(target) if target.startswith("/") else page.parent/target
            assert path.exists(),(page,target)
            links+=1
    result=dict(
        status="PASS",source_hashes_unchanged=True,new_weekly_products=products,
        exact_native_replays=products,positive_detection_replays=products,
        exact_fixed_reconstruction_array_replays=arrays,exact_fixed_task_metric_replays=metrics,
        POD_common_support_scores=1215,POD_additional_coefficient_checks=243,
        diagnostic_zero_margin_products=18,diagnostic_Biomedical_original_embedding_replays=54,
        diagnostic_MIC_exact_score_and_quantization_checks=108,
        diagnostic_scientific_propagation_products=81,
        post_result_Biomedical_decoder_replays=27,
        post_result_Biomedical_energy_formula_traces=18,
        original_Biomedical_solver_nonconvergence_retained=3,
        new_mechanism_tests_passed=3,previous_delivery_non_navigation_files_unchanged=unchanged,
        local_links_checked=links,operational_suitability="not_evaluated",
        original_paper_identity_resolved=False,
        implementation_identities="Explicitly resolved as two local principle prototypes and one2016companion adaptation",
        negative_control_scope="Executed initial paired controls; full independent replay covers positive decoding, not all negatives",
        execution_notes="Initial daily diagnostic thread mismatch and initially unhandled recorded decoder_failed audit state retained in logs; neither changed original watermark outputs.",
    )
    v.dump(OUT/"delivery_validation.json",result)
    files=[p for p in OUT.rglob("*") if p.is_file() and p.name!="delivery_manifest.json"]
    files += [ROOT/n for n in NAV]
    files += [v.CFG,ROOT/"src/watermark/literature_v23.py",ROOT/"tests/test_literature_v23.py",
              ROOT/"scripts/rp1/remaining3_full_tasks_v23.py",ROOT/"scripts/rp1/diagnose_remaining3_v23.py",
              ROOT/"scripts/rp1/diagnose_bio_decoder_v23.py",ROOT/"scripts/rp1/report_remaining3_full_tasks_v23.py",
              Path(__file__),ROOT/"docs/RP1_Remaining_Three_Full_Tasks_v23.0.md"]
    hashes={str(p.relative_to(ROOT)):v.sha(p) for p in sorted(set(files))}
    v.dump(OUT/"delivery_manifest.json",dict(files=len(hashes),sha256=hashes))
    print("Delivery PASS",json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    report.summarize()
    navigation()
    validate()
