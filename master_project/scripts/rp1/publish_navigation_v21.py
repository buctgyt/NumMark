#!/usr/bin/env python3
"""Update current navigation after v21 completion, retaining pre-update snapshots."""
import json
from pathlib import Path
import full_task_extension_v21 as v
ROOT=v.g.ROOT;OUT=v.OUT
paths=["README.md","docs/README.md","docs/RP1_Research_Overview.md","docs/RP1_Experimental_Results_Overview.md",
       "docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md","docs/Project_Architecture.md",
       "configs/project_layout.json","configs/rp1/rp1_current_baseline_scope.json"]
for name in paths:
    dest=OUT/"navigation_before"/name
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
def edit(name,fn):
    p=ROOT/name;p.write_text(fn(p.read_text()))
scope=v.read(ROOT/paths[-1])
previous=scope.get("daily_adaptation_pilots",[])
scope.setdefault("previous_daily_adaptation_pilots_v20",previous)
for item in previous:
    if not any(x["method"]==item["method"] for x in scope["active_methods"]):
        scope["active_methods"].append(dict(method=item["method"],name="DEM-DCT（SST特征适配）" if item["literature_id"]=="S07" else "近无损DWT（2002伴随稿适配）",
            literature_id=item["literature_id"],include_in_current_rp1=True,
            interpretation="Full defined-task evaluation completed, including failures; not full original-paper reproduction or suitability certification.",
            scope=item["scope"],results="results/rp1_full_task_extension_v21"))
assert len(scope["active_methods"])==25
scope["daily_adaptation_pilots"]=[]
scope["current_full_task_adaptations"]=[dict(method=m,status="all_defined_tasks_evaluated",main_panel_member=True) for m in (v.DEM,v.NEAR)]
scope["independent_branches_status"].update(main_methods=25,new_daily_adaptation_pilots=0,mechanism_evidence_pending=3,
    progress="results/rp1_full_task_extension_v21/literature33_status.csv")
scope["current_adaptation_extension"]="results/rp1_full_task_extension_v21"
scope["current_adaptation_protocol"]="configs/rp1/full_task_extension_v21/protocol.json"
scope["current_observational_comparison"]="results/rp1_full_task_extension_v21/main25_shared_periods.md"
scope["current_observational_configuration_table"]="results/rp1_full_task_extension_v21/all25_configuration_comparison.csv"
scope["current_results"]="results/rp1_full_task_extension_v21"
scope["comparison_execution_sources"]=dict(original23="configs/rp1/boundary_validation_v14/protocol.json",
    new2_daily="configs/rp1/remaining5_v20/protocol.json",new2_weekly="configs/rp1/full_task_extension_v21/protocol.json",
    linkage="scripts/rp1/compare_full_task_v21.py")
scope["current_runner_scope"]="current_runner/current_protocol retain original23 execution; v21 full_task_extension runner executes new2 only. Current 25-method comparison is a linkage of the declared batches."
suffix=" v21 completes the two adapters' fixed POD/LSTM and grouped comparison; active observational membership is25. Evaluation includes negative outcomes; remaining3 are mechanism audits only."
if suffix not in scope["decision_basis"]:scope["decision_basis"]+=suffix
v.dump(ROOT/paths[-1],scope)
layout=v.read(ROOT/"configs/project_layout.json")
for m in (v.DEM,v.NEAR):
    if not any(x["method"]==m for x in layout["baselines"]):
        layout["baselines"].append(dict(method=m,implementation_paths=["src/watermark/literature_v20.py"],
            runner="scripts/rp1/full_task_extension_v21.py",scope="Explicit OISST adaptation; all currently defined tasks evaluated"))
if not any(x["id"]=="rp1_full_task_extension_v21" for x in layout["current_experiments"]):
    layout["current_experiments"].append(dict(id="rp1_full_task_extension_v21",runner="scripts/rp1/full_task_extension_v21.py",
        comparison_runner="scripts/rp1/compare_full_task_v21.py",configuration="configs/rp1/full_task_extension_v21/protocol.json",
        results="results/rp1_full_task_extension_v21",report="results/rp1_full_task_extension_v21/report.md",
        verification="results/rp1_full_task_extension_v21/delivery_validation.json",
        embeddings="results/rp1_full_task_extension_v21/runs",fixed_reconstruction="results/rp1_full_task_extension_v21/reconstruction",
        shared_POD="results/rp1_full_task_extension_v21/pod",mechanism_audit="results/rp1_full_task_extension_v21/mechanism_audit.json",
        experimental_identity="54 new weekly products/216 fixed reconstructions;54 reused daily products;25-method grouped linkage"))
v.dump(ROOT/"configs/project_layout.json",layout)
doc="""# RP1 新两项全任务比较与剩余三项机制核查 v21

更新：2026-10-20。当前观测方法由23种扩展到25种；四种生成方法和TIN仍为独立分支，另外三项保留机制待补状态。

本轮为DEM-DCT适配与近无损DWT伴随稿适配新增54份周尺度成品，完成216条固定POD/LSTM重建及810条共同位置评分，并联结v20的54份日尺度成品。所有新成品与重建均已重放验证。原论文适配边界、检测失败、输入条件失败和科学变化同时保留，纳入比较不等于适用性通过。

- [完整报告](../results/rp1_full_task_extension_v21/report.md)：协议、主要结果、反例及边界。
- [25方法分组主表](../results/rp1_full_task_extension_v21/main25_shared_periods.md)：共同数据期的检测、MHW/DHW与固定重建概览。
- [逐配置用途比较](../results/rp1_full_task_extension_v21/all25_configuration_comparison.csv)：预算、消息量、Original、辅助信息及模型成本。
- [共同POD评分](../results/rp1_full_task_extension_v21/all25_common_POD.csv)、[重建容差](../results/rp1_full_task_extension_v21/all25_reconstruction_tolerance.csv)：统一位置及假设要求下的判断。
- [剩余三项机制报告](../results/rp1_full_task_extension_v21/remaining3_mechanism_report.md)、[全33项登记](../results/rp1_full_task_extension_v21/literature33_status.csv)。
- [冻结协议](../configs/rp1/full_task_extension_v21/protocol.json)、[最终核验](../results/rp1_full_task_extension_v21/delivery_validation.json)。

两项较强配置在周尺度均可检出，但存在局部输入约束问题；弱DEM的检出仍不稳定。S05已经定位到同作者前序机制文本，GADEW完成通用DE子步骤检查，MIC明确了通道/分类机制与替代方法的区别，三者均未冒充新增完整baseline。

论文主体仍保留截至v19的证据截点；v21是单独的新增证据入口。系统开发继续暂缓。

## Material Passport

Origin Skill: academic-research-suite；Mode: experiment execution / comparison linkage / mechanism audit；Version: v21。仅在指定数据、配置、模型与研究要求内核验，不代表实际业务认证、跨领域通用性或完整原论文复现。
"""
(ROOT/"docs/RP1_Full_Task_Extension_v21.0.md").write_text(doc)
intro="- **新两项全任务比较已完成：**[v21说明](docs/RP1_Full_Task_Extension_v21.0.md)、[25方法分组主表](results/rp1_full_task_extension_v21/main25_shared_periods.md)、[完整报告](results/rp1_full_task_extension_v21/report.md)。新增54份周成品、216条固定重建并联结54份日成品；[其余三项机制核查](results/rp1_full_task_extension_v21/remaining3_mechanism_report.md)已推进，仍保留未实现身份。\n\n"
edit("README.md",lambda s:s.replace("## 从哪里开始\n\n","## 从哪里开始\n\n"+intro,1).replace("新两项尚未完成固定重建，主比较23种保持原范围。","这是v20历史状态；固定重建与25种分组对比已在v21补齐。",1))
edit("docs/README.md",lambda s:s.replace("当前新增实验：[v20剩余五项推进](RP1_Remaining_Five_Adaptations_v20.0.md)完成两条日尺度适配、90次嵌入／对照运行；剩余3项未实现。各阶段的当前状态见[全33项登记](../results/rp1_remaining5_v20/literature33_status.csv)。",
    "当前新增实验：[v21全任务比较](RP1_Full_Task_Extension_v21.0.md)补齐两项固定POD/LSTM，形成[25方法分组表](../results/rp1_full_task_extension_v21/main25_shared_periods.md)。新增54份周成品、216条重建，日尺度复用v20；剩余3项推进机制核查，状态见[全33项登记](../results/rp1_full_task_extension_v21/literature33_status.csv)。",1))
edit("docs/RP1_Research_Overview.md",lambda s:s.replace("版本：3.25","版本：3.26",1).replace(
    "新增方法来源与适配边界集中登记于[v20机制核查](../results/rp1_remaining5_v20/mechanism_audit.json)：区分保留的机制、OISST替换项、伴随稿与目标版本，以及尚未验证的任务。",
    "新增方法来源与适配边界见[v20方法定义](../results/rp1_remaining5_v20/mechanism_audit.json)，后续三项来源与数学定义核对见[v21机制审查](../results/rp1_full_task_extension_v21/mechanism_audit.json)：区分原文已读范围、伴随版本、OISST替换项及尚缺的算法机制。",1))
v21section="""## 当前扩展：两项全任务比较 v21

[v21说明](RP1_Full_Task_Extension_v21.0.md)与[完整报告](../results/rp1_full_task_extension_v21/report.md)补齐DEM-DCT与近无损DWT伴随稿适配的固定POD/LSTM。54份新周成品、216条固定重建全部重放一致，新增810条POD位置评分，并联结54份既有日成品。

当前形成[25方法分组主表](../results/rp1_full_task_extension_v21/main25_shared_periods.md)及[逐配置表](../results/rp1_full_task_extension_v21/all25_configuration_comparison.csv)。较强配置可检出但周尺度局部输入条件失败；弱DEM周尺度8/9检出，不能宣称稳定。研究容差、科学标签保持与实际用途分开登记。

当前33项为25种观测适配、4种生成分支、TIN1种及3项机制待补。S05定位同作者前序文本，GADEW完成通用DE子步骤检查，MIC完成通道/分类身份核对，均见[三项核查](../results/rp1_full_task_extension_v21/remaining3_mechanism_report.md)。下述v20及论文v19内容保持各自历史截点。

"""
edit("docs/RP1_Experimental_Results_Overview.md",lambda s:s.replace("版本：1.32","版本：1.33",1).replace("## 最新扩展：剩余五项推进 v20",v21section+"## 历史扩展：剩余五项推进 v20",1))
route_old="当前新增任务已按用户要求推进至[v20](RP1_Remaining_Five_Adaptations_v20.0.md)：两条新增日尺度机制适配完成90次嵌入／对照，原5项未实现现剩3项。下一步优先完成两项的固定POD共同评分对齐，并追踪裁剪后DHW≥8差异增加的机制；其余三项只补决定算法身份的证据，不要求完美复现。论文主稿保持v19证据截点，待对齐后合并新结果。"
route_new="当前新增任务已完成[v21全任务比较](RP1_Full_Task_Extension_v21.0.md)：两项新增54份周成品、216条固定POD/LSTM及810条共同位置评分，联结v20日结果形成25种分组比较。下一步优先按[三项机制核查](../results/rp1_full_task_extension_v21/remaining3_mechanism_report.md)补齐S05的μ/SVDD与参考位定义、GADEW目标及位置登记、MIC敏感性与核验公式；允许明确的OISST适配，不要求完美复现。较强配置的局部输入约束失败作为边界保留，若优化另立配置。论文主稿保持v19证据截点，v21提供独立增补材料。"
edit("docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md",lambda s:s.replace("内容版本1.24","内容版本1.25",1).replace("rp1_objective_route_v1.24","rp1_objective_route_v1.25",1).replace(route_old,route_new,1))
archintro="""最新结果为[v21全任务比较](../results/rp1_full_task_extension_v21/report.md)：25种观测方法按任务和访问条件分组；4种生成与TIN仍独立。新两项实现位于[literature_v20.py](../src/watermark/literature_v20.py)，新增周成品在[v21 runs](../results/rp1_full_task_extension_v21/runs)，固定任务在[reconstruction](../results/rp1_full_task_extension_v21/reconstruction)，共同评分在[pod](../results/rp1_full_task_extension_v21/pod)，MHW/DHW复用[v20 runs](../results/rp1_remaining5_v20/runs)。下方v13–v19条目中的23种均指当时范围。

"""
def arch(s):
    s=s.replace("## 一 按职责看项目",archintro+"## 一 按职责看项目",1)
    s=s.replace("不是全部23个方法的唯一实现位置","不是全部25个方法的唯一实现位置",1)
    s=s.replace("当前23方法范围、v9/v11/v12/v13/v14冻结配置","当前25方法范围、各批次冻结配置",1)
    s=s.replace("## 二 23类baseline的实现在哪里","## 二 25类baseline的实现在哪里",1)
    s=s.replace("登记为23种；既有15种","登记为25种；新两项沿用v20实现并由v21完成全任务比较；既有15种",1)
    s=s.replace("| NSHGW / Ontology / Medical CP、Sion开发版 |","| DEM-DCT / 近无损DWT伴随稿适配 | [literature_v20.py](../src/watermark/literature_v20.py) | [v20日尺度](../scripts/rp1/remaining5_v20.py)、[v21周尺度与固定重建](../scripts/rp1/full_task_extension_v21.py) |\n| NSHGW / Ontology / Medical CP、Sion开发版 |",1)
    s=s.replace("当前主比较仍23种；4项生成","该批次主比较为23种；4项生成",1)
    s=s.replace("观测主比较仍为23种，新增目录","该批次观测主比较为23种，新增目录",1)
    s=s.replace("观测主比较保持23种，生成分支","该批次观测比较为23种，生成分支",1)
    return s
edit("docs/Project_Architecture.md",arch)
(OUT/"README.md").write_text("""# v21结果导航

- [报告](report.md)、[25方法主表](main25_shared_periods.md)、[完整逐配置表](all25_configuration_comparison.csv)。
- runs/：54份新周尺度原生差分成品、检测负例、辅助信息、参数和来源。
- reconstruction/：216条固定POD/LSTM系数及指标；pod/：810条共同位置评分。
- all25_trials.csv与all25_reconstruction.csv：历史结果联结，保留批次；不是全部新实验。
- [剩余三项机制报告](remaining3_mechanism_report.md)、[来源审查](mechanism_audit.json)、sources/检索记录。
- [最终核验](delivery_validation.json)、[交付哈希](delivery_manifest.json)；navigation_before/保存导航更新前副本。
""")
v.dump(OUT/"navigation_update.json",dict(status="COMPLETE",scope_methods=25,modified=paths,
    created=["docs/RP1_Full_Task_Extension_v21.0.md"],snapshots="navigation_before"))
print("Current navigation updated to25 evaluated observation methods",flush=True)
