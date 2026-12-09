#!/usr/bin/env python3
"""Publish the v21 comparative evidence; historical batches remain untouched."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import compare_full_task_v21 as c
v=c.v;g=v.g;ROOT=g.ROOT;OUT=v.OUT
def table(headers, rr):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]+
                     ["| "+" | ".join(str(x).replace("|","/").replace("\n"," ") for x in row)+" |" for row in rr])+"\n"
def val(x):return f"{float(x):.6g}"
def fraction(a,n):return f"{int(a)}/{int(n)}"
def publish():
    ns=c.rows(OUT/"new2_summary.csv"); main=c.rows(OUT/"main25_shared_periods.csv")
    trials=c.rows(OUT/"all25_trials.csv");recon=c.rows(OUT/"all25_reconstruction.csv")
    short={v.DEM:"DEM-DCT适配",v.NEAR:"近无损DWT伴随稿适配"}
    # Paired diagnostic: only compare identical scoring positions for a given pair.
    pp=c.rows(OUT/"pod/scores.csv")
    look={(r["dataset"],r["point"],r["repeat"],r["model"],r["support"]):r for r in pp}
    products=sorted({(r["dataset"],r["point"],r["repeat"],r["method"]) for r in pp})
    pairs=[]
    masks=["random_20pct_seed11","random_20pct_seed23","block_nino34"]
    for ds,p,rep,method in products:
        for i,j,support in [(0,1,"pair_01_hidden"),(0,2,"pair_02_hidden"),(1,2,"pair_12_hidden")]:
            a,b=masks[i],masks[j]
            oa=look[(ds,p,rep,a,"original_"+a)];ob=look[(ds,p,rep,b,"original_"+b)]
            ca=look[(ds,p,rep,a,support)];cb=look[(ds,p,rep,b,support)]
            original=float(oa["output_RMS_C"])-float(ob["output_RMS_C"])
            common=float(ca["output_RMS_C"])-float(cb["output_RMS_C"])
            reverse=bool(abs(original)>1e-12 and abs(common)>1e-12 and original*common<0)
            pairs.append(dict(dataset=ds,point=p,method=method,repeat=rep,model_a=a,model_b=b,
                common_support=support,cells=ca["cells"],original_support_RMS_difference_C=original,
                shared_support_RMS_difference_C=common,ordering_reversed=reverse))
    v.write_csv(OUT/"new2_common_POD_pairs.csv",pairs)
    # New source and implementation status, preserving previous versions in columns.
    literature=c.rows(v.v20.OUT/"literature33_status.csv")
    audits={a["id"]:a for a in v.read(OUT/"mechanism_audit.json")["entries"]}
    for r in literature:
        r["pre_v21_status"]=r["current_status"]
        if r["id"] in ("S07","S10"):
            r["current_status"]="observational_full_task_adaptation_evaluated"
            r["v21_progress"]="检测、MHW/DHW、三条件固定POD、固定LSTM及共同位置分析已完成"
            r["current_evidence"]="results/rp1_full_task_extension_v21/report.md"
            r["v21_scope"]="明确适配范围；纳入比较不等于满足检测、预算、输入或科学要求"
        elif r["id"] in audits:
            r["current_status"]=audits[r["id"]]["status"]
            r["v21_progress"]=audits[r["id"]]["new_evidence"][0]
            r["current_evidence"]="results/rp1_full_task_extension_v21/mechanism_audit.json"
            r["v21_scope"]="核查推进；未新增完整baseline"
        else:r["v21_progress"]="联结原证据，未新增该方法实验";r["v21_scope"]="原来源与验证边界保持"
    assert len(literature)==33 and len({r["id"] for r in literature})==33
    v.write_csv(OUT/"literature33_status.csv",literature)
    # The shared-period main table is intentionally not a method leaderboard.
    mm=["# 25种观测数据方法：共同数据期分组主表\n",
        "日尺度采用daily_2020，固定重建采用weekly_2022；全部预先固定配置保留，没有挑选最优重复。各方法配置数、载荷和访问条件不同，计数仅描述覆盖，不构成名次。日尺度与周尺度是不同数据分辨率，不能将两者拼成同一成品的联合成功率。\n",
        "“联合”指检测正例/负例及登记输入条件同时满足；主表科学条件是MHW成员和DHW4/8状态完全保持这一登记研究用途，**不是普遍的科学可用标准**。预算联合结果、类别变化及其他年度见逐配置表。\n",
        "[逐配置完整表](all25_configuration_comparison.csv)保留B1/B2/B3、消息量、辅助信息、Original成本、模型/拟合成本与来源；[容差表](all25_reconstruction_tolerance.csv)区分输出变化和任务误差增量。\n"]
    grouped=defaultdict(list)
    for r in main:grouped[r["comparison_group"]].append(r)
    for group,rr in sorted(grouped.items()):
        mm.append("## "+group+"\n")
        mm.append(table(["方法","消息位","日检出","MHW联合","DHW4/8联合","周检出","周检测/输入联合"],[
            [r["method"],r["information_bits"],fraction(r["daily_detected"],r["daily_n"]),
             fraction(r["MHW_identity_input_joint"],r["daily_n"]),fraction(r["DHW48_identity_input_joint"],r["daily_n"]),
             fraction(r["weekly_detected"],r["weekly_n"]),fraction(r["weekly_identity_input_joint"],r["weekly_n"])] for r in rr]))
    mm.append("## 固定重建变化范围\n")
    mm.append("下表包含失败配置，使用每个模型原评分区。POD两随机缺测条件与块缺测的评分位置不同，其数字不能直接证明模型孰优；共同位置结果另见[共同评分表](all25_common_POD.csv)。LSTM读取固定传感器并评分全场；没有重新训练。\n")
    mm.append(table(["方法","POD seed11输出RMS","POD seed23输出RMS","POD块缺测输出RMS","LSTM输出RMS"],[
        [r["method"]]+[val(r[k+"_output_RMS_C_min"])+"–"+val(r[k+"_output_RMS_C_max"]) for k in
          ["pod_random_20pct_seed11","pod_random_20pct_seed23","pod_block_nino34","lstm_seed0"]] for r in main]))
    mm.append("所有数值单位为℃。每个配置只有3次嵌入；同方法的不同配置和同一年度内的科学位置不是独立重复。比较还需联读消息量、Original/任务标签访问、辅助信息和模型成本。\n")
    (OUT/"main25_shared_periods.md").write_text("\n".join(mm))
    daily=[r for r in ns if r["branch"]=="daily"];weekly=[r for r in ns if r["branch"]=="weekly"]
    mechanism_text="""# 剩余三项机制核查 v21

本轮三项均推进了来源与机制审查，**没有将未完成的算法登记为已运行baseline**。机器可读记录见[mechanism_audit.json](mechanism_audit.json)，数值诊断见[mechanism_probes.json](mechanism_probes.json)。

## GADEW（N06）

新增核查了[2017 FFADEW实验论文](https://onlinelibrary.wiley.com/doi/10.1155/2017/1387375)的§2.1与§4.1：它给出通用DE恢复步骤，并在运行时间比较中实际重复执行两种算法。它的萤火虫优化不能替代GADEW遗传算法。原方法目标仍见[2013论文记录](https://www.sciencedirect.com/science/article/abs/pii/S0164121213001428)。

本地对子步骤进行了321,602组带符号整数DE往返检查，原值和嵌入位均准确恢复；98组int16边界组合中69组会溢出，必须拒绝而非截断。这是代数验证，**不是321,602次水印实验，也没有验证GADEW检测**。未标记整数对本身也有奇偶性，必须另外设计有依据的所有权判定和负例。

仍缺原方法适应度组合及邻域边界、跳过/选中记录到属性位置的登记与恢复对应。2015综述提供了CrC/TwD/AwD检索线索，但没有把二手公式当作已核实原文。作者[官方CV](https://faculty.pieas.edu.pk/asifullah/documents/asifullah-khan-cv.pdf)给出2015年学位论文题名，可继续沿该具体线索获取机制页；本地PDF预检因修复警告为UNAVAILABLE，不引用其本地页码。

## 学习式生物医学小波（S05）

找到了同作者[ICPR 2016论文机构记录](https://researchprofiles.canberra.edu.au/en/publications/a-proposed-pattern-recognition-framework-for-eeg-based-smart-blin/)和[公开论文文件地址](https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICPR-2016/media/files/1109.pdf)。原目标仍是[IJCNN 2017](https://researchprofiles.canberra.edu.au/en/publications/an-intelligent-learning-based-watermarking-scheme-for-outsourced-/)，两版不能未经核对视为相同实现。

2016论文的可索引§III片段已明确：奇偶子帧、四层DWT、参考位与所有者消息分区、利用参考帧训练SVDD。参考位必须计入成本，目标消息不能作为解码器训练标签。现阶段只读到了索引片段，直接PDF访问失败；尚未完成全文核查。

索引式(5)/(8)中“能量均值”与线性缩放存在待核对的定义：若系数为[1,2]，能量均值2.5，目标3.5，直接乘3.5/2.5后得到能量4.9。这个条件算例提示需要核对排版原式，**不能据此宣称原论文有误**。特征长度、SVDD类别构造和同步规则也需补齐。下一步可按这条明确的同作者前序分支实施适配，不应改名套用DWT-SVD、PSO或普通二分类SVM。

## MIC（S08）

[原论文机构记录](https://iris.polito.it/handle/11583/1413857)明确其身份是按分类敏感性分配通道强度，并近似估计簇位移；该记录没有附件。新增追踪的[2008 Springer章节](https://link.springer.com/chapter/10.1007/978-3-540-79353-3_3)在参考文献4引用MIC，但自身研究DCT位置的多目标搜索，不能代替MIC。

当前OISST只有SST一个物理变量。若使用多个时刻或邻域作为通道，必须明示这是OISST适配，不能视为原多光谱实验。后续需要固定分类器、校准数据与标签访问条件，再比较敏感/不敏感通道的扰动；仍缺敏感性系数、簇位移公式及核验器，未编写一个替代方法冒充MIC。

## 后续实施次序与完成条件

1. S05：优先读取已定位的同作者PDF，解决μ、SVDD和参考位定义，形成独立可运行分支，再测未标记/错误密钥/错误声明。
2. GADEW：沿原论文或已识别学位论文补齐目标与定位登记；DE子步骤已核查，后续接GA和恢复/检测。
3. MIC：取得强度分配、簇位移与核验页后确定通道映射；保持其与Medical CP及DCT位置搜索的身份区别。

三项均允许OISST参数、数据组织和算力预算适配；以上缺口涉及方法本身的判定逻辑，不是要求逐字或完美复现。无需用户先给出实际用途容差即可继续；实际适用性结论仍限定在登记研究要求内。

## Material Passport

Origin Skill: academic-research-suite；Mode: scoped source/mechanism audit + numeric component checks；Date: 2026-10-20。来源范围逐项登记；网络失败日志与PDF预检保留在sources/。已确认的结构、索引歧义和待取得全文分开记录；本文件不声称完成三项算法复现。
"""
    (OUT/"remaining3_mechanism_report.md").write_text(mechanism_text)
    report=["# 新两项baseline全任务比较与剩余三项核查 v21\n",
      "**完成范围：**新两项已覆盖检测、日尺度MHW/DHW、三种缺测条件的固定POD和固定LSTM，并与既有23种方法形成25种观测数据方法的分组比较。新增54份周尺度成品、216条固定重建、810条POD评分；联结v20的54份日尺度baseline成品。v20未裁剪对照及追加裁剪试验继续保留独立身份。\n",
      "**当前33项构成：25种观测方法适配＋4种生成分支＋1种TIN独立分支＋3项机制待补。** 这表示可运行和评价覆盖，不表示30篇原论文被完整复现，更不表示30项均满足检测或科学要求。\n",
      "[25方法共同数据期主表](main25_shared_periods.md) · [逐配置表](all25_configuration_comparison.csv) · [新两项汇总](new2_summary.csv) · [剩余三项](remaining3_mechanism_report.md) · [33项登记](literature33_status.csv)\n",
      "## 比较协议\n",
      "保持v20实现和三个预先固定的强度设置；B1/B2/B3分别为RMS≤0.001/0.01/0.05℃、最大绝对改变量≤0.01/0.05/0.1℃。它们是研究预算，不是科学安全阈值。先用weekly_cal的40组Original密钥分数校准DWT，再执行全部配置，未按科学结果调参。\n",
      "新增weekly_2020、weekly_2022、weekly_2019各18份成品；每方法/配置/时期3次嵌入。同一时期同一重复的密钥用于配置配对，不把配置数当独立重复。weekly_2020沿用历史52周索引，实际为2019-12-29至2020-12-20；这些年度已经研究过，不称未见测试集。日尺度继续使用2020、2024、2025，原气候态、上下文和932/422格点评分范围不变。\n",
      "DEM为16位消息提取，核验需要Original和选块位置；地形/HVS已替换为SST特征及单位权重。DWT是2002伴随稿支持的简化空间Haar存在性核验，独立解码载荷为0位。载荷、Original、辅助信息、模型成本和标签访问在分组表保留；两者不能按同一服务功能无条件排序。\n",
      "全任务在这里指当前协议已定义的三维评价，不包括未执行的攻击鲁棒性、预测任务、跨领域实验或业务认证。逐值误差约束也是已登记的研究输入条件。\n",
      "## 日尺度MHW／DHW：复用既有成品\n"]
    report.append(table(["方法","预算","检出","预算满足","检测/预算/输入联合","MHW成员变化范围","DHW≥4变化","DHW≥8变化"],[
        [short[r["method"]],r["budget"],fraction(r["detected"],r["n"]),fraction(r["budget_met"],r["n"]),
         fraction(r["joint"],r["n"]),f'{int(float(r["MHW_changes_min"]))}–{int(float(r["MHW_changes_max"]))}',
         f'{int(float(r["DHW_ge4_changes_min"]))}–{int(float(r["DHW_ge4_changes_max"]))}',
         f'{int(float(r["DHW_ge8_changes_min"]))}–{int(float(r["DHW_ge8_changes_max"]))}'] for r in daily]))
    report.append("每行9份成品，计数是改变的格点—日期状态，不是独立事件数。弱DEM的5/9与弱DWT的0/9说明不能把“科学结果没有变”直接视为水印成功；DWT B2检出但实际RMS超预算。较强配置有科学状态变化，是否影响具体用途须由相应要求解释，不能自动称严重损害。\n")
    report.append("## 周尺度输入与检测边界\n")
    report.append(table(["方法","预算","检出","预算满足","输入条件满足","三条件联合","实测输入RMS范围℃"],[
        [short[r["method"]],r["budget"],fraction(r["detected"],r["n"]),fraction(r["budget_met"],r["n"]),
         fraction(r["input_met"],r["n"]),fraction(r["joint"],r["n"]),val(r["input_RMS_C_min"])+"–"+val(r["input_RMS_C_max"])] for r in weekly]))
    report.append("DEM B1只有0–4个原生数值改变，8/9次检出，仍不足以称稳定；B2/B3都检出且满足整体数值预算，但9/9均违反至少一处已登记输入约束。DWT B2的实际RMS约0.011399℃，9/9超出0.01℃预算；B3满足整体预算但9/9未通过局部输入约束。\n")
    report.append("局部输入问题分别登记为已知误差条件超限与误差依据缺失，不能把未知写成已知损害。[位置追踪表](input_failure_locations.csv)对每份成品分纬度带复核了两类数量。冻结成品未被裁剪或筛点修补；失败配置继续评价重建。\n")
    report.append("## 固定重建与共同评分\n")
    report.append(table(["方法","预算","POD seed11最大输出RMS","POD seed23最大输出RMS","POD块缺测最大输出RMS","LSTM最大输出RMS"],[
        [short[r["method"]],r["budget"]]+[val(r[k+"_output_RMS_C_max"]) for k in
         ["pod_random_20pct_seed11","pod_random_20pct_seed23","pod_block_nino34","lstm_seed0"]] for r in weekly]))
    report.append("单位℃，各行跨3时期×3重复取最大值；表中包含检测/输入失败配置。POD沿用rank64、相同正则和三种缺测掩膜；LSTM沿用seed0检查点、300维表示、固定传感器及连续时间上下文，仅在CUDA推理，无新训练。\n")
    report.append("DEM B1的9份LSTM输出完全不变，且9份均未修改模型读取的传感器值。这揭示模型输入位置的条件效应，不是方法一般不影响重建的证明。B3下DEM与DWT的LSTM最大输出RMS分别约0.0116℃与0.0183℃；这与科学要求是否相容必须另行指定，且两者此时已有输入约束失败。输出RMS、任务RMSE增量和二者的误差分解分开保存，任务误差偶尔降低不等于水印没有改变结果。\n")
    reversed_n=sum(r["ordering_reversed"] for r in pairs)
    report.append(f"新增54份成品的162组POD模型配对中，{reversed_n}组的输出RMS大小关系从各自评分区切换到两者共同缺测位置后反转（近零差值排除）。这是固定配置的描述计数，不是优越性概率。共同位置包括两两交集1720/108/112格点、三者交集27格点；全海洋44219格点结果包含观测点，单独标作全场敏感性。[配对结果](new2_common_POD_pairs.csv)与[全25方法共同POD表](all25_common_POD.csv)可复算。\n")
    report.append("研究容差网格τ=0、0.0001、0.001、0.01℃同时登记“输出RMS≤τ”和“任务RMSE增量≤τ”，后者允许误差改善。该网格用于敏感性分析，没有来源支持其为实际业务验收线。每个判断都同时保存检测/输入及B1/B2/B3联合条件。\n")
    report.append("## 与既有23种的联结\n")
    report.append("共有871份观测成品记录、1228条固定重建、2625条POD评分行进入当前表。新增只有54份周成品及216条固定重建；54份日成品复用v20，其余来自v13/v14/v19。共同数据期主表使用daily_2020和weekly_2022，其他年度/重复波次单独保留，未把旧方法30次重复与新方法3次混为同一精度。\n")
    report.append("历史POD输出保留原始判定字段，当前检测/输入状态按v14后续输入审查逐成品联结；未改写历史结果或模型。完整逐配置表是审查公平性的主要入口，25行主表只能用于导航与概览。\n")
    report.append("## 核验与复算\n")
    report.append("54份新成品逐值重做嵌入、重载并重新检测；216条固定重建全部重放，系数、指标、Original恒等对照逐项一致；162条POD结果另用共同评分脚本复核系数与旧指标，810条新评分检查误差分解。入口为[最终核验](delivery_validation.json)、[成品核验](verification_candidates.json)、[联结核验](linkage_verification.json)。\n")
    report.append("复算代码：scripts/rp1/full_task_extension_v21.py（verify及replay --device cuda:1）、compare_full_task_v21.py（pod及summarize）、mechanism_checks_v21.py。协议已冻结，init不能覆盖；运行前保持所有冻结来源哈希一致。日志记录在本目录。原算法文件、旧v13–v20结果与截至v19的论文初稿不因本轮更新。\n")
    report.append("## 剩余三项与下一步\n")
    report.append("三项均有新的核查记录：GADEW补了DE代数与溢出检查，并追踪到原作者学位论文；S05定位到同作者2016前序论文，识别参考位/SVDD流程及待核对公式；MIC核对了分类敏感通道机制与后续不同方法的界限。三项仍未形成完整可运行baseline，详见[机制核查报告](remaining3_mechanism_report.md)。\n")
    report.append("下一步应优先解决S05已定位来源的关键定义并实现参考位/SVDD分支；GADEW补适应度与定位登记，MIC补强度与核验公式。新两项已有适用边界证据；若继续优化，必须另立“局部约束感知/强度调整”配置，保留本轮失败结果和未优化对照。没有必要在补齐机制前重复扩张相同科学实验。\n")
    report.append("## Material Passport\n")
    report.append("Origin Skill: academic-research-suite；Mode: targeted experiment execution / read-only historical linkage / primary-source mechanism audit；Date: 2026-10-20；Version: v21。54新成品、216固定重建及810共同位置评分在声明范围内核验；未确认实际业务容差、跨领域通用性、攻击鲁棒性或三项完整复现。\n")
    (OUT/"report.md").write_text("\n".join(report))
    v.dump(OUT/"summary.json",dict(version="v21",active_observational_methods=25,generation_branches=4,TIN=1,pending_mechanisms=3,
        literature_total=33,new_weekly_products=54,reused_daily_products=54,new_reconstruction_rows=216,
        new_POD_support_rows=810,POD_model_pairs=162,POD_order_reversals=reversed_n,
        current_observational_products=871,current_reconstruction_rows=1228,current_POD_support_rows=2625,
        no_new_training=True,new2_summary="new2_summary.csv",mechanism_audit="mechanism_audit.json"))
    print("Published v21 comparison and mechanism reports",flush=True)
if __name__=="__main__":publish()
