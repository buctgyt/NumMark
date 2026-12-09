#!/usr/bin/env python3
"""Publish current remaining-five evidence without rewriting frozen v13-v19."""
import csv
import json
from pathlib import Path
import remaining5_v20 as v
OUT, ROOT = v.OUT, v.g.ROOT


def csv_rows(path):
    return list(csv.DictReader(path.open()))


def run():
    trials=[v.read(p) for p in sorted((OUT/"runs").glob("*/*/r*/metrics.json"))]
    assert len(trials)==81 and all(r["status"]=="computed" for r in trials)
    paired=[v.read(p) for p in sorted((OUT/"clipping_activation/runs").glob("*/r*/metrics.json"))]
    assert len(paired)==9
    # Keep the originally declared aggregate field frozen. A different original
    # reference on an already marked input is not an unmarked negative sample.
    interpretation=dict(date=v.g.base.now(),
        frozen_field="detection_checks_passed additionally required rejection with a one-day-shifted original reference",
        correction="That test still contains the genuine watermark. Acceptance is a reference-dependence diagnostic, not an unmarked false positive. The source method does not promise original-file identity authentication.",
        reported_field="identity_detection_checks_passed: positive accepted, genuine Original rejected, wrong-key families rejected, wrong one-bit claim rejected",
        safeguards="No thresholds, parameters, candidates or scientific outcomes changed; raw field and wrong-reference acceptance remain visible.")
    v.dump(OUT/"interpretation_note.json",interpretation)
    for r in trials:
        r["identity_detection_checks_passed"]=bool(r["detected"] and not r["Original_accepted"]
            and not r["wrong_key_accepted_families"] and not r["wrong_claim_accepted"])
        r["detection_budget_input_joint"]=bool(r["identity_detection_checks_passed"] and r["budget_met"] and r["input_constraints_met"])
        r["strict_science_labels_preserved"]=all(r[c]==0 for c in ("MHW_changes","MHW_category_changes","DHW_ge4_changes","DHW_ge8_changes"))
    v.write_csv(OUT/"use_comparison.csv",trials)
    names={v.DEM:"DEM-DCT适配",v.NEAR:"近无损DWT伴随稿适配",v.CONTROL:"未裁剪对照"}
    aggregate=[]
    for method in names:
        for budget in ("B1","B2","B3"):
            rr=[r for r in trials if r["method"]==method and r["budget"]==budget]
            row=dict(method=method,budget=budget,n=len(rr),
                detected=sum(r["detected"] for r in rr),
                identity_detection_checks_passed=sum(r["identity_detection_checks_passed"] for r in rr),
                budget_met=sum(r["budget_met"] for r in rr),
                detection_budget_input_joint=sum(r["detection_budget_input_joint"] for r in rr),
                strict_science_labels_preserved=sum(r["strict_science_labels_preserved"] for r in rr),
                wrong_reference_accepted=sum(bool(r["wrong_reference_accepted"]) for r in rr),
                wrong_key_accepted_families=sum(r["wrong_key_accepted_families"] for r in rr),
                wrong_key_families=sum(r["wrong_key_families"] for r in rr))
            for c in ("input_RMS_C","input_max_C","MHW_changes","DHW_ge4_changes","DHW_ge8_changes","modified_values"):
                row[c+"_min"]=min(r[c] for r in rr);row[c+"_max"]=max(r[c] for r in rr)
            aggregate.append(row)
    v.write_csv(OUT/"summary_table.csv",aggregate)
    statuses=[
        dict(id="N06",name="GADEW",status="mechanism_evidence_pending",implemented=False,
            evidence="出版摘要、作者论文目录；目录中该论文没有下载URL，原文公式仍未取得。",
            retained="GA选择属性并平衡DE容量与扰动。",
            adapted="计划将相邻时间列作为数值属性、原生整数作为变换对象。",
            missing="GA适应度两项的完整定义与组合；可扩展位置/记录登记与恢复的对应。",
            next_action="取得原方法机制说明后实现DE与属性搜索；先测逐值恢复、原始负例、错误密钥，再接科学评价。",
            primary="https://www.sciencedirect.com/science/article/abs/pii/S0164121213001428",
            followup="https://faculty.pieas.edu.pk/asifullah/publications.html"),
        dict(id="S05",name="Biomedical learning-based wavelet",status="mechanism_evidence_pending",implemented=False,
            evidence="IJCNN作者机构记录确认均值调制与SVDD；未提供目标全文。",
            retained="小波近似系数均值关系调制及SVDD学习提取。",
            adapted="计划以真实SST时间窗替换EEG；日期顺序与训练/核验分离。",
            missing="系数组合、SVDD特征/标签与同步恢复规则。",
            next_action="继续查目标作者稿；2015 DWT-SVD、2017 PSO论文各有独立机制，不能代替本条目。",
            primary="https://researchprofiles.canberra.edu.au/en/publications/an-intelligent-learning-based-watermarking-scheme-for-outsourced-/",
            followup="https://doi.org/10.1109/IJCNN.2017.7966414"),
        dict(id="S07",name="DEM DCT adaptive",status="daily_mechanism_adaptation_pilot_complete",implemented=True,
            evidence="取得期刊10页原文，PDF结构PASS；核查§3.1—3.4，已完成27次日尺度嵌入。",
            retained="8×8 DCT加性嵌入；逆变换误差决定强度；中频重复编码；原始数据辅助提取。",
            adapted="SST梯度/块方差替代地形选址，单位权重替代Watson视觉权重；双极16位、HMAC及原生量化。",
            missing="未保留DEM地性线/Watson完整机制；未做周尺度固定重建和攻击验证。",
            next_action="按非盲分组接入固定重建；继续检验弱幅度量化和消息稳定性；不能外推原DEM论文性能。",
            primary="https://www.dqxxkx.cn/EN/PDF/23351",
            followup="results/rp1_remaining5_v20/use_comparison.csv"),
        dict(id="S08",name="MIC",status="mechanism_evidence_pending",implemented=False,
            evidence="机构条目确认分类敏感性与簇位移；明确无附件，作者当前页面未补到目标原文。",
            retained="按分类敏感性分配各通道强度，并以簇位移近似控制分类影响。",
            adapted="计划以相邻真实时间切片为通道，冻结训练段分类器；不虚构多光谱数据。",
            missing="分类敏感性权重、簇位移估计和核验规则。",
            next_action="补齐机制后先验证敏感通道/不敏感通道对照；Medical CP与MIC保持不同身份。",
            primary="https://iris.polito.it/handle/11583/1413857",
            followup="https://doi.org/10.1109/IGARSS.2004.1370134"),
        dict(id="S10",name="Near-lossless remote sensing",status="daily_companion_DWT_adaptation_pilot_complete",implemented=True,
            evidence="公开IGARSS 2002作者稿§II及其DWT来源支持；27次主试验、27次未裁剪对照及9次触发裁剪试验。",
            retained="DWT细节系数加性伪随机码、空间残差限幅、无原始数据的相关检测。",
            adapted="一层空间Haar、统一幅度替代视觉掩膜、独立2009负例校准；最大误差以°C定义。",
            missing="目标2002期刊全文仍未取得；只覆盖伴随稿支持的简化DWT分支，DFT/原视觉权重及周固定重建未完成。",
            next_action="作为伴随稿机制适配独立分组；完成固定重建后决定主表合并；保留未覆盖分支而非要求完美复现。",
            primary="https://doi.org/10.1117/1.1496787",
            followup="https://www.researchgate.net/publication/3962565_Near-lossless_digital_watermarking_for_copyright_protection_of_remote_sensing_images")]
    v.write_csv(OUT/"remaining5_status.csv",statuses)
    v.dump(OUT/"mechanism_audit.json",dict(entries=statuses,
        code="src/watermark/literature_v20.py",S07_local_fulltext="sources/S07_pdf.pdf",
        S10_companion="https://doi.org/10.1109/IGARSS.2002.1026144",
        S10_DWT_source="https://doi.org/10.1109/83.918570",
        S10_read_scope="Author-uploaded full text readable through web tool; local PDF download 403. Not claimed locally archived PDF.",
        adaptation_standard="Explicit core-mechanism adaptations accepted; exact author code, original domain data and perfect numerical reproduction are not prerequisites."))
    old=csv_rows(ROOT/"reports/rp1_manuscript/literature33_with_sources.csv")
    lookup={s["id"]:s for s in statuses}
    for r in old:
        r["pre_v20_status"]=r["current_status"]
        if r["id"] in lookup:
            s=lookup[r["id"]]
            r["current_status"]=s["status"];r["current_evidence"]="results/rp1_remaining5_v20/report.md"
            r["v20_progress"]=s["evidence"];r["v20_scope"]=s["missing"]
        else:
            r["v20_progress"]="沿用已有证据";r["v20_scope"]="本轮未重复运行该条目"
    assert len(old)==33 and len({r["id"] for r in old})==33
    v.write_csv(OUT/"literature33_status.csv",old)
    for s in statuses:
        if not s["implemented"]:
            v.dump(OUT/"implementation_contracts"/(s["id"]+".json"),dict(
                id=s["id"],status="mechanism_evidence_pending_not_implemented",
                planned_input="native numerical SST with fixed dates, coordinates and training/calibration/evaluation splits",
                planned_output="saved native candidate plus explicitly measured side information; decoded result independent of expected claim",
                evidence_needed=s["missing"],next_action=s["next_action"],
                minimum_validation=["same-key marked", "same-key unmarked", "wrong-key marked/unmarked", "wrong message if decodable",
                    "recovery if claimed reversible", "saved-native RMS and peak", "MHW/DHW on unchanged full scoring support"],
                prohibited_shortcut="Do not relabel an unrelated implemented baseline or fabricate missing original formulas."))

    lines=["# v20：剩余五项适配推进与日尺度验证","",
        "更新：2026-10-20。原来确有5项未实现。本轮形成2条有来源支持的机制适配，完成90次实际嵌入／对照运行；3项仍未实现。已有主比较23种、生成分支4种及TIN1种保持原实验身份。新2项仅完成日尺度试验，不等于33项已完成同条件、全任务比较。","",
        "## 五项逐项状态","",
        "| 条目 | 本轮结果 | 仍需补齐 |","|---|---|---|"]
    for s in statuses:
        lines.append(f"| {s['id']}／{s['name']} | {s['evidence']} | {s['missing']} |")
    lines += ["","[全33项当前登记](literature33_status.csv) · [五项状态](remaining5_status.csv) · [机制核查](mechanism_audit.json)","",
        "## 两项适配的来源与范围","",
        "**DEM-DCT：**[期刊全文](https://www.dqxxkx.cn/EN/PDF/23351)§3.2—3.4支持分块DCT加性规则、由逆变换误差约束强度、中频重复嵌入，以及使用原始数据提取。本实现保留这些步骤；SST梯度和块方差替代地形选址，常数权重替代Watson模型，使用16位双极编码。它是精度约束机制的OISST适配，不代表原DEM地形/视觉机制或原论文抗攻击性能。原始数据是必需的核验输入，单独计入成本。",
        "",
        "**近无损DWT：**[2002 IGARSS作者稿](https://www.researchgate.net/publication/3962565_Near-lossless_digital_watermarking_for_copyright_protection_of_remote_sensing_images)§II支持先作变换域嵌入、再限制空间残差；其[DWT来源](https://doi.org/10.1109/83.918570)支持细节子带伪随机加性码和相关检测。本实现采用一层空间Haar、统一幅度与单独负例校准，保留空间残差限幅；不含原视觉掩膜和DFT分支。它明确采用伴随稿来源，不把尚未取得的[目标期刊版](https://doi.org/10.1117/1.1496787)写成已经完整复现。",
        "",
        "## 预先固定的比较条件","",
        "- 主试验：3个年份×3档预算×3次重复×（2项适配＋1项未裁剪对照）＝81次；追加9次裁剪触发试验，总计90次。",
        "- 原生日尺度OISST的932个网格点中，完整、不跨陆地的8×8块覆盖576点。全部MHW评分仍在原932点、DHW在原422个热带点上进行；未嵌入位置也计入整体RMS，不能把它解释为修改位置RMS。",
        "- B1/B2/B3的RMS／最大误差上限分别为0.001／0.01、0.01／0.05、0.05／0.1℃。这是比较预算，不是实际用途容差。固定原始气候基准、完整日期和前后文；不根据科学结果选参数。",
        "- 2009原始数据40个密钥的相关分数校准阈值，最终阈值3.719016；原始负例、错误密钥和消息核验均在保存后执行。2024／2025已被此前研究使用，本轮是回顾性的跨年份确认。",
        "- 16位消息提取与0位独立消息的密钥存在性检测分组报告。DEM另需原始数组，侧信息约4.8KB；DWT侧信息60字节。数据坐标、公开配置、密钥及实现运行环境另列共同条件，侧信息字节不代表全部系统成本。","",
        "## 主试验结果","",
        "下表每行9次＝3年份×3重复，仅是固定条件下的描述性计数。“检测核查”要求正确输入检出、原始负例和错误密钥拒绝、消息方案的错误消息拒绝；最后一列指MHW标签/类别及DHW4/8标签均不变，不是所有科学结果完全相同或实际用途合格。","",
        "| 方法 | 预算 | 检出／9 | 检测核查／9 | 预算内／9 | 检测＋预算＋输入约束／9 | 科学标签均不变／9 |","|---|---|---:|---:|---:|---:|---:|"]
    for r in aggregate:
        lines.append(f"| {names[r['method']]} | {r['budget']} | {r['detected']} | {r['identity_detection_checks_passed']} | {r['budget_met']} | {r['detection_budget_input_joint']} | {r['strict_science_labels_preserved']} |")
    lines += ["",
        "DEM B1仅0—2个原生值改变，5/9次提取16位成功，4/9失败；不能称稳定可用。B2与B3均9/9次提取且符合数值预算，但科学标签已有变化。DWT B1保存后完全回到原始数据，0/9检出；B2检出9/9，但整体RMS约0.010400℃，超过0.01℃上限；B3检出9/9且符合预算，仍改变科学判断。失败结果均保留。",
        "",
        "DEM B2/B3在仍含真实水印、但参考数组平移一天的测试中均能提取同一消息。这反映当前提取对参考差异的容忍，不能等同于未标记数据误接受。初版协议的合取字段把参考拒绝也纳入，现完整保留在[原始试验表](all_trials.csv)；[解释登记](interpretation_note.json)给出分离依据，[用途对比表](use_comparison.csv)新增身份检测核查字段。未修改数据、阈值或任何试验结果；也不声称已验证原始文件身份绑定。",
        "",
        "主81次中裁剪均未触发，配对的两组原生成品完全相同，故不能据此宣称裁剪改善了科学用途。","",
        "## 裁剪触发的配对机制案例","",
        "据上述缺口，另行冻结探索性协议：保持B3幅度、密钥和伪随机码，把空间残差上限改为0.05℃；与原未裁剪B3逐份配对并重算验证。9份成品各改变52,560—52,704个原生值（相对未裁剪成品）。9/9仍检出；原始与错误密钥核查未见接受。RMS由约0.044297降为0.028345℃，最大变化从约0.10降至0.05℃。","",
        "| 指标变化（相对未裁剪） | 减少／9 | 相同／9 | 增加／9 |","|---|---:|---:|---:|"]
    for label,c in (("MHW标签差异","MHW_changes"),("MHW类别差异","MHW_category_changes"),("DHW≥4标签差异","DHW_ge4_changes"),("DHW≥8标签差异","DHW_ge8_changes")):
        vals=[r[c+"_clipped_minus_unclipped"] for r in paired]
        lines.append(f"| {label} | {sum(x<0 for x in vals)} | {sum(x==0 for x in vals)} | {sum(x>0 for x in vals)} |")
    lines += ["",
        "**较小数值误差没有保证每项阈值判断都更接近原结果。**DHW≥8在2/9组中差异增加，其余7组减少；这里只确认现象，具体由哪些时间步的累积与正负扰动造成，需要继续追踪，不能先行归因。完整配对见[逐次结果](clipping_activation/paired_results.csv)。该试验由首轮结果引出，是机制诊断，不冒称预先保留的独立确认集。","",
        "## 接下来按证据缺口推进","",
        "1. 将新两项接入固定POD的相同缺测掩码及共同评分位置，再与原23项按检测功能、消息量、原始数据访问和预算分组联结；先不扩大论文主表的全任务方法数。",
        "2. 追踪裁剪后DHW≥8差异增加的两组，定位日期、网格点和84天累积贡献。DEM低幅度重复不稳应保留为量化边界，后续选参须重新分开开发和验证。",
        "3. 对N06、S05、S08继续补齐[具体实现契约](implementation_contracts)：只要求能确认方法身份的步骤，不要求作者源码或完美复现。取得足够证据后即可按声明的OISST适配实施。",
        "",
        "本轮未进行新的周尺度重建、攻击稳健性或跨领域验证；没有实际用途容差时，继续报告条件曲线与反例，不自动给出科学可用／不可用的总标签。","",
        "## 复算与检查","",
        "运行环境使用项目Python。初始协议文件已冻结，不能在原目录重复initialize；已有run会复用已完成成品。可复查：",
        "",
        "```bash",
        "PYTHONPATH=src:scripts/rp1 .venv/bin/python scripts/rp1/remaining5_v20.py summarize",
        "PYTHONPATH=src:scripts/rp1 .venv/bin/python scripts/rp1/report_remaining5_v20.py",
        "PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_literature_v20.py",
        "```",
        "",
        "文件入口：[主协议](protocol.json)、[追加协议](clipping_activation/protocol.json)、[主验证](verification.json)、[追加验证](clipping_activation/verification.json)。全文下载成功与失败均有download_*.json记录；S07 PDF结构检查通过不表示算法或科学结论自动正确。",""]
    (OUT/"report.md").write_text("\n".join(lines))
    summary=dict(status="COMPLETE_WITH_THREE_MECHANISM_GAPS",
        previous_pending=5,new_daily_adaptations=2,remaining_unimplemented=3,
        main_full_comparison_methods=23,generation_methods=4,zero_watermark_methods=1,
        new_methods_not_full_panel=True,main_trials=81,additional_paired_trials=9,
        total_new_runs=90,independent_untouched_tests=False,actual_operational_usability="not_evaluated",
        main_verification=v.read(OUT/"verification.json")["status"],
        clipping_verification=v.read(OUT/"clipping_activation/verification.json")["status"],
        clipped_DHW8_worse=sum(r["DHW_ge8_changes_clipped_minus_unclipped"]>0 for r in paired))
    v.dump(OUT/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=="__main__":
    run()
