"""Merge use evidence without overwriting historical measurements."""
from pathlib import Path
import sys,json,hashlib
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import interface_uses_v1 as u
run=u.run;OUT=u.OUT;REP=u.REP
USES={"D04":"MHW与DHW","D07":"速度、散度、旋度及速度平方代理量","D09":"采样分钟分表外电量","D10":"完整日污染物均值、峰值和峰时间","D13":"水灰比与水胶比","D14":"合向量和窗口频谱","D18":"温度时间增量、相邻网格差与气压","D19":"32日窗口流量统计","D21":"Top-20与Spearman排序","D22":"响应向量、16通道排序及批次差异"}
PRIMARY={"D07":"speed","D09":"unmetered_energy_delta","D10":"PM2.5__daily_mean_delta","D13":"water_binder_ratio_delta","D14":"acc_magnitude_rmse","D18":"temperature_increment","D19":"q_mean","D21":"top20_overlap","D22":"standardized_response_rmse"}
def interval(v):
    z=list(map(float,v));a,b=min(z),max(z)
    return f"{a:.7g}" if a==b else f"{a:.7g}～{b:.7g}"
def rel(p):return str(p.relative_to(ROOT))
def main():
    master=u.rows(run.REPORT/"three_experiments_master.csv");old=u.rows(run.REPORT/"experiment2_main.csv");assert len(master)==880 and len(old)==1164
    index={(r["dataset"],r["method"]):r for r in master};metrics=u.rows(REP/"scientific_metrics.csv");art=u.rows(REP/"scientific_artifacts.csv")
    summary=[];appended=[];matrix=[]
    def evidence(did,name,module,use,paths,summary_value,metric,input_variant,repeats):
        first=run.read(paths[0]);base=index[did,name]
        ee=dict(evidence_id="interface-uses-"+hashlib.sha256((did+name+module+input_variant).encode()).hexdigest()[:16],
            dataset=did,dataset_name=base["dataset_name"],method=name,module=module,module_name="专项用途补齐",use=use,
            input_variant=input_variant,comparison_group="interface_uses_v1/"+did+"/"+name+"/"+input_variant,
            group_warning="输入、消息量、辅助信息和阈值按来源单列；不可跨不同条件直接排名",repeats=repeats,
            information_bits=first.get("information_bits",base.get("information_bits","")),auxiliary_bytes=first.get("side_bytes","见来源"),
            original_required=base.get("original_required",""),parameters=base.get("interface_profile","见来源"),
            embedding_support=first.get("support_samples","见来源"),scoring_scope="完整范围与输入影响范围分别见明细",
            modification=first.get("changed_cells",first.get("modified_cells","见来源")),distortion="见逐份来源",
            constraints="复用字段/预算检查；新增输入逐份检查",metric=metric,raw="见三类对照",represented="同一表示后无水印对照",
            watermarked=summary_value,delta="报告表示→水印增量；另保留原始→表示及总变化",output_change=summary_value,
            task_condition="只评价指定输出及误差，不设置未经依据的用途合格阈值",
            limits="失败配置保留；重复数指保存凭据或显式输入数，不是新数据集",
            source_table=rel(REP/("scientific_comparison.csv" if module=="science_interface" else "supplementary_tasks.csv")),source_records=[rel(p) for p in paths],
            source_sha256=[run.sha(p) for p in paths],scientific_details=rel(REP/"scientific_metrics.csv") if module=="science_interface" else [rel(p) for p in paths],
            detection_reference="逐份source_records；正例与负例分别读取，不以用途保持替代检测")
        appended.append(ee)
    for did,name in run.pairs():
        base=index[did,name];rs=[run.read(run.OUT/"execution"/did/name/"validation"/f"r{i}"/"record.json") for i in range(3)]
        item=dict(dataset=did,dataset_name=base["dataset_name"],method=name,primary_task="complete_reused",statistics="complete_reused",
            science="not_registered_for_this_dataset",other_tasks=[],positive=sum(r["validation"]["positive_accepted"] for r in rs),
            checks=sum(r["validation"]["detection_checks_pass"] for r in rs))
        if did in USES:
            aa=[r for r in art if (r["dataset"],r["method"])==(did,name)];assert len(aa)==3
            base["interface_science_status"]="complete_reused" if did=="D04" else "complete"
            base["interface_science_use"]=USES[did];base["interface_science_source"]=rel(REP/"scientific_artifacts.csv")
            item["science"]=base["interface_science_status"]
            if did=="D04":value=interval(r["task_metrics"]["dhw_change_rmse_C_weeks"] for r in rs);metric="DHW变化RMSE";unit="degC_weeks";scope="source OISST task";n="见原任务"
            else:
                vv=[r for r in metrics if r["dataset"]==did and r["method"]==name and r["metric"]==PRIMARY[did] and r["comparison"]=="watermark" and r["scope"] in ["embedding_support","support_touched_complete_days"]]
                assert len(vv)==3;stat="mean" if vv[0]["kind"]=="similarity" else "rms";value=interval(r[stat] for r in vv);metric=PRIMARY[did]+"/"+stat;unit=vv[0]["unit"];scope=vv[0]["scope"];n=vv[0]["n"]
                evidence(did,name,"science_interface",USES[did],[run.OUT/"execution"/did/name/"validation"/f"r{i}"/"record.json" for i in range(3)],value,metric,"saved_validation",3)
            summary.append(dict(dataset=did,dataset_name=base["dataset_name"],method=name,use=USES[did],metric=metric,value=value,unit=unit,
                scope=scope,scoring_units=n,positive=f'{item["positive"]}/3',all_detection_checks=f'{item["checks"]}/3',information_bits=rs[0]["information_bits"],
                support_samples=rs[0]["support_samples"],source=rel(REP/"scientific_artifacts.csv")))
        if did=="D15":item["other_tasks"]=["fixed_anomaly_existing","fixed_anomaly_mixed_normal"]
        if did=="D21":item["other_tasks"]=["fixed_cluster","paired_recluster"]
        if did=="D22":item["other_tasks"]=["frozen_ExtraTrees"]
        if did=="D19":item["other_tasks"]=["continuous_events_3_basins","training_Ridge"]
        base["interface_other_tasks"]=item["other_tasks"];matrix.append(item)
    tasks=[]
    for task,did,name,use in [("anomaly/existing","D15","ECGMetadata","固定异常模型"),("cluster","D21","Shehab","固定聚类中心"),
        ("recluster","D21","Shehab","五组配对初始化重新聚类"),("gas_model","D22","Shehab","固定ExtraTrees补充分类模型")]:
        paths=[OUT/task/f"r{i}"/"record.json" for i in range(3)];rs=[run.read(p) for p in paths]
        if task.startswith("anomaly"):metric="异常判定改变数";value=interval(r["comparisons"]["full"]["watermark"]["decision_changes"] for r in rs)
        elif task=="cluster":metric="分组改变数";value=interval(r["comparisons"]["watermark"]["changed_assignments"] for r in rs)
        elif task=="recluster":metric="分组改变数/所有配对初始化";value=interval(x["aligned_changes"] for r in rs for x in r["comparisons"]["watermark"])
        else:metric="分类标签改变数";value=interval(r["comparisons"]["watermark"]["label_changes"] for r in rs)
        evidence(did,name,task,use,paths,value,metric,"saved_validation",3);tasks.append(dict(dataset=did,method=name,use=use,metric=metric,result=value,new_embeddings=0,source_records=[rel(p) for p in paths]))
    p=OUT/"anomaly/mixed/record.json";r=run.read(p);v=r["comparisons"]["full"]["watermark"];value=f'误报率={v["metrics_after"]["fpr"]}；召回率={v["metrics_after"]["recall"]}；判定改变={v["decision_changes"]}'
    evidence("D15","ECGMetadata","anomaly_mixed","修改正常记录后的异常检测",[p],value,"AUROC/AP/FPR/recall","mixed32normal32anomaly",1)
    tasks.append(dict(dataset="D15",method="ECGMetadata",use="正常记录覆盖补充",metric="误报/召回",result=value,new_embeddings=1,source_records=[rel(p)]))
    for p in sorted((OUT/"events").glob("*/record.json")):
        r=run.read(p);v=r["comparisons"]["watermark"];value=f'成员日改变={v["membership_changed"]}；边界改变={v["one_to_one_boundary_changed"]}；累计量Δ={v["all_days_cumulative_delta_mm"]:.7g}mm'
        evidence("D19","ECGMetadata","continuous_events","连续日Q95事件",[p],value,"事件成员/边界/峰/累计量",r["input_case"],1)
        tasks.append(dict(dataset="D19",method="ECGMetadata",use="连续事件/"+r["input_case"],metric="事件及累计量",result=value,new_embeddings=1,source_records=[rel(p)]))
    p=OUT/"training/record.json";r=run.read(p);v=r["phases"]["test"]["comparisons"]["watermark"];value=f'测试RMSE增量={v["primary_degradation"]:.9g}mm/day；预测变化RMSE={v["output_rmse"]:.9g}mm/day'
    evidence("D19","ECGMetadata","training_use","水印训练输入→固定参数Ridge→干净测试",[p],value,"RMSE/MAE/NSE","training3824_clean_test908",1)
    tasks.append(dict(dataset="D19",method="ECGMetadata",use="训练用途",metric="测试RMSE",result=value,new_embeddings=1,source_records=[rel(p)]))
    assert len(appended)==19
    for r in master:
        r.setdefault("interface_science_status","not_in_this_batch");r.setdefault("interface_other_tasks",[])
    u.csvwrite(REP/"scientific_comparison.csv",summary);u.csvwrite(REP/"supplementary_tasks.csv",tasks);u.csvwrite(REP/"completion_matrix.csv",matrix)
    u.csvwrite(REP/"three_experiments_master.csv",master);u.csvwrite(REP/"experiment2_main.csv",old+appended)
    # Byte-level strings of old cells must survive CSV integration unchanged.
    merged=u.rows(REP/"experiment2_main.csv")
    for a,b in zip(old,merged):assert all(b[k]==v for k,v in a.items())
    before=u.rows(run.REPORT/"three_experiments_master.csv");after=u.rows(REP/"three_experiments_master.csv")
    for a,b in zip(before,after):assert all(b[k]==v for k,v in a.items())
    counts={"D04":32,"D07":31,"D09":31,"D10":31,"D13":26,"D14":32,"D18":31,"D19":31,"D20":31,"D21":27,"D22":27,"D25":28}
    assert sum(counts.values())==358
    receipt=dict(scientific_unique_pairs_before=347,scientific_unique_pairs_after=358,scientific_datasets=12,new_science_pairs=11,
      source_artifacts_for_science=33,new_science_computations=30,source_OISST_results_reused=3,
      old_evidence_rows=len(old),new_evidence_rows=len(appended),evidence_rows=len(merged),master_rows=len(master),old_cells_unchanged=True,
      new_input_artifacts=5,unique_existing_candidates_reused=36,new_Ridge_fits=1,other_saved_task_artifacts=12,
      coverage_counts=counts,coverage_does_not_mean_detection_success=True)
    run.write(OUT/"integration.json",receipt)
    lines=["# 新增适配的科学评价与其他任务补齐","","已完成本批21个参数／接口组合中适用的2.3评价和已登记补充任务。数据集不增加，三个核心实验结构不变。","",
      "| 交付 | 本轮完成 |","|---|---|",
      "| 2.3科学计算与信号指标 | 11个新增组合；复用OISST3份已有任务结果、其余30份成品新增计算；覆盖347→358个组合，仍为12个数据集 |",
      "| 其他保存成品评价 | Hydraulic异常检测、RNA固定中心与重新聚类、Gas固定ExtraTrees；共12份任务评价记录，复用原3组凭据 |",
      "| 必要的新输入 | Hydraulic正常/异常混合输入1份、CAMELS三个连续序列各1份、CAMELS训练划分1份；每份仅嵌入一次 |",
      "| 模型计算 | 复用冻结模型；RNA使用原5组配对初始化重新聚类；CAMELS仅新增1个固定alpha=10的Ridge拟合，复用两个原始/表示对照模型 |",
      "| 统一结果 | 880项组合索引不变；1164条用途证据原字段保留，新增19条至1183条；不是1183次独立实验 |","",
      "[11项科学用途比较表](scientific_comparison.csv) · [其他任务表](supplementary_tasks.csv) · [21项补齐状态](completion_matrix.csv) · [实验二统一表](experiment2_main.csv) · [三个实验统一索引](three_experiments_master.csv)","",
      "## 2.3本批结果","","下表为表示后无水印→水印的变化；范围来自同一输入的三组保存凭据，不是置信区间。误差指标越接近0变化越小，Top-20重合率1表示集合相同。每行只列一个入口指标；全部指标、三类对照及完整/受影响范围见scientific_metrics.csv。","",
      "| 数据集 | 方法 | 指标 | 结果与单位 | 正例检出 | 正负例条件均通过 |","|---|---|---|---|---:|---:|"]
    for r in summary:lines.append(f'| {r["dataset_name"]} | {r["method"]} | {r["metric"]} | {r["value"]} {r["unit"]} | {r["positive"]} | {r["all_detection_checks"]} |')
    lines+=["","科学评价包括PDE速度/散度/旋度、ERA时间与网格差分、CAMELS窗口流量、HAR向量与频谱、RNA排序、电量和配合比，以及Air完整日计算、Gas响应与批次差异。PTB和DEM没有本批新增方法，复用已有完整评价。","",
       "CAMELS的high_flow_days等字段是逐日二值标记：指标RMS为无量纲，同时明确给出changed_day_count和changed_day_fraction，不能把RMS读成天数。ERA相邻网格差不是按物理距离归一化的梯度；PDE速度平方量不等于完整能量守恒。Air只评价完整日期；Household仅为采样分钟电量。","",
       "## 其他任务结果","","| 任务 | 指标 | 结果 | 必要新嵌入 |","|---|---|---|---:|"]
    for r in tasks:lines.append(f'| {r["dataset"]}/{r["use"]} | {r["metric"]} | {r["result"]} | {r["new_embeddings"]} |')
    lines+=["",
      "- Hydraulic混合输入实际修改32条正常与32条异常记录，完整169条验证记录上AUROC/AP仍为1、误报率0、召回率1；异常分数变化RMSE约0.000116。该输入水印未检出，因此只是任务影响的失败配置证据。",
      "- RNA/Shehab：固定中心与5组配对重新聚类均无分组改变，但中心距离、SSE、轮廓系数有小幅变化；只有512个选定字段，不扩大为全部表达数据结论。",
      "- Gas/Shehab：水印增量导致1—3条分类标签变化；原始→表示已导致15条变化。必须分开表示误差与水印增量，不能把两者全部归因于嵌入。",
      "- CAMELS连续事件成员和边界均未改变，但05291000有一个匹配事件的峰值日期发生1天变化；全时段累计量仍变化。使用固定训练期Q95规则，不设置通用用途容差。",
      "- CAMELS训练用途：3824条训练窗口，原始/表示模型精确匹配旧训练特征哈希并复用；新增水印模型在908条干净测试记录上RMSE增加约6.51e-6 mm/day。仅一次固定训练、一个凭据，不能称稳定性验证。","",
      "## 比较条件与剩余边界","",
      "必要新增5份输入均满足既定字段/预算，但沿用原校准阈值均未检出。阈值没有按这些新结果重调；CAMELS训练输入没有等规模独立不同内容对照，明确标NA，仅有未嵌入及59组错误密钥检查。连续输入是现有三个流域的2010—2014逐日数据，不能用原32日窗口拼接冒充连续序列。三个流域各一次，不能写成同输入3/3重复。",
      "21项主任务和统计量直接复用，不重做嵌入。补充任务仍按既定数据集与代表配置范围；这次完成不表示所有40项方法在所有任务上均已验证。剩余109个未接入组合（74表示适配、35机制核查）、完整参数—正式攻击联合研究以及其他方法的历史正常记录覆盖限制仍独立登记，未自动开展。成本与攻击仍使用Forest CoverType，未扩张全方法训练或其他数据集攻击。","",
      "## 历史摘要更正","",
      "上一批摘要误写ERA5/DEM-DCT三组同时通过检测正负例。原始记录及结果表实际为正例3/3、完整条件0/3；错误密钥族分别2/59、3/59、3/59，其单侧95%上界约10.29%、12.62%、12.62%，未满足预设5%。Appliances/ECGMetadata不同内容误接受实际2/3，完整条件1/3。上一批63次正例检出仍为10次，完整检测条件通过实际3次，分属PDE/Energy、Bike/SensorStream、Appliances/ECGMetadata各一次；没有某组合完整条件3/3。这里更正解释，不修改实验成品、阈值和历史表格。","",
      "## 复算入口","",
      "- scripts/rp1/interface_uses_v1.py：科学评价。",
      "- scripts/rp1/interface_uses_supplement_v1.py：成品复用及必要输入的任务补齐。",
      "- scripts/rp1/interface_uses_verify_v1.py：冻结来源、指标、检测回放、聚类和训练划分复核。",
      "- configs/rp1/interface_uses_v1/：预先登记条件及执行修复历史；一次元数据重复字段修复、一次指标单位说明修正均有快照。",
      "- results/rp1_interface_uses_v1/verification.json、integration.json：复核与合并记录。",""]
    (REP/"report.md").write_text("\n".join(lines))
    print(receipt)
if __name__=="__main__":main()
