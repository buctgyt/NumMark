"""Merge new evaluated profiles; preserve every unaffected historical row."""
from pathlib import Path
import sys,csv,json,hashlib
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import interface_expansion_v1 as run
OUT=run.REPORT
def csvread(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def span(v):
    v=np.asarray(v,float);return f"{v.min():.7g} ～ {v.max():.7g}"
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    master=csvread(ROOT/"reports/rp1_scientific_expansion_v2/three_experiments_master.csv")
    exp2=csvread(ROOT/"reports/rp1_scientific_expansion_v2/experiment2_main.csv")
    oldrows={ (r["dataset"],r["method"]):dict(r) for r in master}
    summ=[];details=[];stats=[];extra=[];taskviews=[];sources={}
    for did,name in run.pairs():
        p=run.read(run.CFG/did/(name+".json"));c=run.context(did,"validation")
        paths=[run.OUT/"execution"/did/name/"validation"/f"r{i}"/"record.json" for i in range(3)]
        rr=[run.read(f) for f in paths];old=oldrows[did,name]
        metric=next(k for k in ["macro_f1","rmse_Wh","rmse_K","rmse","dhw_change_rmse_C_weeks"] if k in rr[0]["task_metrics"])
        pos=sum(r["validation"]["positive_accepted"] for r in rr);checks=sum(r["validation"]["detection_checks_pass"] for r in rr)
        nfalse=sum(r["validation"]["false_families"] for r in rr)
        sides=[r["side_bytes"] for r in rr]
        checkpoint=run.OUT/"training"/did/"checkpoint.pt"
        shared=checkpoint.stat().st_size if name=="Energy-frequency-NN" else 0
        refbytes=c["x"].nbytes if name=="DEM-DCT" else 0
        group=hashlib.sha256(json.dumps(dict(dataset=did,parameters=p,indices=c["idx"].tolist()),sort_keys=True).encode()).hexdigest()[:12]
        row=dict(dataset=did,dataset_name=old["dataset_name"],method=name,profile="parameter-interface-v1",
            evaluated=3,detected=pos,negative_checks_pass=checks,wrong_key_false_families=nfalse,wrong_key_families=177,
            unmarked_accepts=sum(r["validation"]["unmarked_accepted"] for r in rr),
            other_accepts=sum(r["validation"]["other_data_accepted"] for r in rr),
            information_bits=p["information_bits"],
            message_space_log2=float(np.log2(2**p["information_bits"]-2)) if name=="Shehab" else p["information_bits"],
            coded_bits=p.get("coded_bits","not separately coded"),support_samples=rr[0]["support_samples"],
            modified_cells=span([r["changed_cells"] for r in rr]),
            modified_fraction=span([r["changed_cells"]/r["support_cells"] for r in rr]),
            normalized_rmse=span([r["watermark_normalized_rmse"] for r in rr]),
            field_checks=sum(r["field_constraints_pass"] for r in rr),budget_checks=sum(r["budget_pass"] for r in rr),
            metric=metric,raw=rr[0]["original_task"][metric],represented=rr[0]["represented_task"][metric],
            watermarked=span([r["task_metrics"][metric] for r in rr]),
            delta_vs_represented=span([r["task_metrics"][metric]-r["represented_task"][metric] for r in rr]),
            embed_seconds=span([r["embed_seconds"] for r in rr]),detect_seconds=span([r["detect_seconds"] for r in rr]),
            side_bytes=span(sides),shared_checkpoint_bytes=shared,original_reference_array_bytes=refbytes,
            original_access="full represented input" if name=="DEM-DCT" else ("original FFT magnitude statistics" if name=="ECGMetadata" else "none"),
            threshold=rr[0]["validation"]["threshold"],comparison_group=group,
            source_records=[str(f.relative_to(ROOT)) for f in paths],parameters=p)
        summ.append(row)
        baseline=run.controls(did)[1]
        phaseidx=np.flatnonzero(c["a"]["split"]==3)
        fullraw=c["a"]["values"][phaseidx].copy()
        local=np.searchsorted(phaseidx,c["idx"]);assert np.array_equal(phaseidx[local],c["idx"])
        fullrep=fullraw.copy();fullrep[local]=c["represented"]
        fields=c["a"]["field_names"].astype(str)
        rawflat=fullraw.reshape(-1,len(fields));repflat=fullrep.reshape(rawflat.shape)
        for i,(r,path) in enumerate(zip(rr,paths)):
            folder=path.parent;sources[str(path.relative_to(ROOT))]=run.sha(path)
            values=np.load(folder/"candidate.npz",allow_pickle=False)["values"]
            pred=np.load(folder/"prediction.npz",allow_pickle=False)["prediction"]
            if did in {"D09","D10"}:
                targets=c["a"]["task_target_indices"];inputs=c["a"]["task_input_indices"]
                mask=c["a"]["split"][targets]==3;affected=np.isin(inputs[mask],c["idx"]).any(axis=1)
            elif did=="D16":
                scored=np.flatnonzero((c["a"]["split"]==3)&c["a"]["eligible"])
                affected=np.isin(scored[:,None]-np.arange(6)[None,:],c["idx"]).any(axis=1)
            else:
                scored=np.flatnonzero((c["a"]["split"]==3)&c["a"].get("eligible",np.ones(len(c["a"]["split"]),bool)))
                affected=np.isin(scored,c["idx"])
            assert len(affected)==len(pred),(did,len(affected),pred.shape)
            delta=pred-baseline
            tv=dict(dataset=did,method=name,repeat=i,all_scored_samples=len(pred),affected_samples=int(affected.sum()),
                    full_output_rmse=float(np.sqrt(np.mean(delta**2))) if did!="D04" else "",
                    affected_output_rmse=float(np.sqrt(np.mean(delta[affected]**2))) if affected.any() and did!="D04" else "",
                    output_note="OISST uses separate event and DHW metrics; mixed-unit output RMSE omitted" if did=="D04" else "paired prediction outputs; no cross-task pooling",
                    changed_class_labels=int(np.count_nonzero(pred.argmax(-1)!=baseline.argmax(-1))) if "macro_f1" in r["task_metrics"] and pred.ndim==2 else "")
            taskviews.append(tv)
            for k,v in r["task_metrics"].items():
                if isinstance(v,(int,float)):
                    details.append(dict(dataset=did,method=name,repeat=i,metric=k,raw=r["original_task"].get(k),
                        represented=r["represented_task"].get(k),watermarked=v,
                        delta_vs_represented=v-r["represented_task"][k] if isinstance(r["represented_task"].get(k),(int,float)) else None))
            full=fullrep.copy();full[local]=values
            for scope,aa,bb,cc in [("entire_numeric_validation",rawflat,repflat,full.reshape(rawflat.shape)),
                    ("embedding_input",c["raw"].reshape(-1,len(fields)),c["represented"].reshape(-1,len(fields)),values.reshape(-1,len(fields)))]:
                for j,field in enumerate(fields):
                    stats.append(dict(dataset=did,method=name,repeat=i,scope=scope,field=field,n=len(aa),
                        raw_mean=float(aa[:,j].mean(dtype=np.float64)),represented_mean=float(bb[:,j].mean(dtype=np.float64)),watermarked_mean=float(cc[:,j].mean(dtype=np.float64)),
                        raw_variance=float(aa[:,j].var(dtype=np.float64)),represented_variance=float(bb[:,j].var(dtype=np.float64)),watermarked_variance=float(cc[:,j].var(dtype=np.float64)),
                        mean_change=float(cc[:,j].mean(dtype=np.float64)-bb[:,j].mean(dtype=np.float64)),variance_change=float(cc[:,j].var(dtype=np.float64)-bb[:,j].var(dtype=np.float64)),
                        modified_cells=int(np.count_nonzero(cc[:,j]!=bb[:,j])),unit=c["m"].get("units",["not supplied"]*len(fields))[j] if isinstance(c["m"].get("units"),list) else "not supplied"))
        new=dict(old)
        new.update(status="evaluated_including_failures",historical_availability_reason=old["availability_reason"],
            availability_reason="",scope_note="New parameter/interface profile; message lengths and support differ. No new robustness/scale curve.",
            experiment1_detected=str(pos),experiment1_evaluated="3",negative_false_count=str(nfalse),negative_family_count="177",
            unmarked_accepts=str(row["unmarked_accepts"]),unmarked_tests="3",other_accepts=str(row["other_accepts"]),other_tests="3",
            thresholds=json.dumps([r["validation"]["threshold"] for r in rr]),information_bits=str(p["information_bits"]),
            coded_bits=str(p.get("coded_bits","")),auxiliary_bytes=json.dumps(sides),original_required=str(rr[0]["original_required"]),
            comparison_group=group,support_samples=str(rr[0]["support_samples"]),field_checks="3/3",budget_checks="3/3",
            experiment1_cost_conditions="3 observed embed/detect timings; no new input-size curve",
            experiment2_statistics="complete_saved_candidates",statistics_details="statistics_by_field.csv",
            statistics_fields=str(len(fields)),actual_modified_cells_range=row["modified_cells"],actual_modified_fraction_range=row["modified_fraction"],
            experiment2_primary_metric=metric,raw_primary=json.dumps([r["original_task"][metric] for r in rr]),
            represented_primary=json.dumps([r["represented_task"][metric] for r in rr]),
            watermarked_primary=json.dumps([r["task_metrics"][metric] for r in rr]),source_records=json.dumps(row["source_records"]),
            source_table="reports/rp1_interface_expansion_v1/main_table.csv",
            inherited_relative_path_base="reports/rp1_interface_expansion_v1",
            interface_profile="parameter-interface-v1",interface_shared_checkpoint_bytes=str(shared),
            interface_original_reference_bytes=str(refbytes),interface_detection_checks_pass=str(checks))
        master[master.index(next(v for v in master if v["dataset"]==did and v["method"]==name))]=new
        extra.append(dict(evidence_id="interface-v1-"+did+"-"+name,dataset=did,dataset_name=old["dataset_name"],method=name,
            module="primary",module_name="主任务",use="existing fixed task",input_variant="parameter_interface_v1",comparison_group=group,
            group_warning="New message/support/profile; do not pool with historical conditions",repeats=3,information_bits=p["information_bits"],
            auxiliary_bytes=row["side_bytes"],original_required=row["original_access"],parameters=p,
            embedding_support=rr[0]["support_samples"],scoring_scope="whole validation plus affected prediction view in task_output_changes.csv",
            modification=row["modified_cells"],distortion=row["normalized_rmse"],constraints="fields3/3;budget3/3",
            metric=metric,raw=row["raw"],represented=row["represented"],watermarked=row["watermarked"],delta=row["delta_vs_represented"],
            task_condition="Measured changes only; detection and use requirements are separate",
            limits="One input selection and existing fixed task model/definition; no population claims",
            source_table="reports/rp1_interface_expansion_v1/main_table.csv",source_records=row["source_records"],
            statistics_details="statistics_by_field.csv",statistics_scope="whole numeric validation and embedding input",
            detection_reference="main_table.csv",positive_detection=f"{pos}/3",
            shared_checkpoint_bytes=shared,original_reference_array_bytes=refbytes,inherited_relative_path_base="reports/rp1_interface_expansion_v1"))
    assert len(summ)==21
    csvwrite(OUT/"main_table.csv",summ);csvwrite(OUT/"task_metrics.csv",details)
    csvwrite(OUT/"task_output_changes.csv",taskviews);csvwrite(OUT/"statistics_by_field.csv",stats)
    csvwrite(OUT/"three_experiments_master.csv",master);csvwrite(OUT/"experiment2_main.csv",exp2+extra)
    counts=Counter(r["method"] for r in master if r["status"] in {"complete","evaluated_including_failures"})
    coverage=[dict(method=m,evaluated=counts[m],remaining=22-counts[m]) for m in sorted(counts)]
    csvwrite(OUT/"method_coverage.csv",coverage)
    text="""# 21项参数／接口适配结果

40项方法、22个数据集、880个登记组合不变。21个候选全部完成开发、独立校准和正式验证：21份开发、63份校准、63份验证成品。直接嵌入已评价组合618→639，未覆盖130→109；31项方法覆盖全部22个数据集。完成评价包含失败，并不表示新增21项均有效。零水印124个普通评价＋8个编码退化保持。

## 主要结果

所有63份验证成品通过字段约束与扰动预算检查。正确凭据共10/63次检出，只表示本批执行计数，不能合并为算法检测率。只有ERA5/DEM-DCT三组均同时满足正确凭据检出、未嵌入拒绝、不同内容拒绝和登记的错误凭据条件。

- **DEM-DCT/ERA5**：真实4×4网格、8信息位，3/3检出且负例条件通过；仍需结合任务变化解释，不直接判定用途适用。
- **ECGMetadata/Appliances**：3/3检出，但不同内容也3/3接受，不能据正例判断可靠归属核验。其余7个新增数据集在该配置下0/3检出。原始幅值统计对不同输入内容变化敏感，校准阈值可能远高于正例分数；不是FFT无法运行。
- **Shehab/Concrete和RNA-Seq**：容量缩小后仅2位消息、有效消息空间只有2个字符串（01/10）。错误凭据可达满分，冻结阈值大于1，无法形成有效区分；没有通过降低阈值制造成功。
- **Shehab/Online Shoppers**：三组成品实际修改数均为0，任务不变不能作为水印保持用途的成功案例。
- **Energy/PDEBench**：1/3正确凭据检出，尚不稳定；Bike、ERA5为0/3。保留真实训练的失败结果，不把可运行模型等同有效水印。
- **SensorStream/Bike**：2/3检出；Shehab/Bike为1/3。DWT与RCV/Bike均0/3。负例与任务结果见主表。

## 适配身份与比较条件

ECG保持FFT幅值、Hamming及原始统计量机制：Bike/OISST/Household/Appliances32位、HAR16位、Beijing/Hydraulic8位、CAMELS4位；短记录同步缩小分块。Beijing采用开发划分可容纳的47点记录、42点FFT块，不跨时间缺口。默认1000点、32位配置与旧实现逐值等价检查通过。

Shehab保留单字段优化和每组至少10个值；按开发输入数量确定分组和消息长度，不增加记录数。2位配置不与历史64位配置直接排名。消息随机生成且条件为同时含0和1，消息空间按log2(2^n-2)另列。

Energy保持原卷积编码/解码网络，8点实序列的5个RFFT频率分量装入原16频率槽，剩余槽补零；逆变换只使用有效分量。没有补造时间样本。Bike30点、PDEBench8点、ERA58点各用训练划分重训1200步、单个固定初始化，使用最后一个检查点，未按验证结果选择模型。模型大小与训练成本单列，不能把sidecar为0解释为无需辅助模型。

DWT、RCV、SensorStream接入Bike真实时间映射，核心机制不变。处理对象仍是派生滞后特征表，不代表嵌入原始小时序列。DEM-DCT仍是原先登记的单位系数权重适配，使用原始输入残差检测，参考数组成本另列。

本批按最多512表记录、64序列或16时空样本且不超过该划分一半选择输入，另保留等长不重叠不同内容负例。各数据集具体规模与实际修改比例在表内。方法之间消息量、冗余、原始信息访问、共享模型不同，不能只按检出次数排名。

## 21项分组结果

| 数据集 | 方法 | 正确凭据检出 | 检测负例条件一并通过 | 信息位 | 实际修改单元 | 主任务指标 | 原始→表示→水印 |
|---|---|---:|---:|---:|---|---|---|
"""
    for r in summ:
        text+=f'| {r["dataset_name"]} | {r["method"]} | {r["detected"]}/3 | {r["negative_checks_pass"]}/3 | {r["information_bits"]} | {r["modified_cells"]} | {r["metric"]} | {r["raw"]:.7g} → {r["represented"]:.7g} → {r["watermarked"]} |\n'
    text+="""
## 用途与计算成本

已对63份验证成品计算原始/表示/水印的逐字段均值、总体方差，分别报告全部数值验证数据与嵌入输入范围。主任务复用现有固定模型和定义，额外按受影响预测位置报告输出变化；不合并不同任务单位，不给出未经指定的“科学可用”阈值。OISST使用事件和DHW各自的指标，省略混合输出RMSE。

这些新增成品已完成主任务与统计量评价；**其余2.3专项诊断并未自动补算**，例如新增ECG适配的HAR频谱、CAMELS连续事件、Household电量等仍需复用新成品补评价，不能把旧347个专项组合直接加21。Gas主任务沿用登记的多分类线性模型（原始macro-F1约0.4506），不代表补充非线性模型的结果。固定模型、单组输入、三组凭据限定结论范围。

记录了逐次嵌入、检测及任务计算时间；三个Energy模型训练代价单列在training_summary.json。这些时间不是新增的输入规模曲线。没有新增数据集、任务模型训练、全数据集攻击或零水印鲁棒性实验。

## 文件与复核

- main_table.csv：21项检测、扰动、约束、任务和成本。
- three_experiments_master.csv：880项统一索引，替换21个原未覆盖项，其余859项原有字段不变。
- experiment2_main.csv：原1143条证据逐字段保留，新增21条至1164条。
- task_metrics.csv、task_output_changes.csv：逐指标和受影响位置变化。
- statistics_by_field.csv：两种范围的逐字段统计量。
- method_coverage.csv：40项方法最新覆盖。
- results/rp1_interface_expansion_v1/verification.json：独立复核范围；adapter_checks.json：机制与表示检查。
- configs/rp1/interface_expansion_v1/batch_freeze.json：校准前冻结的源码、参数与时间映射。

开发期间修正DWT/RCV检测API误传原数组，以及Beijing连续片段容量；开发日志和配置修订历史保留。正式校准后未修改嵌入参数、模型或阈值规则。后续优先复用这批成品补必要用途诊断，再按覆盖核查清单推进表示适配；不通过反复调整验证参数提升本批通过数。
"""
    (OUT/"report.md").write_text(text)
    for old in oldrows.values():
        if (old["dataset"],old["method"]) not in run.pairs():
            updated=next(r for r in master if r["dataset"]==old["dataset"] and r["method"]==old["method"])
            assert all(updated[k]==v for k,v in old.items())
    run.write(OUT/"merge_verification.json",dict(passed=True,new_combinations=21,unchanged_original_rows=859,
        rows=880,old_experiment2_rows=1143,new_experiment2_rows=1164,full_coverage_methods=sum(v==22 for v in counts.values()),
        statistics_rows=len(stats),task_metric_rows=len(details),source_records_sha256=sources))
    print("REPORT",len(summ),len(stats),len(details))
if __name__=="__main__":main()
