"""Re-audit coverage; never change frozen experimental results."""
import csv, hashlib, json, zipfile
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/rp1_coverage_reaudit_v1"
MASTER="reports/rp1_scientific_expansion_v2/three_experiments_master.csv"
PROTOCOL="configs/rp1/statistics_core_v1/protocol.json"
DONE={"complete","evaluated_including_failures"}
DEGENERATE={"known_encoding_degeneracy","encoding_degenerate"}
LABELS={"evaluated":"已有评价（含检测失败）","parameter_or_interface":"参数或接口扩展候选",
        "representation_adaptation":"数值表示适配候选","mechanism_review":"机制前提需进一步验证","encoding_degeneracy":"已测编码退化"}
SOURCES={
"Shehab":["src/watermark/benchmark/coverage_methods.py","src/watermark/benchmark/coverage2_methods.py"],
"ECGMetadata":["src/watermark/benchmark/literature_adapters_v8.py","scripts/rp1/literature_comparison_v9.py","configs/rp1/literature_adaptation_v8/method_contracts.json"],
"Dataset-DWT":["src/watermark/benchmark/legacy_adapters_v4.py","src/watermark/benchmark/coverage4_methods.py"],
"Energy-frequency-NN":["src/watermark/benchmark/domain_neural_v5.py"],
"SensorStream":["src/watermark/benchmark/literature_adapters_v8.py","scripts/rp1/literature_comparison_v9.py"],
"RCV":["src/watermark/benchmark/legacy_adapters_v4.py","src/watermark/benchmark/coverage4_methods.py"],
"Medical-CP":["src/watermark/benchmark/domain_methods_v5.py","scripts/rp1/domain_expansion_v5.py"],
"DEM-DCT":["src/watermark/benchmark/domain_methods_v5.py"],
"ST-Mark":["src/watermark/benchmark/domain_methods_v5.py"],
"BC2009-int64-adapted":["src/watermark/benchmark/classic_numeric_v1.py"]}
ACTIONS={
"Shehab":"参数化固定128分组、最小组容量、消息长度与冗余；保留优化机制，不能复制记录充数。",
"ECGMetadata":"解除D20白名单；保留FFT、Hamming和原始幅值统计；同步参数化记录长度、消息长度、频率数与分块。",
"Dataset-DWT":"接真实时间索引；其余输入审查固定ID逐字段数值分块，保留DWT机制，不虚构时间语义。",
"Energy-frequency-NN":"参数化30点窗口；新长度须重训相应网络、独立校准；非时序输入额外登记数值表示。",
"SensorStream":"接真实时间索引；核查短窗口和极值历史；非时序适配须验证分段和同步机制。",
"RCV":"保持不同参考/目标向量、回归与误差补偿；审查ID分组和单字段不同数据块，不能复制目标作为参考。",
"Medical-CP":"核实真实标签及信息增益目标；审查离散评分/辅助类别/多标签适配，不任意分箱连续目标。",
"DEM-DCT":"参数化8×8块；非网格审查固定ID逐字段数值分块，保持DCT残差，不假称地理网格。",
"ST-Mark":"验证坐标和几何分组；特征空间表示须单列受保护字段及尺度，不能伪造物理坐标或替换为普通QIM。",
"BC2009-int64-adapted":"核对signed-int64最高位常量退化；编码变体须独立登记、训练期确定，保留旧失败与不同内容负例。"}
def read_csv(path):
    with (ROOT/path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def sha(path):return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
def shape(path,key):
    with zipfile.ZipFile(ROOT/path) as z,z.open(key+".npy") as f:
        v=np.lib.format.read_magic(f)
        s,_,dt=(np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(f)
        assert not dt.hasobject
        return list(s),str(dt)
def category(row):
    d,m,s=row["dataset"],row["method"],row["status"]
    if s in DONE:return "evaluated",0,"复用现有结果；评价完成不等于检测成功或用途适用。"
    if s in DEGENERATE:return "encoding_degeneracy",2,"已执行核验但编码退化；不是未尝试，也不是有效检测覆盖。"
    assert s=="incompatible",(d,m,s)
    if m=="Shehab":return "parameter_or_interface",1,"固定128组×每组至少10个值造成容量门槛。"
    if m=="ECGMetadata":
        if d in {"D03","D04","D09","D10","D14","D15","D16","D19"}:
            return "parameter_or_interface",1,"已有真实时间结构或可恢复时间戳；短记录须同步缩短消息和分块。"
        return "representation_adaptation",2,"当前32信息位/56编码位/168点块不适配所有原生窗口；审查逐字段数值分块。"
    if m in {"Dataset-DWT","Energy-frequency-NN","SensorStream","RCV"} and d=="D03":
        return "parameter_or_interface",1,"现有源CSV含真实时间戳而prepared未传递；仅按连续时间及固定划分构造窗口。"
    if m=="DEM-DCT" and d=="D18":
        return "parameter_or_interface",1,"已有4×4真实空间网格；缩小8×8块时同步调整系数与消息预算。"
    if m=="Energy-frequency-NN" and d in {"D07","D18"}:
        return "parameter_or_interface",1,"原生8点窗口、当前30点网络；修改长度相关网络参数并重训校准。"
    if m=="Medical-CP":
        if d in {"D08","D20"}:return "mechanism_review",2,"存在原始离散评分/辅助类别或真实多标签；新训练目标必须登记。"
        return "mechanism_review",3,"没有已登记的单标签分类目标；不能为覆盖率任意定义类别。"
    if m=="ST-Mark":return "mechanism_review",3,"核查坐标与几何分组前提；缺少真实空间坐标不能直接推出数学上完全不适用。"
    if m=="RCV" and d in {"D04","D25"}:return "mechanism_review",2,"单字段缺少独立参考向量；不同数据块的参考/目标映射需机制验证。"
    if m=="SensorStream" and d in {"D07","D18"}:return "mechanism_review",2,"8点窗口不足当前10极值历史；缩短历史需原文与实际极值数量支持。"
    assert m in SOURCES,m
    return "representation_adaptation",2,"审查固定ID逐字段数值分块；声明表示变体并验证机制和比较条件。"
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read_csv(MASTER)
    datasets=json.loads((ROOT/PROTOCOL).read_text())["datasets"]
    names={r["dataset"]:r["dataset_name"] for r in rows}
    prechecks=[]
    for did,ds in sorted(datasets.items()):
        sh,dt=shape(ds["prepared"],"validation" if ds["dem"] else "values")
        with np.load(ROOT/ds["prepared"],allow_pickle=False) as z:
            keys=z.files
            counts={str(int(k)):int(v) for k,v in zip(*np.unique(z["split"],return_counts=True))} if "split" in z else {}
        m=json.loads((ROOT/ds["metadata"]).read_text()) if ds["metadata"] else {}
        prechecks.append(dict(dataset=did,name=names[did],shape=sh,dtype=dt,arrays=keys,split_counts=counts,
            task=m.get("task_kind","terrain_computation" if ds["dem"] else m.get("task","see_metadata")),
            prepared=ds["prepared"],metadata=ds["metadata"] or "",note="输入预检，不等于适配或检测通过"))
    with (ROOT/"data/processed/benchmark/D03_bike_hourly_lags.csv").open() as f:source=list(csv.DictReader(f))
    byid={r["record_id"]:r for r in source}
    assert len(byid)==len(source)
    with np.load(ROOT/datasets["D03"]["prepared"],allow_pickle=False) as z:
        ids=z["row_ids"].astype(str);values=z["values"];fields=z["field_names"].astype(str);splits=z["split"]
        selected=[byid[i] for i in ids]
        expected=np.array([[float(r[c]) for c in fields] for r in selected])
        assert np.array_equal(values,expected)
        ts=np.array([r["timestamp"] for r in selected],dtype="datetime64[h]")
        phases={0:"train",1:"development",2:"calibration",3:"validation"}
        assert all(r["benchmark_split"]==({3:"test"}.get(int(s),phases[int(s)])) for r,s in zip(selected,splits))
        assert len(np.unique(ts))==len(ts) and np.all(np.diff(ts)>np.timedelta64(0,"h"))
        windows={}
        for phase in range(4):
            times=ts[splits==phase]
            breaks=np.flatnonzero(np.diff(times)!=np.timedelta64(1,"h"))+1
            lengths=[len(x) for x in np.split(times,breaks)]
            windows[phases[phase]]={str(n):sum(l//n for l in lengths) for n in [8,30,168,1000]}
        mapping=[dict(record_id=i,timestamp=str(t),phase=phases[int(s)]) for i,t,s in zip(ids,ts,splits)]
    write_csv(OUT/"D03_time_mapping.csv",mapping)
    probes={"D03":dict(records=len(mapping),all_fields_exact_match=True,splits_exact_match=True,
        unique_monotonic_times=True,nonoverlapping_contiguous_windows=windows,
        scope="Existing six-lag feature table; not an original-hourly-series release.")}
    for did in ["D08","D20"]:
        with np.load(ROOT/datasets[did]["prepared"],allow_pickle=False) as z:
            target=z["target"]
            probes[did]=dict(target_shape=list(target.shape),target_values=np.unique(target).tolist(),
                training_target_values=np.unique(target[z["split"]==0]).tolist(),
                warning="Candidate only; no new task or method automatically accepted.")
    probes["D18"]=dict(shape=next(r["shape"] for r in prechecks if r["dataset"]=="D18"),
                      spatial_grid="4x4; current DEM-DCT requires 8x8",temporal_length=8)
    audit=[]
    for row in rows:
        cat,priority,note=category(row)
        r=dict(row);r.update(audit_category=cat,audit_label=LABELS[cat],adaptation_priority=priority,
            audit_reason=note,required_change=ACTIONS.get(row["method"],"复用现有结果") if cat!="evaluated" else "复用现有结果",
            implementation_sources=SOURCES.get(row["method"],[]),
            evidence_level="existing_result" if cat in {"evaluated","encoding_degeneracy"} else "code_and_input_review_not_formal_validation",
            new_formal_result=False)
        audit.append(r)
    summary=[]
    for method in sorted({r["method"] for r in rows}):
        mr=[r for r in audit if r["method"]==method];counts=Counter(r["audit_category"] for r in mr)
        summary.append(dict(method=method,total=len(mr),evaluated=counts["evaluated"],
            encoding_degeneracy=counts["encoding_degeneracy"],uncovered=sum(r["status"]=="incompatible" for r in mr),
            parameter_or_interface=counts["parameter_or_interface"],representation_adaptation=counts["representation_adaptation"],
            mechanism_review=counts["mechanism_review"],missing_datasets=[r["dataset"] for r in mr if r["audit_category"]!="evaluated"],
            action=ACTIONS.get(method,"已覆盖22个数据集；复用现有结果。")))
    counts=Counter(r["audit_category"] for r in audit)
    assert len(rows)==880 and len({(r["dataset"],r["method"]) for r in rows})==880
    assert len(datasets)==22 and len(summary)==40
    assert counts["evaluated"]==742 and counts["encoding_degeneracy"]==8
    assert sum(r["status"]=="incompatible" for r in audit)==130
    assert sum(r["evaluated"]==22 for r in summary)==30
    assert all(r["total"]==22 for r in summary)
    write_csv(OUT/"coverage_audit.csv",audit)
    write_csv(OUT/"adaptation_backlog.csv",[r for r in audit if r["audit_category"]!="evaluated"])
    write_csv(OUT/"method_summary.csv",summary)
    write_csv(OUT/"dataset_precheck.csv",prechecks)
    dump(OUT/"input_probes.json",probes)
    files={MASTER,PROTOCOL,"scripts/rp1/coverage_reaudit_v1.py","data/processed/benchmark/D03_bike_hourly_lags.csv"}
    files.update(p for paths in SOURCES.values() for p in paths)
    files.update(d["metadata"] for d in datasets.values() if d["metadata"])
    hashes={p:sha(p) for p in sorted(files)}
    dump(ROOT/"configs/rp1/coverage_reaudit_v1/protocol.json",dict(version="coverage-reaudit-v1",sources=hashes,
        rule="Preserve frozen results. Candidate compatibility is not formal coverage or successful detection.",
        avoid=["new_dataset","repeat_completed_embedding","fabricated_physical_coordinates","validation_driven_parameter_selection"],
        representation_policy="Canonical-ID per-field packing must preserve mechanism, reversibility, budgets, side-information accounting and split boundaries."))
    text="""# 全方法—数据集覆盖复核

本次检查40项方法×22个数据集的全部880项登记。核查覆盖状态、缺项实现和输入接口，没有新增正式嵌入结果。评价完成包含检测失败，不能解释为方法有效。

## 结论

- 30项方法（25项直接嵌入、5项零水印）已经覆盖全部22个数据集。
- 其余9项直接嵌入方法有130个未覆盖组合。以前统一标为incompatible过于粗糙，其中存在参数硬编码、接口缺项和可研究的数值表示适配。
- BC2009另外8个组合已检查出编码退化，不能视为未尝试或有效核验。
- 正式结果仍为618个直接嵌入组合、124个普通零水印评价组合，另8个退化记录；本次候选不计入正式覆盖。

## 缺项重新分类

"""
    text+="\n".join(f"- {LABELS[k]}：{v}个。" for k,v in sorted(counts.items()) if k!="evaluated")
    text+="""

分类是工程核查结论，不是兼容性或检测效果已获证明。没有仅依据论文领域或方法名称永久排除组合；机制不清楚的项保持待核查，不强行替换为另一算法。

## 已核实的接口问题

1. **Bike Sharing时间接口缺失**：源表有timestamp，prepared未传递。已逐记录核对全部16166条ID、6个特征和数据划分，完全对应；导出独立时间映射，未改写旧输入。DWT、RCV、SensorStream、Energy、ECGMetadata共5个候选可先接真实时间；只在同划分连续片段内分块。对象仍是六字段滞后特征表，不称原始小时序列发布。
2. **ECGMetadata仅调度D20**：实现为robust-layer-only，FFT幅值、Hamming和原始幅值统计不读取心搏标签或元数据。32信息位、56编码位、168点块和1000点记录固定。短窗口仅修改length不足以运行，需同步调整消息和分块；非ECG变体不声称完整复现原医疗方案，辅助统计量仍计成本。
3. **Shehab容量固定**：128组×每组至少10个值，表格接口只选择一个字段。RNA-Seq字段多不能自动解决记录数少；参数化消息/分组/冗余后按条件比较，不复制数据或悄悄增加规模。
4. **ERA5原生4×4网格**：DEM-DCT可检查缩小8×8分块；PDEBench/ERA5的8点时间窗口不能直接使用Energy当前30点网络。
5. **Medical-CP标签限制可复查**：Wine Quality有原始离散评分、PTB-XL有真实多标签，可研究显式登记的分类保持目标；一般回归任务不能任意分箱来制造类别。

## 批量推进顺序

**第一批：参数与接口。** 统一输入能力描述（时间、空间、字段约束、标签、长度），替换数据集名称白名单；接Bike时间映射，参数化Shehab与ECGMetadata，审查DEM-DCT缩块、Energy短窗。通过表示、预算和机制检查后才进入校准及验证。

**第二批：通用数值表示。** 对ECGMetadata、Dataset-DWT、DEM-DCT、Energy、SensorStream、RCV剩余项，审查固定公开ID排序、逐字段数值分块及独立序列分段。映射必须可逆，保留单位、字段预算、缺失掩码和划分；排序不代表真实时间、矩阵分块不代表真实地理网格。单独登记profile，与原生表示分组比较，保留消息量、冗余、辅助信息、成本。

**第三批：机制与失败。** Medical-CP补保护目标，RCV补独立参考向量条件，ST-Mark核查几何分组与声明的特征空间表示，BC2009核对编码语义。保留旧失败；不能以哈希替换BC特征、普通QIM替换ST-Mark或虚构标签替换Medical-CP目标。

开发阶段选参数，独立校准阶段定阈值，再冻结验证；保留错误凭据、未嵌入和不同内容负例。已有742个普通评价组合复用，只为新组合补必要嵌入并复用成品做用途评价。零水印只做专用核验。Forest CoverType之外不新增鲁棒性实验；新方法在该数据集正式接入后，另核查其鲁棒性缺项。

## 40项方法覆盖表

| 方法 | 已评价/22 | 未覆盖 | 编码退化 | 扩展方向 |
|---|---:|---:|---:|---|
"""
    text+="\n".join(f'| {r["method"]} | {r["evaluated"]} | {r["uncovered"]} | {r["encoding_degeneracy"]} | {r["action"]} |' for r in summary)
    text+="\n\n## 22个数据集输入预检\n\n| ID | 数据集 | 数值数组形状 | 任务登记 |\n|---|---|---|---|\n"
    text+="\n".join(f'| {r["dataset"]} | {r["name"]} | {r["shape"]} | {r["task"]} |' for r in prechecks)
    text+="""

## 文件与证据

- coverage_audit.csv：880行，原状态、原因、结果字段不变，追加新分类、所需改动、代码来源。
- adaptation_backlog.csv：130个未覆盖组合＋8个已测退化组合；method_summary.csv：40方法计数。
- dataset_precheck.csv、input_probes.json：输入预检；D03_time_mapping.csv：16166条时间映射。
- verification.json、configs/rp1/coverage_reaudit_v1/protocol.json：检查与来源哈希。
- 复跑：.venv/bin/python scripts/rp1/coverage_reaudit_v1.py

本轮机制判断依据列出的现有实现和适配合同。[DWT作者机构页面](https://research.tudelft.nl/en/publications/dataset-watermarking-using-the-discrete-wavelet-transform/)、[RCV原文](https://justc.ustc.edu.cn/article/doi/10.52396/JUSTC-2023-0091)、[Shehab作者机构记录](https://docs.lib.purdue.edu/ccpubs/175/)用于核对原始方法背景，不证明新增适配已经有效。
"""
    text+="\n\n完整交叉表见 [40×22覆盖矩阵](coverage_matrix.md)。A/B/C均为候选，不是新增正式结果。Bike的开发划分没有1000点连续窗口，因此不能沿用ECG原固定长度；分块长度必须在开发阶段确定。\n"
    matrix="# 40项方法×22个数据集覆盖矩阵\n\nE=已有评价（包括检测失败）；A=参数/接口候选；B=数值表示候选；C=机制待核查；F=已测编码退化。A/B/C未完成新增正式评价。\n\n"
    dids=sorted(datasets)
    matrix+="| 方法 | "+" | ".join(dids)+" |\n|---|"+"---|"*len(dids)+"\n"
    symbols={"evaluated":"E","parameter_or_interface":"A","representation_adaptation":"B","mechanism_review":"C","encoding_degeneracy":"F"}
    lookup={(r["method"],r["dataset"]):symbols[r["audit_category"]] for r in audit}
    matrix+="\n".join("| "+r["method"]+" | "+" | ".join(lookup[r["method"],d] for d in dids)+" |" for r in summary)
    matrix+="\n\n数据集对应：\n\n"+"\n".join("- "+d+"："+names[d] for d in dids)+"\n"
    (OUT/"coverage_matrix.md").write_text(matrix)
    (OUT/"report.md").write_text(text)
    assert sha(MASTER)==hashes[MASTER]
    dump(OUT/"verification.json",dict(passed=True,rows=880,methods=40,datasets=22,categories=dict(counts),
        full_coverage_methods=30,direct_evaluated=618,ordinary_zero_evaluated=124,encoding_degenerate=8,
        formal_new_results=0,unique_pairs=True,all_method_rows_22=True,D03_all_records_fields_matched=True,
        frozen_master_unchanged=True,limitations=["No new embedding/detection","Candidate compatibility unvalidated"],
        outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!="verification.json"}))
    print(json.dumps(dict(categories=dict(counts),D03_windows=windows,report=str(OUT/"report.md")),ensure_ascii=False))
if __name__=="__main__":main()
