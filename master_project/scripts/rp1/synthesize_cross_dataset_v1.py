#!/usr/bin/env python3
"""Read-only synthesis of the frozen v5 panel. No embedding, training or thresholds."""
from pathlib import Path
import argparse, csv, hashlib, json, math, statistics
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/rp1_domain_expansion_v5"
OUT = ROOT / "reports/rp1_cross_dataset_synthesis_v1"
PRIMARY = {
"D01":("accuracy","classification","pp"),"D03":("rmse","regression","relative_pct"),
"D04":("mhw_membership_changed_fraction","event","pp"),"D07":("rmse","reconstruction","relative_pct"),
"D08":("rmse","regression","relative_pct"),"D09":("rmse","forecast","relative_pct"),
"D10":("rmse","forecast","relative_pct"),"D11":("accuracy","classification","pp"),
"D12":("accuracy","classification","pp"),"D13":("rmse","regression","relative_pct"),
"D14":("accuracy","classification","pp"),"D15":("accuracy","classification","pp"),
"D16":("rmse_Wh","forecast","relative_pct"),"D17":("rmse","regression","relative_pct"),
"D18":("rmse_K","forecast","relative_pct"),"D19":("rmse_mm_day","forecast","relative_pct"),
"D20":("macro_auroc","multilabel","pp"),"D21":("accuracy","classification","pp"),
"D22":("accuracy","classification","pp"),"D23":("accuracy","classification","pp")}
COMPARISON = {
"Medical-CP":"training-label-informed; original-equivalent side information",
"Ontology-guided":"declared-relation-informed; side information",
"Energy-frequency-NN":"secret-key + shared trained decoder",
"Physics-aware":"public shared trained decoder; one fixed message",
"ST-Mark":"public coordinate/feature reference; no secret ownership key",
"DEM-DCT":"original numerical input required",
"TabularMark":"original numerical input required",
}
inputs = {}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    p=Path(p); p=p if p.is_absolute() else ROOT/p
    inputs[str(p.relative_to(ROOT))]=sha(p)
    return json.loads(p.read_text())
def write_json(name,obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def write_csv(name,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def flatten(d,prefix=""):
    for k,v in d.items():
        key=f"{prefix}.{k}" if prefix else k
        if isinstance(v,dict): yield from flatten(v,key)
        elif type(v) in (int,float) and math.isfinite(v):yield key,float(v)
def diagnostic_summary(value):
    if isinstance(value, list):
        if len(value)>16:return {"omitted_array_length":len(value),"full_value":"source record diagnostics"}
        return [diagnostic_summary(x) for x in value]
    if isinstance(value, dict):
        if len(value)>50:return {"omitted_mapping_length":len(value),"full_value":"source record diagnostics"}
        return {k:diagnostic_summary(v) for k,v in value.items()}
    return value
def rng(v):
    v=[x for x in v if x is not None and math.isfinite(x)]
    return (min(v),statistics.median(v),max(v)) if v else (None,None,None)
def put_range(obj,name,values):
    for suffix,v in zip(("min","median","max"),rng(values)):obj[name+"_"+suffix]=v
def condition(method):
    return {"ST-Mark":"alternative_public_reference","Physics-aware":"public_fixed_message_separation"}.get(method,"conditional_wrong_key")
def access(row):
    return COMPARISON.get(row["method"],"original required" if row.get("original_required") else "secret-key + method-specific side information")
def effect(value,baseline,unit):
    if unit=="pp":return 100*(value-baseline)
    return 100*(value-baseline)/abs(baseline) if baseline else None
def format_num(x):return "NA" if x is None else f"{x:.6g}"
def format_range(r,key):return f"{format_num(r.get(key+'_min'))}…{format_num(r.get(key+'_max'))}"
def verify_close(a,b,label):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(label,a,b)

def build():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read(SOURCE/"current_main_table.json")
    expected=read(SOURCE/"summary.json")
    corrections=read(SOURCE/"metadata_corrections.json")
    v5exposure=read(SOURCE/"review/exposure.json")
    exposure_map={(x["dataset"],x["method"],int(x["repeat"])):x for x in v5exposure}
    d16=read(ROOT/"results/rp1_scientific_expansion_v3/review/D16_constraint_attribution.json")
    for x in d16["rows"]:
        exposure_map["D16",x["method"],int(x["repeat"])]=dict(
          raw_field_violations=x["raw_violations"],represented_field_violations=x["represented_violations"],
          watermarked_field_violations=x["watermarked_violations"],
          watermark_added_field_violations=x["watermark_added_vs_represented"])
    with (SOURCE/"dataset_coverage.csv").open() as f: names={r["dataset"]:r["name"] for r in csv.DictReader(f)}
    inputs[str((SOURCE/"dataset_coverage.csv").relative_to(ROOT))]=sha(SOURCE/"dataset_coverage.csv")
    main=[];records=[];metrics=[];mismatch=[];allgroups=defaultdict(list);trainrows=[]
    for row in sorted(rows,key=lambda r:(r["dataset"],condition(r["method"]),(r.get("capability") or {}).get("function",""),access(r),r["method"])):
        did,method=row["dataset"],row["method"]
        metric,kind,unit=PRIMARY[did]
        protocol_path=row.get("protocol_path","configs/rp1/numerical_methods_v2/protocol.json")
        cfg=read(protocol_path)
        if "datasets" in cfg: cfg=next(x for x in cfg["datasets"] if x["id"]==did)
        # New v5 metadata describes unchanged scoring input/task, but row's own controls remain authoritative.
        info=read(ROOT/"configs/rp1/domain_expansion_v5"/(did+".json"))
        mdpath=next(p for p in info["files"] if p.endswith("metadata.json"))
        md=read(mdpath)
        cap=row.get("capability") or {}
        base={"dataset":did,"dataset_name":names[did],"method":method,"status":row["status"],
              "protocol":row["protocol"],"method_identity":cap.get("identity"),"literature_id":cap.get("literature_id"),
              "detection_condition":condition(method),"function":cap.get("function"),
              "nominal_message_bits":row.get("information_bits"),
              "selectable_message_bits":0 if method=="Physics-aware" else row.get("information_bits"),
              "information_access":access(row),"original_required_flag":row.get("original_required"),
              "effective_original_equivalent":method=="Medical-CP" or bool(row.get("original_required")),
              "parameters_json":row.get("method_parameters"),"protocol_path":protocol_path,
              "metadata_path":mdpath,"primary_metric":metric,"task_kind":kind,"primary_change_unit":unit,
              "task_scope":md.get("task",md.get("task_scenario",md.get("task_kind",""))),
              "incompatibility_reason":row.get("reason",""),"validation_records":row["validation_records"],
              "task_requirement_judgment":"not assigned; no operational tolerance",
              "cost_comparability":"logged full pipeline; not isolated embed/detect latency; hardware/parallelism differ",
              "normalized_rmse_scope":"sqrt(mean(((marked-represented)/train_SD)^2)) over allowed support, not all task scoring inputs"}
        if row["status"]!="complete":
            base["detection_pass_records"]=None;base["all3_detection"]=None;base["all3_detection_budget_fields"]=None
            main.append(base);continue
        source_paths=[p for p in row["records_paths"] if "/validation/" in p]
        paths=sorted(source_paths)
        if paths!=source_paths: mismatch.append(dict(dataset=did,method=method,source_order=source_paths,analysis_order=paths,reason="legacy arrays follow stored path order; bind by record repeat rather than array position"))
        assert len(paths)==3,(did,method)
        orig=dict(flatten(row["original_task"]));rep=dict(flatten(row["represented_task"]))
        assert metric in rep and metric in orig
        base.update(original_primary=orig[metric],represented_primary=rep[metric],
                    representation_primary_change=effect(rep[metric],orig[metric],unit))
        val=[]
        for p in paths:
            rec=read(p);assert (rec["dataset"],rec["method"],rec["phase"])==(did,method,"validation")
            i=rec["repeat"];det=rec["detection_validation"];pos=rec.get("positive",{})
            t=dict(flatten(rec["task_metrics"]))
            # Exact scalar reconciliation between execution and consolidated table.
            source_i=source_paths.index(p)
            listed=dict(flatten(row["task_metrics"][source_i]))
            assert t==listed,(did,method,i,"task summary drift")
            verify_close(rec["watermark_normalized_rmse"],row["watermark_normalized_rmse"][source_i],(did,method,i,"distortion"))
            passed=bool(det.get("presence_separation_pass",False) if method=="Physics-aware" else det.get("detection_checks_pass",False))
            jointly=passed and bool(rec["budget_pass"]) and bool(rec["field_constraints_pass"])
            phase_cfg=cfg["phases"]["validation"]
            diagnostics=rec.get("diagnostics",{})
            domain=rec.get("task_constraints",{})
            control_domain=phase_cfg.get("represented_task_constraints",{})
            exposure=next((x for x in row.get("review_exposure",[]) if int(x["repeat"])==i),{})
            relation_keys=("nonnegative_violations","std_above_range","dewpoint_above_temperature","tmin_above_tmax","negative_expression_count")
            relation_marked={k:domain[k] for k in relation_keys if k in domain}
            relation_base={k:control_domain[k] for k in relation_keys if k in control_domain}
            if "represented_std_above_range" in exposure:
                relation_base["std_above_range"]=int(exposure["represented_std_above_range"])
            relation_delta={k:v-relation_base[k] for k,v in relation_marked.items() if k in relation_base}
            recout={
              "dataset":did,"method":method,"protocol":row["protocol"],"repeat":i,
              "detection_condition":condition(method),"detection_pass":passed,
              "positive_accepted":det.get("positive_accepted"),"clean_accepted":det.get("unmarked_correct_key_accepted"),
              "conditional_rate_supported":None if method=="Physics-aware" else det.get("conditional_rate_supported"),
              "false_families":det.get("false_families"),"negative_families":det.get("families"),
              "conditional_rate_upper":det.get("conditional_rate_upper"),"threshold":det.get("threshold"),
              "positive_score":pos.get("score"),"positive_valid":pos.get("valid"),
              "message_ber":pos.get("message_ber"),"payload_match":pos.get("payload_match"),
              "erased_bits":pos.get("erased_bits"),
              "budget_pass":rec["budget_pass"],"field_constraints_pass":rec["field_constraints_pass"],
              "detection_budget_fields_pass":jointly,
              "watermark_normalized_rmse":rec["watermark_normalized_rmse"],
              "total_normalized_rmse":rec.get("total_normalized_rmse"),
              "representation_normalized_rmse":phase_cfg.get("representation_normalized_rmse"),
              "changed_scalar_cells":rec.get("changed_scalar_cells"),
              "support_cells":rec.get("support_cells"),"phase_cells":rec.get("phase_cells"),
              "support_samples":rec.get("support_samples",phase_cfg.get("support_samples")),
              "phase_eligible_samples":phase_cfg.get("phase_eligible_samples"),
              "changed_input_samples":rec.get("changed_input_samples"),
              "task_scored_samples":t.get("n",t.get("samples")),
              "max_tick_change":rec.get("max_tick_change"),
              "side_bytes":rec.get("side_bytes"),"pipeline_seconds":rec.get("seconds"),
              "raw_field_violations":row.get("raw_field_violations",phase_cfg.get("raw_field_violations")),
              "represented_field_violations":row.get("represented_field_violations",phase_cfg.get("represented_field_violations")),
              "primary_metric":metric,"primary_marked":t[metric],"primary_represented":rep[metric],"primary_original":orig[metric],
              "primary_change":effect(t[metric],rep[metric],unit),
              "primary_total_change":effect(t[metric],orig[metric],unit),
              "primary_change_unit":unit,"record_path":p,"record_sha256":inputs[p],
              "diagnostics_json":diagnostic_summary(diagnostics),"full_diagnostics_reference":p,"domain_diagnostics_json":domain,
              "domain_violation_counts":relation_marked,"represented_domain_violation_counts":relation_base,
              "domain_violation_count_changes":relation_delta,
              "known_new_domain_violations":sum(max(0,v) for v in relation_delta.values()),
              "relation_baseline_complete":bool(relation_marked) and set(relation_marked)<=set(relation_base),
              "registered_relation_diagnostics_available":bool(relation_marked),
              "prior_review_exposure":exposure,
            }
            n=recout["support_cells"]
            recout["changed_fraction_allowed_support"]=recout["changed_scalar_cells"]/n if n else None
            recout["allowed_support_fraction_phase_values"]=n/recout["phase_cells"] if n and recout["phase_cells"] else None
            # Phase values may include ineligible times; do not call this scoring coverage.
            flags=[]
            if not passed:
                if not det.get("positive_accepted",False):flags.append("positive_not_accepted")
                if det.get("unmarked_correct_key_accepted"):flags.append("unmarked_control_accepted")
                if method!="Physics-aware" and not det.get("conditional_rate_supported",False):flags.append("conditional_false_rate_not_supported")
                if pos.get("valid") is False:flags.append("decoder_invalid")
                if pos.get("payload_match") is False:flags.append("payload_not_exact")
                if pos.get("erased_bits",0):flags.append("message_erasures")
            if not rec["budget_pass"]:flags.append("budget_violation")
            if not rec["field_constraints_pass"]:flags.append("field_constraint_violation")
            if recout["changed_scalar_cells"]==0:flags.append("no_saved_numerical_change")
            recout["observed_failure_flags"]=";".join(flags)
            attribution=exposure_map.get((did,method,i),{})
            for k in ["raw_field_violations","represented_field_violations","watermarked_field_violations","watermark_added_field_violations"]:
                if k in attribution:recout[k]=attribution[k]
            records.append(recout);val.append(recout)
            for k,v in t.items():
                if k not in rep or k not in orig:continue
                metrics.append({"dataset":did,"method":method,"protocol":row["protocol"],"repeat":i,"metric":k,
                  "original":orig[k],"represented":rep[k],"watermarked":v,
                  "representation_change":rep[k]-orig[k],"watermark_change":v-rep[k],"total_change":v-orig[k],
                  "record_path":p})
        assert [x["repeat"] for x in val]==[0,1,2]
        assert sum(x["detection_pass"] for x in val)==row.get("presence_separation_pass",0) if method=="Physics-aware" else sum(x["detection_pass"] for x in val)==row["detection_pass"]
        for key,source_key in [("field_constraints_pass","field_constraints_pass"),("budget_pass","budget_pass")]:
            assert sum(x[key] for x in val)==row[source_key]
        base["detection_pass_records"]=sum(x["detection_pass"] for x in val)
        base["field_constraints_pass_records"]=sum(x["field_constraints_pass"] for x in val)
        base["budget_pass_records"]=sum(x["budget_pass"] for x in val)
        base["joint_pass_records"]=sum(x["detection_budget_fields_pass"] for x in val)
        base["all3_detection"]=base["detection_pass_records"]==3
        base["all3_detection_budget_fields"]=base["joint_pass_records"]==3
        base["all3_primary_exactly_unchanged"]=all(x["primary_marked"]==x["primary_represented"] for x in val)
        base["max_abs_primary_change"]=max(abs(x["primary_change"]) for x in val)
        base["changed_scalar_task_metrics"]=sorted({x["metric"] for x in metrics if x["dataset"]==did and x["method"]==method and x["watermark_change"]!=0})
        base["failure_flags"]=sorted({f for v in val for f in v["observed_failure_flags"].split(";") if f})
        for name in ["watermark_normalized_rmse","total_normalized_rmse","primary_change","primary_total_change",
                     "pipeline_seconds","side_bytes","changed_scalar_cells","changed_fraction_allowed_support",
                     "allowed_support_fraction_phase_values","message_ber","conditional_rate_upper","max_tick_change"]:
            put_range(base,name,[v.get(name) for v in val])
        for name in ["support_cells","phase_cells","support_samples","phase_eligible_samples","task_scored_samples","represented_field_violations","raw_field_violations"]:
            base[name]=val[0].get(name)
        base["record_paths"]=paths
        added=[v.get("watermark_added_field_violations") for v in val]
        base["field_violation_attribution_available"]=all(v is not None for v in added)
        base["max_known_added_field_violations"]=max((v for v in added if v is not None),default=None)
        base["domain_violation_counts_by_repeat"]=[v["domain_violation_counts"] for v in val]
        base["domain_violation_changes_by_repeat"]=[v["domain_violation_count_changes"] for v in val]
        base["max_known_new_domain_violations"]=max(v["known_new_domain_violations"] for v in val)
        base["domain_baseline_complete"]=all(v["relation_baseline_complete"] for v in val)
        base["registered_relation_diagnostics_available"]=all(v["registered_relation_diagnostics_available"] for v in val)
        base["constraint_scope"]="field/budget checks and separately registered domain diagnostics; unknown relation baselines are not passes"
        train_summary=SOURCE/"training"/did/method/"summary.json"
        if train_summary.exists():
            tr=read(train_summary)
            base["training_seconds"]=tr.get("elapsed_seconds")
            base["training_device"]=tr.get("GPU")
            base["training_initializations"]=1
            base["shared_checkpoint_bytes"]=(train_summary.parent/"checkpoint.pt").stat().st_size
            trainrows.append({"dataset":did,"method":method,**tr,"summary_path":str(train_summary.relative_to(ROOT))})
        else:
            base["training_seconds"]=None;base["training_device"]=None;base["training_initializations"]=None
            base["shared_checkpoint_bytes"]=None
        base["cost_exclusions"]="external offline training and original reference storage excluded; per-run preparation may be included; side_bytes excludes external original/model assets"
        main.append(base)
    assert len(main)==480 and len(records)==1122
    completed=[x for x in main if x["status"]=="complete"]
    ds=[]
    for did in PRIMARY:
        group=[x for x in completed if x["dataset"]==did]
        ds.append({"dataset":did,"dataset_name":names[did],"complete":len(group),
          "incompatible":24-len(group),
          "all3_detection":sum(x["all3_detection"] for x in group),
          "all3_detection_budget_fields":sum(x["all3_detection_budget_fields"] for x in group),
          "all3_joint_and_primary_unchanged":sum(x["all3_detection_budget_fields"] and x["all3_primary_exactly_unchanged"] for x in group),
          "all3_joint_primary_unchanged_methods":[x["method"] for x in group if x["all3_detection_budget_fields"] and x["all3_primary_exactly_unchanged"]],
          "primary_metric":PRIMARY[did][0],"primary_unit":PRIMARY[did][2]})
    sensitivity=[]
    for did in PRIMARY:
        group=[x for x in completed if x["dataset"]==did]
        for tol in [0,0.01,0.1,1]:
            matches=[x for x in group if x["all3_detection_budget_fields"] and x["max_abs_primary_change"]<=tol]
            sensitivity.append({"dataset":did,"primary_metric":PRIMARY[did][0],"unit":PRIMARY[did][2],"max_abs_change_threshold":tol,
                "complete_pairs":len(group),"all3_joint_pairs":sum(x["all3_detection_budget_fields"] for x in group),
                "qualifying_pairs":len(matches),"methods":[x["method"] for x in matches],
                "interpretation":"descriptive sensitivity grid, not domain acceptability; primary metric only"})
    groups=[]
    for x in completed:
        key=(x["protocol"],x["detection_condition"],x["function"],x["selectable_message_bits"],x["information_access"])
        allgroups[key].append(x)
    for key,g in allgroups.items():
        groups.append(dict(zip(["protocol","detection_condition","function","selectable_message_bits","information_access"],key),
           complete_pairs=len(g),validation_records=3*len(g),all3_detection=sum(x["all3_detection"] for x in g),
           all3_joint=sum(x["all3_detection_budget_fields"] for x in g),
           methods=sorted({x["method"] for x in g}),datasets=sorted({x["dataset"] for x in g})))
    failure_counts=Counter(f for r in records for f in r["observed_failure_flags"].split(";") if f)
    summary={"datasets":len(ds),"methods":24,"registered_pairs":len(main),"complete_pairs":len(completed),
             "incompatible_pairs":len(main)-len(completed),"validation_records":len(records),
             "detection_pass_records":sum(r["detection_pass"] for r in records),
             "all3_detection_pairs":sum(x["all3_detection"] for x in completed),
             "all3_joint_pairs":sum(x["all3_detection_budget_fields"] for x in completed),
             "all3_joint_primary_unchanged_pairs":sum(x["all3_detection_budget_fields"] and x["all3_primary_exactly_unchanged"] for x in completed),
             "zero_saved_change_records":sum(r["changed_scalar_cells"]==0 for r in records),
             "failure_flags_nonexclusive":dict(failure_counts),
             "incompatibility_reasons":dict(Counter(r["reason"] for r in rows if r["status"]!="complete")),
             "record_reconciliation":"all1122 validation task scalars/distortions and per-pair detection/constraint/budget counts matched source panel",
             "pairs_with_known_added_domain_violations":sum(x["max_known_new_domain_violations"]>0 for x in completed),
             "new_embeddings":0,"new_training_runs":0,"statistics":"descriptive; 3 repeats not population stability; no hypothesis tests or inferred usability"}
    assert summary["detection_pass_records"]==expected["detection_pass_records"]
    for file,data in [("grouped_main_table",main),("validation_records",records),("task_metric_changes",metrics),
                      ("dataset_summary",ds),("comparison_groups",groups),("tolerance_sensitivity",sensitivity),("training_costs",trainrows)]:
        write_json(file+".json",data);write_csv(file+".csv",data)
    summary["source_order_alignment_pairs"]=len(mismatch)
    write_json("source_order_alignment.json",mismatch)
    write_json("summary.json",summary)
    write_json("source_manifest.json",{"sources":inputs,"builder":str(Path(__file__).relative_to(ROOT)),"builder_sha256":sha(Path(__file__))})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":build()
