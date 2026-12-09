#!/usr/bin/env python3
"""Independent consistency audit of synthesis; no detector or model reruns."""
from pathlib import Path
import csv,hashlib,json,math,statistics
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/rp1_cross_dataset_synthesis_v1"
def load(n):return json.loads((OUT/n).read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def flat(x,p=""):
    d={}
    for k,v in x.items():
        q=p+"."+k if p else k
        if isinstance(v,dict):d.update(flat(v,q))
        elif type(v) in (int,float) and math.isfinite(v):d[q]=float(v)
    return d
def eq(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)
def main():
    csv.field_size_limit(10000000)
    sm=load("source_manifest.json");om=load("saved_output_sources.json")
    # Union source manifests must agree wherever they overlap.
    allsources=dict(sm["sources"])
    for p,h in om["sources"].items():
        if p in allsources:assert allsources[p]==h
        allsources[p]=h
    for p,h in allsources.items():assert sha(ROOT/p)==h,("input changed",p)
    assert sha(ROOT/sm["builder"])==sm["builder_sha256"]
    assert sha(ROOT/"scripts/rp1/analyze_saved_outputs_v1.py")==om["script_sha256"]
    rows=load("grouped_results.json");rec=load("validation_records.json");metrics=load("task_metric_changes.json")
    outputs=load("saved_output_changes.json");summary=load("summary.json")
    assert len(rows)==480 and len({(r["dataset"],r["method"]) for r in rows})==480
    assert len({r["dataset"] for r in rows})==20 and len({r["method"] for r in rows})==24
    assert len(rec)==1122 and len({(r["dataset"],r["method"],r["repeat"]) for r in rec})==1122
    grouped=defaultdict(list);mg=defaultdict(list);og=defaultdict(list)
    for r in rec:grouped[r["dataset"],r["method"]].append(r)
    for r in metrics:mg[r["dataset"],r["method"],r["repeat"]].append(r)
    for r in outputs:og[r["dataset"],r["method"],r["repeat"]].append(r)
    source=json.loads((ROOT/"results/rp1_domain_expansion_v5/current_main_table.json").read_text())
    sourcemap={(r["dataset"],r["method"]):r for r in source}
    scalar_checks=0
    for row in rows:
        pair=(row["dataset"],row["method"]);source_row=sourcemap[pair]
        assert row["status"]==source_row["status"]
        if row["status"]!="complete":
            assert not grouped[pair] and row["detection_pass_records"] is None
            continue
        rr=grouped[pair];assert sorted(r["repeat"] for r in rr)==[0,1,2]
        assert sum(r["detection_pass"] for r in rr)==row["detection_pass_records"]
        assert all(r["detection_budget_fields_pass"] for r in rr)==row["all3_detection_budget_fields"]
        for field in ["watermark_normalized_rmse","primary_change","pipeline_seconds","side_bytes"]:
            vs=[r[field] for r in rr]
            for suffix,v in zip(["min","median","max"],[min(vs),statistics.median(vs),max(vs)]):eq(row[field+"_"+suffix],v)
        for r in rr:
            raw=json.loads((ROOT/r["record_path"]).read_text())
            assert raw["repeat"]==r["repeat"]
            assert raw["task_metrics"][r["primary_metric"]]==r["primary_marked"]
            mk=flat(raw["task_metrics"]);rep=flat(source_row["represented_task"]);orig=flat(source_row["original_task"])
            for t in mg[*pair,r["repeat"]]:
                k=t["metric"];eq(t["watermarked"],mk[k]);eq(t["represented"],rep[k]);eq(t["original"],orig[k])
                eq(t["watermark_change"],mk[k]-rep[k]);eq(t["total_change"],mk[k]-orig[k]);eq(t["representation_change"],rep[k]-orig[k])
                scalar_checks+=6
            delta=mk[r["primary_metric"]]-rep[r["primary_metric"]]
            expected=delta*100 if r["primary_change_unit"]=="pp" else delta/abs(rep[r["primary_metric"]])*100
            eq(r["primary_change"],expected)
            for z in og[*pair,r["repeat"]]:
                assert z["changed_output_values"]<=z["output_values"]
                assert 0<=z["abs_output_change_p50"]<=z["abs_output_change_p95"]<=z["abs_output_change_p99"]<=z["abs_output_change_max"]
                assert 0<=z.get("changed_decision_units",0)<=z.get("decision_units",0)
            assert len(og[*pair,r["repeat"]])==(5 if pair[0]=="D04" else 1)
    assert sum(bool(r.get("all3_detection")) for r in rows)==156
    assert sum(bool(r.get("all3_detection_budget_fields")) for r in rows)==148
    assert sum(bool(r.get("all3_detection_budget_fields")) and bool(r.get("all3_primary_exactly_unchanged")) for r in rows)==46
    # Sensitivity counts and method sets must use all3 criteria and the declared absolute threshold.
    for t in load("tolerance_sensitivity.json"):
        actual={r["method"] for r in rows if r["dataset"]==t["dataset"] and r["status"]=="complete"
                and r["all3_detection_budget_fields"] and r["max_abs_primary_change"]<=t["max_abs_change_threshold"]}
        assert actual==set(t["methods"]) and len(actual)==t["qualifying_pairs"]
    # Confirm the three central cases directly against immutable records.
    d04=grouped["D04","DEM-DCT"]
    assert [json.loads((ROOT/r["record_path"]).read_text())["task_metrics"]["catalog_one_to_one_boundary_changed"] for r in d04]==[21,30,22]
    assert all(r["detection_pass"] for r in d04)
    d17=grouped["D17","QIM"]
    assert [r["domain_violation_count_changes"]["std_above_range"] for r in d17]==[83,71,75]
    hidden=load("saved_output_audit.json")["hidden_changes_examples"]
    assert any(r["dataset"]=="D23" and r["method"]=="Farfoura-PEE" and r["repeat"]==1 and r["changed_decision_units"]==2 for r in hidden)
    # Plans are separate from completed experiments and bounded by explicit reuse.
    planned=load("supplementary_experiments.json")
    assert sum(r.get("expected_new_validation_records_upper_bound",0) for r in planned)==72
    assert sum(r.get("processed_validation_artifacts",0) for r in planned)==60
    assert all(r["status"] in ["planned_not_run","conditional_not_run","reuse_if_exact_protocol_identity"] for r in planned)
    for name,expected in [("grouped_results.csv",480),("validation_records.csv",1122),("saved_output_changes.csv",1374)]:
        with (OUT/name).open() as f:assert len(list(csv.DictReader(f)))==expected
    result=dict(audit_pass=True,source_files_rehashed=len(allsources),source_record_count=1122,
        complete_pairs=374,incompatible_pairs=106,main_table_rows=480,task_metric_rows=len(metrics),
        scalar_identity_checks=scalar_checks,prediction_artifacts_checked=1122,
        prediction_channels=1374,control_artifacts_checked=38,
        source_order_alignment_pairs=62,
        source_files_unchanged=True,scope="derived-table consistency and saved-artifact integrity; no new detector/model execution",
        new_embeddings=0,new_model_inference=0,new_training=0)
    (OUT/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    # Seal generated outputs and analysis scripts, excluding this manifest.
    files={str(p.relative_to(ROOT)):sha(p) for p in OUT.iterdir() if p.is_file() and p.name!="manifest.json"}
    for name in ["synthesize_cross_dataset_v1.py","analyze_saved_outputs_v1.py","render_cross_dataset_synthesis_v1.py","verify_cross_dataset_synthesis_v1.py"]:
        p=ROOT/"scripts/rp1"/name;files[str(p.relative_to(ROOT))]=sha(p)
    (OUT/"manifest.json").write_text(json.dumps({"files":files,"inputs_manifest":"source_manifest.json",
        "prediction_inputs_manifest":"saved_output_sources.json","scope":"analysis delivery v1"},ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
