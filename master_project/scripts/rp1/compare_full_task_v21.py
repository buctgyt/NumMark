#!/usr/bin/env python3
"""Read-only linkage of historical comparisons and v21 fixed-task results."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="2"
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import full_task_extension_v21 as v
g=v.g; ROOT=g.ROOT; OUT=v.OUT
V19=ROOT/"results/rp1_temporal_pod_diagnostics_v19"
V14=ROOT/"results/rp1_boundary_validation_v14"
V17=ROOT/"results/rp1_generation_controls_v17/benchmark"
def rows(path):return list(csv.DictReader(path.open()))
def yes(x):return x is True or x=="True"
def num(x,default=0.):return float(x) if x not in ("",None) else default
def write(path,rr):v.write_csv(path,rr)
def pod():
    v.verify_source()
    rep=dict(np.load(g.core.POD/"representation.npz"));model=dict(np.load(g.core.POD/"reconstruction_model.npz"))
    masks=dict(np.load(g.core.POD/"missing_masks.npz"));rank=int(model["rank"])
    u=rep["U_area_weighted"][:,:rank];weights=rep["weights"];basis=(u/np.sqrt(weights)[:,None]).T
    catalog=v.read(V19/"pod_supports.json");supports=dict(np.load(V19/"pod_supports.npz"))
    scored=[];weekly=[];audits=[]
    for dataset in v.DATASETS:
        s=g.load_state(dataset);truth=s["q"].T.astype(float)*s["scale"];clim=rep["climatology_C"][s["iso_weeks"]-1]
        trials=[v.read(p) for p in sorted((OUT/"runs"/dataset).glob("*/r*/metrics.json"))]
        for maskname in ("random_20pct_seed11","random_20pct_seed23","block_nino34"):
            hidden=masks[maskname];obs=np.flatnonzero(~hidden);uo=u[obs];gram=uo.T@uo
            matrix=gram+float(model["relative_penalty"])*np.trace(gram)/rank*np.eye(rank)
            oc=np.linalg.solve(matrix,((truth[:,obs]-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
            original=oc@basis+clim
            for r in trials:
                path=OUT/"reconstruction"/dataset/("pod_"+maskname)/f"{r['point']}_r{r['repeat']:03d}"
                old=v.read(path.with_suffix(".json"));assert v.sha(path.with_suffix(".npz"))==old["coefficients_sha256"]
                coef=np.load(path.with_suffix(".npz"))["coefficients"]
                y=g.base.load_candidate(OUT/"runs"/dataset/r["point"]/f"r{r['repeat']:03d}",s["q"]).T.astype(float)*s["scale"]
                fresh=np.linalg.solve(matrix,((y[:,obs]-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
                np.testing.assert_allclose(coef,fresh,rtol=0,atol=2e-12)
                pred=coef@basis+clim
                legacy,_=g.base.metrics(pred,original,truth,hidden,weights,s["ref"]["coordinates"])
                for k,val in legacy.items():np.testing.assert_allclose(val,old["metrics"][k],rtol=1e-9,atol=2e-12)
                audits.append(dict(dataset=dataset,point=r["point"],repeat=r["repeat"],model=maskname,
                                   coefficients_max_abs=float(abs(coef-fresh).max())))
                for e in catalog:
                    if maskname not in e["models"]:continue
                    ix=supports[e["support"]+"_indices"];w=supports[e["support"]+"_weights"]
                    d=pred[:,ix]-original[:,ix];err=original[:,ix]-truth[:,ix]
                    om=d*d@w;cross=2*(err*d@w);bm=err*err@w;cm=(err+d)**2@w
                    np.testing.assert_allclose(cm-bm,om+cross,rtol=1e-7,atol=2e-12)
                    head=dict(dataset=dataset,point=r["point"],method=r["method"],repeat=r["repeat"],model=maskname,
                        support=e["support"],cells=len(ix),role=e["role"],detected=r["detected"],
                        observed_gate=r["observed_gate"],observed_modified_values=int(np.count_nonzero(y[:,obs]-truth[:,obs])),
                        source_result=str(path.with_suffix(".json").relative_to(ROOT)),batch="v21")
                    scored.append(dict(**head,output_RMS_C=float(np.sqrt(om.mean())),output_max_C=float(abs(d).max()),
                        original_RMSE_C=float(np.sqrt(bm.mean())),candidate_RMSE_C=float(np.sqrt(cm.mean())),
                        task_RMSE_change_C=float(np.sqrt(cm.mean())-np.sqrt(bm.mean())),output_MSE_C2=float(om.mean()),
                        error_alignment_cross_C2=float(cross.mean()),task_MSE_change_C2=float(cm.mean()-bm.mean())))
                    for j,date in enumerate(s["dates"]):
                        weekly.append(dict(**head,date=str(date),output_RMS_C=float(np.sqrt(om[j])),
                            task_RMSE_change_C=float(np.sqrt(cm[j])-np.sqrt(bm[j]))))
            print("Common POD",dataset,maskname,flush=True)
    assert len(scored)==810 and len(audits)==162
    write(OUT/"pod/scores.csv",scored);write(OUT/"pod/weekly_scores.csv",weekly);write(OUT/"pod/replay_audit.csv",audits)
    v.dump(OUT/"pod/verification.json",dict(status="PASS",products=54,models=162,scores=810,
        coefficient_replay=True,original_metric_replay=True,error_decomposition_checked=True,
        support_source_sha256=v.sha(V19/"pod_supports.npz")))
def normalize():
    old=rows(V14/"all_trials.csv")
    # This file includes v13 and v14 and the subsequent uncertainty review.
    conditions={(r["batch"],r["dataset"],r["point"]):r for r in rows(V17/"comparison_conditions.csv")}
    normalized=[]
    for r0 in old:
        r=dict(r0);c=conditions[(r["batch"],r["dataset"],r["point"])]
        for k in ("comparison_group","Original_required","Original_equivalent_side","label_informed","message_mode","information_bits","coded_bits"):
            r[k]=c[k]
        r["identity_detection_checks_passed"]=yes(r["detected"]) and not yes(r["correct_Original_accept"]) and not num(r["null_accepted"])
        r["original_required"]=c["Original_required"];r["original_reference_bytes"]=r.get("Original_native_bytes","")
        r["source_batch"]=r["batch"];r["declared_setting"]=r["point"]
        r["source_result"]=r["artifact_path"]+"/metrics.json"
        normalized.append(r)
    for r0 in rows(v.v20.OUT/"use_comparison.csv")+rows(OUT/"all_trials.csv"):
        if not yes(r0["is_baseline"]):continue
        r=dict(r0);daily=r["dataset"].startswith("daily")
        r["branch"]="daily" if daily else "weekly";r["source_batch"]="v20" if daily else "v21";r["batch"]=r["source_batch"]
        r["point"]=("dem_" if r["method"]==v.DEM else "near_")+r["budget"]
        r["declared_setting"]=r["budget"]
        r["comparison_group"]="16位消息／需要Original" if r["method"]==v.DEM else "存在性／无需Original"
        r["Original_required"]=r["original_required"];r["Original_equivalent_side"]=False
        r["label_informed"]=False;r["message_mode"]="decoded_message" if r["method"]==v.DEM else "presence"
        r["coded_bits"]=r["information_bits"];r["label_access_stage"]="none"
        r["negative_control_kind"]="Original + wrong key + wrong one-bit claim (DEM); rolled reference separate"
        r["shared_model_bytes"]=0;r["embedding_fit_bytes"]=0
        r["Original_native_bytes"]=r["original_reference_bytes"]
        r["observed_gate"]=yes(r["identity_detection_checks_passed"]) and yes(r["input_constraints_met"])
        r["constraint_status"]="not_met" if num(r["invalid_range"])+num(r["uncertainty_violations"]) else "insufficient" if num(r["missing_uncertainty_modified"]) else "met"
        r["source_result"]=str(((v.v20.OUT if daily else OUT)/"runs"/r["dataset"]/r["point"]/f"r{int(r['repeat']):03d}"/"metrics.json").relative_to(ROOT))
        normalized.append(r)
    for r in normalized:
        for b in g.BUDGETS:
            met=num(r["input_RMS_C"])<=b["rms_C"]+1e-12 and num(r["input_max_C"])<=b["max_C"]+1e-12
            r[b["id"]+"_met"]=met
            r[b["id"]+"_identity_input_joint"]=met and yes(r["observed_gate"])
    assert len({r["method"] for r in normalized})==25
    write(OUT/"all25_trials.csv",normalized)
    return normalized
def summarize():
    trials=normalize();lookup={(r["dataset"],r["point"],int(r["repeat"]),r["source_batch"]):r for r in trials}
    recon=[]
    for root,batch in [(g.OUT,"v13"),(V14,"v14"),(OUT,"v21")]:
        for p in sorted((root/"reconstruction").glob("*/metrics.csv")):
            for a in rows(p):
                r=lookup[(a["dataset"],a["point"],int(a["repeat"]),batch)]
                a["historical_observed_gate"]=a["observed_gate"];a["observed_gate"]=r["observed_gate"]
                for k in ("source_batch","comparison_group","information_bits","side_bytes","original_reference_bytes","Original_required","Original_equivalent_side","label_informed"):
                    a[k]=r[k]
                a["source_result"]=str((p.parent/a["condition"]/(a["point"]+f"_r{int(a['repeat']):03d}.json")).relative_to(ROOT))
                for b in g.BUDGETS:
                    a[b["id"]+"_met"]=r[b["id"]+"_met"]
                    a[b["id"]+"_identity_input_joint"]=r[b["id"]+"_identity_input_joint"]
                recon.append(a)
    assert len(recon)==1228,(len(recon))
    write(OUT/"all25_reconstruction.csv",recon)
    shared=[]
    for p,batch in [(V19/"pod/scores.csv","historical"),(OUT/"pod/scores.csv","v21")]:
        for a in rows(p):
            batch0=batch if batch=="v21" else "v13" if a["dataset"]=="weekly_2022" else "v14"
            r=lookup[(a["dataset"],a["point"],int(a["repeat"]),batch0)]
            a["historical_observed_gate"]=a["observed_gate"];a["observed_gate"]=r["observed_gate"]
            a["source_batch"]=batch0;a["comparison_group"]=r["comparison_group"]
            for b in g.BUDGETS:a[b["id"]+"_identity_input_joint"]=r[b["id"]+"_identity_input_joint"]
            shared.append(a)
    assert len(shared)==2625
    write(OUT/"all25_common_POD.csv",shared)
    groups=defaultdict(list)
    for r in trials:groups[(r["source_batch"],r["dataset"],r["point"])].append(r)
    summary=[];taskrows=[];recs=defaultdict(list)
    for r in recon:recs[(r["source_batch"],r["dataset"],r["point"])].append(r)
    for key,rr in sorted(groups.items()):
        r=rr[0]
        a={k:r[k] for k in ("source_batch","dataset","point","method","comparison_group","information_bits","coded_bits","Original_required","Original_equivalent_side","label_informed","message_mode")}
        a.update(n=len(rr),detected=sum(yes(x["detected"]) for x in rr),
                 identity_checked=sum(yes(x["identity_detection_checks_passed"]) for x in rr),
                 identity_input_joint=sum(yes(x["observed_gate"]) for x in rr),
                 insufficient_input_evidence=sum(x.get("constraint_status")=="insufficient" for x in rr),
                 source_results=json.dumps([x["source_result"] for x in rr],ensure_ascii=False))
        for col in ("input_RMS_C","input_max_C","side_bytes","original_reference_bytes","shared_model_bytes","embedding_fit_bytes"):
            vals=[num(x.get(col)) for x in rr if x.get(col) not in ("",None)]
            a[col+"_min"]=min(vals) if vals else "";a[col+"_max"]=max(vals) if vals else ""
        for b in g.BUDGETS:
            a[b["id"]+"_met"]=sum(yes(x[b["id"]+"_met"]) for x in rr)
            a[b["id"]+"_identity_input_joint"]=sum(yes(x[b["id"]+"_identity_input_joint"]) for x in rr)
        if r["branch"]=="daily":
            for col in ("MHW_changes","MHW_category_changes","DHW_ge4_changes","DHW_ge8_changes","DHW_max_C_weeks"):
                a[col+"_min"]=min(num(x[col]) for x in rr);a[col+"_max"]=max(num(x[col]) for x in rr)
            for x in rr:
                for task,cols in [("MHW_membership",["MHW_changes"]),("MHW_category",["MHW_category_changes"]),
                                  ("DHW48",["DHW_ge4_changes","DHW_ge8_changes"])]:
                    preserved=all(num(x[c])==0 for c in cols)
                    t={k:x[k] for k in ("source_batch","dataset","point","method","repeat","comparison_group","information_bits","side_bytes","original_reference_bytes","source_result")}
                    t.update(task=task,scientific_requirement="registered exact-label-preservation scenario; not operational standard",
                        scientific_requirement_met=preserved,identity_input_joint=yes(x["observed_gate"]),
                        joint_requirement_met=preserved and yes(x["observed_gate"]))
                    for b in g.BUDGETS:t[b["id"]+"_joint"]=preserved and yes(x[b["id"]+"_identity_input_joint"])
                    taskrows.append(t)
        for condition in sorted(set(x["condition"] for x in recs[key])):
            cc=[x for x in recs[key] if x["condition"]==condition]
            for col in ("output_RMS_C","output_max_C","task_RMSE_change_C"):
                a[condition+"_"+col+"_min"]=min(num(x[col]) for x in cc)
                a[condition+"_"+col+"_max"]=max(num(x[col]) for x in cc)
        summary.append(a)
    write(OUT/"all25_configuration_comparison.csv",summary);write(OUT/"all25_daily_requirements.csv",taskrows)
    sensitivity=[]
    for a in recon:
        for tau in (0.,.0001,.001,.01):
            t={k:a[k] for k in ("source_batch","dataset","point","method","repeat","condition","comparison_group","information_bits","side_bytes","original_reference_bytes","source_result")}
            output=num(a["output_RMS_C"])<=tau
            err=num(a["task_RMSE_change_C"])<=tau
            t.update(tolerance_C=tau,tolerance_source="research sensitivity grid; not operational acceptance",
                output_RMS_within=output,task_RMSE_increase_within=err,
                identity_input_joint=yes(a["observed_gate"]),joint_output=output and yes(a["observed_gate"]),
                joint_task=err and yes(a["observed_gate"]))
            for b in g.BUDGETS:
                t[b["id"]+"_joint_output"]=output and yes(a[b["id"]+"_identity_input_joint"])
                t[b["id"]+"_joint_task"]=err and yes(a[b["id"]+"_identity_input_joint"])
            sensitivity.append(t)
    write(OUT/"all25_reconstruction_tolerance.csv",sensitivity)
    # Summary for the two adapters: keep yearly counts available in configuration table.
    new=[]
    for branch in ("daily","weekly"):
        for method in (v.DEM,v.NEAR):
            for budget in ("B1","B2","B3"):
                rr=[r for r in trials if r["source_batch"] in ("v20","v21") and r["branch"]==branch and r["method"]==method and r["budget"]==budget]
                a=dict(branch=branch,method=method,budget=budget,n=len(rr),
                    detected=sum(yes(r["detected"]) for r in rr),
                    identity_checked=sum(yes(r["identity_detection_checks_passed"]) for r in rr),
                    budget_met=sum(yes(r["budget_met"]) for r in rr),
                    input_met=sum(yes(r["input_constraints_met"]) for r in rr),
                    joint=sum(yes(r[budget+"_identity_input_joint"]) for r in rr))
                for col in ("input_RMS_C","input_max_C","modified_values","uncertainty_violations","missing_uncertainty_modified"):
                    a[col+"_min"]=min(num(r[col]) for r in rr);a[col+"_max"]=max(num(r[col]) for r in rr)
                if branch=="daily":
                    for col in ("MHW_changes","MHW_category_changes","DHW_ge4_changes","DHW_ge8_changes"):
                        a[col+"_min"]=min(num(r[col]) for r in rr);a[col+"_max"]=max(num(r[col]) for r in rr)
                else:
                    cc=[r for r in recon if r["source_batch"]=="v21" and r["method"]==method and r["point"].endswith(budget)]
                    for condition in sorted(set(r["condition"] for r in cc)):
                        ee=[r for r in cc if r["condition"]==condition]
                        for col in ("output_RMS_C","output_max_C","task_RMSE_change_C"):
                            a[condition+"_"+col+"_min"]=min(num(r[col]) for r in ee)
                            a[condition+"_"+col+"_max"]=max(num(r[col]) for r in ee)
                new.append(a)
    write(OUT/"new2_summary.csv",new)
    # One row per method, shared calendar/data/model conditions; no best-result selection.
    main=[]
    for method in sorted({r["method"] for r in trials}):
        dd=[r for r in trials if r["method"]==method and r["dataset"]=="daily_2020"]
        ww=[r for r in trials if r["method"]==method and r["dataset"]=="weekly_2022"]
        cc=[r for r in recon if r["method"]==method and r["dataset"]=="weekly_2022"]
        a=dict(method=method,comparison_group=dd[0]["comparison_group"],information_bits=dd[0]["information_bits"],
            Original_required=dd[0]["Original_required"],label_informed=dd[0]["label_informed"],
            Original_equivalent_side=dd[0]["Original_equivalent_side"],
            daily_n=len(dd),daily_detected=sum(yes(r["detected"]) for r in dd),
            daily_identity_input_joint=sum(yes(r["observed_gate"]) for r in dd),
            MHW_equal=sum(num(r["MHW_changes"])==0 for r in dd),
            MHW_identity_input_joint=sum(num(r["MHW_changes"])==0 and yes(r["observed_gate"]) for r in dd),
            DHW48_equal=sum(num(r["DHW_ge4_changes"])+num(r["DHW_ge8_changes"])==0 for r in dd),
            DHW48_identity_input_joint=sum(num(r["DHW_ge4_changes"])+num(r["DHW_ge8_changes"])==0 and yes(r["observed_gate"]) for r in dd),
            weekly_n=len(ww),weekly_detected=sum(yes(r["detected"]) for r in ww),
            weekly_identity_input_joint=sum(yes(r["observed_gate"]) for r in ww),
            weekly_B1_joint=sum(yes(r["B1_identity_input_joint"]) for r in ww),
            weekly_B2_joint=sum(yes(r["B2_identity_input_joint"]) for r in ww),
            weekly_B3_joint=sum(yes(r["B3_identity_input_joint"]) for r in ww),
            side_bytes_min=min(num(r["side_bytes"]) for r in dd+ww),
            side_bytes_max=max(num(r["side_bytes"]) for r in dd+ww),
            original_reference_bytes_max=max(num(r["original_reference_bytes"]) for r in dd+ww),
            operational_status="not_evaluated",comparison_warning="All fixed configurations, unequal settings/payloads/costs; do not interpret counts as ranking.")
        for condition in sorted({r["condition"] for r in cc}):
            ee=[r for r in cc if r["condition"]==condition]
            for col in ("output_RMS_C","task_RMSE_change_C"):
                a[condition+"_"+col+"_min"]=min(num(r[col]) for r in ee)
                a[condition+"_"+col+"_max"]=max(num(r[col]) for r in ee)
        main.append(a)
    assert len(main)==25
    write(OUT/"main25_shared_periods.csv",main)
    manifest={str(p.relative_to(ROOT)):v.sha(p) for p in [
        V14/"all_trials.csv",V17/"comparison_conditions.csv",V19/"pod/scores.csv",
        V19/"pod_supports.npz",v.v20.OUT/"use_comparison.csv",Path(__file__)]}
    v.dump(OUT/"linkage_verification.json",dict(status="PASS",methods=25,products=len(trials),
        new_weekly_products=54,reused_daily_products=54,reconstruction_rows=len(recon),
        new_reconstruction_rows=216,common_POD_rows=len(shared),new_common_POD_rows=810,
        historical_gate_join="v14 all_trials.csv by dataset/point/repeat/batch; raw historical gates retained",
        no_new_training=True,source_sha256=manifest,
        comparison="daily_2020 / weekly_2022 common datasets; other years/repetition waves retain separate rows"))
    print("Linked",len(trials),"products;",len(recon),"fixed reconstructions;",len(shared),"POD support scores",flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["pod","summarize"]);args=p.parse_args()
    pod() if args.stage=="pod" else summarize()
