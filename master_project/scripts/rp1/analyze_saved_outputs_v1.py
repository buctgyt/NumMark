#!/usr/bin/env python3
"""Summarize saved model outputs; no model fitting or embedding."""
from pathlib import Path
import json, csv, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reports/rp1_cross_dataset_synthesis_v1"
cache={};sources={};audit=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def capture(p,expected=None):
    p=Path(p);rel=str(p.relative_to(ROOT));h=sha(p)
    if expected is not None:assert h==expected,(rel,"hash mismatch")
    sources[rel]=h
def controls(path,expected):
    path=Path(path)
    if path not in cache:
        capture(path,expected)
        with np.load(path) as a:cache[path]=(a["clean_prediction"].copy(),a["represented_prediction"].copy())
    return cache[path]
def stats(delta):
    z=np.abs(delta).ravel()
    return dict(output_values=z.size,changed_output_values=int(np.count_nonzero(z)),abs_output_change_mean=float(z.mean()),
                abs_output_change_p50=float(np.quantile(z,.5)),abs_output_change_p95=float(np.quantile(z,.95)),
                abs_output_change_p99=float(np.quantile(z,.99)),abs_output_change_max=float(z.max()),
                output_change_rmse=float(np.sqrt(np.mean(delta*delta))))
def main():
    rows=json.loads((OUT/"grouped_main_table.json").read_text())
    records=json.loads((OUT/"validation_records.json").read_text())
    rowmap={(x["dataset"],x["method"]):x for x in rows};result=[]
    with np.load(ROOT/"data/derived/scientific_expansion_v3/D20/model.npz") as a:ptb_threshold=a["threshold"]
    capture(ROOT/"data/derived/scientific_expansion_v3/D20/model.npz")
    for r in records:
        did,method=r["dataset"],r["method"];row=rowmap[did,method]
        rp=ROOT/r["record_path"];raw=json.loads(rp.read_text());capture(rp,r["record_sha256"])
        cp=rp.parents[5]/"baselines"/did/"validation"/"controls.npz"
        cfg=json.loads((ROOT/row["protocol_path"]).read_text())
        if "datasets" in cfg:cfg=next(x for x in cfg["datasets"] if x["id"]==did)
        clean,rep=controls(cp,cfg["phases"]["validation"]["controls_sha256"])
        pp=rp.parent/"prediction.npz";capture(pp,raw["artifacts"][str(pp.relative_to(ROOT))])
        with np.load(pp) as a:pred=a["prediction"]
        assert pred.shape==rep.shape==clean.shape,(did,method,pred.shape,rep.shape)
        assert np.isfinite(pred).all() and np.isfinite(rep).all()
        # OISST channels have different units and must never be pooled.
        parts=list(zip(["MHW_membership","MHW_category","DHW_C_weeks","heat_stress_level","trailing7_level"],range(5))) if did=="D04" else [("task_output",None)]
        for channel,j in parts:
            p=pred if j is None else pred[...,j]
            b=rep if j is None else rep[...,j]
            o=clean if j is None else clean[...,j]
            e=dict(dataset=did,method=method,repeat=r["repeat"],channel=channel,
                   prediction_path=str(pp.relative_to(ROOT)),control_path=str(cp.relative_to(ROOT)),
                   **stats(p-b))
            e["original_to_represented_output_rmse"]=float(np.sqrt(np.mean((b-o)**2)))
            e["original_to_marked_output_rmse"]=float(np.sqrt(np.mean((p-o)**2)))
            if did=="D04" and j in [0,1,3,4]:
                e["decision_units"]=p.size;e["changed_decision_units"]=int(np.count_nonzero(p!=b))
                e["decision_rule"]="saved discrete event/state channel"
            elif row["task_kind"]=="classification":
                if did=="D01":a,bv=p>=.5,b>=.5;rule="original binary decision threshold0.5"
                elif p.ndim==2:a,bv=p.argmax(1),b.argmax(1);rule="original multiclass argmax"
                else:a,bv=p,b;rule="saved class labels"
                e.update(decision_units=a.size,changed_decision_units=int(np.count_nonzero(a!=bv)),decision_rule=rule)
            elif did=="D20":
                a,bv=p>=ptb_threshold,b>=ptb_threshold
                e.update(decision_units=a.size,changed_decision_units=int(np.count_nonzero(a!=bv)),
                         records_with_changed_labels=int(np.any(a!=bv,axis=1).sum()),
                         decision_rule="original development-selected per-label thresholds")
            result.append(e)
    (OUT/"saved_output_changes.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    fields=list(dict.fromkeys(k for r in result for k in r))
    with (OUT/"saved_output_changes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result)
    # A stable accuracy can hide label swaps; derive rather than assume.
    lookup={(r["dataset"],r["method"],r["repeat"]):r for r in records}
    hidden=[r for r in result if r.get("changed_decision_units",0)>0 and lookup[r["dataset"],r["method"],r["repeat"]]["primary_change"]==0 and r["dataset"]!="D04"]
    summary=dict(validation_records=len(records),output_channel_rows=len(result),verified_prediction_artifacts=len(records),
                 unique_control_artifacts=len(cache),unchanged_primary_with_changed_decisions_records=len(hidden),
                 unchanged_primary_with_changed_decisions_pairs=len({(r["dataset"],r["method"]) for r in hidden}),
                 hidden_changes_examples=[{k:r[k] for k in ["dataset","method","repeat","changed_decision_units","decision_units"]} for r in hidden],
                 new_embeddings=0,new_inference_runs=0,scope="saved outputs only; original task thresholds; output distributions not population confidence intervals")
    (OUT/"saved_output_audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    (OUT/"saved_output_sources.json").write_text(json.dumps({"sources":sources,"script_sha256":sha(Path(__file__))},indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="hidden_changes_examples"},ensure_ascii=False))
if __name__=="__main__":main()
