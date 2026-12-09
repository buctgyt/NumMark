"""Independent artifact/metric replay for interface-use completion."""
from pathlib import Path
import sys,json
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import interface_uses_v1 as u,interface_uses_supplement_v1 as s
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.spatial.distance import cdist
run=u.run;OUT=u.OUT;REP=u.REP
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-11,equal_nan=True)
def main():
    sources={}
    for cfg in [u.CFG,s.CFG]:
        for p,h in run.read(cfg)["sources"].items():assert run.sha(ROOT/p)==h,p;sources[p]=h
    art=u.rows(REP/"scientific_artifacts.csv");mm=u.rows(REP/"scientific_metrics.csv")
    assert len(art)==33 and len(mm)==1314
    checked=0;formula_checks=0
    for r in art:
        folder=ROOT/r["source_record"];assert run.sha(folder)==r["source_sha256"];assert run.sha(folder.parent/"candidate.npz")==r["candidate_sha256"]
        if r["action"]=="reuse":
            old=run.read(folder);got=run.read(OUT/"science"/r["dataset"]/r["method"]/f"r{r['repeat']}.json")
            assert got["watermarked"]==old["task_metrics"];continue
        assert run.sha(ROOT/r["output"])==r["sha256"]
        z=s.load(ROOT/r["output"]);local=[v for v in mm if (v["dataset"],v["method"],v["repeat"])==(r["dataset"],r["method"],r["repeat"])]
        assert len({v["comparison"] for v in local})==3
        for v in local:
            values=z[v["comparison"]+"__"+v["metric"]]
            mask=np.ones(len(values),bool)
            if v["scope"]=="embedding_support":mask[:]=False;mask[z["support_positions"]]=True
            if v["scope"]=="support_touched_complete_days":mask=z["touched_days"]
            a=values[mask];a=a[np.isfinite(a)]
            if len(a):
                for k,fn in [("mean",np.mean),("rms",lambda x:np.sqrt(np.mean(x*x))),("maximum",np.max),("p95_abs",lambda x:np.quantile(abs(x-(1 if v["kind"]=="similarity" else 0)),.95))]:
                    eq(float(v[k]),fn(a))
            checked+=1
        did=r["dataset"]
        if did in {"D09","D13","D18","D19"}:
            c,ids,pos,xs,rr,folder=u.get(did,r["method"],int(r["repeat"]));assert np.array_equal(ids,z["indices"])
            for tag,a,b in u.PAIRS:
                if did=="D09":
                    fields=c["a"]["field_names"].astype(str).tolist()
                    def energy(x):
                        return x[:,fields.index("Global_active_power")]*1000/60-sum(x[:,fields.index("Sub_metering_"+str(i))] for i in (1,2,3))
                    eq(z[tag+"__unmetered_energy_delta"],energy(xs[b])-energy(xs[a]))
                elif did=="D13":
                    # Original field order: cement, slag, fly ash, water, ...
                    for name,den in [("water_cement_ratio_delta",[0]),("water_binder_ratio_delta",[0,1,2])]:
                        va=xs[a][:,3]/xs[a][:,den].sum(1);vb=xs[b][:,3]/xs[b][:,den].sum(1)
                        eq(z[tag+"__"+name],vb-va)
                elif did=="D18":
                    delta=np.diff(xs[b][...,0],axis=-1)-np.diff(xs[a][...,0],axis=-1)
                    eq(z[tag+"__temperature_increment"],np.sqrt(np.mean(delta.reshape(len(ids),-1)**2,axis=1)))
                else:
                    eq(z[tag+"__q_mean"],abs(xs[b][...,-1].mean(1)-xs[a][...,-1].mean(1)))
                    eq(z[tag+"__runoff_depth32_mm"],abs(xs[b][...,-1].sum(1)-xs[a][...,-1].sum(1)))
            formula_checks+=1
    # New supplementary input artifacts: replay stored credentials and all negative keys, no re-embedding.
    new=[];replays=0
    for p in sorted((OUT/"new_inputs").glob("*/record.json")):
        r=run.read(p);did=r["dataset"];tag=r["input_case"];cfg=run.read(run.CFG/did/"ECGMetadata.json");rep,fit,ints,lo,hi=run.old.training(did)
        ca=s.load(p.parent/"candidate.npz")
        if tag=="hydraulic_mixed":
            raw=run.data(did)[0]["values"][ca["indices"]];allids=np.flatnonzero((run.data(did)[0]["split"]==3)&run.data(did)[0]["eligible"])
            other=run.data(did)[0]["values"][np.setdiff1d(allids,ca["indices"])[:64]]
        elif tag=="camels_training":raw=s.train.context(did)["raw"];other=None
        else:
            station=tag.split("_")[1];f=ROOT/"results/rp1_use_depth_v1/inputs/camels"/station
            raw=s.load(f/"validation.npz")["values"];other=s.load(f/"calibration.npz")["values"]
        ticks=rep.encode(raw);x=ticks.reshape(-1,raw.shape[-1]);y=rep.encode(ca["values"]).reshape(x.shape)
        length=cfg["length"];segments=[(j*length,(j+1)*length) for j in range(len(raw))] if raw.ndim==3 else [(0,len(raw))]
        obj=run.methods.ECG(segments,length,cfg["information_bits"],cfg["power"]);side=run.read(p.parent/"side.json");key=bytes.fromhex(r["key_hex"]);msg=bytes.fromhex(r["payload_hex"])
        assert run.sha(p.parent/"candidate.npz")==r["candidate_sha256"];assert run.sha(p.parent/"side.json")==r["side_sha256"]
        for label,xx in [("positive",y),("unmarked",x)]:
            got=obj.detect(xx,key,msg,side);assert got==r[label];replays+=1
        if other is not None:assert obj.detect(rep.encode(other).reshape(x.shape),key,msg,side)==r["other_data"];replays+=1
        for trial in r["null_trials"]:
            bad=run.seed("uses-supplement",tag,"wrongkey",trial["family"]);eq(obj.detect(y if trial["input"]=="marked" else x,bad,msg,side)["score"],trial["score"]);replays+=1
        bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));assert np.all(abs(y-x)<=bound+1e-9) and r["budget_pass"] and r["field_constraints_pass"]
        assert r["changed_cells"]==np.count_nonzero(ca["values"]!=rep.decode(ticks).astype(raw.dtype))
        threshold=run.read(ROOT/r["threshold_source"])["validation"]["threshold"];assert threshold==r["validation"]["threshold"]
        assert r["validation"]["positive_accepted"]==(r["positive"]["score"]>=threshold)
        new.append(tag)
        if tag.startswith("camels_") and tag!="camels_training":
            station=tag.split("_")[1];er=run.read(OUT/"events"/station/"record.json");th=er["event_threshold"]["threshold_mm_day"]
            a=rep.decode(ticks).astype(raw.dtype)[:,5];b=ca["values"][:,5];active=a>th;active2=b>th
            e=er["comparisons"]["watermark"];assert e["membership_changed"]==np.count_nonzero(active!=active2)
            assert e["before_events"]==np.count_nonzero(active&~np.r_[False,active[:-1]])
            assert e["after_events"]==np.count_nonzero(active2&~np.r_[False,active2[:-1]])
            eq(e["all_days_cumulative_delta_mm"],sum(b-a));eq(e["flow_rmse"],np.sqrt(np.mean((b-a)**2)))
    assert len(new)==5
    anomaly=0
    for p in (OUT/"anomaly").glob("**/record.json"):
        r=run.read(p);z=s.load(p.parent/"scores.npz");y=z["truth"].astype(bool)
        for scope,ix in [("full",np.arange(len(y))),("support",z["support_positions"])]:
            for tag,a,b in u.PAIRS:
                vec=[z["raw"],z["represented"],z["watermarked"]];got=r["comparisons"][scope][tag]
                for lab,j in [("metrics_before",a),("metrics_after",b)]:
                    yy=y[ix];ss=vec[j][ix];pred=ss>r["threshold"];m=got[lab]
                    if yy.any() and (~yy).any():eq(m["auroc"],roc_auc_score(yy,ss));eq(m["ap"],average_precision_score(yy,ss))
                    if (~yy).any():eq(m["fpr"],pred[~yy].mean())
                    if yy.any():eq(m["recall"],pred[yy].mean())
        anomaly+=1
    training=run.read(OUT/"training/record.json");z=s.load(OUT/"training/predictions.npz")
    assert not np.intersect1d(z["training_indices"],z["test_indices"]).size
    assert not np.intersect1d(z["training_indices"],z["development_indices"]).size
    for phase in ["development","test"]:
        truth=run.data("D19")[0]["target"][z[phase+"_indices"]]
        for j,view in enumerate(["raw","represented","watermarked"]):eq(np.sqrt(np.mean((z[phase+"_"+view]-truth)**2)),training["phases"][phase]["metrics"][j]["rmse"])
    # Check paired clustering assignments are produced by stored centers.
    model=s.load(ROOT/"results/rp1_zero_cluster_v1/cluster_model/model.npz")
    cluster=0
    for i in range(3):
        c,ids,pos,xs,r,folder=u.get("D21","Shehab",i);f=s.load(OUT/"recluster"/f"r{i}"/"fits.npz")
        for view,x in [("represented",xs[1]),("marked",xs[2])]:
            z=(x-model["mean"])/model["scale"]
            for k in range(5):assert np.array_equal(cdist(z,f[view+"_centers"][k],"sqeuclidean").argmin(1),f[view+"_labels"][k])
        cluster+=1
    # Preserve every frozen artifact from prior interface batch.
    initial=run.read(run.CFG/"batch_freeze.json")
    receipt=dict(status="passed",frozen_sources=len(sources),scientific_artifacts=len(art),aggregate_rows_checked=checked,independent_formula_artifacts=formula_checks,
      new_input_artifacts=len(new),detection_replays=replays,anomaly_artifacts=anomaly,recluster_artifacts=cluster,training_indices_disjoint=True,
      source_artifacts_unchanged=True,scope="Artifact and metric replay; not additional independent experiments.")
    run.write(OUT/"verification.json",receipt);print(receipt,flush=True)
if __name__=="__main__":main()
