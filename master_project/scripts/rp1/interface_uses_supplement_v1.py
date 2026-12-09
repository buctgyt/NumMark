"""Reuse saved artifacts to fill registered tasks; only five necessary new inputs."""
from pathlib import Path
import sys,time,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import interface_uses_v1 as u
from scripts.rp1 import parameter_anomaly_v1 as ano,zero_cluster_v1 as clu,use_depth_v1 as depth
from scripts.rp1 import task_model_validation_v1 as gas,training_use_v1 as train
import joblib
run=u.run;OUT=u.OUT;REP=u.REP;CFG=ROOT/"configs/rp1/interface_uses_v1/supplement.json"
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def prepare():
    if CFG.exists():return run.read(CFG)
    paths=[Path(__file__),Path(ano.__file__),Path(clu.__file__),Path(depth.__file__),Path(gas.__file__),Path(train.__file__),Path(run.methods.__file__),
      ROOT/"results/rp1_use_depth_v1/recluster/clean.npz",ROOT/"results/rp1_use_depth_v1/recluster/clean.json",
      ROOT/"configs/rp1/training_use_v1/protocol.json"]
    for did in ["D15","D19"]:
        paths.extend([run.CFG/did/"ECGMetadata.json",run.OUT/"execution"/did/"ECGMetadata"/"validation"/"r0"/"record.json"])
    for s in run.read(ROOT/"configs/rp1/use_depth_v1/protocol.json")["camels"]:
        for phase in ["calibration","validation"]:paths.append(ROOT/"results/rp1_use_depth_v1/inputs/camels"/s["station"]/(phase+".npz"))
    for view in ["raw","represented"]:
        folder=ROOT/"results/rp1_training_use_v1/controls/D19/s0"/view
        paths.extend(folder.glob("*"))
    cfg=dict(sources={str(p.relative_to(ROOT)):run.sha(p) for p in paths if p.is_file()},new_embeddings=5,
       tasks=["fixed anomaly","fixed and paired re-clustering","Gas frozen ExtraTrees","CAMELS continuous Q95 events","CAMELS training Ridge"],
       input_cases=["Hydraulic32normal32anomalous"]+[s["station"] for s in run.read(ROOT/"configs/rp1/use_depth_v1/protocol.json")["camels"]]+["CAMELS training3824"],
       repeats_per_new_input=1,watermark_threshold="transfer frozen interface-v1 threshold; not recalibrated or tuned",
       scientific_threshold="reuse frozen task definitions",budget="10ticks AND 0.01trainingSD; same representation",
       comparisons=["representation","watermark","total"],training="Ridge alpha10; frozen protocol; reuse exact clean/represented controls; no validation fit",
       scope="Supplementary input-specific evidence; no stability claim from one credential; no dataset or attack expansion")
    run.write(CFG,cfg);return cfg
def metadata(did,name,i):
    p=run.OUT/"execution"/did/name/"validation"/f"r{i}"/"record.json";r=run.read(p)
    return dict(dataset=did,method=name,repeat=i,source_record=str(p.relative_to(ROOT)),candidate_sha256=run.sha(p.parent/"candidate.npz"),
        correct_credential_detected=r["validation"]["positive_accepted"],negative_checks_pass=r["validation"]["detection_checks_pass"],
        information_bits=r["information_bits"],side_bytes=r["side_bytes"],new_embedding=False)
def anomaly_views(ids,pos,xs,meta,dest):
    a=run.data("D15")[0];truth=a["target"][ids]!=100
    model=load(ROOT/"results/rp1_parameter_anomaly_v1/anomaly_model/model.npz")
    threshold=run.read(ROOT/"results/rp1_parameter_anomaly_v1/anomaly_model/record.json")["threshold"]
    ss=[ano.scores(model,x) for x in xs]
    changed=np.any(xs[2]!=xs[1],axis=tuple(range(1,xs[1].ndim)))
    result=dict(meta,full_samples=len(ids),support_samples=len(pos),normal_in_support=int((~truth[pos]).sum()),
        modified_normal_records=int((changed&~truth).sum()),modified_anomaly_records=int((changed&truth).sum()),threshold=threshold,
        comparisons={scope:{tag:ano.changes(truth[ix],ss[a][ix],ss[b][ix],threshold) for tag,a,b in u.PAIRS}
          for scope,ix in [("full",np.arange(len(ids))),("support",pos)]})
    dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/"scores.npz",indices=ids,support_positions=pos,truth=truth,raw=ss[0],represented=ss[1],watermarked=ss[2])
    run.write(dest/"record.json",result);return result
def saved():
    prepare()
    for i in range(3):
        c,ids,pos,xs,r,folder=u.get("D15","ECGMetadata",i)
        anomaly_views(ids,pos,xs,metadata("D15","ECGMetadata",i),OUT/"anomaly"/"existing"/f"r{i}")
    model=load(ROOT/"results/rp1_zero_cluster_v1/cluster_model/model.npz");clean=load(ROOT/"results/rp1_use_depth_v1/recluster/clean.npz")
    cj=run.read(ROOT/"results/rp1_use_depth_v1/recluster/clean.json")
    base=dict(centers=clean["centers"],labels=clean["labels"],runs=cj["runs"],best=cj["best"]);cache={}
    for i in range(3):
        c,ids,pos,xs,r,folder=u.get("D21","Shehab",i);truth=c["a"]["target"][ids];assert np.array_equal(ids,clean["indices"])
        meta=metadata("D21","Shehab",i)
        run.write(OUT/"cluster"/f"r{i}"/"record.json",dict(**meta,full_samples=len(ids),support_samples=len(pos),
          comparisons={tag:clu.contrast(model,xs[a],xs[b],truth) for tag,a,b in u.PAIRS}))
        zs=[(x-model["mean"])/model["scale"] for x in xs];key=clu.fp(zs[1])
        if key not in cache:cache[key]=base if np.array_equal(zs[0],zs[1]) else depth.fit_clusters(zs[1],clean["starts"])
        fits=[base,cache[key],depth.fit_clusters(zs[2],clean["starts"])]
        dest=OUT/"recluster"/f"r{i}";dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/"fits.npz",indices=ids,starts=clean["starts"],represented_centers=fits[1]["centers"],represented_labels=fits[1]["labels"],
            marked_centers=fits[2]["centers"],marked_labels=fits[2]["labels"])
        run.write(dest/"record.json",dict(**meta,full_samples=len(ids),support_samples=len(pos),
          comparisons={tag:depth.cluster_compare(zs[a],fits[a],zs[b],fits[b],truth,pos) for tag,a,b in u.PAIRS},
          represented_runs=fits[1]["runs"],marked_runs=fits[2]["runs"],raw_fit_reused=True))
    selected=run.read(ROOT/"results/rp1_task_model_validation_v1/selection.json")["selected"]["D22"];gm=joblib.load(ROOT/selected["model"])
    for i in range(3):
        c,ids,pos,xs,r,folder=u.get("D22","Shehab",i);truth=c["a"]["target"][ids];classes=np.unique(c["a"]["target"])
        ps=[gm.predict(x) for x in xs];metrics=[gas.metrics(truth,p,classes) for p in ps]
        dest=OUT/"gas_model"/f"r{i}";dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/"predictions.npz",indices=ids,raw=ps[0],represented=ps[1],watermarked=ps[2])
        run.write(dest/"record.json",dict(**metadata("D22","Shehab",i),model=selected,full_samples=len(ids),support_samples=len(pos),metrics=metrics,
          comparisons={tag:gas.compare(truth,ps[a],ps[b],metrics[a],metrics[b]) for tag,a,b in u.PAIRS},
          support_comparisons={tag:gas.compare(truth[pos],ps[a][pos],ps[b][pos],gas.metrics(truth[pos],ps[a][pos],classes),gas.metrics(truth[pos],ps[b][pos],classes)) for tag,a,b in u.PAIRS}))
    print("SAVED tasks complete",flush=True)
def embed(did,tag,raw,ids,segments,other=None):
    dest=OUT/"new_inputs"/tag
    if (dest/"record.json").exists():return load(dest/"candidate.npz")["values"],run.read(dest/"record.json")
    p=run.read(run.CFG/did/"ECGMetadata.json");rep,fit,ints,lo,hi=run.old.training(did)
    ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype);x=ticks.reshape(-1,raw.shape[-1])
    obj=run.methods.ECG(segments,p["length"],p["information_bits"],p["power"])
    key=run.seed("uses-supplement",tag,"key");msg=run.seed("uses-supplement",tag,"payload")[:(p["information_bits"]+7)//8]
    t=time.monotonic();proposal,side,diag=obj.embed(x,key,msg);candidate=rep.decode(rep.project(proposal.reshape(ticks.shape),ticks,10)).astype(raw.dtype)
    dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/"candidate.npz",indices=ids,values=candidate)
    run.write(dest/"side.json",side);candidate=load(dest/"candidate.npz")["values"];side=run.read(dest/"side.json")
    y=rep.encode(candidate).reshape(x.shape);positive=obj.detect(y,key,msg,side);unmarked=obj.detect(x,key,msg,side)
    neg=None if other is None else obj.detect(rep.encode(other).reshape(x.shape),key,msg,side)
    source=run.OUT/"execution"/did/"ECGMetadata"/"validation"/"r0"/"record.json";threshold=run.read(source)["validation"]["threshold"]
    trials=[]
    for j in range(59):
        bad=run.seed("uses-supplement",tag,"wrongkey",j)
        for label,xx in [("marked",y),("unmarked",x)]:trials.append(dict(family=j,input=label,score=obj.detect(xx,bad,msg,side)["score"]))
    false=sum(any(v["score"]>=threshold for v in trials if v["family"]==j) for j in range(59));upper=run.upper_binomial(false,59)
    bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));flat=candidate.reshape(x.shape)
    rec=dict(dataset=did,method="ECGMetadata",input_case=tag,repeat=0,new_embedding=True,protocol_sha256=run.sha(CFG),
        key_hex=key.hex(),payload_hex=msg.hex(),information_bits=p["information_bits"],method_parameters=obj.p,diagnostics=diag,
        positive=positive,unmarked=unmarked,other_data=neg,null_trials=trials,threshold_source=str(source.relative_to(ROOT)),
        validation=dict(threshold=threshold,positive_accepted=positive["score"]>=threshold,unmarked_accepted=unmarked["score"]>=threshold,
            other_data_accepted=None if neg is None else neg["score"]>=threshold,false_families=false,families=59,conditional_upper95=upper,
            checked_conditions_pass=positive["score"]>=threshold and unmarked["score"]<threshold and (neg is None or neg["score"]<threshold) and upper<=.05,
            other_content_checked=neg is not None),
        budget_pass=bool((abs(y-x)<=bound+1e-9).all()),field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints])))),
        changed_cells=int(np.count_nonzero(candidate!=represented)),support_cells=candidate.size,support_samples=len(ids),side_bytes=(dest/"side.json").stat().st_size,
        candidate_sha256=run.sha(dest/"candidate.npz"),side_sha256=run.sha(dest/"side.json"),seconds=time.monotonic()-t)
    run.write(dest/"record.json",rec);print("EMBED",tag,rec["changed_cells"],rec["validation"],flush=True);return candidate,rec
def mixed():
    c=run.context("D15","validation");a=c["a"];ids=np.flatnonzero((a["split"]==3)&a["eligible"]);truth=a["target"][ids]!=100
    idx=np.sort(np.r_[ids[~truth][:32],ids[truth][:32]]);assert len(idx)==64
    others=np.setdiff1d(ids,idx)[:64];raw=a["values"][idx];length=raw.shape[1]
    marked,meta=embed("D15","hydraulic_mixed",raw,idx,[(j*length,(j+1)*length) for j in range(len(idx))],a["values"][others])
    pos=np.searchsorted(ids,idx);xs=[a["values"][ids].copy() for _ in range(3)];xs[1][pos]=c["rep"].decode(c["rep"].encode(raw)).astype(raw.dtype);xs[2][pos]=marked
    anomaly_views(ids,pos,xs,meta,OUT/"anomaly"/"mixed")
def events():
    cfg=run.read(ROOT/"configs/rp1/use_depth_v1/protocol.json")
    for spec in cfg["camels"]:
        station=spec["station"];folder=ROOT/"results/rp1_use_depth_v1/inputs/camels"/station
        v=load(folder/"validation.npz");cal=load(folder/"calibration.npz");raw=v["values"]
        assert np.all(np.diff(v["dates"].astype("datetime64[D]")).astype(int)==1)
        candidate,meta=embed("D19","camels_"+station,raw,v["ids"],[(0,len(raw))],cal["values"] if len(cal["values"])==len(raw) else None)
        rep=run.old.training("D19")[0];xs=[raw,rep.decode(rep.encode(raw)).astype(raw.dtype),candidate];comparisons={}
        for tag,a,b in u.PAIRS:
            result=depth.event_compare(xs[a][:,5],xs[b][:,5],spec["threshold_mm_day"]);comparisons[tag]=result["metrics"]
            run.write(OUT/"events"/station/(tag+".json"),result)
        run.write(OUT/"events"/station/"record.json",dict(**meta,event_threshold=spec,comparisons=comparisons,days=len(raw),dates=[str(v["dates"][0]),str(v["dates"][-1])],
          modified_flow_days=int(np.count_nonzero(xs[2][:,5]!=xs[1][:,5]))))
def training():
    c=train.context("D19");n=len(c["idx"]);length=32
    marked,meta=embed("D19","camels_training",c["raw"],c["idx"],[(j*length,(j+1)*length) for j in range(n)])
    models=[];control_receipts=[]
    for view,values in [("raw",c["raw"]),("represented",c["represented"])]:
        r=run.read(ROOT/"results/rp1_training_use_v1/controls/D19/s0"/view/"record.json")
        assert r["training_features_sha256"]==train.digest(train.features("D19",c["idx"],values))
        assert r["training_target_sha256"]==train.digest(c["a"]["target"][c["idx"]])
        assert r["source_values_sha256"]==train.digest(values)
        for path,h in r["artifacts"].items():assert run.sha(ROOT/path)==h
        models.append(joblib.load(ROOT/r["model"]));control_receipts.append(r)
    dest=OUT/"training";dest.mkdir(parents=True,exist_ok=True);features=train.features("D19",c["idx"],marked)
    t=time.monotonic();model=train.fit_model("D19",features,c["a"]["target"][c["idx"]],0);fit_seconds=time.monotonic()-t
    joblib.dump(model,dest/"model.joblib");models.append(joblib.load(dest/"model.joblib"))
    result=dict(**meta,training_rows=n,model="Ridge alpha10",new_model_fits=1,reused_control_models=2,fit_seconds=fit_seconds,
        training_features_sha256=train.digest(features),training_target_sha256=train.digest(c["a"]["target"][c["idx"]]),phases={})
    payload={"training_indices":c["idx"]}
    for phase,code in [("development",1),("test",3)]:
        ids=train.indices("D19",code);assert not np.intersect1d(c["idx"],ids).size
        x=train.features("D19",ids);ps=[train.predict("D19",m,x) for m in models]
        for j in range(2):
            old=load(ROOT/control_receipts[j]["prediction"]);assert np.allclose(old[phase],ps[j],rtol=0,atol=1e-12)
        result["phases"][phase]=dict(indices_count=len(ids),metrics=[train.metrics("D19",ids,p) for p in ps],
            comparisons={tag:train.compare("D19",ids,ps[a],ps[b]) for tag,a,b in u.PAIRS})
        payload[phase+"_indices"]=ids
        for view,p in zip(["raw","represented","watermarked"],ps):payload[phase+"_"+view]=p
    np.savez_compressed(dest/"predictions.npz",**payload);run.write(dest/"record.json",result)
    print("TRAIN complete",result["phases"]["test"]["comparisons"]["watermark"],flush=True)
if __name__=="__main__":
    prepare()
    action=sys.argv[1] if len(sys.argv)>1 else "all"
    for name,fn in [("saved",saved),("mixed",mixed),("events",events),("training",training)]:
        if action in ("all",name):fn()
