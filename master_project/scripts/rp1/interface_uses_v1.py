"""Complete existing use evaluations for interface-v1 saved artifacts."""
from pathlib import Path
import sys,json,csv,hashlib,time
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import interface_expansion_v1 as run
from scripts.rp1 import scientific_existing_v1 as se,scientific_expansion_v2 as sx
from scripts.rp1 import evaluation_revision_v1 as ev
OUT=ROOT/"results/rp1_interface_uses_v1";REP=ROOT/"reports/rp1_interface_uses_v1";CFG=ROOT/"configs/rp1/interface_uses_v1/protocol.json"
PAIRS=[("representation",0,1),("watermark",1,2),("total",0,2)]
SCI={"D04","D07","D09","D10","D13","D14","D18","D19","D21","D22"}
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def csvwrite(p,rr):
    p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rr for k in r))
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rr:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def prepare():
    if CFG.exists():return run.read(CFG)
    sources={}
    for did,name in run.pairs():
        if did not in SCI|{"D15"}:continue
        for i in range(3):
            folder=run.OUT/"execution"/did/name/"validation"/f"r{i}"
            for p in folder.iterdir():
                if p.is_file():sources[str(p.relative_to(ROOT))]=run.sha(p)
    for f in [Path(__file__),Path(se.__file__),Path(sx.__file__),Path(ev.__file__),
              ROOT/"results/rp1_evaluation_revision_v1/camels_training_references.json",
              ROOT/"results/rp1_scientific_expansion_v2/air_calendar.npz",ROOT/"results/rp1_scientific_expansion_v2/gas_context.npz",
              ROOT/"results/rp1_parameter_anomaly_v1/anomaly_model/model.npz",ROOT/"results/rp1_parameter_anomaly_v1/anomaly_model/record.json",
              ROOT/"results/rp1_zero_cluster_v1/cluster_model/model.npz",ROOT/"configs/rp1/use_depth_v1/protocol.json",
              ROOT/"results/rp1_task_model_validation_v1/selection.json",ROOT/"results/rp1_task_model_validation_v1/models/D22/extra_trees_balanced/model.joblib"]:
        sources[str(f.relative_to(ROOT))]=run.sha(f)
    cfg=dict(sources=sources,science_pairs=[(d,m) for d,m in run.pairs() if d in SCI],three_views=["raw","represented","watermarked"],
        scopes=["full_validation","embedding_support"],same_definitions=True,new_embedding_for_science=0,
        supplemental=["Hydraulic fixed anomaly model","RNA fixed centers","RNA paired re-clustering","Gas frozen ExtraTrees"],
        necessary_new_input="one Hydraulic mixed64-cycle ECG artifact, same parameters and transferred threshold; no new calibration or stability claim",
        exclusions="No new dataset or all-method training/independent-input/attack grid. Existing representative-study scopes remain explicit.",
        positive_detection="read source records; no science-driven threshold or parameter changes")
    run.write(CFG,cfg);return cfg
def get(did,name,i):
    c=run.context(did,"validation")
    ids=np.flatnonzero(c["a"]["split"]==3)
    if did not in {"D09","D10"}:ids=ids[c["a"].get("eligible",np.ones(len(c["a"]["split"]),bool))[ids]]
    pos=np.searchsorted(ids,c["idx"]);assert np.array_equal(ids[pos],c["idx"])
    folder=run.OUT/"execution"/did/name/"validation"/f"r{i}"
    r=run.read(folder/"record.json")
    with np.load(folder/"candidate.npz",allow_pickle=False) as z:values=z["values"];assert np.array_equal(z["indices"],c["idx"])
    raw=c["a"]["values"][ids].astype(float);represented=raw.copy();marked=raw.copy()
    represented[pos]=c["represented"];marked[pos]=values
    return c,ids,pos,[raw,represented,marked],r,folder
def record_metrics(did,name,i,mm,spec,scopes,meta,payload,details):
    for pair,_,_ in PAIRS:
        for metric,unit,kind in spec:
            v=np.asarray(mm[pair][metric]);payload[pair+"__"+metric]=v
            for scope,mask in scopes:
                details.append(dict(dataset=did,method=name,repeat=i,comparison=pair,scope=scope,metric=metric,unit=unit,kind=kind,
                                    **se.aggregate(v[mask],kind),**meta,**(dict(changed_day_count=int(round(np.sum(v[mask]**2)*32)),changed_day_fraction=float(np.mean(v[mask]**2))) if did=="D19" and metric in {"high_flow_days","low_flow_days","zero_flow_days"} else {})))
def science():
    cfg=prepare();details=[];art=[];gasrows=[]
    for did,name in cfg["science_pairs"]:
        for i in range(3):
            c,ids,pos,xs,r,folder=get(did,name,i)
            meta=dict(source_record=str((folder/"record.json").relative_to(ROOT)),source_sha256=run.sha(folder/"record.json"),
                candidate_sha256=run.sha(folder/"candidate.npz"),information_bits=r["information_bits"],side_bytes=r["side_bytes"],
                correct_credential_detected=r["validation"]["positive_accepted"],
                negative_checks_pass=r["validation"]["detection_checks_pass"],support_samples=len(pos),
                full_samples=len(ids),modified_cells=r["changed_cells"])
            support=np.zeros(len(ids),bool);support[pos]=True
            fields=c["a"]["field_names"].astype(str).tolist()
            payload=dict(indices=ids,support_positions=pos)
            scopes=[("full_validation",np.ones(len(ids),bool)),("embedding_support",support)]
            if did=="D04":
                # Native event catalogue and DHW evaluation are already in the source record.
                run.write(OUT/"science"/did/name/f"r{i}.json",dict(**meta,action="reused_existing_event_and_DHW_result",
                    original=r["original_task"],represented=r["represented_task"],watermarked=r["task_metrics"]))
                art.append(dict(dataset=did,method=name,repeat=i,action="reuse",**meta))
                continue
            if did in se.DATASETS:
                views=[se.derive(did,x,fields) for x in xs];mm=se.metrics(did,views);spec=se.SPECS[did]
            elif did=="D10":
                with np.load(ROOT/"results/rp1_scientific_expansion_v2/air_calendar.npz") as z:
                    assert np.array_equal(z["indices"],ids);groups=z["groups"];days=z["day_names"]
                views=[sx.day_view(x,groups,fields) for x in xs];mm=sx.day_metrics(views);spec=sx.SPECS[did]
                touched=support[groups].any(1);scopes=[("all_complete_days",np.ones(len(groups),bool)),("support_touched_complete_days",touched)]
                payload.update(groups=groups,day_names=days,touched_days=touched)
                meta.update(complete_days=len(groups),touched_complete_days=int(touched.sum()),excluded_support_hours=int(len(pos)-support[groups].sum()))
            elif did=="D22":
                with np.load(ROOT/"results/rp1_scientific_expansion_v2/gas_context.npz") as z:
                    assert np.array_equal(z["indices"],ids);scale=z["scale"];batch=z["batch"];truth=z["target"]
                mm=sx.gas_metrics(xs,scale);spec=sx.SPECS[did]
                centers=[{(int(g),int(b)):x[(truth==g)&(batch==b)].mean(0)/scale for g in np.unique(truth) for b in np.unique(batch)} for x in xs]
                for pair,a,b in PAIRS:
                    for gas in np.unique(truth):
                        for b1,b2 in [(8,9),(8,10),(9,10)]:
                            va=centers[a][int(gas),b2]-centers[a][int(gas),b1];vb=centers[b][int(gas),b2]-centers[b][int(gas),b1]
                            gasrows.append(dict(dataset=did,method=name,repeat=i,comparison=pair,gas=int(gas),batch_a=b1,batch_b=b2,
                                response_difference_rmse=float(np.sqrt(np.mean((vb-va)**2))),
                                reference_difference_rms=float(np.sqrt(np.mean(va**2))),
                                support_a=int(np.count_nonzero(support&(truth==gas)&(batch==b1))),
                                support_b=int(np.count_nonzero(support&(truth==gas)&(batch==b2)))))
                payload.update(batch=batch,target=truth)
            else:
                if did=="D07":
                    views=[ev.pde_quantities(x) for x in xs]
                    units={"speed":"source_velocity","velocity_energy_proxy":"squared_source_velocity","divergence":"velocity/source_grid_index",
                           "vorticity":"velocity/source_grid_index","frame_mean_energy_proxy":"squared_source_velocity"}
                elif did=="D18":
                    views=[]
                    for x in xs:
                        grid=x.reshape(-1,4,4,8,5)[...,0]
                        views.append(dict(temperature_increment=np.diff(x[...,0],axis=-1),
                            temperature_adjacent_difference=np.concatenate([np.diff(grid,axis=1).reshape(len(x),-1),np.diff(grid,axis=2).reshape(len(x),-1)],axis=1),
                            surface_pressure=x[...,1]))
                    units=dict(temperature_increment="K",temperature_adjacent_difference="K",surface_pressure="Pa")
                else:
                    refs=run.read(ROOT/"results/rp1_evaluation_revision_v1/camels_training_references.json")
                    basins=c["a"]["basin_id"][ids];views=[ev.flow_quantities(x,basins,refs) for x in xs]
                    units={k:("fraction" if "fraction" in k else "dimensionless_indicator_RMS" if "days" in k else "mm/32days" if k=="runoff_depth32_mm" else "mm/day") for k in views[0]}
                    payload["basin_id"]=basins
                mm={};spec=[(k,units[k],"error") for k in views[0]]
                for pair,a,b in PAIRS:
                    mm[pair]={}
                    for k in views[0]:
                        va,vb=views[a][k],views[b][k]
                        delta=(va!=vb).astype(float) if va.dtype==bool else vb-va
                        mm[pair][k]=np.sqrt(np.mean(np.asarray(delta).reshape(len(ids),-1)**2,axis=1))
                # Retain signed/range summaries of derived quantities as well as per-record RMS.
                allq=[]
                for pair,a,b in PAIRS:
                    for k in views[0]:allq.append(dict(comparison=pair,quantity=k,unit=units[k],**ev.comparison(views[a][k],views[b][k])))
                run.write(OUT/"science"/did/name/f"r{i}_quantity_changes.json",allq)
            record_metrics(did,name,i,mm,spec,scopes,meta,payload,details)
            dest=OUT/"science"/did/name/f"r{i}.npz";dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**payload)
            art.append(dict(dataset=did,method=name,repeat=i,action="computed",output=str(dest.relative_to(ROOT)),sha256=run.sha(dest),**meta))
        print("SCIENCE",did,name,flush=True)
    csvwrite(REP/"scientific_metrics.csv",details);csvwrite(REP/"scientific_artifacts.csv",art);csvwrite(REP/"gas_batch_changes.csv",gasrows)
    run.write(OUT/"science_receipt.json",dict(combinations=len(cfg["science_pairs"]),artifacts=len(art),metric_rows=len(details),
        reused=sum(r["action"]=="reuse" for r in art),computed=sum(r["action"]=="computed" for r in art),gas_batch_rows=len(gasrows),new_embeddings=0))
if __name__=="__main__":science()
