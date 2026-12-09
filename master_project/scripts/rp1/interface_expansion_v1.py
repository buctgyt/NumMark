"""Execute the 21 audited interface candidates under a versioned protocol."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import sys,csv,json,time,traceback,hashlib,argparse
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import domain_expansion_v5 as old
from watermark.benchmark import interface_expansion_v1 as methods
from watermark.benchmark import literature_adapters_v8 as lit
from watermark.benchmark.detection_protocol import upper_binomial
from watermark.benchmark.common import Incompatible
OUT=ROOT/"results/rp1_interface_expansion_v1";CFG=ROOT/"configs/rp1/interface_expansion_v1"
REPORT=ROOT/"reports/rp1_interface_expansion_v1"
PHASES={"train":0,"development":1,"calibration":2,"validation":3}
write,read,sha=old.write,old.read,old.sha
def pairs():
    with (ROOT/"reports/rp1_coverage_reaudit_v1/coverage_audit.csv").open(encoding="utf-8-sig") as f:
        return sorted((r["dataset"],r["method"]) for r in csv.DictReader(f) if r["audit_category"]=="parameter_or_interface")
def seed(*args):return lit.digest("interface-expansion-v1",*args)
@lru_cache(None)
def data(did):
    a,m=old.load(did);a=dict(a);m=dict(m)
    if did=="D03":
        with (ROOT/"reports/rp1_coverage_reaudit_v1/D03_time_mapping.csv").open(encoding="utf-8-sig") as f:rr=list(csv.DictReader(f))
        assert [r["record_id"] for r in rr]==a["row_ids"].astype(str).tolist()
        ts=np.array([r["timestamp"] for r in rr],dtype="datetime64[h]").astype(np.int64)
        a["sample_index"]=ts-ts[0];a["entity"]=np.zeros(len(ts),int);m["sample_interval_seconds"]=3600
    if did=="D16":a["sample_index"]=np.arange(len(a["values"]));a["entity"]=np.zeros(len(a["values"]),int)
    return a,m
@lru_cache(None)
def context(did,phase):
    a,m=data(did);rep,fit,ints,lo,hi=old.training(did)
    mask=a["split"]==PHASES[phase]
    if did not in {"D09","D10"}:mask &= a.get("eligible",np.ones(len(mask),bool))
    allidx=np.flatnonzero(mask)
    cap=16 if a["values"].ndim==4 else (64 if a["values"].ndim==3 else 512)
    if phase=="train":cap=256 if a["values"].ndim<4 else 4
    n=min(cap,len(allidx)//2)
    if n<1:raise Incompatible("No disjoint samples")
    idx=allidx[:n];negative=allidx[n:2*n];raw=a["values"][idx]
    ticks=rep.encode(raw);represented=rep.decode(ticks).astype(raw.dtype);x=ticks.reshape(-1,raw.shape[-1])
    if raw.ndim>=3:
        length=raw.shape[-2];segments=[(i,i+length) for i in range(0,len(x),length)]
    else:
        starts=[0]
        for i in range(1,len(idx)):
            boundary=idx[i]!=idx[i-1]+1
            if "sample_index" in a:boundary |= a["sample_index"][idx[i]]!=a["sample_index"][idx[i-1]]+1
            if "entity" in a:boundary |= a["entity"][idx[i]]!=a["entity"][idx[i-1]]
            if boundary:starts.append(i)
        starts.append(len(idx));segments=list(zip(starts[:-1],starts[1:]))
    return dict(a=a,m=m,rep=rep,fit=fit,ints=ints,lo=lo,hi=hi,idx=idx,negative=negative,raw=raw,ticks=ticks,
                represented=represented,x=x,segments=segments)
def parameters(did,name):
    c=context(did,"development");raw=c["raw"]
    p=dict(dataset=did,method=name,budget_ticks=10,physical_sd_fraction=.01)
    if name=="ECGMetadata":
        length=raw.shape[-2] if raw.ndim>=3 else min(168,max(b-a for a,b in c["segments"]))
        info=max(n for n in [4,8,16,32] if 3*(n//4*7)<=length)
        p.update(length=length,information_bits=info,power=.5,coded_bits=info//4*7)
    elif name=="Shehab":
        groups=max(2,min(64,2**int(np.floor(np.log2(max(2,len(c["idx"])//20))))))
        p.update(partitions=groups,information_bits=min(groups,32),minimum=10,
                 payload_distribution="uniform random bit strings conditioned on containing both 0 and 1")
    elif name=="Energy-frequency-NN":p.update(length=8 if did in {"D07","D18"} else 30,information_bits=16,training_steps=1200)
    elif name=="DEM-DCT":p.update(size=4,information_bits=8)
    elif name=="SensorStream":p.update(information_bits=16)
    else:p.update(information_bits=64)
    return p
def instance(did,name,phase,p):
    c=context(did,phase);x=c["x"]
    if name=="ECGMetadata":return methods.ECG(c["segments"],p["length"],p["information_bits"],p["power"])
    if name=="Shehab":return methods.Shehab([str(c["a"]["row_ids"][i]) for i in c["idx"]],p["partitions"],p["information_bits"])
    if name=="DEM-DCT":return methods.DEM(c["a"],c["m"],c["idx"],x)
    if name=="Energy-frequency-NN":return methods.Energy(c["a"],c["m"],c["idx"],p["length"],OUT/"training"/did/"checkpoint.pt")
    if name=="SensorStream":
        obj=lit.SensorStreams(c["segments"]);obj.p=dict(profile="unchanged-SensorStream-real-time-interface-v1")
        obj.original_required=False
        return obj
    metadata=dict(c["m"],_entity=c["a"]["entity"][c["idx"]])
    return methods.Legacy(name,x,c["a"]["row_ids"][c["idx"]],c["a"]["field_names"],did,c["fit"],metadata,
                          c["a"]["sample_index"][c["idx"]],x)
def prepare(did,name):
    path=CFG/did/(name+".json")
    if path.exists():
        previous=read(path)
        changed=any(sha(ROOT/f)!=h for f,h in previous["code_sha256"].items())
        if not changed:return previous
        if list((OUT/"execution"/did/name/"calibration").glob("r*/record.json")):raise ValueError("Cannot revise after calibration")
        history=previous.get("development_revisions",[])
        history.append(dict(configuration_sha256=sha(path),code_sha256=previous["code_sha256"],
                            parameters={k:v for k,v in previous.items() if k not in {"code_sha256","development_revisions"}}))
    else:history=[]
    p=parameters(did,name)
    p.update(selection="one structure-based profile fixed from development input, not validation outcomes",
             phases={"development":1,"calibration":3,"validation":3},null_families={"calibration":39,"validation":59},
             threshold="nextafter(maximum of all calibration wrong-key, unmarked, other-data scores)",
             representation=context(did,"development")["rep"].to_dict(),
             source_prepared=str(old.directory(did).relative_to(ROOT)/"prepared.npz"),
             source_prepared_sha256=sha(old.directory(did)/"prepared.npz"),
             metadata_sha256=sha(old.directory(did)/"metadata.json"),
             model_sources={str(f.relative_to(ROOT)):sha(f) for f in old.directory(did).iterdir() if f.suffix in {".pkl",".joblib",".pt"}},
             code_sha256={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),Path(methods.__file__),Path(lit.__file__),Path(old.__file__)]},
             score_scope="correct credential detection; incomplete messages allowed; negatives retained separately",
             task_scope="existing fixed model/definition; validation only; no task retraining")
    p["development_revisions"]=history
    write(path,p);return p
def payload(did,name,phase,r,n):
    i=0
    while True:
        b=seed(did,name,phase,r,"payload",i)[:(n+7)//8]
        if name!="Shehab" or len(set(methods.payload_bits(b,n)))==2:return b
        i+=1
@lru_cache(None)
def controls(did):
    c=context(did,"validation");folder=OUT/"controls"/did
    if (folder/"record.json").exists():return read(folder/"record.json"),np.load(folder/"arrays.npz",allow_pickle=False)["prediction"]
    base=old.evaluate(did,c["a"]["values"],"validation")
    values=c["a"]["values"].copy();values[c["idx"]]=c["represented"]
    represented=old.evaluate(did,values,"validation")
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"arrays.npz",prediction=represented["prediction"],original_prediction=base["prediction"],indices=c["idx"])
    rec=dict(original_metrics=base["metrics"],represented_metrics=represented["metrics"],
             indices=c["idx"],arrays_sha256=sha(folder/"arrays.npz"))
    write(folder/"record.json",rec)
    return rec,np.asarray(represented["prediction"])
def run_one(did,name,phase,r,p):
    folder=OUT/"execution"/did/name/phase/f"r{r}";path=folder/"record.json"
    if path.exists():
        rec=read(path)
        accepted=[sha(CFG/did/(name+".json"))]
        if phase=="development":accepted += [h["configuration_sha256"] for h in p.get("development_revisions",[])]
        assert rec["configuration_sha256"] in accepted
        for f,h in rec.get("artifacts",{}).items():assert sha(folder/f)==h
        return rec
    c=context(did,phase);t0=time.monotonic();folder.mkdir(parents=True,exist_ok=True)
    key=seed(did,name,phase,r,"key");msg=payload(did,name,phase,r,p["information_bits"])
    method=instance(did,name,phase,p);t=time.monotonic()
    proposed,side,diag=method.embed(c["x"],key,msg);embed_seconds=time.monotonic()-t
    projected=c["rep"].project(proposed.reshape(c["ticks"].shape),c["ticks"],10)
    candidate=c["rep"].decode(projected).astype(c["raw"].dtype)
    np.savez_compressed(folder/"candidate.npz",indices=c["idx"],values=candidate);write(folder/"side.json",side)
    candidate=np.load(folder/"candidate.npz",allow_pickle=False)["values"];side=read(folder/"side.json")
    decoded=c["rep"].encode(candidate).reshape(c["x"].shape)
    t=time.monotonic();positive=method.detect(decoded,key,msg,side);detect_seconds=time.monotonic()-t
    unmarked=method.detect(c["x"],key,msg,side)
    other=method.detect(c["rep"].encode(c["a"]["values"][c["negative"]]).reshape(c["x"].shape),key,msg,side)
    trials=[]
    for j in range(p["null_families"].get(phase,0)):
        bk=seed(did,name,phase,r,"null-key",j)
        for label,xx in [("marked",decoded),("unmarked",c["x"])]:
            result=method.detect(xx,bk,msg,side);trials.append(dict(family=j,input=label,score=result["score"]))
    diff=decoded-c["x"];bound=np.minimum(10,np.floor(.01*c["rep"].std/c["rep"].quantum+1e-10))
    flat=candidate.reshape(-1,candidate.shape[-1]);reference=c["represented"].reshape(flat.shape)
    sd=np.where(c["rep"].std>0,c["rep"].std,1)
    rec=dict(dataset=did,method=name,phase=phase,repeat=r,status="evaluated_including_failures",
        configuration_sha256=sha(CFG/did/(name+".json")),key_hex=key.hex(),payload_hex=msg.hex(),
        positive=positive,unmarked=unmarked,other_data=other,null_trials=trials,
        information_bits=p["information_bits"],method_parameters=method.p,original_required=getattr(method,"original_required",False),
        side_bytes=(folder/"side.json").stat().st_size,diagnostics=diag,embed_seconds=embed_seconds,detect_seconds=detect_seconds,
        budget_pass=bool((abs(diff)<=bound+1e-9).all()),field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=c["lo"]).all() and (flat<=c["hi"]).all() and (not c["ints"] or np.array_equal(flat[:,c["ints"]],np.rint(flat[:,c["ints"]])))),
        max_tick_change=float(abs(diff).max()),changed_cells=int(np.count_nonzero(candidate!=c["represented"])),
        support_cells=candidate.size,support_samples=len(c["idx"]),
        watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-c["represented"])/sd)**2))),
        field_mean_change=(flat.mean(0)-reference.mean(0)).tolist(),field_variance_change=(flat.var(0)-reference.var(0)).tolist(),
        score_scope="input_support_statistics; full phase fixed task below")
    if phase=="validation":
        cal=[read(OUT/"execution"/did/name/"calibration"/f"r{i}"/"record.json") for i in range(3)]
        threshold=float(np.nextafter(max([s for q in cal for s in [q["unmarked"]["score"],q["other_data"]["score"]]+[v["score"] for v in q["null_trials"]]]),np.inf))
        false=sum(any(v["score"]>=threshold for v in trials if v["family"]==j) for j in range(59))
        upper=upper_binomial(false,59)
        rec["validation"]=dict(threshold=threshold,positive_accepted=positive["score"]>=threshold,
            unmarked_accepted=unmarked["score"]>=threshold,other_data_accepted=other["score"]>=threshold,
            false_families=false,families=59,conditional_upper95=upper,
            detection_checks_pass=positive["score"]>=threshold and unmarked["score"]<threshold and other["score"]<threshold and upper<=.05)
        baseline,baseline_prediction=controls(did)
        values=c["a"]["values"].copy();values[c["idx"]]=candidate;t=time.monotonic()
        task=old.evaluate(did,values,"validation");pred=np.asarray(task["prediction"])
        delta=pred-baseline_prediction;np.savez_compressed(folder/"prediction.npz",prediction=pred)
        rec.update(task_metrics=task["metrics"],task_constraints=task.get("task_constraints",task.get("constraints",{})),
            task_seconds=time.monotonic()-t,original_task=baseline["original_metrics"],represented_task=baseline["represented_metrics"],
            full_prediction_change_rmse=float(np.sqrt(np.mean(delta**2))),full_prediction_change_max=float(abs(delta).max()),
            changed_prediction_entries=int(np.count_nonzero(delta)),scored_prediction_entries=pred.size,
            calibration_records={str((OUT/"execution"/did/name/"calibration"/f"r{i}"/"record.json").relative_to(ROOT)):sha(OUT/"execution"/did/name/"calibration"/f"r{i}"/"record.json") for i in range(3)})
    rec["seconds"]=time.monotonic()-t0
    rec["artifacts"]={f.name:sha(f) for f in folder.iterdir() if f.name!="record.json"}
    write(path,rec);print("EVALUATED",did,name,phase,r,positive["score"],flush=True);return rec
def combo(did,name,development_only=False):
    p=prepare(did,name)
    for f,h in p["code_sha256"].items():
        if sha(ROOT/f)!=h:raise ValueError("Frozen code changed: "+f)
    if name=="Energy-frequency-NN":
        checkpoint=OUT/"training"/did/"checkpoint.pt"
        if not checkpoint.exists():
            c=context(did,"train");maps=methods.temporal_layout(c["a"],c["m"],c["idx"],length=p["length"],limit=1024)
            write(checkpoint.parent/"plan.json",dict(parameters=p,training_indices=c["idx"],maps_sha256=hashlib.sha256(maps.tobytes()).hexdigest(),selection="final checkpoint, seed5617, training only"))
            methods.train_energy(c["x"],maps,p["length"],checkpoint,write)
        trainpath=checkpoint.parent/"checkpoint_hash.json"
        if trainpath.exists():assert read(trainpath)["sha256"]==sha(checkpoint)
        else:write(trainpath,dict(sha256=sha(checkpoint)))
    for phase,n in [("development",1),("calibration",3),("validation",3)]:
        if development_only and phase!="development":break
        for r in range(n):run_one(did,name,phase,r,p)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--dataset");parser.add_argument("--method");parser.add_argument("--development",action="store_true")
    args=parser.parse_args()
    for did,name in pairs():
        if args.dataset and did!=args.dataset or args.method and name!=args.method:continue
        try:combo(did,name,args.development)
        except Exception as exc:
            write(OUT/"errors"/did/(name+".json"),dict(dataset=did,method=name,type=type(exc).__name__,reason=str(exc),traceback=traceback.format_exc()))
            print("ERROR",did,name,repr(exc),flush=True)
if __name__=="__main__":main()
