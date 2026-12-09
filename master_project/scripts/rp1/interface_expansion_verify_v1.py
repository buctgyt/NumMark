"""Independent stored-artifact checks and targeted detector/task replay."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from scripts.rp1 import interface_expansion_v1 as run
def main():
    start=time.monotonic();freeze=run.read(run.CFG/"batch_freeze.json")
    for f,h in freeze["sources"].items():assert run.sha(ROOT/f)==h,f
    count=positive_count=null_count=task_count=0;models={};inputhashes={};records={}
    for did,name in run.pairs():
        p=run.read(run.CFG/did/(name+".json"))
        source=ROOT/p["source_prepared"]
        if str(source) not in inputhashes:
            assert run.sha(source)==p["source_prepared_sha256"]
            inputhashes[str(source.relative_to(ROOT))]=p["source_prepared_sha256"]
        for f in run.old.directory(did).iterdir():
            if f.suffix in {".npz",".pkl",".joblib",".json",".pt"} and f.name!="prepared.npz":
                models[str(f.relative_to(ROOT))]=run.sha(f)
        cal=[]
        for phase,n in [("development",1),("calibration",3),("validation",3)]:
            c=run.context(did,phase);obj=run.instance(did,name,phase,p)
            assert not np.intersect1d(c["idx"],c["negative"]).size
            assert np.all(c["a"]["split"][c["idx"]]==run.PHASES[phase])
            for r in range(n):
                folder=run.OUT/"execution"/did/name/phase/f"r{r}";rec=run.read(folder/"record.json")
                records[str((folder/"record.json").relative_to(ROOT))]=run.sha(folder/"record.json")
                for f,h in rec["artifacts"].items():assert run.sha(folder/f)==h
                with np.load(folder/"candidate.npz",allow_pickle=False) as z:
                    values=z["values"];assert np.array_equal(z["indices"],c["idx"])
                decoded=c["rep"].encode(values).reshape(c["x"].shape)
                delta=decoded-c["x"];bounds=np.minimum(10,np.floor(.01*c["rep"].std/c["rep"].quantum+1e-10))
                assert bool(np.all(abs(delta)<=bounds+1e-9))==rec["budget_pass"]
                assert np.count_nonzero(values!=c["represented"])==rec["changed_cells"]
                assert np.isfinite(values).all() and np.all(values>=c["lo"]) and np.all(values<=c["hi"])
                if c["ints"]:assert np.array_equal(values[...,c["ints"]],np.rint(values[...,c["ints"]]))
                side=run.read(folder/"side.json");key=bytes.fromhex(rec["key_hex"]);payload=bytes.fromhex(rec["payload_hex"])
                for label,xx in [("positive",decoded),("unmarked",c["x"]),("other_data",c["rep"].encode(c["a"]["values"][c["negative"]]).reshape(c["x"].shape))]:
                    det=obj.detect(xx,key,payload,side)
                    assert np.isclose(det["score"],rec[label]["score"],rtol=0,atol=1e-9),(did,name,phase,r,label)
                    assert det["bits"]==rec[label]["bits"]
                    positive_count+=1
                for trial in rec["null_trials"]:
                    if trial["family"] not in {0,7,38,58}:continue
                    bk=run.seed(did,name,phase,r,"null-key",trial["family"])
                    score=obj.detect(decoded if trial["input"]=="marked" else c["x"],bk,payload,side)["score"]
                    assert np.isclose(score,trial["score"],rtol=0,atol=1e-9)
                    null_count+=1
                if phase=="calibration":cal.append(rec)
                if phase=="validation":
                    threshold=np.nextafter(max(s for q in cal for s in [q["unmarked"]["score"],q["other_data"]["score"]]+[t["score"] for t in q["null_trials"]]),np.inf)
                    assert threshold==rec["validation"]["threshold"]
                    false=len({t["family"] for t in rec["null_trials"] if t["score"]>=threshold})
                    assert false==rec["validation"]["false_families"]
                    pred=np.load(folder/"prediction.npz",allow_pickle=False)["prediction"]
                    # Recompute the fixed task on r0 of every combination; the other saved predictions remain hash checked.
                    if r==0:
                        full=c["a"]["values"].copy();full[c["idx"]]=values
                        task=run.old.evaluate(did,full,"validation")
                        assert np.allclose(task["prediction"],pred,rtol=1e-10,atol=1e-10)
                        task_count+=1
                count+=1
        print("VERIFIED",did,name,flush=True)
    assert count==147
    run.write(run.OUT/"verification.json",dict(passed=True,records=count,stored_candidate_checks=count,
        positive_unmarked_other_replays=positive_count,selected_wrong_key_replays=null_count,
        frozen_threshold_checks=63,fixed_task_replays=task_count,
        source_sha256=freeze["sources"],input_sha256=inputhashes,task_input_model_sha256=models,record_sha256=records,
        seconds=time.monotonic()-start,
        limits="Wrong-key replay samples families0/7/38/58; remaining stored null scores retained, hash checked; task replay r0 per combination, r1/r2 predictions hash checked. Three credentials are not population detection rates."))
if __name__=="__main__":main()
