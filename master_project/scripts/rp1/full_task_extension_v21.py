#!/usr/bin/env python3
"""v21: full fixed-task extension of the two explicitly scoped v20 adapters."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
from pathlib import Path
import time
import numpy as np
import grouped_budget_v13 as g
import boundary_validation_v14 as b
import remaining5_v20 as v20
from watermark import literature_v20 as algorithms

OUT = g.ROOT/"results/rp1_full_task_extension_v21"
CFG = g.ROOT/"configs/rp1/full_task_extension_v21/protocol.json"
DATASETS = ["weekly_2020", "weekly_2022", "weekly_2019"]
DEM, NEAR = v20.DEM, v20.NEAR
dump, read, sha, write_csv = g.dump, g.read, g.sha, g.write_csv

def key(s, domain, index):
    return hmac.new(s["root"], f"RP1-v21/{s['dataset']}/{domain}/{index}".encode(), hashlib.sha256).digest()

def initialize():
    if CFG.exists():
        raise FileExistsError("Protocol already frozen")
    paths = [Path(__file__), Path(algorithms.__file__),
             g.ROOT/"scripts/rp1/remaining5_v20.py",
             g.ROOT/"scripts/rp1/grouped_budget_v13.py",
             g.ROOT/"scripts/rp1/boundary_validation_v14.py",
             g.ROOT/"scripts/rp1/reconstruct_grouped_budget_v13.py",
             g.ROOT/"scripts/rp1/run_expanded_panel_v9.py",
             g.CFG, g.core.POD/"representation.npz",
             g.core.POD/"reconstruction_model.npz",
             g.core.POD/"missing_masks.npz",
             g.core.LSTM/"paired_original/seed_0/trained_lstm.pt",
             g.ROOT/"results/rp1_remaining5_v20/use_comparison.csv",
             g.ROOT/"results/rp1_remaining5_v20/delivery_manifest.json",
             g.ROOT/"results/rp1_boundary_validation_v14/all_trials.csv"]
    p = dict(id="rp1_full_task_extension_v21", created_utc=g.base.now(),
        authorization="Complete full-task comparison of the two new baselines; advance mechanism checks for remaining three.",
        methods=[DEM, NEAR], budgets=g.BUDGETS, datasets=DATASETS, repeats=3,
        selection="All three frozen v20 strengths retained without tuning on weekly results.",
        calibration=dict(dataset="weekly_cal", keys=40,
            rule="max(3.719016, nextafter(max Original correlation, +inf)); frozen before any embedding",
            interpretation="Empirical calibration, not certified population false-positive rate"),
        periods="Previously studied periods; independent embedding keys, not untouched test years. weekly_2020 inherits 2019-12-29 through 2020-12-20.",
        daily="Link 54 baseline products from v20 with corrected identity checks; controls remain separate. No regenerated daily products.",
        weekly="54 new native products; all 216 evaluations use original fixed POD x 3 masks and fixed LSTM seed 0; no training.",
        scoring="Original model supports plus v19 shared hidden supports and full-field sensitivity; full-field includes observed positions.",
        uncertainty="weekly_2019 uses v14 verified sigma aligned to reference dates; other years use current v13 source loader.",
        negative_controls="Original; paired marked/Original wrong keys: 20 families at repeat 0, one family at repeats 1/2; DEM wrong one-bit claim. Rolled Original diagnostic is not a negative identity control.",
        interpretation="Observed identity/input gate and measured research budgets remain separate; scientific equality and tolerance sensitivity are research requirements, not operational usability.",
        adaptation="Unchanged v20 SST-feature/unit-weight DEM-DCT (16 bits, Original reference) and companion-supported simplified spatial Haar near-lossless (keyed presence, 0 decoded bits).",
        not_claimed=["complete original-paper reproduction", "attack robustness", "operational suitability", "statistically established low false-positive rate", "equal payload or auxiliary-information cost"],
        source_sha256={str(p.relative_to(g.ROOT)):sha(p) for p in paths})
    dump(CFG, p); dump(OUT/"protocol.json", p)
    print("Protocol frozen", flush=True)

def verify_source():
    p=read(CFG)
    for name, expected in p["source_sha256"].items():
        assert sha(g.ROOT/name)==expected, name
    return p

def calibrate():
    verify_source()
    path=OUT/"calibration.json"
    if path.exists(): return read(path)
    s=g.load_state("weekly_cal"); blocks=algorithms.spatial_blocks(s["c"])
    x=s["q"].astype(float)*s["scale"]
    scores=[]
    for i in range(40):
        k=key(s,"calibration",i)
        scores.append(dict(draw=i, score=algorithms.near_lossless_score(x,blocks,k),
                           key_sha256=hashlib.sha256(k).hexdigest()))
    p=dict(dataset=s["dataset"], original_sha256=g.base.arrhash(s["q"]),
           dates=s["dates"].astype(str).tolist(), scores=scores, blocks=len(blocks),
           threshold=max(3.719016,float(np.nextafter(max(r["score"] for r in scores),np.inf))))
    dump(path,p); print("Calibration frozen",p["threshold"],flush=True)
    return p

def run_dataset(dataset):
    cfg=verify_source(); threshold=read(OUT/"calibration.json")["threshold"]
    s=b.state(dataset) if dataset=="weekly_2019" else g.load_state(dataset)
    x=s["q"].astype(float)*s["scale"]; blocks=algorithms.spatial_blocks(s["c"])
    assert len(blocks)>0
    data=OUT/"data"/dataset; data.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(data/"input.npz",original=s["q"],dates=s["dates"],
        indices=s["c"]["indices"],scale=s["scale"],blocks=blocks,sigma=s["sigma"])
    dump(data/"manifest.json",dict(dataset=dataset,file_sha256=sha(data/"input.npz"),
        native_sha256=g.base.arrhash(s["q"]),scoring_cells=x.shape[0],
        complete_block_cells=len(blocks)*64,dates=s["dates"].astype(str).tolist()))
    rows=[]
    for budget in cfg["budgets"]:
        for method in cfg["methods"]:
            short="dem" if method==DEM else "near"
            point=short+"_"+budget["id"]
            for rep in range(cfg["repeats"]):
                folder=OUT/"runs"/dataset/point/f"r{rep:03d}"
                if (folder/"metrics.json").exists():
                    rows.append(read(folder/"metrics.json")); continue
                folder.mkdir(parents=True,exist_ok=True); start=time.monotonic()
                k=key(s,"embedding",rep)
                bits=np.unpackbits(np.frombuffer(key(s,"message",rep)[:2],dtype=np.uint8))
                if method==DEM:
                    floating,side,diag=algorithms.dem_embed(x,blocks,k,bits,budget["rms_C"],budget["max_C"])
                    np.savez_compressed(folder/"side.npz",**side); side=dict(np.load(folder/"side.npz"))
                else:
                    floating,diag=algorithms.near_lossless_embed(x,blocks,k,budget["rms_C"],budget["max_C"])
                    side={}; dump(folder/"side.json",dict(function="keyed presence",information_bits=0))
                q=np.rint(floating/s["scale"])
                assert np.isfinite(q).all() and q.min()>-32768 and q.max()<32767
                z=g.base.save_candidate(folder,s["q"],q.astype(np.int16)); y=z.astype(float)*s["scale"]
                def decode(data,tested_key,original=x):
                    if method==DEM:
                        return v20.evaluate_message(algorithms.dem_decode(data,original,blocks,tested_key,side),bits)
                    score=algorithms.near_lossless_score(data,blocks,tested_key)
                    return dict(score=score,accepted=bool(score>=threshold),BER=None)
                draws=[dict(stage="positive",**decode(y,k)),dict(stage="Original",**decode(x,k))]
                nf=20 if rep==0 else 1; false_families=0
                for j in range(nf):
                    nk=key(s,f"wrong-key/{rep}",j)
                    ff=[dict(stage="wrong_key",data=label,family=j,**decode(a,nk))
                        for label,a in (("Original",x),("marked",y))]
                    draws.extend(ff); false_families+=any(d["accepted"] for d in ff)
                wrong_reference=None; wrong_claim=None
                if method==DEM:
                    wrong_reference=decode(y,k,original=np.roll(x,1,axis=1))
                    draws.append(dict(stage="wrong_reference_one_week_roll",**wrong_reference))
                    claim=bits.copy(); claim[0]^=1
                    wrong_claim=v20.evaluate_message(algorithms.dem_decode(y,x,blocks,k,side),claim)
                    draws.append(dict(stage="wrong_single_bit_claim",**wrong_claim))
                identity=bool(draws[0]["accepted"] and not draws[1]["accepted"]
                              and not false_families and not(wrong_claim and wrong_claim["accepted"]))
                c=b.constraints(s,z)
                budget_met=bool(c["input_RMS_C"]<=budget["rms_C"]+1e-12 and c["input_max_C"]<=budget["max_C"]+1e-12)
                row=dict(dataset=dataset,branch="weekly",method=method,point=point,budget=budget["id"],repeat=rep,
                    status="computed",batch="v21",is_baseline=True,information_bits=16 if method==DEM else 0,
                    coded_bits=16 if method==DEM else 0,detected=draws[0]["accepted"],BER=draws[0]["BER"],
                    correct_Original_accept=draws[1]["accepted"],null_accepted=false_families,
                    wrong_key_families=nf,wrong_key_accepted_families=false_families,
                    wrong_reference_accepted=wrong_reference["accepted"] if wrong_reference else None,
                    wrong_claim_accepted=wrong_claim["accepted"] if wrong_claim else None,
                    identity_detection_checks_passed=identity,original_required=method==DEM,
                    original_reference_bytes=int(s["q"].nbytes) if method==DEM else 0,
                    side_bytes=sum(p.stat().st_size for p in folder.glob("side.*")),
                    complete_block_cells=len(blocks)*64,scoring_cells=x.shape[0],
                    observed_gate=identity and c["input_constraints_met"],budget_met=budget_met,
                    detection_budget_input_joint=identity and c["input_constraints_met"] and budget_met,
                    actual_use_status="not_evaluated_no_sourced_operational_requirement",**c)
                dump(folder/"detection.json",draws)
                dump(folder/"metadata.json",dict(parameters=budget,key_sha256=hashlib.sha256(k).hexdigest(),
                    message_hex=bytes(np.packbits(bits)).hex() if method==DEM else None,diagnostics=diag,
                    original_sha256=g.base.arrhash(s["q"]),marked_sha256=g.base.arrhash(z),
                    runtime_s=time.monotonic()-start,
                    files_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
                dump(folder/"metrics.json",row); rows.append(row)
                print(dataset,point,rep,"detected",row["detected"],"joint",row["detection_budget_input_joint"],round(time.monotonic()-start,1),flush=True)
    write_csv(OUT/"runs"/dataset/"metrics.csv",rows)
    return dict(dataset=dataset,products=len(rows))

def reconstruct(dataset,device,replay=False):
    import reconstruct_grouped_budget_v13 as r
    r.OUT=OUT
    if replay:
        import verify_grouped_budget_v13 as v
        # Redirect verifier output only; g.load_state must retain its original data/config roots.
        old=v.g.OUT
        try:
            v.g.OUT=OUT
            v.replay_reconstruction(dataset,device)
        finally: v.g.OUT=old
    else: r.run(dataset,device)

def verify_candidates():
    cfg=verify_source(); checks=[]
    for dataset in cfg["datasets"]:
        s=b.state(dataset) if dataset=="weekly_2019" else g.load_state(dataset)
        x=s["q"].astype(float)*s["scale"]; blocks=algorithms.spatial_blocks(s["c"])
        for p in sorted((OUT/"runs"/dataset).glob("*/r*/metrics.json")):
            row=read(p); meta=read(p.parent/"metadata.json")
            for name,expected in meta["files_sha256"].items(): assert sha(p.parent/name)==expected
            k=key(s,"embedding",row["repeat"])
            bits=np.unpackbits(np.frombuffer(key(s,"message",row["repeat"])[:2],dtype=np.uint8))
            budget=meta["parameters"]
            if row["method"]==DEM:
                floating,side,_=algorithms.dem_embed(x,blocks,k,bits,budget["rms_C"],budget["max_C"])
                np.testing.assert_array_equal(side["selected"],np.load(p.parent/"side.npz")["selected"])
            else:
                floating,_=algorithms.near_lossless_embed(x,blocks,k,budget["rms_C"],budget["max_C"])
            z=g.base.load_candidate(p.parent,s["q"])
            np.testing.assert_array_equal(z,np.rint(floating/s["scale"]).astype(np.int16))
            cc=b.constraints(s,z)
            for name,value in cc.items(): assert value==row[name],(p,name)
            if row["method"]==DEM:
                decoded=v20.evaluate_message(algorithms.dem_decode(z*s["scale"],x,blocks,k,side),bits)
                assert decoded["accepted"]==row["detected"]
            else:
                score=algorithms.near_lossless_score(z*s["scale"],blocks,k)
                np.testing.assert_allclose(score,read(p.parent/"detection.json")[0]["score"],rtol=0,atol=0)
            checks.append(str(p.parent.relative_to(g.ROOT)))
    assert len(checks)==54
    dump(OUT/"verification_candidates.json",dict(status="PASS",native_exact_replays=len(checks),
         detection_positive_replays=len(checks),constraint_replays=len(checks),runs=checks))
    print("Verified 54 weekly candidates",flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("stage",choices=["init","embed","reconstruct","verify","replay"])
    ap.add_argument("--device",default="cuda:1"); args=ap.parse_args()
    if args.stage=="init": initialize()
    elif args.stage=="embed":
        calibrate()
        with ProcessPoolExecutor(max_workers=3) as pool: print(list(pool.map(run_dataset,DATASETS)),flush=True)
        rows=[read(p) for p in sorted((OUT/"runs").glob("*/*/r*/metrics.json"))]
        assert len(rows)==54; write_csv(OUT/"all_trials.csv",rows)
    elif args.stage=="verify": verify_candidates()
    else:
        verify_source()
        for ds in DATASETS: reconstruct(ds,args.device,replay=args.stage=="replay")
if __name__=="__main__": main()
