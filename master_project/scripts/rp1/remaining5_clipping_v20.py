#!/usr/bin/env python3
"""Exploratory clipping activation check; freezes protocol before its nine runs."""
import argparse
from pathlib import Path
import time
import numpy as np
import remaining5_v20 as v
g, a = v.g, v.algorithms
OUT = v.OUT/"clipping_activation"
CFG = g.ROOT/"configs/rp1/remaining5_v20/clipping_activation.json"


def initialize():
    if CFG.exists():
        raise FileExistsError(CFG)
    cfg = dict(id="v20_clipping_activation", created_utc=g.base.now(),
        motivation="All original v20 clipped and unclipped saved products were identical; clipping was inactive. This new design follows that observation and is exploratory.",
        datasets=v.read(v.CFG)["datasets"], repeats=3, rms_C=.05, max_C=.05,
        pairing="Same key, carrier and amplitude as existing unclipped B3; only pre-quantization residual clipping changes.",
        control_root=str((v.OUT/"runs").relative_to(g.ROOT)),
        detection="Use already frozen 2009 threshold; original and wrong-key checks, no recalibration",
        science="Same MHW/DHW implementation and full original scoring positions",
        source_sha256={str(p.relative_to(g.ROOT)):v.sha(p) for p in (Path(__file__), Path(a.__file__), v.CFG)},
        interpretation="Causal effect of clipping conditional on this carrier/input, no independently held-out validation claim.")
    v.dump(CFG, cfg);v.dump(OUT/"protocol.json", cfg)


def run():
    cfg = v.read(CFG)
    for p, h in cfg["source_sha256"].items():
        assert v.sha(g.ROOT/p) == h
    threshold = v.read(v.OUT/"calibration.json")["threshold"]
    rows = []
    for dataset in cfg["datasets"]:
        g.init_worker(dataset);s=g.STATE
        x=s["q"].astype(float)*s["scale"]
        blocks=a.spatial_blocks(s["c"])
        for rep in range(cfg["repeats"]):
            folder=OUT/"runs"/dataset/f"r{rep:03d}"
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/"metrics.json").exists():
                rows.append(v.read(folder/"metrics.json"));continue
            start=time.monotonic();k=v.key(s,"embedding",rep)
            floating,diag=a.near_lossless_embed(x,blocks,k,cfg["rms_C"],cfg["max_C"],clipped=True)
            z=g.base.save_candidate(folder,s["q"],np.rint(floating/s["scale"]).astype(np.int16))
            y=z.astype(float)*s["scale"]
            control_dir=v.OUT/"runs"/dataset/"unclipped_B3"/f"r{rep:03d}"
            control=g.base.load_candidate(control_dir,s["q"])
            control_metrics=v.read(control_dir/"metrics.json")
            # Validate paired candidate before comparing scientific outcomes.
            floating_control,_=a.near_lossless_embed(x,blocks,k,cfg["rms_C"],cfg["max_C"],clipped=False)
            np.testing.assert_array_equal(np.rint(floating_control/s["scale"]).astype(np.int16),control)
            detections=[]
            for label,data,dk in [("positive",y,k),("Original",x,k)]:
                score=a.near_lossless_score(data,blocks,dk)
                detections.append(dict(stage=label,score=score,accepted=bool(score>=threshold)))
            false_families=0
            for j in range(20 if rep==0 else 1):
                nk=v.key(s,f"wrong-key/{rep}",j);fam=[]
                for label,data in [("Original",x),("marked",y)]:
                    score=a.near_lossless_score(data,blocks,nk)
                    r=dict(stage="wrong_key",data=label,family=j,score=score,accepted=bool(score>=threshold))
                    detections.append(r);fam.append(r["accepted"])
                false_families+=any(fam)
            delta=(z.astype(np.int64)-s["q"].astype(np.int64))*s["scale"]
            row=dict(dataset=dataset,repeat=rep,method=v.NEAR,setting="clipping_activation",
                detected=detections[0]["accepted"],Original_accepted=detections[1]["accepted"],
                wrong_key_accepted_families=false_families,
                changed_vs_unclipped=int(np.count_nonzero(z!=control)),
                input_RMS_C=float(np.sqrt(np.mean(delta**2))),input_max_C=float(abs(delta).max()),
                actual_use_status="not_evaluated_no_sourced_operational_requirement",
                **g.science_score(s,z,folder))
            for name in ("input_RMS_C","input_max_C","MHW_changes","MHW_category_changes",
                         "DHW_ge4_changes","DHW_ge8_changes","DHW_max_C_weeks"):
                row[name+"_unclipped"]=control_metrics[name]
                row[name+"_clipped_minus_unclipped"]=row[name]-control_metrics[name]
            v.dump(folder/"detection.json",detections)
            v.dump(folder/"metadata.json",dict(diagnostics=diag,control=str(control_dir.relative_to(g.ROOT)),
                control_candidate_sha256=v.sha(control_dir/"candidate.npz"),runtime_s=time.monotonic()-start,
                files_sha256={p.name:v.sha(p) for p in folder.iterdir() if p.is_file()}))
            v.dump(folder/"metrics.json",row);rows.append(row)
            print(dataset,rep,"clipped",row["changed_vs_unclipped"],flush=True)
    v.write_csv(OUT/"paired_results.csv",rows)
    assert len(rows)==9 and all(r["changed_vs_unclipped"]>0 for r in rows)
    v.dump(OUT/"verification.json",dict(status="PASS",runs=9,unclipped_pairs_reproduced=9,
        clipping_active_all_runs=True,scientific_outcome_direction_not_assumed=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["initialize","run"])
    args=parser.parse_args()
    initialize() if args.stage=="initialize" else run()
