"""D135 fixed HTRU2 stress test. Preflight reads frozen inputs; run is exclusive."""
import csv
import json
import sys
import time
import traceback
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path[:0] = [str(ROOT / "scripts/rp1"), str(ROOT / "src"), str(ROOT)]
import robustness_single_config_v1 as old
import run_htru2_deletion_extension_20261117_v1 as ext
from benchmark_contract_v1 import native_information_bits, score_information_bits, require_admission
from htru2_deletion_receivers_v2 import extract as compact_extract
from qns_deletion_receivers_v4 import extract as qns_extract
from farfoura_rowwise_v2 import extract as far_extract

load, dump, sha = old.load, old.dump, old.sha
E = ROOT / "papers/dsit2026/evidence/mber_20261118"
base = ext.OLD / "datasets/htru2"
meta = ext.metadata()
meta["mask"] = np.load(base / "attack_mask.npy")
field = np.load(base / "noise.npy")
plans = {p["id"]: p for p in load(base / "attacks.json")}
noise, delete = plans["noise_0.01"], plans["delete_random_0.5"]
rows = delete["rows"]
conditions = [r for r in load(E / "conditions.json") if not r["zero"]]
scores = {r["method"]: r["mBER"] for r in load(E / "summary.json") if not r["zero"]}
specs = [s for s in load(ext.OUT / "sources.json") if s["method"] in scores]

def original(spec, kind, level):
    match, = [r for r in conditions if r["method"] == spec["method"] and r["attack"] == kind and r["level"] == level]
    return ROOT / match["source"]

def public_ids(s):
    return np.load(ROOT / s["ids"]) if s.get("ids") else np.asarray(["htru2/" + str(i) for i in meta["ids"]])

def preflight():
    assert len(specs) == len(scores) == 16 and len(rows) == len(set(rows)) == 1790
    order = sorted(range(3580), key=lambda i: old.hashlib.sha256(f"20261112/htru2/delete/{i}".encode()).digest())
    assert rows == sorted(order[:1790])
    assert np.array_equal(field, old.noise_field((3580,8), "htru2"))
    assert np.array_equal(meta["mask"][0].nonzero()[0], [0,2,3,4,6,7]) and (meta["mask"] == meta["mask"][0]).all()
    with np.load(ROOT / 'reports/rp1_k1_baselines_20261114/htru2/data/train.npz') as train:
        assert np.allclose(meta["sd"], train["x"].std(axis=0), rtol=1e-14, atol=0)
    hist = load(ext.OUT / "run_manifest.json")["files"]
    files = {}
    def record(path):
        path = Path(path)
        name = old.rel(path)
        digest = sha(path)
        if name in hist: assert hist[name] == digest, name
        files[name] = digest
    for f in [*base.glob("*"), E/"conditions.json", E/"summary.json", ext.OUT/"sources.json", Path(__file__)]:
        if f.is_file(): record(f)
    checks = []
    for s in specs:
        m = s["method"]
        a = require_admission(m, "htru2", "S1")
        for name in a['approved_source_sha256']:
            record(ROOT/name)
        for name in ["side","identity","ids","carrier"]:
            if s.get(name): record(ROOT / s[name])
        nx = original(s,"noise",.01); dx = original(s,"delete_random",.5)
        n, d = load(nx), load(dx)
        nf = nx.parent/"attacked.npy"
        df = ROOT/d["saved_attacked_array"] if "saved_attacked_array" in d else dx.parent/"attacked.npy"
        carrier = ROOT / s["carrier"] if s.get("carrier") else ROOT/s["source"]/"watermarked/carrier.csv"
        for f in [nx,dx,nf,df,carrier]: record(f)
        x = np.load(carrier) if s.get("carrier") else old.saved_carrier(s["row"],meta)
        assert sha(nf)==n["attacked_sha256"] and sha(df)==d.get("saved_attacked_sha256",d.get("attacked_sha256"))
        assert np.array_equal(np.load(nf),old.apply_attack(x,meta,noise,field)),m
        assert np.array_equal(np.load(df),x[rows]),m
        if (dx.parent/"received_ids.npy").exists():
            assert np.array_equal(np.load(dx.parent/"received_ids.npy"), public_ids(s)[rows])
        if s.get("identity"): assert load(ROOT/s["identity"])["canonical_public_ids"] == sorted(public_ids(s).tolist())
        checks.append(dict(method=m, receiver=s["receiver"], bits=s["bits"], noise=old.rel(nx),deletion=old.rel(dx),carrier=old.rel(carrier)))
    return dict(dataset="HTRU2",stage="S1",alpha=.01,beta=.01,deletion=.5,order=["frozen Gaussian perturbation","frozen record deletion"],attack_seed=20261112,protocol="3580 rows; beta times original training SD, 6 public fields; saved SHA256-ranked 1790 rows in original order",key="SHA256(K1-utility-20261114/key)",message="SHA256(K1-utility-20261114/message) first L bits",no_refit=True,repeats=1,conditions=checks,input_sha256=files)

def execute():
    assert load(OUT/"config.json")==preflight()
    with (OUT/"batch_started.json").open("x") as f: json.dump({"utc":old.now()},f)
    result=[]
    for s in specs:
        m=s["method"]; dest=OUT/m; dest.mkdir()
        dump(dest/"started.json",dict(utc=old.now(),receiver=s["receiver"],beta=.01,deleted=.5))
        try:
            start=time.monotonic()
            nf=original(s,"noise",.01); df=original(s,"delete_random",.5)
            y=old.apply_attack(np.load(nf.parent/"attacked.npy"),meta,delete,field)
            ids=public_ids(s)[rows]
            np.save(dest/"received.npy",y);np.save(dest/"ids.npy",ids)
            y=np.load(dest/"received.npy"); ids=np.load(dest/"ids.npy")
            side=load(ROOT/s["side"]) if s.get("side") else {}
            cols=[meta["features"].index(c) for c in s["mutable_columns"]]; q=np.asarray(s["quantum"])
            if m in ext.QNS:
                native=qns_extract(m,y[:,cols],ids,s["mutable_columns"],old.key(),q,side,load(ROOT/s["identity"]));bits=native["bits"]
            elif m in ext.COMPACT:
                native=compact_extract(m,y[:,cols],ids,old.key(),q,side,load(ROOT/s["identity"]));bits=native["bits"]
            elif m==ext.FAR:
                native=far_extract(y[:,cols],ids,s["mutable_columns"],old.key(),q,side);bits=native_information_bits(m,native,s["bits"])
            else:
                native=ext.native_generic(s,meta,y,delete,side);bits=native["final_information_bits"]
            dump(dest/"native.json",native)
            recovery=score_information_bits(bits,old.payload(s["bits"]))
            r=dict(method=m,bits=s["bits"],noise_BER=load(nf)["recovery"]["ber"],deletion_BER=load(df)["recovery"]["ber"],combined_BER=recovery["ber"],errors=recovery["errors"],erasures=recovery["erasures_counted_as_errors"],original_four_family_mBER=scores[m])
            dump(dest/"result.json",dict(**r,recovery=recovery,received_sha256=sha(dest/"received.npy"),ids_sha256=sha(dest/"ids.npy"),seconds=time.monotonic()-start,utc=old.now()))
            result.append(r);print(m,recovery["errors"],"/",s["bits"],flush=True)
        except Exception:
            (dest/"exception.log").write_text(traceback.format_exc());raise
    with (OUT/"paired_results.csv").open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        c=preflight()
        with (OUT/"config.json").open("x") as f:json.dump(c,f,indent=2)
        print("Confirmed both component inputs for all 16 conditions.")
    elif sys.argv[1:]==["run"]:execute()
