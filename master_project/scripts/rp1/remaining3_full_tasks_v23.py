#!/usr/bin/env python3
"""v23: fixed-task evaluation of three named experimental implementations."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import hmac
from pathlib import Path
import time
import traceback
import numpy as np
import remaining3_v22 as old
import boundary_validation_v14 as b
from watermark import literature_v23 as adapter

g, a = old.g, old.a
OUT = g.ROOT / "results/rp1_remaining3_full_tasks_v23"
CFG = g.ROOT / "configs/rp1/remaining3_full_tasks_v23/protocol.json"
DATASETS = ["weekly_2020", "weekly_2022", "weekly_2019"]
METHODS = {k:old.METHODS[k] for k in ("ga", "bio", "mic")}
read, dump, sha, write_csv = g.read, g.dump, g.sha, g.write_csv


def key(s, domain, repeat):
    return hmac.new(s["root"], f"RP1-v23/{s['dataset']}/{domain}/{repeat}".encode(), hashlib.sha256).digest()


def config():
    cfg = read(CFG)
    for name, expected in cfg["source_sha256"].items():
        assert sha(g.ROOT/name) == expected, name
    return cfg


def initialize():
    if CFG.exists():
        raise FileExistsError("Protocol already frozen")
    paths = [Path(__file__), Path(adapter.__file__), Path(a.__file__), old.CFG,
             old.OUT/"mic_model.npz", old.OUT/"calibration.json", old.OUT/"delivery_manifest.json",
             OUT/"identity_register.json", g.ROOT/"tests/test_literature_v23.py",
             g.ROOT/"scripts/rp1/reconstruct_grouped_budget_v13.py",
             g.ROOT/"scripts/rp1/verify_grouped_budget_v13.py",
             g.ROOT/"scripts/rp1/diagnose_remaining3_v23.py",
             g.ROOT/"scripts/rp1/boundary_validation_v14.py", Path(g.__file__), g.CFG,
             g.core.POD/"representation.npz", g.core.POD/"reconstruction_model.npz",
             g.core.POD/"missing_masks.npz", g.core.LSTM/"paired_original/seed_0/trained_lstm.pt",
             g.ROOT/"results/rp1_temporal_pod_diagnostics_v19/pod_supports.npz"]
    cfg = dict(
        id="rp1_remaining3_full_tasks_v23", created_utc=g.base.now(),
        authorization="User: clarify identity, complete task evaluation and explain failures; benchmark allows failed methods.",
        methods=METHODS, datasets=DATASETS, budgets=g.BUDGETS, repeats=3,
        settings="All v22 primary settings retained. Biomedical weekly frame32; four-level Haar and same pilot/owner counts. No artificial samples or cross-cell concatenation.",
        daily="Read-only link of all81 primary and54 MIC control products from v22; same recorded scientific calculations.",
        weekly="81 new primary products; all retained including detection/budget/input failures; 324 fixed task evaluations.",
        sampling="Previously studied periods, new keys; not untouched independent test data. weekly2020 is the inherited52-week index interval.",
        MIC_model="Transfer the frozen daily2007 centers/weights; explicit eight-day to eight-week semantic change. No new fitting.",
        calibration=dict(dataset="weekly_cal", negative_keys=99,
                         rule="max(3.719016,nextafter(max Original score,+inf))",
                         inference="Empirical calibration only; no population FPR guarantee."),
        negatives="Every product Original/correct key; repeat0 has20 marked/Original wrong-key families, repeats1/2 each have1; one-bit wrong claim for message methods; errors remain unknown.",
        input="Native int16; no clipping. Shared B1/B2/B3 research budgets and existing weekly uncertainty constraints; unknown uncertainty separate.",
        tasks="Unchanged fixed POD rank64 with three missing masks; fixed LSTM seed0 CUDA inference; no model training; full continuous LSTM context.",
        common_scoring="v19 predefined original, pairwise/triple hidden intersections and full-field sensitivity supports.",
        failure_probes=dict(
            bio="Daily and weekly all9 year/repeat combinations: margin0 paired with original strengths; positive decoding and native distortion; diagnostic intervention only, no promoted method/configuration.",
            mic="Original-background plus added-watermark exact score decomposition; channel weight/quantization bins; compare native control hashes; no threshold adjustment.",
            science="All81 existing primary daily products: label change at directly edited versus unchanged date/cell; DHW84-day edited-history check.",
        ),
        inference="Descriptive three repeats per configuration; task RMSE change and output change separate. Tolerance0,1e-4,1e-3,1e-2 are analysis scenarios, not operational requirements.",
        identity="Two principle prototypes, one2016 companion adaptation; does not resolve missing original-paper equations or2017 equivalence.",
        source_sha256={str(p.relative_to(g.ROOT)):sha(p) for p in paths},
    )
    dump(CFG, cfg)
    dump(OUT/"protocol.json", cfg)
    print("Frozen v23 protocol", flush=True)


def calibrate():
    config()
    if (OUT/"calibration.json").exists():
        raise FileExistsError("Calibration already frozen")
    s = g.load_state("weekly_cal")
    x = s["q"]*s["scale"]
    scores = [a.mic_score(x, key(s, "calibration", i)) for i in range(99)]
    dump(OUT/"calibration.json", dict(
        dataset=s["dataset"], dates=s["dates"].astype(str).tolist(),
        original_sha256=g.base.arrhash(s["q"]), scores=scores,
        threshold=max(3.719016, float(np.nextafter(max(scores), np.inf))),
        model_sha256=sha(old.OUT/"mic_model.npz")))
    print("Weekly threshold frozen", flush=True)


def state(dataset):
    return b.state(dataset) if dataset == "weekly_2019" else g.load_state(dataset)


def embed(s, method, index, k, bits):
    if method != "bio":
        return old.embed(s, method, index, k, bits, old.model())
    floating, side, diag = adapter.bio_embed(s["q"]*s["scale"], k, bits, [.0025,.0125,.025][index])
    q = np.rint(floating/s["scale"])
    if not np.isfinite(q).all() or q.min() <= -32768 or q.max() >= 32767:
        raise ValueError("Native overflow/nonfinite values; no clipping")
    return q.astype(np.int16), side, diag


def decode(s, q, method, k, side, bits):
    try:
        if method == "mic":
            score = a.mic_score(q*s["scale"], k)
            return dict(status="computed", accepted=score > read(OUT/"calibration.json")["threshold"], score=score)
        decoded = a.ga_decode(q, k, side) if method == "ga" else adapter.bio_decode(q*s["scale"], k)
        value = decoded.pop("bits")
        return dict(status="computed", accepted=bool(np.array_equal(value,bits)),
                    BER=float(np.mean(value != bits)), decoded_bits=value.tolist(), **decoded)
    except Exception as error:
        return dict(status="decoder_failed", accepted=False, error=str(error))


def run(dataset):
    cfg, s = config(), state(dataset)
    dest = OUT/"data"/dataset
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/"input.npz", original=s["q"], scale=s["scale"], dates=s["dates"],
                        indices=s["c"]["indices"], sigma=s["sigma"])
    dump(dest/"manifest.json", dict(dataset=dataset, native_sha256=g.base.arrhash(s["q"]),
                                    file_sha256=sha(dest/"input.npz"), shape=s["q"].shape))
    for method in METHODS:
        for index, budget in enumerate(cfg["budgets"]):
            for repeat in range(3):
                folder = OUT/"runs"/dataset/(method+"_"+budget["id"])/f"r{repeat:03d}"
                if (folder/"metrics.json").exists():
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                start = time.monotonic()
                k = key(s, "embedding", repeat)
                bits = np.unpackbits(np.frombuffer(key(s, "message", repeat)[:2], np.uint8))
                row = dict(dataset=dataset, branch="weekly", method_key=method, method=METHODS[method],
                           point=method+"_"+budget["id"], budget=budget["id"], repeat=repeat, batch="v23")
                try:
                    packed, side, diag = embed(s, method, index, k, bits)
                    z = g.base.save_candidate(folder, s["q"], packed)
                    np.testing.assert_array_equal(z, packed)
                    np.savez_compressed(folder/"side.npz", **side)
                    side = dict(np.load(folder/"side.npz"))
                    positive = decode(s,z,method,k,side,bits)
                    original = decode(s,s["q"],method,k,side,bits)
                    negatives = []
                    for j in range(20 if repeat == 0 else 1):
                        nk = key(s,f"negative/{repeat}",j)
                        negatives.append(dict(
                            family=j, original=decode(s,s["q"],method,nk,side,bits),
                            marked=decode(s,z,method,nk,side,bits)))
                    failures = sum(n[c]["status"] != "computed" for n in negatives for c in ("original","marked"))
                    accepted = sum(n["original"]["accepted"] or n["marked"]["accepted"] for n in negatives)
                    wrong = None
                    if method != "mic" and positive["status"] == "computed":
                        claim = bits.copy()
                        claim[0] ^= 1
                        wrong = bool(np.array_equal(positive["decoded_bits"],claim))
                    complete = failures == 0 and original["status"] == "computed"
                    identity = positive["accepted"] and complete and not original["accepted"] and not accepted and not wrong
                    constraints = b.constraints(s,z)
                    budget_met = constraints["input_RMS_C"] <= budget["rms_C"]+1e-12 and constraints["input_max_C"] <= budget["max_C"]+1e-12
                    row.update(status="computed", detected=positive["accepted"], BER=positive.get("BER"),
                               information_bits=16 if method != "mic" else 0,
                               original_accepted=original["accepted"], negative_families=len(negatives),
                               wrong_key_accepted_families=accepted, negative_decoder_errors=failures,
                               negative_complete=complete, identity_detection_checks_passed=bool(identity),
                               budget_met=budget_met, observed_gate=bool(identity and constraints["input_constraints_met"]),
                               budget_gate=bool(identity and constraints["input_constraints_met"] and budget_met),
                               original_needed_for_detection=False, scientific_labels_used=False,
                               side_bytes=(folder/"side.npz").stat().st_size,
                               actual_use_status="not_evaluated", **constraints)
                    if method == "ga":
                        np.testing.assert_array_equal(a.ga_restore(z,side),s["q"])
                        row["restoration_exact"] = True
                    if method == "mic":
                        diag.update(adapter.correlation_terms(s["q"]*s["scale"],z*s["scale"],k))
                    dump(folder/"detection.json",dict(positive=positive,original=original,
                         wrong_one_bit_claim_accepted=wrong,wrong_key_families=negatives))
                    dump(folder/"diagnostics.json",diag)
                    dump(folder/"metadata.json",dict(
                        key_sha256=hashlib.sha256(k).hexdigest(), message_hex=np.packbits(bits).tobytes().hex() if method != "mic" else None,
                        original_sha256=g.base.arrhash(s["q"]),packed_sha256=g.base.arrhash(z),
                        parameters=dict(method=method,budget=budget,index=index,frame_length=32 if method=="bio" else 8)))
                except Exception as error:
                    row.update(status="runtime_failed",error=str(error),traceback=traceback.format_exc())
                row["runtime_s"] = time.monotonic()-start
                dump(folder/"metrics.json",row)
                print(dataset, method, budget["id"], repeat, row["status"],
                      "detected",row.get("detected"),"RMS",row.get("input_RMS_C"),flush=True)


def reconstruct(dataset, device, replay=False):
    config()
    import reconstruct_grouped_budget_v13 as r
    r.OUT = OUT
    if not replay:
        r.run(dataset,device)
    else:
        import verify_grouped_budget_v13 as verify
        previous = verify.g.OUT
        try:
            verify.g.OUT = OUT
            verify.replay_reconstruction(dataset,device)
        finally:
            verify.g.OUT = previous


def verify_candidates(dataset):
    config()
    s, checks = state(dataset), []
    for p in sorted((OUT/"runs"/dataset).glob("*/*/metrics.json")):
        row = read(p)
        if row["status"] != "computed":
            raise ValueError("Runtime failure requires separate review: "+str(p))
        method, repeat = row["method_key"], row["repeat"]
        k = key(s,"embedding",repeat)
        bits = np.unpackbits(np.frombuffer(key(s,"message",repeat)[:2],np.uint8))
        z, side, _ = embed(s,method,int(row["budget"][-1])-1,k,bits)
        np.testing.assert_array_equal(z,g.base.load_candidate(p.parent,s["q"]))
        assert g.base.arrhash(z) == read(p.parent/"metadata.json")["packed_sha256"]
        assert decode(s,z,method,k,side,bits) == read(p.parent/"detection.json")["positive"]
        for name,value in b.constraints(s,z).items():
            assert value == row[name], (p,name)
        if method == "ga":
            np.testing.assert_array_equal(a.ga_restore(z,side),s["q"])
        checks.append(str(p.relative_to(g.ROOT)))
    assert len(checks) == 27
    dump(OUT/("verification_"+dataset+".json"),dict(status="PASS",products=27,positive_replays=27,
                                                   constraint_replays=27,restorations=9,runs=checks))
    print("Verified candidates",dataset,27,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["init","calibrate","run","reconstruct","replay","verify"])
    parser.add_argument("--dataset",default="weekly_2020")
    parser.add_argument("--device",default="cuda:1")
    args = parser.parse_args()
    if args.stage == "init": initialize()
    elif args.stage == "calibrate": calibrate()
    elif args.stage == "run": run(args.dataset)
    elif args.stage == "verify": verify_candidates(args.dataset)
    else: reconstruct(args.dataset,args.device,replay=args.stage=="replay")
