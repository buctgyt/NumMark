#!/usr/bin/env python3
"""Development/transfer pilot; source-incomplete prototypes remain explicit."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
import argparse
import hashlib
import hmac
from pathlib import Path
import time
import traceback

import netCDF4
import numpy as np
import grouped_budget_v13 as g
from watermark import literature_v22 as a

OUT = g.ROOT / "results/rp1_remaining3_v22"
CFG = g.ROOT / "configs/rp1/remaining3_v22/protocol.json"
METHODS = {
    "ga": "GADEW-principle-OISST-prototype",
    "bio": "Biomedical-SVDD-ICPR2016-OISST-adapted",
    "mic": "MIC-channel-sensitivity-OISST-prototype",
    "mic_uniform": "MIC-uniform-allocation-control",
    "mic_sensitive": "MIC-sensitive-allocation-control",
}
dump, read, sha, write_csv = g.dump, g.read, g.sha, g.write_csv


def key(s, domain, repeat):
    return hmac.new(s["root"], f"RP1-v22/{s['dataset']}/{domain}/{repeat}".encode(), hashlib.sha256).digest()


def initialize():
    if CFG.exists():
        raise FileExistsError("Frozen protocol exists")
    sources = [Path(__file__), Path(a.__file__), g.ROOT/"tests/test_literature_v22.py",
               OUT/"source_register.json", Path(g.__file__),
               g.ROOT/"scripts/rp1/daily_mhw_dhw_v1.py"]
    config = dict(
        id="rp1_remaining3_v22", created_utc=g.base.now(),
        authorization="User requested resolving remaining three and applying them to data; OISST adaptation already permitted.",
        scope="Daily real-OISST runnable pilot; not full task/main-panel promotion.",
        methods=METHODS, primary_methods=["ga", "bio", "mic"],
        source_status=dict(ga="core-principle prototype; original objective/map/detector unverified",
                           bio="2016 companion-based adaptation; indexed primary mechanism, no full PDF verified",
                           mic="core-principle prototype; original strength/displacement/detector equations unverified"),
        datasets=["daily_2020", "daily_2024", "daily_2025"],
        periods="Previously used project data; 2020 development-period application and 2024/2025 retrospective transfer, NOT untouched tests.",
        fit=dict(dataset="daily_2007", method="mic", records=4096, seed=22002,
                 labels="four frozen unsupervised SST clusters; no scientific event labels"),
        calibration=dict(dataset="daily_2009", method="mic", negative_keys=99,
                         rule="max(3.719016,nextafter(max Original-key scores,+inf))",
                         meaning="Empirical threshold; year exchangeability and population 1% FPR not established"),
        budgets=g.BUDGETS, repeats=3, negative_families_every_product=20,
        settings=dict(ga=dict(max_ticks=[1,5,10], population=20, generations=30, records=512, bits=16),
                      bio=dict(margin_C=[.0025,.0125,.025], frame=64, reference_bits=128,
                               coded_payload_bits=512, information_bits=16,
                               wavelet="four-level orthonormal Haar, odd/even subframes",
                               update="literal indexed Eq8 linear energy ratio; not target-energy equality",
                               features="all four approximation coefficients, pair centered and frame energy normalized",
                               classifier="signed SVDD with negative reference examples; gamma .125 nu .1; SLSQP",
                               extraction="retrain only on received key-derived pilot frames; no owner payload or Original"),
                      mic=dict(amplitude_C=[.001,.01,.05], channels=8,
                               allocation="inverse RMS classifier margin gradient, unit RMS channel weights",
                               carrier="local additive keyed PN, blind centered correlation, presence only",
                               controls=["equal weights", "direct sensitivity weights"],
                               cost="shared frozen centers/weights, no Original for detection")),
        selection="All settings and failures retained; no test/scientific-result tuning.",
        negatives="Original/correct key; marked and Original/wrong key per family; wrong-one-bit declaration for message methods. Decoder errors remain unknown.",
        native="int16 source scale, persist/reload before detection and science; no evaluator clipping",
        science="Existing MHW/DHW climatologies and full contextual years, all 932/422 original scoring positions; unchanged surrounding data",
        inference="Descriptive 3 repeats per configuration/year. Pilot does not establish stable low FPR, robustness or operational use.",
        deferred=["weekly POD/LSTM", "attack robustness", "unseen geography", "original GADEW/MIC complete mechanism verification"],
        source_sha256={str(p.relative_to(g.ROOT)):sha(p) for p in sources},
    )
    dump(CFG, config)
    dump(OUT/"protocol.json", config)
    print("Frozen v22 protocol", flush=True)


def config():
    cfg = read(CFG)
    for name, expected in cfg["source_sha256"].items():
        if sha(g.ROOT/name) != expected:
            raise ValueError("Frozen source changed: "+name)
    return cfg


def fit_and_calibrate():
    config()
    if (OUT/"calibration.json").exists():
        raise FileExistsError("Calibration is frozen")
    s = g.load_state("daily_2007")
    model = a.mic_fit(s["q"]*s["scale"])
    np.savez_compressed(OUT/"mic_model.npz", **model)
    dump(OUT/"fit.json", dict(dataset=s["dataset"], source_array_sha256=g.base.arrhash(s["q"]),
                             model_sha256=sha(OUT/"mic_model.npz"), training_rows=4096,
                             method="fixed nearest-centroid unsupervised classification"))
    s = g.load_state("daily_2009")
    x = s["q"]*s["scale"]
    scores = [a.mic_score(x, key(s, "calibration", i)) for i in range(99)]
    dump(OUT/"calibration.json", dict(
        dataset=s["dataset"], original_sha256=g.base.arrhash(s["q"]), scores=scores,
        threshold=max(3.719016, float(np.nextafter(max(scores), np.inf))),
        model_sha256=sha(OUT/"mic_model.npz"),
        scope="MIC prototype and its two allocation controls only",
    ))
    print("MIC model/threshold frozen", flush=True)


def model():
    expected = read(OUT/"calibration.json")["model_sha256"]
    if sha(OUT/"mic_model.npz") != expected:
        raise ValueError("Model changed")
    return dict(np.load(OUT/"mic_model.npz"))


def embed(s, method, index, k, payload, fitted):
    x = s["q"].astype(float)*s["scale"]
    if method == "ga":
        q, side, diag = a.ga_embed(s["q"], k, payload, [1,5,10][index])
        return q, side, diag
    if method == "bio":
        floating, side, diag = a.bio_embed(x, k, payload, [.0025,.0125,.025][index])
    else:
        variant = {"mic":"inverse_sensitivity", "mic_uniform":"uniform_control",
                   "mic_sensitive":"sensitive_control"}[method]
        floating, side, diag = a.mic_embed(x, k, fitted, [.001,.01,.05][index], variant)
    q = np.rint(floating/s["scale"])
    if not np.isfinite(q).all() or q.min() <= -32768 or q.max() >= 32767:
        raise ValueError("Nonfinite/native overflow; no clipping")
    return q.astype(np.int16), side, diag


def decode(s, q, method, k, side, payload):
    try:
        if method == "ga":
            result = a.ga_decode(q, k, side)
        elif method == "bio":
            result = a.bio_decode(q.astype(float)*s["scale"], k)
        else:
            score = a.mic_score(q.astype(float)*s["scale"], k)
            return dict(status="computed", accepted=score > read(OUT/"calibration.json")["threshold"], score=score)
        bits = result.pop("bits")
        return dict(status="computed", accepted=bool(np.array_equal(bits, payload)),
                    BER=float(np.mean(bits != payload)), decoded_bits=bits.tolist(), **result)
    except Exception as error:
        return dict(status="decoder_failed", accepted=False, error=str(error))


def export_netcdf(s, q, method, destination):
    with netCDF4.Dataset(destination, "w") as ds:
        ds.createDimension("cell", q.shape[0])
        ds.createDimension("time", q.shape[1])
        for field in ("lat", "lon"):
            variable = ds.createVariable(field, "f8", ("cell",))
            variable[:] = s["c"][field]
            variable.units = "degrees_north" if field == "lat" else "degrees_east"
        t = ds.createVariable("time", "i4", ("time",))
        t.units, t.calendar = "days since 1982-01-01", "standard"
        t[:] = s["c"]["time_ids"]
        variable = ds.createVariable("sst", "i2", ("cell", "time"), zlib=True, fill_value=-32768)
        variable.scale_factor, variable.add_offset, variable.units = s["scale"], 0., "degree_Celsius"
        variable.set_auto_maskandscale(False)
        variable[:] = q
        ds.method = METHODS[method]
        ds.status = "Experimental OISST subset; see metrics.json for detection and scientific results"
        ds.source = s["dataset"]
    with netCDF4.Dataset(destination) as ds:
        ds["sst"].set_auto_maskandscale(False)
        np.testing.assert_array_equal(ds["sst"][:], q)


def run(dataset):
    cfg, fitted = config(), model()
    g.init_worker(dataset)
    s = g.STATE
    dump(OUT/"inputs"/(dataset+".json"), dict(
        dataset=dataset, original_sha256=g.base.arrhash(s["q"]), shape=s["q"].shape,
        scale=s["scale"], dates=[str(s["dates"][s["ev"]][0]), str(s["dates"][s["ev"]][-1])],
        climatology_sha256={name:sha(g.core.REF/name) for name in ("mhw_climatology.npz","dhw_climatology.npz")},
    ))
    for method in METHODS:
        for index, budget in enumerate(cfg["budgets"]):
            for repeat in range(cfg["repeats"]):
                folder = OUT/"runs"/dataset/(method+"_"+budget["id"])/f"r{repeat:03d}"
                if (folder/"metrics.json").exists():
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                start = time.monotonic()
                row = dict(dataset=dataset, method=METHODS[method], method_key=method,
                           budget=budget["id"], repeat=repeat, primary=method in cfg["primary_methods"])
                try:
                    k = key(s, "embedding", repeat)
                    payload = np.unpackbits(np.frombuffer(key(s, "message", repeat)[:2], np.uint8))
                    packed, side, diagnostic = embed(s, method, index, k, payload, fitted)
                    z = g.base.save_candidate(folder, s["q"], packed)
                    np.testing.assert_array_equal(z, packed)
                    np.savez_compressed(folder/"side.npz", **side)
                    side = dict(np.load(folder/"side.npz"))
                    positive = decode(s,z,method,k,side,payload)
                    original = decode(s,s["q"],method,k,side,payload)
                    negatives = []
                    for j in range(cfg["negative_families_every_product"]):
                        nk = key(s, f"negative/{repeat}", j)
                        negatives.append(dict(
                            family=j, original=decode(s,s["q"],method,nk,side,payload),
                            marked=decode(s,z,method,nk,side,payload),
                        ))
                    negative_errors = sum(
                        r[label]["status"] != "computed" for r in negatives for label in ("original","marked"))
                    false_families = sum(r["original"]["accepted"] or r["marked"]["accepted"] for r in negatives)
                    wrong_claim = None
                    if method in ("ga","bio") and positive["status"] == "computed":
                        flipped = payload.copy()
                        flipped[0] ^= 1
                        wrong_claim = bool(np.array_equal(positive["decoded_bits"], flipped))
                    dump(folder/"detection.json", dict(
                        positive=positive, original=original, wrong_one_bit_claim_accepted=wrong_claim,
                        wrong_key_families=negatives))
                    ticks = z.astype(np.int64)-s["q"].astype(np.int64)
                    delta = ticks*s["scale"]
                    changed = ticks != 0
                    rms, maximum = float(np.sqrt(np.mean(delta**2))), float(abs(delta).max())
                    missing = int(np.count_nonzero(changed & (s["err"] < 0)))
                    violate = int(np.count_nonzero(changed & (s["err"] >= 0) & (abs(ticks) >= s["err"])))
                    invalid = int(np.count_nonzero((z < -300) | (z > 4500)))
                    within_budget = rms <= budget["rms_C"]+1e-12 and maximum <= budget["max_C"]+1e-12
                    detected = positive["status"] == "computed" and positive["accepted"]
                    negative_complete = negative_errors == 0 and original["status"] == "computed"
                    gate = bool(detected and negative_complete and not original["accepted"] and
                                false_families == 0 and not wrong_claim and not (missing or violate or invalid))
                    row.update(status="computed", information_bits=16 if method in ("ga","bio") else 0,
                               detected=detected, detection_status=positive["status"], BER=positive.get("BER"),
                               original_accepted=original["accepted"], wrong_key_accepted_families=int(false_families),
                               negative_families=len(negatives), negative_decoder_errors=int(negative_errors),
                               negative_complete=negative_complete, input_RMS_C=rms,input_max_C=maximum,
                               modified_values=int(changed.sum()),budget_met=within_budget,
                               missing_uncertainty_modified=missing,uncertainty_violations=violate,
                               invalid_values=invalid,input_constraints_met=not(missing or violate or invalid),
                               observed_gate=gate, budget_gate=bool(gate and within_budget),
                               side_bytes=(folder/"side.npz").stat().st_size,
                               scientific_labels_used=False, original_needed_for_detection=False)
                    if method == "ga":
                        row["restoration_exact"] = bool(np.array_equal(a.ga_restore(z, side), s["q"]))
                        if not row["restoration_exact"]:
                            raise AssertionError("GA recovery differs from Original")
                    if method.startswith("mic"):
                        diagnostic.update(a.mic_diagnostics(s["q"]*s["scale"], z*s["scale"], fitted))
                    row.update(g.science_score(s,z,folder))
                    row["MHW_joint"] = bool(row["budget_gate"] and row["MHW_changes"] == 0)
                    row["DHW48_joint"] = bool(row["budget_gate"] and row["DHW_ge4_changes"] == 0 and row["DHW_ge8_changes"] == 0)
                    row["actual_use_status"] = "not_evaluated"
                    dump(folder/"diagnostics.json", diagnostic)
                    dump(folder/"metadata.json", dict(
                        parameters=dict(method=method,budget=budget,index=index),
                        key_sha256=hashlib.sha256(k).hexdigest(),message_hex=payload.tobytes().hex(),
                        packed_sha256=g.base.arrhash(z),source_sha256=cfg["source_sha256"],
                        model_sha256=sha(OUT/"mic_model.npz") if method.startswith("mic") else None))
                    if dataset == "daily_2025" and repeat == 0 and index == 2 and row["primary"]:
                        export_netcdf(s,z,method,folder/"watermarked_sst.nc")
                except Exception as error:
                    row.update(status="runtime_failed",error=str(error),traceback=traceback.format_exc())
                row["runtime_s"] = time.monotonic()-start
                dump(folder/"metrics.json", row)
                print(dataset,method,budget["id"],repeat,row["status"],
                      "detected",row.get("detected"),"RMS",row.get("input_RMS_C"),flush=True)


def verify(dataset):
    config()
    s, fitted = g.load_state(dataset), model()
    counts = dict(products=0,positive_decodes=0,restorations=0)
    for path in sorted((OUT/"runs"/dataset).glob("*/*/metrics.json")):
        row = read(path)
        if row["status"] != "computed":
            continue
        folder, method = path.parent, row["method_key"]
        k = key(s,"embedding",row["repeat"])
        payload = np.unpackbits(np.frombuffer(key(s,"message",row["repeat"])[:2],np.uint8))
        old = g.base.load_candidate(folder,s["q"])
        actual, side, _ = embed(s,method,int(row["budget"][-1])-1,k,payload,fitted)
        np.testing.assert_array_equal(actual,old)
        assert g.base.arrhash(actual) == read(folder/"metadata.json")["packed_sha256"]
        got = decode(s,actual,method,k,side,payload)
        expected = read(folder/"detection.json")["positive"]
        assert got == expected
        counts["products"] += 1
        counts["positive_decodes"] += 1
        if method == "ga":
            np.testing.assert_array_equal(a.ga_restore(actual,side),s["q"])
            counts["restorations"] += 1
    dump(OUT/("verification_"+dataset+".json"),dict(status="PASS",**counts))
    print("Replay verified",dataset,counts,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["init","fit","run","verify"])
    parser.add_argument("--dataset",default="daily_2020")
    args = parser.parse_args()
    if args.command == "init":
        initialize()
    elif args.command == "fit":
        fit_and_calibrate()
    elif args.command == "run":
        run(args.dataset)
    else:
        verify(args.dataset)
