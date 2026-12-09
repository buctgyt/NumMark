#!/usr/bin/env python3
"""Frozen daily pilot for two source-supported remaining-method adaptations."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import grouped_budget_v13 as g
from watermark import literature_v20 as algorithms

OUT = g.ROOT/"results/rp1_remaining5_v20"
CFG = g.ROOT/"configs/rp1/remaining5_v20/protocol.json"
DEM = "DEM-DCT-accuracy-OISST-adapted"
NEAR = "NearLossless-DWT-companion-OISST-adapted"
CONTROL = "NearLossless-DWT-unclipped-control"
dump, read, sha, write_csv = g.dump, g.read, g.sha, g.write_csv


def key(s, domain, index):
    return hmac.new(s["root"], f"RP1-v20/{s['dataset']}/{domain}/{index}".encode(), hashlib.sha256).digest()


def initialize():
    if CFG.exists():
        raise FileExistsError("Protocol already frozen")
    source_paths = [Path(__file__), Path(algorithms.__file__),
        g.ROOT/"tests/test_literature_v20.py", OUT/"sources/S07_pdf.pdf",
        g.ROOT/"scripts/rp1/grouped_budget_v13.py",
        g.ROOT/"scripts/rp1/run_expanded_panel_v9.py",
        g.ROOT/"scripts/rp1/daily_mhw_dhw_v1.py",
        g.ROOT/"scripts/rp1/run_core_evaluation_v1.py"]
    protocol = dict(id="rp1_remaining5_v20", created_utc=g.base.now(),
        authorization="Continue five not-yet-implemented entries; OISST adaptations permitted.",
        scope="First daily pilot for S07 and companion-supported S10 DWT branch; not full main-panel promotion.",
        methods=[DEM, NEAR], controls=[CONTROL], budgets=g.BUDGETS,
        datasets=["daily_2020", "daily_2024", "daily_2025"],
        periods="2020 development-era data; 2024/2025 retrospective transfer, already used in previous research. No untouched-test claim.",
        repeats=3, wrong_key_families_first_repeat=20, wrong_key_families_later_repeat=1,
        calibration=dict(dataset="daily_2009", keys=40, method=NEAR,
            threshold="max(3.719016, nextafter(max original-key normalized correlations, +inf)); frozen before marked runs",
            interpretation="Pilot calibration only; 40 draws do not certify a population false-positive rate."),
        selection="All three predeclared settings kept; no tuning or selection on scientific outcomes or detection results.",
        source_support=dict(S07="https://www.dqxxkx.cn/EN/PDF/23351",
            S10_companion="https://doi.org/10.1109/IGARSS.2002.1026144",
            S10_carrier="https://doi.org/10.1109/83.918570",
            S10_target_journal_unresolved="https://doi.org/10.1117/1.1496787"),
        DEM=dict(bits=16, block=8, zigzag_start_one_based=8, coefficients=16,
            access="original array plus selected block/date positions; no original-free claim",
            retained="additive DCT; inverse-transform RMS/peak analytic strength; original-reference extraction",
            adapted="SST gradient/variance feature proxy instead of DEM terrain/visual exclusion; constant coefficient weights instead of Watson; bipolar coding and HMAC permutation/whitening; native quantization",
            strength="alpha=min(1, max_C/max_abs(epsilon), rms_C/RMS(epsilon)); epsilon=idct(.1 C signed message); no post-quantization repair"),
        near_lossless=dict(bits=0, function="keyed presence", block=8,
            retained="additive detail-band PN carrier; spatial residual clipping; blind correlation",
            adapted="one-level Haar on complete native spatial blocks; uniform strength instead of HVS; HMAC carrier; separate empirical calibration; no DFT branch",
            amplitude="1.1*rms_C/sqrt(.75); no use of measured scientific outcomes",
            control="same data/key/carrier/amplitude before spatial clipping",
            source_identity="Family adaptation based on 2002 IGARSS companion; not full Optical Engineering 2002 reproduction."),
        science="Existing fixed daily MHW/DHW climatologies, full-year score with unchanged contextual years; compare on all 932/422 original scoring cells, disclose marked-block coverage.",
        native="native int16 and source scale; save sparse candidate and reload before every detection/science evaluation; evaluator never clips",
        inference="Three embeddings per fixed dataset/configuration. Counts/ranges only; no security, robustness or operational usability certification.",
        not_evaluated=["weekly fixed reconstruction", "attack robustness", "operational tolerance", "S10 DFT"],
        source_sha256={str(p.relative_to(g.ROOT)):sha(p) for p in source_paths})
    dump(CFG, protocol)
    dump(OUT/"protocol.json", protocol)
    print("Protocol frozen", flush=True)


def verify_source():
    cfg = read(CFG)
    for name, expected in cfg["source_sha256"].items():
        if sha(g.ROOT/name) != expected:
            raise ValueError("Frozen source changed: "+name)
    return cfg


def calibrate():
    verify_source()
    path = OUT/"calibration.json"
    if path.exists():
        return read(path)
    s = g.load_state("daily_2009")
    blocks = algorithms.spatial_blocks(s["c"])
    x = s["q"].astype(float)*s["scale"]
    scores = []
    for i in range(40):
        k = key(s, "calibration", i)
        scores.append(dict(draw=i, score=algorithms.near_lossless_score(x, blocks, k),
            key_sha256=hashlib.sha256(k).hexdigest()))
    result = dict(dataset=s["dataset"], original_sha256=g.base.arrhash(s["q"]),
        threshold=max(3.719016, float(np.nextafter(max(r["score"] for r in scores), np.inf))),
        scores=scores, blocks=blocks.tolist(), original_access=False)
    dump(path, result)
    print("Calibration frozen", result["threshold"], flush=True)
    return result


def evaluate_message(decoded, bits):
    actual = np.asarray(decoded["bits"])
    return dict(accepted=bool(np.array_equal(actual, bits)),
        BER=float(np.mean(actual != bits)), decoded_bits=actual.tolist(),
        evidence_norm=decoded["evidence_norm"])


def run_dataset(dataset):
    cfg = verify_source()
    threshold = read(OUT/"calibration.json")["threshold"]
    g.init_worker(dataset)
    s = g.STATE
    x = s["q"].astype(float)*s["scale"]
    blocks = algorithms.spatial_blocks(s["c"])
    if not len(blocks):
        raise ValueError("No complete spatial blocks")
    data_dir = OUT/"data"/dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir/"input.npz", original=s["q"], dates=s["dates"][s["ev"]],
        indices=s["c"]["indices"], region_id=s["c"]["region_id"], scale=s["scale"], blocks=blocks)
    dump(data_dir/"manifest.json", dict(dataset=dataset,
        file_sha256=sha(data_dir/"input.npz"), packed_sha256=g.base.arrhash(s["q"]),
        grid_cells=x.shape[0], complete_block_cells=len(blocks)*64,
        context="Inherited unchanged from grouped_budget_v13 daily_arrays; original scientific arrays are recomputed.",
        source_manifest_sha256={str(p.relative_to(g.ROOT)):sha(p) for p in (
            g.core.REF/"extraction.json", g.core.REF/"mhw_climatology.npz",
            g.core.REF/"dhw_climatology.npz", g.OUT/"data"/dataset/"manifest.json") if p.exists()}))
    rows = []
    for budget in cfg["budgets"]:
        for method in cfg["methods"]+cfg["controls"]:
            short = "dem" if method == DEM else "near" if method == NEAR else "unclipped"
            for rep in range(cfg["repeats"]):
                folder = OUT/"runs"/dataset/(short+"_"+budget["id"])/f"r{rep:03d}"
                if (folder/"metrics.json").exists():
                    rows.append(read(folder/"metrics.json"))
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                start = time.monotonic()
                try:
                    k = key(s, "embedding", rep)
                    bits = np.unpackbits(np.frombuffer(key(s, "message", rep)[:2], dtype=np.uint8))
                    if method == DEM:
                        floating, side, diag = algorithms.dem_embed(x, blocks, k, bits,
                            budget["rms_C"], budget["max_C"])
                        np.savez_compressed(folder/"side.npz", **side)
                        side = dict(np.load(folder/"side.npz"))
                    else:
                        floating, diag = algorithms.near_lossless_embed(x, blocks, k,
                            budget["rms_C"], budget["max_C"], clipped=method == NEAR)
                        side = {}
                        dump(folder/"side.json", dict(function="keyed presence", information_bits=0))
                    q = np.rint(floating/s["scale"])
                    if not np.isfinite(q).all() or q.min() <= -32768 or q.max() >= 32767:
                        raise ValueError("Nonfinite or overflowing candidate; no clipping")
                    z = g.base.save_candidate(folder, s["q"], q.astype(np.int16))
                    y = z.astype(float)*s["scale"]
                    def decode(data, tested_key, original=x):
                        if method == DEM:
                            return evaluate_message(algorithms.dem_decode(data, original, blocks, tested_key, side), bits)
                        score = algorithms.near_lossless_score(data, blocks, tested_key)
                        return dict(score=score, accepted=bool(score >= threshold), BER=None)
                    draws = [dict(stage="positive", **decode(y, k)),
                        dict(stage="Original", **decode(x, k))]
                    false_families = 0
                    nfamilies = 20 if rep == 0 else 1
                    for j in range(nfamilies):
                        nk = key(s, f"wrong-key/{rep}", j)
                        family = [dict(stage="wrong_key", data=label, family=j, **decode(data, nk))
                                  for label, data in (("Original", x), ("marked", y))]
                        draws.extend(family)
                        false_families += any(d["accepted"] for d in family)
                    wrong_reference = None
                    wrong_claim = None
                    if method == DEM:
                        swapped = decode(y, k, original=np.roll(x, 1, axis=1))
                        wrong_reference = swapped["accepted"]
                        draws.append(dict(stage="wrong_reference_one_day_roll", **swapped))
                        changed_claim = bits.copy(); changed_claim[0] ^= 1
                        wrong = evaluate_message(algorithms.dem_decode(y, x, blocks, k, side), changed_claim)
                        wrong_claim = wrong["accepted"]
                        draws.append(dict(stage="wrong_single_bit_claim", **wrong))
                    delta = (z.astype(np.int64)-s["q"].astype(np.int64))*s["scale"]
                    changed = z != s["q"]
                    ticks = abs(z.astype(np.int64)-s["q"].astype(np.int64))
                    invalid = int(np.count_nonzero((z < -300) | (z > 4500)))
                    missing = int(np.count_nonzero(changed & (s["err"] < 0)))
                    uncertainty = int(np.count_nonzero(changed & (s["err"] >= 0) & (ticks >= s["err"])))
                    rms, peak = float(np.sqrt(np.mean(delta**2))), float(np.max(abs(delta)))
                    det_gate = bool(draws[0]["accepted"] and not draws[1]["accepted"] and not false_families
                        and not wrong_reference and not wrong_claim)
                    row = dict(dataset=dataset, method=method, budget=budget["id"], repeat=rep,
                        status="computed", is_baseline=method != CONTROL, information_bits=16 if method == DEM else 0,
                        detected=draws[0]["accepted"], BER=draws[0]["BER"], Original_accepted=draws[1]["accepted"],
                        wrong_key_accepted_families=false_families, wrong_key_families=nfamilies,
                        wrong_reference_accepted=wrong_reference, wrong_claim_accepted=wrong_claim,
                        detection_checks_passed=det_gate, original_required=method == DEM,
                        original_reference_bytes=int(s["q"].nbytes) if method == DEM else 0,
                        side_bytes=sum(p.stat().st_size for p in folder.glob("side.*")),
                        complete_block_cells=len(blocks)*64, scoring_cells=x.shape[0],
                        input_RMS_C=rms, input_max_C=peak, modified_values=int(changed.sum()),
                        modified_fraction=float(changed.mean()),
                        budget_met=bool(rms <= budget["rms_C"]+1e-12 and peak <= budget["max_C"]+1e-12),
                        input_constraints_met=not(invalid or missing or uncertainty),
                        invalid_range=invalid, missing_uncertainty_modified=missing, uncertainty_violations=uncertainty,
                        actual_use_status="not_evaluated_no_sourced_operational_requirement",
                        **g.science_score(s, z, folder))
                    dump(folder/"detection.json", draws)
                    dump(folder/"metadata.json", dict(parameters=budget, key_sha256=hashlib.sha256(k).hexdigest(),
                        message_hex=bytes(np.packbits(bits)).hex() if method == DEM else None,
                        diagnostics=diag, original_sha256=g.base.arrhash(s["q"]),
                        marked_sha256=g.base.arrhash(z), runtime_s=time.monotonic()-start,
                        files_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
                except Exception as exc:
                    row = dict(dataset=dataset, method=method, budget=budget["id"], repeat=rep,
                        status="runtime_failed", reason=str(exc), traceback=traceback.format_exc())
                dump(folder/"metrics.json", row)
                rows.append(row)
                print(dataset, short, budget["id"], rep, row["status"], row.get("detected"),
                    round(time.monotonic()-start, 1), flush=True)
    write_csv(OUT/"runs"/dataset/"metrics.csv", rows)
    return dict(dataset=dataset, rows=len(rows), failures=sum(r["status"] != "computed" for r in rows))


def summarize():
    cfg = verify_source()
    rows = [read(p) for p in sorted((OUT/"runs").glob("*/*/r*/metrics.json"))]
    write_csv(OUT/"all_trials.csv", rows)
    grouped = []
    for dataset in cfg["datasets"]:
        for method in cfg["methods"]+cfg["controls"]:
            for budget in cfg["budgets"]:
                rr = [r for r in rows if (r["dataset"], r["method"], r["budget"]) == (dataset, method, budget["id"])]
                ok = [r for r in rr if r["status"] == "computed"]
                d = dict(dataset=dataset, method=method, budget=budget["id"], trials=len(rr), computed=len(ok),
                    detected=sum(r["detected"] for r in ok),
                    detection_checks_passed=sum(r["detection_checks_passed"] for r in ok),
                    budget_met=sum(r["budget_met"] for r in ok),
                    input_constraints_met=sum(r["input_constraints_met"] for r in ok))
                if ok:
                    for col in ("input_RMS_C", "input_max_C", "MHW_changes", "MHW_category_changes",
                                "DHW_ge4_changes", "DHW_ge8_changes", "DHW_max_C_weeks"):
                        d[col+"_min"] = min(r[col] for r in ok); d[col+"_max"] = max(r[col] for r in ok)
                    d["joint_detection_budget_input_pass"] = sum(r["detection_checks_passed"] and r["budget_met"] and r["input_constraints_met"] for r in ok)
                grouped.append(d)
    write_csv(OUT/"grouped_results.csv", grouped)
    verification = []
    for dataset in cfg["datasets"]:
        with np.load(OUT/"data"/dataset/"input.npz") as a:
            original = a["original"]
        for p in sorted((OUT/"runs"/dataset).glob("*/r*/metadata.json")):
            meta = read(p)
            for name, expected in meta["files_sha256"].items():
                assert sha(p.parent/name) == expected, p.parent/name
            z = g.base.load_candidate(p.parent, original)
            assert g.base.arrhash(z) == meta["marked_sha256"]
            verification.append(str(p.parent.relative_to(g.ROOT)))
    expected = len(cfg["datasets"])*len(cfg["budgets"])*(len(cfg["methods"])+len(cfg["controls"]))*cfg["repeats"]
    assert len(rows) == expected
    assert all(r["status"] == "computed" for r in rows)
    dump(OUT/"verification.json", dict(status="PASS", runs=expected, reloaded_candidates=len(verification),
        frozen_source_hashes=len(cfg["source_sha256"]), artifacts_verified=True,
        checked_runs=verification, main23_unchanged=True, complete_33_comparison=False))
    print("Verified", len(rows), "runs", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["initialize", "calibrate", "run", "summarize"])
    args = parser.parse_args()
    if args.stage == "initialize":
        initialize()
    elif args.stage == "calibrate":
        calibrate()
    elif args.stage == "run":
        verify_source()
        if not (OUT/"calibration.json").exists():
            raise ValueError("Run calibration before marked experiments")
        with ProcessPoolExecutor(max_workers=3) as pool:
            print(list(pool.map(run_dataset, read(CFG)["datasets"])), flush=True)
    else:
        summarize()


if __name__ == "__main__":
    main()
