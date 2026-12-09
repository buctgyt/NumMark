"""Reproducible development pilot; no RP1 or old RP2 output is modified."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import hashlib
import hmac
import json
import sys
import time
from pathlib import Path
import numpy as np
import netCDF4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rp1"))
import native_precision_v9 as native
import daily_mhw_dhw_v1 as science
from constraints import EventConstraints
from owb.payload import result, evaluate

OUT = ROOT / "results/rp2_events_pilot_v1"
REG = ROOT / "configs/rp2_events/pilot_v1.json"
b = native.b


def decode(packed, key, scale, strength, floor, maps=None):
    # Candidate, key and public shape/scale/strength ONLY; no expected payload.
    if maps is None:
        maps = native.w.ScalarMethod("QIM").prepare(packed.size, key)._maps
    bits, aux = maps
    values = np.ascontiguousarray(packed.T).ravel().astype(float) * scale
    scores = np.bincount(bits, weights=native.w.lattice_scores(values, strength, 2*strength*aux), minlength=240)
    scores /= np.bincount(bits, minlength=240)
    answer = result(scores)
    answer["accept"] = bool(answer["crc_pass"] and answer["score"] >= floor)
    return answer


def save_host(path, packed, dates, coordinates, scale):
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", len(dates))
        ds.createDimension("cell", packed.shape[1])
        v = ds.createVariable("sst", "i2", ("time", "cell"), zlib=True, fill_value=np.int16(-999))
        v.scale_factor = np.float32(scale)
        v.add_offset = np.float32(0)
        v.units = "degree_Celsius"
        v.set_auto_maskandscale(False)
        v[:] = packed
        t = ds.createVariable("time", "i4", ("time",))
        t.units = "days since 1970-01-01"
        t.calendar = "proleptic_gregorian"
        t[:] = dates.astype(int)
        for name, dtype in [("lat", "f8"), ("lon", "f8"), ("indices", "i4"), ("region_id", "i1")]:
            ds.createVariable(name, dtype, ("cell",))[:] = coordinates[name]
        ds.description = "RP2 event-preservation development pilot; 932 selected native daily cells, not global raster"
    with netCDF4.Dataset(path) as ds:
        ds["sst"].set_auto_maskandscale(False)
        back = np.asarray(ds["sst"][:]).astype(np.int16)
        np.testing.assert_array_equal(back, packed)
        np.testing.assert_array_equal(ds["time"][:], dates.astype(int))
        for name in coordinates:
            np.testing.assert_array_equal(ds[name][:], coordinates[name])
        assert float(ds["sst"].scale_factor) == scale
    return back


def scientific(packed, reference, cl, dc, dates, tropical, scale):
    x = packed.astype(float)*scale
    member, cat, events = science.mhw_events(dates, x, cl["seasonal"], cl["threshold"])
    _, dhw, level, level7 = science.dhw_metrics(x, dc["mmm"])
    om, oc, oe, od, ol, ol7 = reference
    oo, ee, excluded_o, excluded_e = b.complete_catalogs(oe, events)
    catalog, pairs, lost, new = science.compare_catalog(oo, ee, str(dates[0]), str(dates[-1]))
    counts = dict(MHW_membership_changes=int((member != om).sum()),
                  MHW_category_changes=int((cat != oc).sum()),
                  DHW_daily_level_changes=int((level[:, tropical] != ol[:, tropical]).sum()),
                  DHW_7day_level_changes=int((level7[:, tropical] != ol7[:, tropical]).sum()),
                  DHW_ge4_changes=int(((dhw[:, tropical] >= 4) != (od[:, tropical] >= 4)).sum()),
                  DHW_ge8_changes=int(((dhw[:, tropical] >= 8) != (od[:, tropical] >= 8)).sum()))
    valid = np.isfinite(od[:, tropical])
    counts["DHW_max_value_change_C_weeks"] = float(abs(dhw[:, tropical]-od[:, tropical])[valid].max())
    counts["all_target_states_preserved"] = not any(counts[k] for k in counts if k.endswith("changes"))
    counts.update({"event_"+k: catalog[k] for k in ["new", "disappeared", "original_split", "candidate_merged", "one_to_one_boundary_changed", "one_to_one_category_changed"]})
    counts.update(excluded_original_events=excluded_o, excluded_candidate_events=excluded_e)
    return counts, dict(matched=pairs, disappeared=lost, new=new)


def run():
    cfg = b.read(REG)
    host_name = f"{cfg['embedding_year']}.nc"
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "completion.json").exists():
        raise RuntimeError("Completed pilot is immutable; use verification or a new experiment version")
    native.setup()
    assert native.ERR is not None
    dates, original, coordinates, scale = native.DATES, native.PACK, native.C, native.Q
    assert [str(dates[0]), str(dates[-1])] == cfg["context_dates"]
    selected = native.YEARS == cfg["embedding_year"]
    cl = dict(np.load(b.REF / "mhw_climatology.npz"))
    dc = dict(np.load(b.REF / "dhw_climatology.npz"))
    tropical = np.isin(coordinates["region_id"], [2, 3])
    _, _, doy = science.calendar(dates)
    constraints = EventConstraints(original, scale, native.ERR, cl["seasonal"][doy], cl["threshold"][doy], dc["mmm"], tropical,
                                   tuple(cfg["tasks"]), cfg["constraints"]["guard_C_days"])
    om, oc, oe = science.mhw_events(dates, native.X, cl["seasonal"], cl["threshold"])
    _, od, ol, ol7 = science.dhw_metrics(native.X, dc["mmm"])
    reference = om, oc, oe, od, ol, ol7
    # Confirm we are using precisely the historical scientific references.
    old = np.load(b.REF / "original_mhw_arrays.npz")
    np.testing.assert_array_equal(om, old["membership"])
    np.testing.assert_array_equal(oc, old["category"])
    sources = [REG, Path(__file__), Path(__file__).with_name("constraints.py"),
               ROOT/"scripts/rp1/daily_mhw_dhw_v1.py", ROOT/"SciWaterBench/owb/methods.py",
               ROOT/"SciWaterBench/owb/payload.py", b.REF/"original_packed.npy", b.REF/"dates.npy",
               b.REF/"coordinates.npz", b.REF/"mhw_climatology.npz", b.REF/"dhw_climatology.npz",
               native.OUT/"err_packed.npy"]
    provenance = dict(status="RUNNING", config=cfg, hashes={str(p.relative_to(ROOT)): b.sha(p) for p in sources},
                      started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      scale_factor=scale, embedding_values=int(original[selected].size),
                      MHW_context_values=int(original.size),
                      DHW_valid_context_values=int(np.isfinite(od[:, tropical]).sum()),
                      Original_event_days_in_embedding_year=int(om[selected].sum()),
                      Original_non_event_days_in_embedding_year=int((~om[selected]).sum()),
                      independent_confirmation=False, neural_tasks_run=False)
    if not (OUT/"run.json").exists():
        b.dump(OUT/"run.json", provenance)
    else:
        attempt = 2 + len(list(OUT.glob("run_attempt_*.json")))
        b.dump(OUT/f"run_attempt_{attempt:02d}.json", provenance)
    rows = []
    cache = []
    for case in cfg["cases"]:
        payload = bytes.fromhex(case["payload_hex"])
        if case["id"] == "rp1_reference":
            embed_key = native.w.manifest_key(native.ROOTKEY, case["key_id"])
        else:
            # New RP2 domain, without changing the historical RP1 key registry.
            embed_key = hmac.new(native.ROOTKEY, f"RP2-events-pilot-v1/embed/{case['key_id']}".encode(), hashlib.sha256).digest()
        key = native.hostkey(embed_key, {"method": "QIM"}, cfg["embedding_year"])
        method = native.w.ScalarMethod("QIM").prepare(original[selected].size, key)
        floating = method.embed(np.ascontiguousarray(native.X[selected].T), payload, key, {"strength": cfg["qim_strength_C"]})
        proposal = original.copy()
        codes = np.rint(floating.T / scale).astype(np.int64)
        assert codes.min() >= -300 and codes.max() <= 4500
        proposal[selected] = codes.astype(np.int16)
        if case["id"] == "rp1_reference":
            np.testing.assert_array_equal(proposal[selected], native.read_packed(native.OUT/"candidates/nqim_0.006"/host_name))
        original_dec = decode(original[selected], key, scale, cfg["qim_strength_C"], cfg["detector"]["score_floor"], method._maps)
        original_path = OUT/case["id"]/"Original_detection.json"
        if original_path.exists():
            assert b.read(original_path) == original_dec
        else:
            b.dump(original_path, original_dec)
        for name in cfg["methods"]:
            folder = OUT/case["id"]/name
            if (folder/"summary.json").exists():
                saved = b.read(folder/"summary.json")
                assert b.sha(folder/host_name) == saved["host_sha256"]
                back = native.read_packed(folder/host_name)
                d = decode(back, key, scale, cfg["qim_strength_C"], cfg["detector"]["score_floor"], method._maps)
                assert d == b.read(folder/"detection.json")
                rows.append(saved)
                cache.append((case["id"], name, back))
                print("resumed verified", case["id"], name, flush=True)
                continue
            start = time.monotonic()
            if name == "QIM":
                output, log = proposal.copy(), {"strategy": "unconstrained_original_QIM"}
            else:
                output, log = constraints.apply(proposal, "local" if name == "Local-safe-QIM" else "window")
            elapsed = time.monotonic()-start
            back = save_host(folder/host_name, output[selected], dates[selected], coordinates, scale)
            output[selected] = back
            delta = output.astype(np.int64)-original.astype(np.int64)
            changed = delta != 0
            valid_input = bool(np.all((native.ERR[changed] > 0) & (abs(delta[changed]) < native.ERR[changed])))
            dec = decode(back, key, scale, cfg["qim_strength_C"], cfg["detector"]["score_floor"], method._maps)
            ev = evaluate(dec, payload)  # truth enters evaluation only, not decode
            metrics, catalog = scientific(output, reference, cl, dc, dates, tropical, scale)
            record = dict(case=case["id"], method=name, payload_bits=64, coded_bits=240,
                          roundtrip_exact=True, input_conditions_pass=valid_input,
                          modified_values=int(changed.sum()),
                          embedding_RMS_C=float(np.sqrt(np.mean(delta[selected].astype(float)**2))*scale),
                          max_change_C=float(abs(delta).max()*scale),
                          constraint_seconds=elapsed, decoded_payload=dec["payload_hex"],
                          crc_pass=dec["crc_pass"], detector_accept=dec["accept"],
                          Original_correct_key_accept=original_dec["accept"], score=dec["score"],
                          **ev, **metrics)
            record["pilot_positive_and_states_pass"] = bool(valid_input and dec["accept"] and ev["payload_recovered"] and
                                                            not original_dec["accept"] and metrics["all_target_states_preserved"])
            b.dump(folder/"detection.json", dec)
            b.dump(folder/"embedding.json", log)
            b.dump(folder/"events.json", catalog)
            b.dump(folder/"summary.json", dict(**record, host_sha256=b.sha(folder/host_name)))
            rows.append(record)
            cache.append((case["id"], name, back))
            b.savecsv(OUT/"results.csv", rows)
            print(case["id"], name, "recovered", ev["payload_recovered"], "MHW", metrics["MHW_membership_changes"],
                  "DHW", metrics["DHW_daily_level_changes"], "states", metrics["all_target_states_preserved"], flush=True)

    # Same single-year substitution into Original context, not the old multi-year table.
    hp = native.OUT/"candidates/hgw_128"/host_name
    hx = original.copy()
    hx[selected] = native.read_packed(hp)
    metrics, catalog = scientific(hx, reference, cl, dc, dates, tropical, scale)
    hdelta = hx.astype(np.int64)-original.astype(np.int64)
    b.dump(OUT/"HGW_reference.json", dict(case="rp1_reference", method="HGW-OISST-adapted", source=str(hp.relative_to(ROOT)),
            source_sha256=b.sha(hp), detection="Historical RP1 v9 correct-key/64-bit evidence; not rerun for new messages or pilot null rule",
            embedding_RMS_C=float(np.sqrt(np.mean(hdelta[selected].astype(float)**2))*scale),
            side_information="per-file predictor/histogram/recovery information", **metrics))

    # Pilot null screening: one family is the union over every saved host and Original.
    null_rows = []
    count = cfg["detector"]["wrong_key_families"]
    for i in range(count):
        key = hmac.new(native.ROOTKEY, f"RP2-events-pilot-v1/null/{i}".encode(), hashlib.sha256).digest()
        maps = native.w.ScalarMethod("QIM").prepare(original[selected].size, key)._maps
        hosts = [("Original", "Original", original[selected])] + cache
        for case_id, name, host in hosts:
            d = decode(host, key, scale, cfg["qim_strength_C"], cfg["detector"]["score_floor"], maps)
            null_rows.append(dict(family=i, case=case_id, method=name, accept=d["accept"], crc_pass=d["crc_pass"], score=d["score"]))
        print("pilot wrong-key family", i+1, "/", count, flush=True)
    b.savecsv(OUT/"wrong_keys.csv", null_rows)
    false = sum(any(r["accept"] for r in null_rows if r["family"] == i) for i in range(count))
    b.dump(OUT/"completion.json", dict(status="COMPLETE_DEVELOPMENT_PILOT", config_sha256=b.sha(REG),
        positive_rows=len(rows), recovered=sum(r["payload_recovered"] for r in rows),
        positive_and_states_pass=sum(r["pilot_positive_and_states_pass"] for r in rows),
        wrong_key_families=count, false_families=false, conditional_upper95=b.cp_upper(false, count),
        independent_confirmation=False, algorithmic_advantage_established=False,
        simple_control_all_pass=all(r["pilot_positive_and_states_pass"] for r in rows if r["method"]=="Local-safe-QIM"),
        scope="One embedding year, three paired key/message cases, Original context on both sides; pilot null screening only",
        completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REG)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    REG, OUT = args.config.resolve(), args.output.resolve()
    run()
