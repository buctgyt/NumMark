#!/usr/bin/env python3
"""Run RP1 detection on the independent confirmation blocks.

This runner is deliberately separate from the frozen 2021 detection run.  It
reads the seven 52-week artifact blocks (2014--2020), uses the same pinned
detectors and keys, and never writes to an artifact.  Blind and semi-blind
detectors are summarized independently.  ST-Mark aliases are collapsed to one
native extraction per spatial block and time block.
"""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import netCDF4
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "SciWaterBench"), str(ROOT / "src"),
               str(ROOT / "v2_srp_watermark" / "src")]
try:
    import tqdm  # type: ignore  # noqa: F401
except ImportError:
    import types
    shim = types.ModuleType("tqdm")
    shim.tqdm = lambda x, *a, **k: x
    sys.modules["tqdm"] = shim

from SciWaterBench.owb.keys import manifest_key
from watermark.carrier import read_key
from watermark.benchmark_contract.mapping import global_pk
from watermark.srpwm_adapter.detect import detect as srp_detect
from watermark.stmark_adapter.detect import detect as st_detect
from watermark.hgw_adapter import core as hgw
from SciWaterBench.baselines_v07.methods import AK
from SciWaterBench.reproduction_phase1 import stmark_phase1

SOURCE = ROOT / "data/processed/oisst_train_original.nc"
MASK = ROOT / "data/lsmask.nc"
ROOT_KEY = ROOT / "keys/watermark_v1.key"
BASE_MANIFEST = ROOT / "manifests/rq1_formal_host_blocks_v1.34.json"
KEY_MANIFEST = ROOT / "manifests/key_null_manifest.json"
OUT = ROOT / "results/rp1_confirmation_v2/detection"
ART_ROOT = ROOT / "results/rp1_confirmation_v2/artifacts"
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]
SPATIAL = ["S01_north_latitude_half", "S02_south_latitude_half"]
BLOCKS = ["block_1253_1305", "block_1305_1357", "block_1357_1409",
          "block_1409_1461", "block_1461_1513", "block_1513_1565",
          "block_1565_1617"]
START = 1253
STOP = 1617
N_WEEKS = 52
PAYLOAD = bytes.fromhex("4f49535354563231")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261010
RESUME_HGW = "--resume-hgw" in sys.argv
HGW_WORKERS = 16
_HGW_BLOCKS = None
_HGW_KEYS = None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def cp95(k: int, n: int) -> list[float | None]:
    if not n:
        return [None, None]
    return [0.0 if k == 0 else float(beta.ppf(.025, k, n-k+1)),
            1.0 if k == n else float(beta.ppf(.975, k+1, n-k))]


def bootstrap_matrix(values: dict[tuple[str, str, str], float], keys: list[str]) -> dict:
    missing = [(k, t, s) for k in keys for t in BLOCKS for s in SPATIAL if (k, t, s) not in values]
    if missing:
        return {"status": "N/A", "reason": "missing valid key x unit cells", "missing": missing}
    # Both hemispheres remain paired; resample keys and complete 52-week blocks.
    matrix = np.asarray([[[values[(k, t, s)] for s in SPATIAL] for t in BLOCKS] for k in keys], dtype=float).mean(axis=2)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    kd = rng.integers(0, len(keys), size=(BOOTSTRAP_RESAMPLES, len(keys)))
    ud = rng.integers(0, len(BLOCKS), size=(BOOTSTRAP_RESAMPLES, len(BLOCKS)))
    vals = np.empty(BOOTSTRAP_RESAMPLES, dtype=float)
    for i in range(BOOTSTRAP_RESAMPLES):
        vals[i] = matrix[np.ix_(kd[i], ud[i])].mean()
    return {"status": "PASS", "estimate": float(matrix.mean()),
            "ci95": [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))],
            "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
            "resampling_unit": "keys and whole 52-week temporal blocks; two hemispheres kept paired",
            "limitation": "Seven adjacent time blocks are not a random sample of all OISST periods; bootstrap is descriptive, not a population guarantee."}


def load_grid(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return np.asarray(z["sst"])
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        return np.asarray(ds.variables["sst"][:])


def write_reference(path: Path, grid: np.ndarray, block: dict, time_axis: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("time", len(time_axis)); ds.createDimension("lat", grid.shape[1]); ds.createDimension("lon", grid.shape[2])
        ds.createVariable("time", "f8", ("time",))[:] = time_axis
        ds.createVariable("lat", "f8", ("lat",))[:] = block["lat"]
        ds.createVariable("lon", "f8", ("lon",))[:] = block["lon"]
        v = ds.createVariable("sst", "f8", ("time", "lat", "lon"), fill_value=False)
        v.units = "degC"
        v[:] = grid.astype(float) * .01


def load_inputs():
    manifest = json.loads(BASE_MANIFEST.read_text())
    key_manifest = json.loads(KEY_MANIFEST.read_text())
    with netCDF4.Dataset(SOURCE) as ds:
        v = ds.variables["sst"]; v.set_auto_maskandscale(False)
        packed = np.asarray(v[START:STOP], dtype=np.int16)
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        t = np.asarray(ds.variables["time"][START:STOP], dtype=float)
    with netCDF4.Dataset(MASK) as ds:
        mask = np.asarray(ds.variables["mask"][0], dtype=np.int16) == 1
    if packed.shape != (364, 180, 360) or mask.shape != (180, 360):
        raise RuntimeError(f"input shape mismatch: packed={packed.shape}, mask={mask.shape}")
    blocks = {}
    for sb in manifest["spatial_blocks"]:
        bid = sb["spatial_id"]; lo, hi = sb["lat_index_bounds"]; llo, lhi = sb["lon_index_bounds"]
        local_mask = mask[lo:hi+1, llo:lhi+1]
        gidx = np.asarray(sb["ocean_pk_indices"], dtype=np.int64)
        expected = np.flatnonzero(local_mask.ravel()).astype(np.int64)
        expected = (expected // (lhi-llo+1) + lo) * 360 + (expected % (lhi-llo+1) + llo)
        if not np.array_equal(gidx, expected):
            raise RuntimeError(f"spatial mapping mismatch for {bid}")
        blocks[bid] = {"id": bid, "lat0": lo, "lat1": hi, "lon0": llo, "lon1": lhi,
                       "mask": local_mask, "local_ocean": np.flatnonzero(local_mask.ravel()).astype(np.int64),
                       "gidx": gidx, "packed": packed[:, lo:hi+1, llo:lhi+1],
                       "lat": lat[lo:hi+1], "lon": lon[llo:lhi+1]}
    master = read_key(ROOT_KEY)
    embed = list(key_manifest["key_panel"]["embedding_key_ids"])
    wrong = list(key_manifest["key_panel"]["wrong_key_ids"])
    keys = {kid: manifest_key(master, kid) for kid in embed + wrong}
    return manifest, blocks, embed, wrong, keys, t


def artifact_path(block_name: str, method: str, kid: str, sid: str) -> Path:
    idx = json.loads((ART_ROOT / block_name / "artifact_index.json").read_text())
    rows = [x for x in idx["cells"] if x["method"] == method and x["key_id"] == kid and x["host_block"] == sid]
    if not rows:
        raise KeyError((block_name, method, kid, sid))
    return ROOT / rows[0]["artifact"]


def side_paths(block_name: str, method: str, kid: str, sid: str) -> tuple[Path, Path]:
    d = ART_ROOT / block_name / "artifacts" / method / kid / sid
    return d / "native_side_information.json", d / "benchmark_wrapper_metadata.json"


def ak_detection(path, original, b, kid, wrong_id, keys, block_start):
    c = load_grid(path).astype(np.int16); local = b["local_ocean"]
    y = np.ascontiguousarray(c.reshape(N_WEEKS, -1)[:, local].T)
    o = np.ascontiguousarray(original.reshape(N_WEEKS, -1)[:, local].T)
    rows = (b["gidx"] // 360).astype(np.uint32); cols = (b["gidx"] % 360).astype(np.uint32)
    cfg = {"lat_index": rows.tolist(), "lon_index": cols.tolist(), "time_start": block_start,
           "gamma": 50, "xi": 1, "alpha": .01}
    out = {}
    for label, data, key_id in [("positive", y, kid), ("original_null", o, kid), ("wrong_key_null", y, wrong_id)]:
        r = AK().detect(data, keys[key_id], cfg)
        out[label] = {"accepted": bool(r.get("native_accept", False)), "native": r,
                      "status": "valid", "key_id": key_id}
    return out


def srp_detection(path, ref, native, kid, wrong_id, keys):
    out = {}
    for label, candidate, key_id in [("positive", path, kid), ("original_null", ref, kid), ("wrong_key_null", path, wrong_id)]:
        r = srp_detect(candidate, keys[key_id], native); nr = r.get("native_result", r)
        out[label] = {"accepted": bool(nr.get("accept", False)), "native": nr,
                      "adapter": {k: r.get(k) for k in ("detector", "schema_adapter", "threshold_changed", "detector_meaning_changed")},
                      "status": "valid", "key_id": key_id}
    return out


def st_detection(path, ref, native, wrapper, truth_bits):
    cfg = {**native, **wrapper, "payload_bits": truth_bits.tolist(), "grid_resolution": 1.0,
           "label": "rp1_confirmation_stmark"}
    out = {}
    for label, candidate, pa, pb in [("positive", path, native["pa"], native["pb"]),
                                     ("reference_null", ref, native["pa"], native["pb"]),
                                     ("wrong_reference", path, native["pb"], native["pa"])]:
        cc = dict(cfg); cc["pa"] = pa; cc["pb"] = pb
        r = st_detect(candidate, None, cc)
        out[label] = {"accepted": bool(r.get("exact_recovery", False)),
                      "native": {k: r.get(k) for k in ("payload_BER", "exact_recovery", "NC", "NC_defined", "paper_NC_ge_075", "ownership_exact_claim_check", "not_calibrated_FPR")},
                      "status": "valid", "key_id": native.get("key_identifier")}
    return out


def hgw_detection(path, original, b, native, kid, keys, block_start):
    c = load_grid(path).astype(np.int64); local = b["local_ocean"]
    pk = global_pk(np.arange(block_start, block_start+N_WEEKS, dtype=np.int64), b["gidx"], 180*360)
    y = c.reshape(N_WEEKS, -1)[:, local].reshape(-1); o = original.reshape(N_WEEKS, -1)[:, local].reshape(-1)
    # Call the frozen detector verbatim; acceleration is across independent
    # cells, without reimplementing extraction or changing any threshold.
    out = {}
    dec = hgw.extract(y, pk, native, key=keys[kid]); ver = hgw.verify(dec, PAYLOAD)
    out["positive"] = {"accepted": bool(ver["accepted"]), "native": ver, "status": "valid", "key_id": kid}
    dec = hgw.extract(o, pk, native, key=keys[kid]); ver = hgw.verify(dec, PAYLOAD)
    out["reference_null"] = {"accepted": bool(ver["accepted"]), "native": ver, "status": "valid", "key_id": kid}
    wrong = copy.deepcopy(native); wrong["predictor"] = int(wrong["predictor"]) + 1
    dec = hgw.extract(y, pk, wrong, key=keys[kid]); ver = hgw.verify(dec, PAYLOAD)
    out["wrong_reference"] = {"accepted": bool(ver["accepted"]), "native": ver, "status": "valid", "key_id": kid}
    return out


def hgw_worker_init():
    """Spawn clean CPU workers and cache read-only Original data per worker."""
    global _HGW_BLOCKS, _HGW_KEYS
    _, _HGW_BLOCKS, _, _, _HGW_KEYS, _ = load_inputs()


def hgw_worker(job):
    block_name, sid, kid = job
    start = int(block_name.split("_")[1]); offset = start - START
    b = _HGW_BLOCKS[sid]
    original = b["packed"][offset:offset + N_WEEKS]
    path = artifact_path(block_name, "HGW-OISST-adapted", kid, sid)
    np_, wp_ = side_paths(block_name, "HGW-OISST-adapted", kid, sid)
    native = json.loads(np_.read_text()); wrapper = json.loads(wp_.read_text())
    if wrapper["time_indices"] != list(range(start, start + N_WEEKS)):
        raise RuntimeError("HGW wrapper time indices mismatch")
    return hgw_detection(path, original, b, native, kid, _HGW_KEYS, start)


def run_hgw_parallel(records, embed, errors, t0):
    method = "HGW-OISST-adapted"
    labels = ["positive", "reference_null", "wrong_reference"]
    records[method] = {label: [] for label in labels}
    jobs = [(block, sid, kid) for block in BLOCKS for sid in SPATIAL for kid in embed]
    print(f"HGW native extraction: {len(jobs)} cells, {HGW_WORKERS} spawned CPU workers", flush=True)
    with ProcessPoolExecutor(max_workers=HGW_WORKERS, mp_context=multiprocessing.get_context("spawn"),
                             initializer=hgw_worker_init) as pool:
        pending = {pool.submit(hgw_worker, job): job for job in jobs}
        for completed, future in enumerate(as_completed(pending), 1):
            block, sid, kid = pending[future]
            context = {"method": method, "embedding_key_id": kid, "unit": f"{block}/{sid}",
                       "host_block": sid, "temporal_block": block, "alias_count": 1}
            try:
                cases = future.result()
                for label, row in cases.items():
                    row.update(context); records[method][label].append(row)
            except Exception as exc:
                row = {**context, "status": "invalid", "reason": f"{type(exc).__name__}: {exc}"}
                errors.append(row)
                for label in labels: records[method][label].append(copy.deepcopy(row))
            if completed % 20 == 0 or completed == len(jobs):
                dump(OUT / "detection_records.partial.json", records)
                print(f"HGW {completed}/{len(jobs)} cells; errors={len(errors)} elapsed={time.time()-t0:.1f}s", flush=True)
    for rows in records[method].values():
        rows.sort(key=lambda r: (r["temporal_block"], r["host_block"], r["embedding_key_id"]))


def summarize(rows, expected_keys):
    valid = [r for r in rows if r.get("status") == "valid" and r.get("accepted") is not None]
    k = sum(bool(r["accepted"]) for r in valid); n = len(valid)
    matrix = {(r["embedding_key_id"], r["temporal_block"], r["host_block"]): float(bool(r["accepted"])) for r in valid}
    actual_keys = sorted({r["embedding_key_id"] for r in valid})
    actual_units = sorted({r["unit"] for r in valid})
    return {"accepted": int(k), "n": int(n), "rate": k/n if n else None,
            "clopper_pearson_95": cp95(k, n),
            "clopper_pearson_caveat": "Reference binomial interval only: shared hosts and adjacent periods violate independent Bernoulli sampling.",
            "bootstrap": bootstrap_matrix(matrix, expected_keys) if n == len(matrix) else {"status": "N/A", "reason": "duplicate cells"},
            "invalid_n": len(rows)-len(valid), "valid_key_count": len(actual_keys), "valid_unit_count": len(actual_units),
            "criterion": "positive rate >= 0.95; null rate <= 0.05 (empirical point estimate; CI reported separately)"}


def main():
    if OUT.exists() and any(OUT.iterdir()) and not RESUME_HGW:
        raise RuntimeError(f"refusing to overwrite {OUT}")
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    manifest, blocks, embed, wrong, keys, time_axis = load_inputs()
    emb_phase = stmark_phase1.module("watermark_embedding_sst")
    truth_bits = np.asarray(emb_phase.load_watermark(str(ROOT / "SciWaterBench/results/baseline_phase1/source/watermark2.bin")), dtype=np.uint8)
    refs = OUT / "references"
    if RESUME_HGW:
        records = json.loads((OUT / "detection_records.json").read_text())
        for method in ["AK", "SRP-WM", "ST-Mark"]:
            labels = ["positive", "original_null", "wrong_key_null"] if method != "ST-Mark" else ["positive", "reference_null", "wrong_reference"]
            expected = 14 if method == "ST-Mark" else 280
            if set(records.get(method, {})) != set(labels) or any(
                len(records[method][label]) != expected or
                any(r.get("status") != "valid" for r in records[method][label]) for label in labels
            ):
                raise RuntimeError(f"cannot resume: incomplete prior {method} records")
    else:
        records = {m: {} for m in METHODS}
    preserved_records = {m: copy.deepcopy(records[m]) for m in ["AK", "SRP-WM", "ST-Mark"]} if RESUME_HGW else None
    errors = []
    input_paths = {SOURCE, MASK, BASE_MANIFEST, KEY_MANIFEST, Path(__file__), Path(hgw.__file__)}
    for block_name in BLOCKS:
        directory = ART_ROOT / block_name
        summary = json.loads((directory / "summary.json").read_text())
        if summary.get("status") != "ARTIFACT_REGENERATION_PASS" or not summary.get("detection_stage_allowed"):
            raise RuntimeError(f"artifact generation incomplete: {block_name}")
        idx = json.loads((directory / "artifact_index.json").read_text())
        if len(idx["cells"]) != 160 or not all(r.get("eligible_for_detection") and r["validation"]["status"] == "PASS" for r in idx["cells"]):
            raise RuntimeError(f"artifact index invalid: {block_name}")
        bm = json.loads((directory / "host_manifest.json").read_text())
        start = int(block_name.split("_")[1]); stop = int(block_name.split("_")[2])
        if bm["split"]["confirmation"]["time_indices"] != list(range(start, stop)):
            raise RuntimeError(f"time indices invalid: {block_name}")
        lock = json.loads((directory / "execution_lock.json").read_text())
        for kid, digest in lock["verified_derived_key_sha256"].items():
            if sha256_bytes(keys[kid]) != digest:
                raise RuntimeError(f"derived key mismatch: {kid}")
        input_paths.update(directory / f for f in ["summary.json", "artifact_index.json", "host_manifest.json", "execution_lock.json"])
        for row in idx["cells"]:
            p = ROOT / row["artifact"]
            digest = sha256(p)
            if digest != row["validation"]["readback_artifact_sha256"]:
                raise RuntimeError(f"artifact checksum mismatch: {p}")
            input_paths.add(p)
            input_paths.update(side_paths(block_name, row["method"], row["key_id"], row["host_block"]))
    before_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(input_paths)}
    if RESUME_HGW:
        previous = json.loads((OUT / "inputs_before.json").read_text())
        changed = [p for p, digest in previous.items() if p != str(Path(__file__).relative_to(ROOT)) and before_hashes.get(p) != digest]
        if changed:
            raise RuntimeError(f"inputs changed since prior detection: {changed}")
        dump(OUT / "inputs_before_hgw_resume.json", before_hashes)
    else:
        dump(OUT / "inputs_before.json", before_hashes)
    methods_to_run = ["HGW-OISST-adapted"] if RESUME_HGW else METHODS
    for method in methods_to_run:
        if method == "HGW-OISST-adapted":
            run_hgw_parallel(records, embed, errors, t0)
            continue
        method_keys = [embed[0]] if method == "ST-Mark" else embed
        labels = ["positive", "original_null", "wrong_key_null"] if method in ["AK", "SRP-WM"] else ["positive", "reference_null", "wrong_reference"]
        records[method] = {label: [] for label in labels}
        for block_name in BLOCKS:
            for sid in SPATIAL:
                b = blocks[sid]
                block_start = int(block_name.split('_')[1])
                offset = block_start - START
                original_block = b["packed"][offset:offset + N_WEEKS]
                ref = refs / block_name / sid / "original.nc"
                if method in ["SRP-WM", "ST-Mark"] and not ref.exists():
                    write_reference(ref, original_block, b, time_axis[offset:offset + N_WEEKS])
                for kid in method_keys:
                    wrong_id = wrong[embed.index(kid)]
                    path = artifact_path(block_name, method, kid, sid)
                    np_, wp_ = side_paths(block_name, method, kid, sid)
                    native = json.loads(np_.read_text()); wrapper = json.loads(wp_.read_text())
                    unit = f"{block_name}/{sid}"
                    try:
                        if wrapper["time_indices"] != list(range(block_start, block_start + N_WEEKS)):
                            raise RuntimeError("wrapper time indices mismatch")
                        if method == "AK": cases = ak_detection(path, original_block, b, kid, wrong_id, keys, block_start)
                        elif method == "SRP-WM": cases = srp_detection(path, ref, native, kid, wrong_id, keys)
                        elif method == "ST-Mark": cases = st_detection(path, ref, native, wrapper, truth_bits)
                        else: cases = hgw_detection(path, original_block, b, native, kid, keys, block_start)
                        for label, row in cases.items():
                            row.update({"method": method, "embedding_key_id": kid, "unit": unit, "host_block": sid, "temporal_block": block_name,
                                        "alias_count": len(embed) if method == "ST-Mark" else 1})
                            records[method].setdefault(label, []).append(row)
                    except Exception as exc:
                        row = {"method": method, "embedding_key_id": kid, "unit": unit, "host_block": sid, "temporal_block": block_name,
                               "status": "invalid", "reason": f"{type(exc).__name__}: {exc}"}
                        errors.append(row)
                        for label in labels: records[method][label].append(copy.deepcopy(row))
            dump(OUT / "detection_records.partial.json", records)
            print(f"completed {method} {block_name}; errors={len(errors)} elapsed={time.time()-t0:.1f}s", flush=True)
    # Public records omit no valid cells; ST alias reuse is represented by alias_count.
    summaries = {}
    for method in METHODS:
        cls = "blind_ownership" if method in ("AK", "SRP-WM") else "semi_blind_reference"
        labels = ["positive", "original_null", "wrong_key_null"] if cls == "blind_ownership" else ["positive", "reference_null", "wrong_reference"]
        expected = 14 if method == "ST-Mark" else 280
        if set(records[method]) != set(labels):
            raise RuntimeError(f"required detection labels missing or unexpected: {method}")
        summaries[method] = {"detection_class": cls, "execution_unit_definition": "native temporal block x spatial block (ST aliases collapsed)" if method == "ST-Mark" else "key x temporal block x spatial block",
            "detection": {label: summarize(records[method][label], [embed[0]] if method == "ST-Mark" else embed) for label in labels}}
        cases = summaries[method]["detection"]
        complete = all(v["invalid_n"] == 0 and v["rate"] is not None and v["n"] == expected and v["bootstrap"]["status"] == "PASS" for v in cases.values())
        summaries[method]["independent_status"] = "COMPLETE" if complete else "INCOMPLETE"
        summaries[method]["decision"] = "证据不足" if not complete else ("满足" if all(v["rate"] >= .95 if label == "positive" else v["rate"] <= .05 for label, v in cases.items()) else "不满足")
    if RESUME_HGW and any(records[m] != preserved_records[m] for m in preserved_records):
        raise RuntimeError("HGW resume unexpectedly altered previously completed method records")
    after_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(input_paths)}
    changed = [p for p, digest in before_hashes.items() if after_hashes[p] != digest]
    integrity = {"status": "PASS" if not changed else "FAIL", "before": before_hashes, "after": after_hashes, "changed_paths": changed}
    dump(OUT / "artifact_integrity.json", integrity)
    lock = {"protocol": "RP1 independent confirmation detection v1", "stage": "DETECTION_ONLY", "time_indices": list(range(START, STOP)), "temporal_blocks": BLOCKS, "spatial_blocks": SPATIAL, "methods": METHODS, "embedding_key_ids": embed, "wrong_key_ids": wrong, "detection_classes_separate": True, "stmark_aliases_collapsed": True, "clopper_pearson": "exact two-sided 95%", "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED}, "artifacts_read_only": True,
            "hgw_execution": {"implementation": "frozen hgw.extract and hgw.verify, no reimplementation", "worker_count": HGW_WORKERS, "multiprocessing_start_method": "spawn"}, "resume_hgw": RESUME_HGW, "prior_completed_method_records_preserved": RESUME_HGW}
    dump(OUT / "execution_lock.json", lock); dump(OUT / "detection_records.json", records)
    complete = all(v["independent_status"] == "COMPLETE" for v in summaries.values())
    dump(OUT / "summary.json", {"status": "PASS" if not errors and not changed and complete else "PARTIAL_OR_BLOCKED", "runtime_seconds_current_execution": time.time()-t0, "methods": summaries, "errors": errors, "artifact_integrity": integrity["status"], "embedding_executed": False, "downstream_executed": False,
          "inference_scope": "Empirical rates on seven frozen 52-week blocks; CP intervals are binomial references, not guarantees under shared-host dependence; temporal block bootstrap keeps hemispheres together."})
    for m in METHODS: print(m, json.dumps(summaries[m], sort_keys=True), flush=True)
    print("status", "PASS" if not errors else "PARTIAL_OR_BLOCKED", "errors", len(errors), "runtime_seconds", time.time()-t0, flush=True)


if __name__ == "__main__":
    main()
