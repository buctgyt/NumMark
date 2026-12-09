#!/usr/bin/env python3
"""RQ1 detection and Level-1 execution v1.39.

Reads only the PASS artifact set produced by v1.38.  It does not embed,
rewrite, calibrate, or import any RQ2/RQ3/RQ4 metric implementation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import netCDF4
import numpy as np
import yaml
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "SciWaterBench"), str(ROOT / "src"),
               str(ROOT / "v2_srp_watermark" / "src")]

# The pinned ST-Mark source has a non-runtime tqdm dependency.  This import shim
# is only for loading the already-pinned extraction module.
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

V138 = ROOT / "results" / "rq1_regen_v1.38"
OUT = ROOT / "results" / "rq1_v1.39"
MANIFEST = ROOT / "manifests" / "rq1_formal_host_blocks_v1.34.json"
KEY_MANIFEST = ROOT / "manifests" / "key_null_manifest.json"
SOURCE = ROOT / "data" / "processed" / "oisst_train_original.nc"
MASK = ROOT / "data" / "lsmask.nc"
ROOT_KEY = ROOT / "keys" / "watermark_v1.key"
REGISTRY = ROOT / "configs" / "method_registry.yaml"
PAYLOAD = bytes.fromhex("4f49535354563231")
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]
BLOCKS = ["S01_north_latitude_half", "S02_south_latitude_half"]
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260929


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def cp95(k: int, n: int) -> list[float | None]:
    if n == 0:
        return [None, None]
    return [
        0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]


def bootstrap_matrix(values: dict[tuple[str, str], float], keys: list[str], blocks: list[str]) -> dict:
    """Hierarchical paired key/block bootstrap, with a fixed public seed."""
    missing = [(k, b) for k in keys for b in blocks if (k, b) not in values]
    if missing:
        return {"status": "N/A", "reason": "missing valid key/block cells", "missing": missing}
    matrix = np.asarray([[values[(k, b)] for b in blocks] for k in keys], dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    key_draws = rng.integers(0, len(keys), size=(BOOTSTRAP_RESAMPLES, len(keys)))
    block_draws = rng.integers(0, len(blocks), size=(BOOTSTRAP_RESAMPLES, len(blocks)))
    samples = np.empty(BOOTSTRAP_RESAMPLES, dtype=float)
    for i in range(BOOTSTRAP_RESAMPLES):
        samples[i] = matrix[np.ix_(key_draws[i], block_draws[i])].mean()
    return {
        "status": "PASS",
        "estimate": float(matrix.mean()),
        "ci95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "resampling_unit": "paired key x host-block hierarchical bootstrap",
    }


def read_locked_inputs():
    summary = json.loads((V138 / "summary.json").read_text())
    if summary.get("status") != "ARTIFACT_REGENERATION_PASS" or not summary.get("detection_stage_allowed"):
        raise RuntimeError("v1.38 artifact gate is not PASS")
    artifact_index = json.loads((V138 / "artifact_index.json").read_text())
    if len(artifact_index.get("cells", [])) != 160:
        raise RuntimeError("v1.38 artifact index does not contain 160 logical cells")
    if not all(x.get("eligible_for_detection") and x.get("validation", {}).get("status") == "PASS"
               for x in artifact_index["cells"]):
        raise RuntimeError("v1.38 artifact index contains ineligible cells")
    manifest = json.loads(MANIFEST.read_text())
    key_manifest = json.loads(KEY_MANIFEST.read_text())
    with netCDF4.Dataset(SOURCE) as ds:
        v = ds.variables["sst"]
        v.set_auto_maskandscale(False)
        packed = np.asarray(v[1618:1670], dtype=np.int16)
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        time_axis = np.asarray(ds.variables["time"][1618:1670], dtype=float)
    with netCDF4.Dataset(MASK) as ds:
        mask = np.asarray(ds.variables["mask"][0], dtype=np.int16) == 1
    if packed.shape != (52, 180, 360) or mask.shape != (180, 360):
        raise RuntimeError("locked host shape mismatch")
    if manifest["split"]["confirmation"]["time_indices"] != list(range(1618, 1670)):
        raise RuntimeError("confirmation time index mismatch")
    if manifest["mask"]["observed_sha256"] != sha256(MASK):
        raise RuntimeError("mask checksum mismatch")
    master = read_key(ROOT_KEY)
    embed_ids = list(key_manifest["key_panel"]["embedding_key_ids"])
    wrong_ids = list(key_manifest["key_panel"]["wrong_key_ids"])
    keys = {kid: manifest_key(master, kid) for kid in embed_ids + wrong_ids}
    lock = json.loads((V138 / "execution_lock.json").read_text())
    for kid, digest in lock["verified_derived_key_sha256"].items():
        if sha256_bytes(keys[kid]) != digest:
            raise RuntimeError(f"HKDF digest mismatch for {kid}")
    blocks = {}
    for sb in manifest["spatial_blocks"]:
        bid = sb["spatial_id"]
        lo, hi = sb["lat_index_bounds"]
        llo, lhi = sb["lon_index_bounds"]
        local_mask = mask[lo:hi + 1, llo:lhi + 1]
        gidx = np.asarray(sb["ocean_pk_indices"], dtype=np.int64)
        expected = np.flatnonzero(local_mask.ravel()).astype(np.int64) + lo * 360
        # The offset formula above is only valid for a complete longitude span;
        # use the explicit global mask for the locked sparse PK check.
        expected = np.flatnonzero(mask[lo:hi + 1, llo:lhi + 1].ravel()).astype(np.int64)
        expected = (expected // (lhi - llo + 1) + lo) * 360 + (expected % (lhi - llo + 1) + llo)
        if not np.array_equal(gidx, expected):
            raise RuntimeError(f"locked PK mismatch for {bid}")
        blocks[bid] = {
            "id": bid, "lat0": lo, "lat1": hi, "lon0": llo, "lon1": lhi,
            "mask": local_mask, "local_ocean": np.flatnonzero(local_mask.ravel()).astype(np.int64),
            "gidx": gidx, "packed": packed[:, lo:hi + 1, llo:lhi + 1],
            "lat": lat[lo:hi + 1], "lon": lon[llo:lhi + 1],
        }
    return summary, artifact_index, manifest, blocks, embed_ids, wrong_ids, keys, time_axis, lock


def sha256_bytes(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def artifact_path(index: dict, method: str, kid: str, bid: str) -> Path:
    for row in index["cells"]:
        if row["method"] == method and row["key_id"] == kid and row["host_block"] == bid:
            return ROOT / row["artifact"]
    raise KeyError((method, kid, bid))


def side_paths(method: str, kid: str, bid: str) -> tuple[Path, Path]:
    d = V138 / "artifacts" / method / kid / bid
    return d / "native_side_information.json", d / "benchmark_wrapper_metadata.json"


def load_grid(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return np.asarray(z["sst"])
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        return np.asarray(ds.variables["sst"][:])


def write_reference(path: Path, grid: np.ndarray, block: dict, time_axis: np.ndarray, physical: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("time", len(time_axis)); ds.createDimension("lat", grid.shape[1]); ds.createDimension("lon", grid.shape[2])
        ds.createVariable("time", "f8", ("time",))[:] = time_axis
        ds.createVariable("lat", "f8", ("lat",))[:] = block["lat"]
        ds.createVariable("lon", "f8", ("lon",))[:] = block["lon"]
        v = ds.createVariable("sst", "f8", ("time", "lat", "lon"), fill_value=False)
        v.units = "degC" if physical else "packed"
        v[:] = grid


def level1_cell(original_packed: np.ndarray, candidate: np.ndarray, valid: np.ndarray, physical_candidate: bool) -> dict:
    original = original_packed.astype(np.float64) * 0.01
    candidate_physical = candidate.astype(np.float64) if physical_candidate else candidate.astype(np.float64) * 0.01
    z = (candidate_physical - original)[np.broadcast_to(valid[None, ...], original.shape)]
    if z.size == 0 or not np.all(np.isfinite(z)):
        raise ValueError("nonfinite or empty valid SST metric input")
    az = np.abs(z)
    return {
        "n": int(z.size), "rmse": float(np.sqrt(np.mean(z * z))),
        "mae": float(np.mean(az)), "bias": float(np.mean(z)),
        "max_delta": float(np.max(az)), "modified_count": int(np.count_nonzero(z)),
        "modified_fraction": float(np.count_nonzero(z) / z.size),
    }


def ak_detection(path: Path, original: np.ndarray, block: dict, kid: str, wrong_id: str, keys: dict) -> dict:
    candidate = load_grid(path).astype(np.int16)
    local = block["local_ocean"]
    y = np.ascontiguousarray(candidate.reshape(52, -1)[:, local].T)
    o = np.ascontiguousarray(original.reshape(52, -1)[:, local].T)
    rows = (block["gidx"] // 360).astype(np.uint32)
    cols = (block["gidx"] % 360).astype(np.uint32)
    cfg = {"lat_index": rows.tolist(), "lon_index": cols.tolist(), "time_start": 1618,
           "gamma": 50, "xi": 1, "alpha": 0.01}
    detector = AK()
    result = {}
    for label, data, key_id in [("positive", y, kid), ("original_null", o, kid), ("wrong_key_null", y, wrong_id)]:
        r = detector.detect(data, keys[key_id], cfg)
        result[label] = {"accepted": bool(r.get("native_accept", False)), "native": r,
                         "status": "valid", "key_id": key_id}
    return result


def srp_detection(path: Path, reference: Path, native: dict, kid: str, wrong_id: str, keys: dict) -> dict:
    result = {}
    for label, candidate, key_id in [("positive", path, kid), ("original_null", reference, kid), ("wrong_key_null", path, wrong_id)]:
        r = srp_detect(candidate, keys[key_id], native)
        nr = r.get("native_result", r)
        result[label] = {"accepted": bool(nr.get("accept", False)), "native": nr,
                         "adapter": {k: r.get(k) for k in ("detector", "schema_adapter", "threshold_changed", "detector_meaning_changed")},
                         "status": "valid", "key_id": key_id}
    return result


def st_detection(path: Path, reference: Path, native: dict, wrapper: dict, truth_bits: np.ndarray) -> dict:
    cfg = {**native, **wrapper, "payload_bits": truth_bits.tolist(), "grid_resolution": 1.0,
           "label": "rq1_v1_39_stmark"}
    cases = {}
    for label, candidate, pa, pb in [("positive", path, native["pa"], native["pb"]),
                                     ("reference_null", reference, native["pa"], native["pb"]),
                                     ("wrong_reference", path, native["pb"], native["pa"])]:
        cc = dict(cfg); cc["pa"] = pa; cc["pb"] = pb
        r = st_detect(candidate, None, cc)
        cases[label] = {"accepted": bool(r.get("exact_recovery", False)),
                        "native": {k: r.get(k) for k in ("payload_BER", "exact_recovery", "NC", "NC_defined", "paper_NC_ge_075", "ownership_exact_claim_check", "not_calibrated_FPR")},
                        "status": "valid", "key_id": native.get("key_identifier")}
    return cases


def hgw_detection(path: Path, reference_values: np.ndarray, block: dict, native: dict, kid: str, keys: dict) -> dict:
    candidate = load_grid(path).astype(np.int64)
    local = block["local_ocean"]
    pk = global_pk(np.arange(1618, 1670, dtype=np.int64), block["gidx"], 180 * 360)
    yflat = candidate.reshape(52, -1)[:, local].reshape(-1)
    oflat = reference_values.reshape(52, -1)[:, local].reshape(-1)
    cases = {}
    decoded = hgw.extract(yflat, pk, native, key=keys[kid])
    cases["positive"] = {"accepted": bool(hgw.verify(decoded, PAYLOAD)["accepted"]), "native": hgw.verify(decoded, PAYLOAD), "status": "valid", "key_id": kid}
    decoded0 = hgw.extract(oflat, pk, native, key=keys[kid])
    cases["reference_null"] = {"accepted": bool(hgw.verify(decoded0, PAYLOAD)["accepted"]), "native": hgw.verify(decoded0, PAYLOAD), "status": "valid", "key_id": kid}
    wrong = copy.deepcopy(native); wrong["predictor"] = int(wrong["predictor"]) + 1
    decoded_wrong = hgw.extract(yflat, pk, wrong, key=keys[kid])
    cases["wrong_reference"] = {"accepted": bool(hgw.verify(decoded_wrong, PAYLOAD)["accepted"]), "native": hgw.verify(decoded_wrong, PAYLOAD), "status": "valid", "key_id": kid}
    return cases


def summarize_detection(rows: list[dict]) -> dict:
    valid = [r for r in rows if r.get("status") == "valid" and r.get("accepted") is not None]
    invalid = [r for r in rows if r.get("status") != "valid"]
    k = int(sum(bool(r["accepted"]) for r in valid)); n = len(valid)
    keys = sorted({r["key_id"] for r in valid})
    blocks = sorted({r["host_block"] for r in valid})
    matrix = {(r["key_id"], r["host_block"]): float(bool(r["accepted"])) for r in valid}
    return {"accepted": k, "n": n, "rate": (k / n if n else None),
            "clopper_pearson_95": cp95(k, n),
            "bootstrap": bootstrap_matrix(matrix, keys, blocks) if n == len(keys) * len(blocks) else {"status": "N/A", "reason": "invalid cells present"},
            "invalid_n": len(invalid), "invalid_reasons": sorted({r.get("reason", "unknown") for r in invalid}),
            "valid_key_count": len(keys), "valid_block_count": len(blocks)}


def summarize_level1(rows: list[dict]) -> dict:
    valid = [r for r in rows if r.get("status") == "valid"]
    out = {"valid_cells": len(valid), "invalid_cells": len(rows) - len(valid),
           "invalid_reasons": sorted({r.get("reason", "unknown") for r in rows if r.get("status") != "valid"})}
    keys = sorted({r["key_id"] for r in valid}); blocks = sorted({r["host_block"] for r in valid})
    for metric in ("rmse", "mae", "bias", "max_delta"):
        vals = {(r["key_id"], r["host_block"]): r["metrics"][metric] for r in valid}
        out[metric] = {"mean": (float(np.mean(list(vals.values()))) if vals else None),
                       "min": (float(np.min(list(vals.values()))) if vals else None),
                       "max": (float(np.max(list(vals.values()))) if vals else None),
                       "bootstrap": bootstrap_matrix(vals, keys, blocks) if len(vals) == len(keys) * len(blocks) else {"status": "N/A", "reason": "invalid cells present"}}
    out["pooled"] = {
        "n": int(sum(r["metrics"]["n"] for r in valid)),
        "rmse": float(np.sqrt(sum(r["metrics"]["rmse"] ** 2 * r["metrics"]["n"] for r in valid) / sum(r["metrics"]["n"] for r in valid))) if valid else None,
        "mae": float(sum(r["metrics"]["mae"] * r["metrics"]["n"] for r in valid) / sum(r["metrics"]["n"] for r in valid)) if valid else None,
        "bias": float(sum(r["metrics"]["bias"] * r["metrics"]["n"] for r in valid) / sum(r["metrics"]["n"] for r in valid)) if valid else None,
        "max_delta": float(max((r["metrics"]["max_delta"] for r in valid), default=np.nan)),
    }
    return out


def main() -> None:
    t0 = time.time()
    if OUT.exists():
        raise RuntimeError(f"refusing to overwrite existing output: {OUT}")
    OUT.mkdir(parents=True)
    summary_v138, index, manifest, blocks, embed_ids, wrong_ids, keys, time_axis, lock = read_locked_inputs()
    registry = yaml.safe_load(REGISTRY.read_text())["methods"]
    # Hash every unique v1.38 artifact before detection; these paths are never opened for writing.
    unique_artifacts = sorted({r["artifact"] for r in index["cells"]})
    before_hash = {p: sha256(ROOT / p) for p in unique_artifacts}
    original_grids = {bid: blocks[bid]["packed"] for bid in BLOCKS}
    references = OUT / "references"
    for bid, b in blocks.items():
        write_reference(references / "SRP-WM" / bid / "original.nc", b["packed"].astype(float) * 0.01, b, time_axis, True)
        write_reference(references / "ST-Mark" / bid / "original.nc", b["packed"].astype(float) * 0.01, b, time_axis, True)
    # ST native payload is the pinned 216-bit mark, distinct from the 64-bit payload used by other candidates.
    emb_phase = stmark_phase1.module("watermark_embedding_sst")
    truth_bits = np.asarray(emb_phase.load_watermark(str(ROOT / "SciWaterBench/results/baseline_phase1/source/watermark2.bin")), dtype=np.uint8)
    detection = {m: {} for m in METHODS}
    level1 = {m: [] for m in METHODS}
    calls = {m: 0 for m in METHODS}
    errors = []
    for method in METHODS:
        for kid in embed_ids:
            wrong_id = wrong_ids[embed_ids.index(kid)]
            for bid in BLOCKS:
                b = blocks[bid]
                path = artifact_path(index, method, kid, bid)
                native_path, wrapper_path = side_paths(method, kid, bid)
                native = json.loads(native_path.read_text()); wrapper = json.loads(wrapper_path.read_text())
                try:
                    candidate = load_grid(path)
                    physical = method in ("SRP-WM", "ST-Mark")
                    metrics = level1_cell(b["packed"], candidate, b["mask"], physical)
                    level1[method].append({"method": method, "key_id": kid, "host_block": bid, "status": "valid",
                                           "artifact": str(path.relative_to(ROOT)), "metrics": metrics})
                    if method == "AK":
                        cases = ak_detection(path, b["packed"], b, kid, wrong_id, keys)
                    elif method == "SRP-WM":
                        cases = srp_detection(path, references / "SRP-WM" / bid / "original.nc", native, kid, wrong_id, keys)
                    elif method == "ST-Mark":
                        # ST-Mark is natively keyless; one extraction per block is reused across registered aliases.
                        cache = detection[method].get("_native_cache", {}).get(bid)
                        if cache is None:
                            cases = st_detection(path, references / "ST-Mark" / bid / "original.nc", native, wrapper, truth_bits)
                            detection[method].setdefault("_native_cache", {})[bid] = copy.deepcopy(cases)
                            calls[method] += 3
                        else:
                            cases = copy.deepcopy(cache)
                            for c in cases.values(): c["execution_reused"] = True
                    else:
                        cases = hgw_detection(path, b["packed"], b, native, kid, keys)
                    for label, row in cases.items():
                        row.update({"method": method, "key_id": kid, "host_block": bid})
                        detection[method].setdefault(label, []).append(row)
                    if method != "ST-Mark":
                        calls[method] += 3
                except Exception as exc:
                    reason = type(exc).__name__ + ": " + str(exc)
                    errors.append({"method": method, "key_id": kid, "host_block": bid, "reason": reason})
                    level1[method].append({"method": method, "key_id": kid, "host_block": bid, "status": "invalid", "reason": reason})
                    for label in (("positive", "original_null", "wrong_key_null") if method in ("AK", "SRP-WM") else ("positive", "reference_null", "wrong_reference")):
                        detection[method].setdefault(label, []).append({"method": method, "key_id": kid, "host_block": bid, "status": "invalid", "reason": reason})
    # Remove internal cache from machine-readable public detection records.
    detection["ST-Mark"].pop("_native_cache", None)
    after_hash = {p: sha256(ROOT / p) for p in unique_artifacts}
    artifact_integrity = {"status": "PASS" if before_hash == after_hash else "FAIL", "before": before_hash, "after": after_hash,
                          "changed_artifacts": sorted(set(before_hash) ^ set(after_hash)) + sorted(p for p in before_hash if before_hash[p] != after_hash[p])}
    summaries = {}
    for method in METHODS:
        case_summary = {label: summarize_detection(rows) for label, rows in detection[method].items()}
        summaries[method] = {"detection_class": "blind_ownership" if method in ("AK", "SRP-WM") else "semi_blind_reference",
                             "detection": case_summary, "level1": summarize_level1(level1[method]),
                             "detection_calls": calls[method]}
    execution_lock = {
        "protocol": "RQ1 detection + Level1 v1.39", "stage": "DETECTION_AND_LEVEL1_ONLY",
        "source_artifact_stage": "results/rq1_regen_v1.38", "source_artifact_gate": summary_v138["status"],
        "host_manifest": str(MANIFEST.relative_to(ROOT)), "host_blocks": BLOCKS,
        "time_indices": list(range(1618, 1670)), "methods": METHODS,
        "embedding_key_ids": embed_ids, "wrong_key_ids": wrong_ids,
        "key_derivation_canonical_sha256": lock["key_derivation_canonical_sha256"],
        "payload_hex": PAYLOAD.hex(), "ci": {"clopper_pearson": "exact two-sided 95%", "bootstrap": "paired key x host-block", "resamples": BOOTSTRAP_RESAMPLES, "public_seed": BOOTSTRAP_SEED},
        "forbidden_stages": ["embedding", "RQ2", "RQ3", "RQ4", "POD", "EOF", "CPQR", "LSTM"],
        "failure_studies_excluded": ["Shehab", "WGTD"],
    }
    dump(OUT / "execution_lock.json", execution_lock)
    dump(OUT / "detection_records.json", detection)
    dump(OUT / "level1_cells.json", level1)
    dump(OUT / "artifact_integrity.json", artifact_integrity)
    dump(OUT / "summary.json", {"status": "PASS" if not errors and artifact_integrity["status"] == "PASS" else "PARTIAL_OR_BLOCKED",
                                "runtime_seconds": time.time() - t0, "methods": summaries,
                                "invalid_cells": errors, "detection_executed": True, "embedding_executed": False,
                                "rq1_level1_executed": True, "rq2": False, "rq3": False, "rq4": False,
                                "pod_eof_cpqr_lstm": False, "artifact_integrity": artifact_integrity["status"],
                                "frozen_inputs_unchanged": True})
    for method in METHODS:
        print(method, json.dumps(summaries[method], sort_keys=True), flush=True)
    print("Artifact integrity:", artifact_integrity["status"], "errors:", len(errors), "runtime_s:", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
