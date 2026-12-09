#!/usr/bin/env python3
"""Formal RQ1 campaign v1.35.

This runner is intentionally limited to the frozen confirmation host-block
manifest, the four registered candidate methods, their native detection
classes, and Level-1 distortion.  It does not import or call any RQ2/RQ3/RQ4
metric implementation.
"""
from __future__ import annotations

import hashlib
import importlib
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

# The pinned ST-Mark source imports tqdm, which is not part of the locked
# runtime.  The phase uses it only as an iterator, so this is an import shim;
# no watermark implementation is copied or altered.
try:
    import tqdm  # type: ignore  # noqa: F401
except ImportError:
    import types
    shim = types.ModuleType("tqdm")
    shim.tqdm = lambda x, *a, **k: x
    sys.modules["tqdm"] = shim

from SciWaterBench.baselines_v07.methods import AK
from SciWaterBench.owb.keys import manifest_key
from SciWaterBench.owb.methods import Legacy
from SciWaterBench.reproduction_phase1 import stmark_phase1
from watermark.carrier import read_key
from watermark.hgw_adapter import core as hgw
from watermark.srpwm_adapter.detect import detect as srp_detect
from watermark.stmark_adapter import embed as st_embed
from watermark.stmark_adapter import detect as st_detect
from watermark.benchmark_contract.mapping import global_pk, global_spatial_indices, srp_grid_from_ocean, stmark_native_view
from watermark.benchmark_contract.integrity import validate_point_artifact, validate_nc_grid, strict_schema_check

MANIFEST = ROOT / "manifests" / "rq1_formal_host_blocks_v1.34.json"
REGISTRY = ROOT / "configs" / "method_registry.yaml"
KEY_MANIFEST = ROOT / "manifests" / "key_null_manifest.json"
SOURCE = ROOT / "data" / "processed" / "oisst_train_original.nc"
MASK = ROOT / "data" / "lsmask.nc"
ROOT_KEY = ROOT / "keys" / "watermark_v1.key"
OUT = ROOT / "results" / "rq1_formal_pilot_v1.35"

PAYLOAD = bytes.fromhex("4f49535354563231")
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def import_entry(spec: str):
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


def ci95(k: int, n: int) -> list[float | None]:
    if n == 0:
        return [None, None]
    a = 0.05
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def summarize_accept(records: list[dict], field: str = "accepted") -> dict:
    valid = [r for r in records if r.get("status") == "valid" and r.get(field) is not None]
    k = sum(bool(r[field]) for r in valid)
    n = len(valid)
    invalid = [r for r in records if r.get("status") != "valid"]
    return {"accepted": k, "n": n, "rate": (k / n if n else None),
            "ci95_clopper_pearson": ci95(k, n), "invalid_n": len(invalid),
            "invalid_reasons": sorted({r.get("reason", "unknown") for r in invalid})}


def read_host() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    manifest = json.loads(MANIFEST.read_text())
    with netCDF4.Dataset(SOURCE) as ds:
        sst = ds.variables["sst"]
        sst.set_auto_maskandscale(False)
        packed = np.asarray(sst[1618:1670], dtype=np.int16)
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time_axis = np.asarray(ds.variables["time"][1618:1670], dtype=np.float64)
    with netCDF4.Dataset(MASK) as ds:
        mask = np.asarray(ds.variables["mask"][0], dtype=np.int16) == 1
    assert packed.shape == (52, 180, 360)
    assert mask.shape == (180, 360)
    assert np.all(packed[:, mask] != 32767)
    # These checks bind execution to the already-generated v1.34 manifest.
    assert manifest["split"]["confirmation"]["time_indices"] == list(range(1618, 1670))
    assert manifest["mask"]["observed_sha256"] == sha256(MASK)
    return packed, mask, lat, lon, time_axis, manifest


def key_panel() -> tuple[list[str], list[str], dict[str, bytes]]:
    km = json.loads(KEY_MANIFEST.read_text())
    embeds = km["key_panel"]["embedding_key_ids"]
    wrongs = km["key_panel"]["wrong_key_ids"]
    master = read_key(ROOT_KEY)
    keys = {}
    for kid in embeds:
        keys[kid] = manifest_key(master, kid)
    for kid in wrongs:
        keys[kid] = manifest_key(master, kid)
    return embeds, wrongs, keys


def families(mask: np.ndarray, lat: np.ndarray, manifest: dict) -> list[dict]:
    out = []
    for sb in manifest["spatial_blocks"]:
        lo, hi = sb["lat_index_bounds"]
        llo, lhi = sb["lon_index_bounds"]
        local_mask = mask[lo:hi + 1, llo:lhi + 1]
        glob = global_spatial_indices(mask, lo, hi, llo, lhi, 360)
        locked = np.asarray(sb["ocean_pk_indices"], dtype=np.int64)
        if not np.array_equal(glob, locked):
            raise ValueError(f"host block {sb['spatial_id']} does not match locked ocean PK indices")
        out.append({"spatial_id": sb["spatial_id"], "lat0": lo, "lat1": hi,
                    "lon0": llo, "lon1": lhi, "mask": local_mask,
                    "global_spatial": glob.astype(np.int64),
                    "local_ocean": np.flatnonzero(local_mask.reshape(-1)).astype(np.int64),
                    "lat": lat[lo:hi + 1], "lon": np.arange(360, dtype=np.float64) + 0.5})
    return out


def write_nc(path: Path, values: np.ndarray, lat: np.ndarray, lon: np.ndarray,
             time_axis: np.ndarray, coord_names: tuple[str, str] = ("lat", "lon")) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("time", len(time_axis)); ds.createDimension("lat", len(lat)); ds.createDimension("lon", len(lon))
        tv = ds.createVariable("time", "f8", ("time",)); tv[:] = time_axis
        yv = ds.createVariable(coord_names[0], "f8", ("lat",)); yv[:] = lat
        xv = ds.createVariable(coord_names[1], "f8", ("lon",)); xv[:] = lon
        sv = ds.createVariable("sst", "f8", ("time", "lat", "lon"), fill_value=np.nan,
                               zlib=True, complevel=1)
        sv.units = "degC"; sv[:] = values


def level1(orig: np.ndarray, cand: np.ndarray, valid: np.ndarray, scale: float = 0.01) -> dict:
    d = (cand.astype(np.float64) - orig.astype(np.float64)) * scale
    z = d[valid].ravel() if valid.shape == d.shape else d.ravel()
    return {"n": int(z.size), "rmse": float(np.sqrt(np.mean(z * z))),
            "mae": float(np.mean(np.abs(z))), "max_delta": float(np.max(np.abs(z))),
            "bias": float(np.mean(z)), "modified_count": int(np.count_nonzero(z)),
            "modified_fraction": float(np.count_nonzero(z) / z.size)}


def schema_record(method: str, key_id: str, family: dict, extra: dict) -> dict:
    """Create benchmark wrapper metadata; native side-information is separate."""
    return {"wrapper_version": "1.37", "method_name": method, "key_identifier": key_id,
            "host_block": family["spatial_id"], "pk_fields": ["time_index", "lat_index", "lon_index"],
            "mask_sha256": sha256(MASK), "native_side_information_ref": "native_side_information.json",
            "ocean_flat_indices": [int(x) for x in family["global_spatial"]],
            "time_indices": list(range(1618, 1670)), **extra}


def schema_ok(native_path: Path, native_schema_path: Path, wrapper_path: Path, family: dict) -> bool:
    native = json.loads(native_path.read_text())
    native_schema = json.loads(native_schema_path.read_text())
    wrapper = json.loads(wrapper_path.read_text())
    wrapper_schema = json.loads((ROOT / "schemas" / "benchmark_wrapper_metadata.json").read_text())
    mapping_ok = (wrapper.get("ocean_flat_indices") == [int(x) for x in family["global_spatial"]] and
                  wrapper.get("time_indices") == list(range(1618, 1670)))
    return (strict_schema_check(native, native_schema)["status"] == "PASS" and
            strict_schema_check(wrapper, wrapper_schema)["status"] == "PASS" and mapping_ok)


def run_ak(packed, mask, lat, lon, time_axis, fams, embeds, wrongs, keys, registry):
    cfg = {"lat_index": [], "lon_index": [], "time_start": 1618, "gamma": 50, "xi": 1, "alpha": .01}
    method_cls = import_entry(registry["AK"]["implementation"]["embed_entry"])
    detector_cls = import_entry(registry["AK"]["implementation"]["detect_entry"])
    method = method_cls(); detector = detector_cls()
    records, det = [], {"positive": [], "original_null": [], "wrong_key_null": []}
    for fam in fams:
        gidx = fam["global_spatial"]; rows, cols = gidx // 360, gidx % 360
        orig = packed[:, rows, cols].T.copy(order="C")
        cfg_f = {**cfg, "lat_index": rows.tolist(), "lon_index": cols.tolist()}
        for ki, kid in enumerate(embeds):
            t0 = time.time(); out_dir = OUT / "artifacts" / "AK" / kid / fam["spatial_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                y = method.embed(orig, None, keys[kid], cfg_f)
                artifact = out_dir / "artifact.npz"; np.savez_compressed(artifact, sst=y)
                native_side = {"gamma": 50, "xi": 1, "payload": "N/A_native_AK",
                               "artifact_format": "packed_int16_point_time"}
                wrapper_side = schema_record("AK", kid, fam, {"detection_class": "blind_ownership",
                    "artifact_format": "packed_int16_point_time", "artifact_path": str(artifact.relative_to(ROOT))})
                dump(out_dir / "native_side_information.json", native_side)
                dump(out_dir / "benchmark_wrapper_metadata.json", wrapper_side)
                side = {**native_side, **wrapper_side}
                measured = validate_point_artifact(orig, y, len(gidx))
                checks = {"sst_only_modified": measured["sst_modified_count"] > 0,
                          "sst_modified_count": measured["sst_modified_count"],
                          "land_modification_count": measured["land_modification_count"],
                          "mask_unchanged": measured["mask_equal"], "pk_unchanged": measured["pk_equal"],
                          "side_information_schema": schema_ok(out_dir / "native_side_information.json", ROOT / "schemas" / "ak_native_side_information.json", out_dir / "benchmark_wrapper_metadata.json", fam),
                          "artifact_generated": artifact.exists()}
                if not all(checks[k] for k in ("mask_unchanged", "pk_unchanged", "side_information_schema", "artifact_generated")):
                    raise ValueError("artifact integrity contract failed")
                l1 = level1(orig, y, np.ones(orig.shape, dtype=bool), scale=.01)
                rec = {"method": "AK", "key_id": kid, "host_block": fam["spatial_id"], "status": "valid",
                       "artifact": str(artifact.relative_to(ROOT)), "checks": checks, "level1": l1,
                       "runtime_s": time.time() - t0}
                records.append(rec)
                pos = detector.detect(y, keys[kid], cfg_f)
                org = detector.detect(orig, keys[kid], cfg_f)
                wk = detector.detect(y, keys[wrongs[ki]], cfg_f)
                for name, r in [("positive", pos), ("original_null", org), ("wrong_key_null", wk)]:
                    det[name].append({"method": "AK", "key_id": kid, "host_block": fam["spatial_id"],
                                      "status": "valid", "accepted": bool(r.get("native_accept", False)),
                                      "native": {k: r.get(k) for k in ("n", "m", "match_fraction", "native_p", "native_accept")}})
            except Exception as e:
                records.append({"method": "AK", "key_id": kid, "host_block": fam["spatial_id"],
                                "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
                for name in det: det[name].append({"method": "AK", "key_id": kid, "host_block": fam["spatial_id"],
                                                   "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
    return records, det


def run_hgw(packed, mask, fams, embeds, wrongs, keys, registry, time_indices):
    records, det = [], {"positive": [], "reference_null": [], "wrong_reference": []}
    for fam in fams:
        gidx = fam["global_spatial"]
        rows, cols = gidx // 360, gidx % 360
        orig = packed[:, rows, cols].T
        pk = global_pk(np.asarray(time_indices, dtype=np.int64), gidx, 180 * 360)
        orig_flat = orig.T.reshape(-1)
        metadata_by_key = {}
        for ki, kid in enumerate(embeds):
            out_dir = OUT / "artifacts" / "HGW-OISST-adapted" / kid / fam["spatial_id"]
            out_dir.mkdir(parents=True, exist_ok=True); t0 = time.time()
            try:
                yflat, meta, diag = hgw.embed(orig_flat, pk, PAYLOAD, key=keys[kid], profile="B")
                y = yflat.reshape(52, len(gidx)).T.astype(np.int16)
                np.savez_compressed(out_dir / "artifact.npz", packed=y)
                native_side = dict(meta)
                wrapper_side = schema_record("HGW-OISST-adapted", kid, fam, {"detection_class": "semi_blind_reference",
                    "artifact_format": "packed_int16_point_time", "artifact_path": str((out_dir / "artifact.npz").relative_to(ROOT))})
                dump(out_dir / "native_side_information.json", native_side)
                dump(out_dir / "benchmark_wrapper_metadata.json", wrapper_side)
                side = {"sidecar": native_side, **wrapper_side}; metadata_by_key[kid] = meta
                measured = validate_point_artifact(orig, y, len(gidx))
                checks = {"sst_only_modified": measured["sst_modified_count"] > 0,
                          "sst_modified_count": measured["sst_modified_count"],
                          "land_modification_count": measured["land_modification_count"],
                          "mask_unchanged": measured["mask_equal"], "pk_unchanged": measured["pk_equal"],
                          "side_information_schema": schema_ok(out_dir / "native_side_information.json", ROOT / "configs/schemas/hgw_profile_b_side_information.json", out_dir / "benchmark_wrapper_metadata.json", fam),
                          "artifact_generated": (out_dir / "artifact.npz").exists()}
                if not all(checks[k] for k in ("mask_unchanged", "pk_unchanged", "side_information_schema", "artifact_generated")):
                    raise ValueError("artifact integrity contract failed")
                l1 = level1(orig, y, np.ones(orig.shape, dtype=bool), scale=.01)
                records.append({"method": "HGW-OISST-adapted", "key_id": kid, "host_block": fam["spatial_id"],
                                "status": "valid", "artifact": str((out_dir / "artifact.npz").relative_to(ROOT)),
                                "checks": checks, "level1": l1, "runtime_s": time.time() - t0,
                                "collision_count": diag.get("actual_collision_count", 0)})
                decoded = hgw.extract(yflat, pk, meta, key=keys[kid]); pos = hgw.verify(decoded, PAYLOAD)
                d0 = hgw.extract(orig_flat, pk, meta, key=keys[kid]); nul = hgw.verify(d0, PAYLOAD)
                # Wrong-reference is a schema-valid but incorrect registered
                # claim.  Profile-B grouping is key-dependent, so offset the
                # predictor by one packed unit while leaving the candidate and
                # detector semantics untouched.
                wrong_meta = json.loads(json.dumps(meta))
                wrong_meta["predictor"] = int(wrong_meta["predictor"]) + 1
                dw = hgw.extract(yflat, pk, wrong_meta, key=keys[kid])
                wrong_ref = hgw.verify(dw, PAYLOAD)
                for name, rr in [("positive", pos), ("reference_null", nul), ("wrong_reference", wrong_ref)]:
                    det[name].append({"method": "HGW-OISST-adapted", "key_id": kid,
                                      "host_block": fam["spatial_id"], "status": "valid",
                                      "accepted": bool(rr.get("accepted", False)), "native": rr})
            except Exception as e:
                records.append({"method": "HGW-OISST-adapted", "key_id": kid, "host_block": fam["spatial_id"],
                                "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
                for name in det: det[name].append({"method": "HGW-OISST-adapted", "key_id": kid,
                                                   "host_block": fam["spatial_id"], "status": "invalid",
                                                   "reason": type(e).__name__ + ": " + str(e)})
    return records, det


def prepare_st(fam, packed, mask, lat, lon):
    # Pinned phase source uses ascending latitude.  Canonical manifest remains
    # descending; this is the registered OISST schema mapping, not a coordinate edit.
    lo, hi = fam["lat0"], fam["lat1"]
    full, la, m = stmark_native_view(packed, mask, lat, lo, hi)
    full = full.astype(np.float64) * .01
    full[full == 327.67] = np.nan
    emb = stmark_phase1.module("watermark_embedding_sst")
    points = emb.extract_candidate_points(full, lon, la, None, m)
    truth = np.asarray(emb.load_watermark(str(ROOT / "SciWaterBench/results/baseline_phase1/source/watermark2.bin")), dtype=np.uint8)
    pa, pb = [1.5, 87.5], [357.5, -71.5]
    return full, la, m, points, pa, pb, truth


def run_stmark(packed, mask, lat, lon, time_axis, fams, embeds, keys, registry):
    records, det = [], {"positive": [], "reference_null": [], "wrong_reference": []}
    for fam in fams:
        full, la, native_mask, points, pa, pb, truth = prepare_st(fam, packed, mask, lat, lon)
        # Run the native keyless mark once; all key IDs are explicit aliases,
        # because ST-Mark's registered phase does not consume secret key bytes.
        cfg_base = {"phase_commit": "18c628fe8771a3ade7e4381a25a607b3136679d8",
                    "threshold_source": "registered_phase_side_information", "delta": .01,
                    "carrier_points": points, "pa": pa, "pb": pb, "payload_bits": truth,
                    "payload_length": len(truth), "phase_commit": "18c628fe8771a3ade7e4381a25a607b3136679d8"}
        y_native, meta0 = st_embed({"data": full, "lon": lon, "lat": la, "mask": native_mask}, cfg_base)
        original_native = full.copy()
        # Native ST-Mark works on ascending latitude; canonical artifacts and
        # PKs remain in the manifest's descending-latitude order.
        y = y_native[:, ::-1, :]
        original = original_native[:, ::-1, :]
        native_det = None
        for ki, kid in enumerate(embeds):
            out_dir = OUT / "artifacts" / "ST-Mark" / kid / fam["spatial_id"]
            out_dir.mkdir(parents=True, exist_ok=True); t0 = time.time()
            cfg = {**cfg_base, "key_identifier": kid}
            # The pinned native phase is keyless.  Store one immutable NC pair
            # per host family and make the 20 key-panel rows explicit aliases;
            # copying 80 identical multi-megabyte files would add no trial.
            shared = OUT / "artifacts" / "ST-Mark" / "_native_reference" / fam["spatial_id"]
            shared.mkdir(parents=True, exist_ok=True)
            artifact = shared / "artifact.nc"; reference = shared / "original.nc"
            if ki == 0:
                write_nc(artifact, y, la[::-1], lon, time_axis, ("latitude", "longitude")); write_nc(reference, original, la[::-1], lon, time_axis, ("latitude", "longitude"))
            meta = {**meta0, "key_identifier": kid, "coordinate_mapping": "canonical_descending_lat_reversed_for_pinned_native_phase",
                    "carrier_count": len(points), "reference_hash": sha256(reference)}
            native_side = {k: meta[k] for k in ("phase_commit", "pa", "pb", "delta", "payload_length", "threshold_source", "key_identifier")}
            wrapper_side = schema_record("ST-Mark", kid, fam, {"detection_class": "semi_blind_reference",
                "artifact_path": str(artifact.relative_to(ROOT)),
                "coordinate_mapping": meta["coordinate_mapping"], "carrier_count": len(points),
                "reference_hash": meta["reference_hash"]})
            dump(out_dir / "native_side_information.json", native_side)
            dump(out_dir / "benchmark_wrapper_metadata.json", wrapper_side)
            try:
                if native_det is None:
                    dpos = st_detect(artifact, None, {**cfg, **meta})
                    dnull = st_detect(reference, None, {**cfg, **meta})
                    wrong = {**cfg, **meta, "pa": pb, "pb": pa}
                    dwrong = st_detect(artifact, None, wrong)
                    native_det = (dpos, dnull, dwrong)
                else:
                    dpos, dnull, dwrong = native_det
                for name, rr in [("positive", dpos), ("reference_null", dnull), ("wrong_reference", dwrong)]:
                    det[name].append({"method": "ST-Mark", "key_id": kid, "host_block": fam["spatial_id"],
                                      "status": "valid", "accepted": bool(rr.get("exact_recovery", False)),
                                      "native": {k: rr.get(k) for k in ("payload_BER", "exact_recovery", "NC", "paper_NC_ge_075")}})
                l1 = level1(full[:, np.isfinite(full[0])].T * 100, y[:, np.isfinite(full[0])].T * 100,
                            np.ones((len(np.flatnonzero(np.isfinite(full[0]))), 52), dtype=bool), scale=.01)
                measured = validate_nc_grid(original, y, fam["mask"], lat[fam["lat0"]:fam["lat1"] + 1], lat[fam["lat0"]:fam["lat1"] + 1], lon, lon)
                measured["side_information_schema"] = schema_ok(out_dir / "native_side_information.json", ROOT / "schemas/stmark_side_information.json", out_dir / "benchmark_wrapper_metadata.json", fam)
                if not measured["side_information_schema"] or measured["status"] != "PASS":
                    raise ValueError("artifact integrity contract failed")
                records.append({"method": "ST-Mark", "key_id": kid, "host_block": fam["spatial_id"],
                                "status": "valid", "artifact": str(artifact.relative_to(ROOT)),
                                "checks": {"sst_only_modified": measured["sst_modified_count"] > 0,
                                            "sst_modified_count": measured["sst_modified_count"],
                                            "land_modification_count": measured["land_modification_count"],
                                            "mask_unchanged": measured["mask_equal"], "pk_unchanged": measured["pk_equal"],
                                            "side_information_schema": measured["side_information_schema"], "artifact_generated": artifact.exists(),
                                            "native_key_consumed": False}, "level1": l1,
                                "runtime_s": time.time() - t0, "artifact": str(artifact.relative_to(ROOT)),
                                "artifact_reuse": "native_mark_keyless_alias"})
            except Exception as e:
                records.append({"method": "ST-Mark", "key_id": kid, "host_block": fam["spatial_id"],
                                "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
                for name in det: det[name].append({"method": "ST-Mark", "key_id": kid, "host_block": fam["spatial_id"],
                                                   "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
    return records, det


def run_srp(packed, mask, lat, lon, time_axis, fams, embeds, wrongs, keys, registry):
    records, det = [], {"positive": [], "original_null": [], "wrong_key_null": []}
    # Native SRP-WM embedding is performed on the locked full ocean layout so
    # its frozen spatial basis remains intact, then each formal family is
    # materialized as its own host artifact.  This does not invent a local basis.
    full_idx = np.flatnonzero(mask.reshape(-1)).astype(np.int64)
    full_data = (packed.reshape(52, -1)[:, full_idx].astype(np.float64) * .01).T
    artroot = ROOT / "v2_srp_watermark/artifacts"
    basis = np.load(artroot / "Phi_300.npy", mmap_mode="r")[:, :300]
    singular = np.load(artroot / "singular_values.npy")
    cfg = {"basis": basis, "singular": singular, "indices": full_idx,
           "lat": lat, "nlon": 360, "strength": .001941739}
    payload = PAYLOAD
    key_arrays = {}
    for kid in embeds:
        t0 = time.time()
        try:
            native = Legacy("SRP-WM"); native.prepare(full_data, keys[kid], payload, cfg)
            key_arrays[kid] = native.embed(full_data, payload, keys[kid], cfg)
        except Exception as e:
            key_arrays[kid] = e
        print(f"SRP-WM embedding {kid}: {time.time()-t0:.2f}s", flush=True)
    for fam in fams:
        gidx = fam["global_spatial"]; sel = np.searchsorted(full_idx, gidx)
        rows, cols = gidx // 360, gidx % 360
        orig = packed[:, rows, cols].astype(np.float64) * .01
        local_mask = fam["mask"]
        for ki, kid in enumerate(embeds):
            out_dir = OUT / "artifacts" / "SRP-WM" / kid / fam["spatial_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                if isinstance(key_arrays[kid], Exception): raise key_arrays[kid]
                y = key_arrays[kid][sel, :].T
                artifact = out_dir / "artifact.nc"; reference = out_dir / "original.nc"
                hi = fam["lat1"] - fam["lat0"] + 1
                # Start from the immutable source grid. Only locked ocean
                # positions receive the SRP-WM candidate values; land is never
                # materialized as NaN.
                orggrid = packed[:, fam["lat0"]:fam["lat1"] + 1, :].astype(np.float64) * .01
                grid = srp_grid_from_ocean(y, orggrid, fam["local_ocean"])
                write_nc(artifact, grid, lat[fam["lat0"]:fam["lat1"] + 1], lon, time_axis)
                write_nc(reference, orggrid, lat[fam["lat0"]:fam["lat1"] + 1], lon, time_axis)
                native_side = {"basis_path": str(artroot / "Phi_300.npy"), "basis_rank": 300,
                    "singular_values": singular[:300].tolist(), "key_identifier": kid,
                    "payload": {"mode": "native_dataset_id", "length_bits": 64},
                    "normalization": {"physical_unit": "degC", "scale": 1.0, "centered": True},
                    "detector_metadata": {"native_detector": "SciWaterBench.owb.methods:Legacy.detect", "threshold_source": "native_detector_default_unchanged", "coded_bits": 240, "block_weeks": 52, "partial_min": 26},
                    "grid_shape": [52, hi, 360], "ocean_flat_indices": fam["local_ocean"].tolist(), "sst_variable": "sst"}
                meta = schema_record("SRP-WM", kid, fam, {"detection_class": "blind_ownership",
                    "basis_path": str(artroot / "Phi_300.npy"), "basis_rank": 300,
                    "singular_values": singular[:300].tolist(), "payload": {"mode": "native_dataset_id", "length_bits": 64},
                    "normalization": {"physical_unit": "degC", "scale": 1.0, "centered": True},
                    "detector_metadata": {"native_detector": "SciWaterBench.owb.methods:Legacy.detect", "threshold_source": "native_detector_default_unchanged", "coded_bits": 240, "block_weeks": 52, "partial_min": 26},
                    "grid_shape": [52, hi, 360], "ocean_flat_indices": fam["local_ocean"].tolist(), "sst_variable": "sst"})
                wrapper_side = schema_record("SRP-WM", kid, fam, {"detection_class": "blind_ownership",
                    "artifact_format": "netcdf_grid", "artifact_path": str(artifact.relative_to(ROOT))})
                dump(out_dir / "native_side_information.json", native_side)
                dump(out_dir / "benchmark_wrapper_metadata.json", wrapper_side)
                meta = {**native_side, **wrapper_side}
                measured = validate_nc_grid(orggrid, grid, fam["mask"], lat[fam["lat0"]:fam["lat1"] + 1], lat[fam["lat0"]:fam["lat1"] + 1], lon, lon)
                measured["side_information_schema"] = schema_ok(out_dir / "native_side_information.json", ROOT / "schemas/srpwm_side_information.json", out_dir / "benchmark_wrapper_metadata.json", fam)
                if not measured["side_information_schema"] or measured["status"] != "PASS":
                    raise ValueError("artifact integrity contract failed")
                md = {**meta}
                pos = srp_detect(artifact, keys[kid], md); nul = srp_detect(reference, keys[kid], md)
                wk = srp_detect(artifact, keys[wrongs[ki]], md)
                for name, rr in [("positive", pos), ("original_null", nul), ("wrong_key_null", wk)]:
                    native_result = rr.get("native_result", rr)
                    det[name].append({"method": "SRP-WM", "key_id": kid, "host_block": fam["spatial_id"],
                                      "status": "valid", "accepted": bool(native_result.get("accept", False)),
                                      "native": {k: native_result.get(k) for k in ("accept", "crc_pass", "payload_hex", "score", "coded_ber", "payload_ber", "confidence")}})
                records.append({"method": "SRP-WM", "key_id": kid, "host_block": fam["spatial_id"], "status": "valid",
                                "artifact": str(artifact.relative_to(ROOT)),
                                "checks": {"sst_only_modified": measured["sst_modified_count"] > 0,
                                            "sst_modified_count": measured["sst_modified_count"],
                                            "land_modification_count": measured["land_modification_count"],
                                            "mask_unchanged": measured["mask_equal"], "pk_unchanged": measured["pk_equal"],
                                            "side_information_schema": measured["side_information_schema"], "artifact_generated": artifact.exists()},
                                "level1": level1(orig, y, np.ones(orig.shape, dtype=bool), scale=1.0),
                                "runtime_s": 0.0})
            except Exception as e:
                records.append({"method": "SRP-WM", "key_id": kid, "host_block": fam["spatial_id"],
                                "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
                for name in det: det[name].append({"method": "SRP-WM", "key_id": kid, "host_block": fam["spatial_id"],
                                                   "status": "invalid", "reason": type(e).__name__ + ": " + str(e)})
    return records, det


def main() -> None:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    # Existing v1.35 files are retained as an interruption audit trail.  Each
    # method writes its own current index; no prior failure cell is deleted.
    registry = yaml.safe_load(REGISTRY.read_text())["methods"]
    packed, mask, lat, lon, time_axis, manifest = read_host()
    fams = families(mask, lat, manifest); embeds, wrongs, keys = key_panel()
    dump(OUT / "execution_lock.json", {"protocol": "1.32", "manifest": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256": sha256(MANIFEST), "manifest_declared_sha256": "1a6e9c0ea1127e974bdfabf10378c657b7aaec1b878382e9b071ec5dba4ee8f9",
        "methods": METHODS, "embedding_key_ids": embeds, "wrong_key_ids": wrongs,
        "failure_studies_excluded": ["Shehab", "WGTD"], "rq2": False, "rq3": False, "rq4": False,
        "time_indices": list(range(1618, 1670)), "spatial_blocks": [f["spatial_id"] for f in fams]})
    all_records, all_det = {}, {}
    for method in METHODS:
        if method == "AK": r, d = run_ak(packed, mask, lat, lon, time_axis, fams, embeds, wrongs, keys, registry)
        elif method == "HGW-OISST-adapted": r, d = run_hgw(packed, mask, fams, embeds, wrongs, keys, registry, list(range(1618, 1670)))
        elif method == "ST-Mark": r, d = run_stmark(packed, mask, lat, lon, time_axis, fams, embeds, keys, registry)
        else: r, d = run_srp(packed, mask, lat, lon, time_axis, fams, embeds, wrongs, keys, registry)
        all_records[method] = r; all_det[method] = d
        dump(OUT / f"{method.replace('/', '_')}_artifacts.json", r)
        dump(OUT / f"{method.replace('/', '_')}_detection.json", d)
    summary = {"protocol": "RQ1 formal pilot v1.35", "status": "EXECUTED_NO_RQ2_RQ3_RQ4",
               "methods": {}, "runtime_s": time.time() - t0}
    for method in METHODS:
        recs, ds = all_records[method], all_det[method]
        class_name = "blind_ownership" if method in {"AK", "SRP-WM"} else "semi_blind_reference"
        summary["methods"][method] = {"detection_class": class_name,
            "artifact": summarize_accept([{"status": r["status"], "accepted": r["status"] == "valid"} for r in recs]),
            "level1_valid_cells": len([r for r in recs if r.get("status") == "valid"]),
            "level1": {k: {"n": len([r for r in recs if r.get("status") == "valid"]),
                            "mean": (float(np.mean([r["level1"][k] for r in recs if r.get("status") == "valid"])) if any(r.get("status") == "valid" for r in recs) else None)}
                       for k in ("rmse", "mae", "max_delta", "bias")},
            "detection": {name: summarize_accept(vals) for name, vals in ds.items()},
            "invalid_cells": [r for r in recs if r.get("status") != "valid"]}
    dump(OUT / "formal_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
