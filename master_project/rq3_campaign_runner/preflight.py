from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import yaml

from .contract import METHODS, OCEAN_POINTS, PRIMARY_KEY, TRAIN_WEEKS, branch_contracts, expected_branch_plan
from .hashing import sha256_file
from .schema import load_and_validate


EXPECTED_MASK_SHA256 = "7f5a9e7459a42c29ec5658e1458f71205034de1a01fc30f8225d5905a8fe2078"
EXPECTED_TRAIN_SHA256 = "e7fb6850e2e8ca4d71b6be289636eef2f3aed4af1dc6797b055ca133837e3ea5"
EXPECTED_RAW_SOURCE_SHA256 = "07cb78dcda836d1322897141fbdd79be1bd20190eeb10ffe6e9596588d2160f8"
EXPECTED_SUPPORT_MANIFEST_SHA256 = "9e1d057315eb0ecf015a9c06b199bc98b4f32553883ee764290e8bbd6eacb337"
EXPECTED_ARTIFACT_INDEX_SHA256 = "347923e4f2973b9111ce6ec6bbf38a0550af2e5a0af781067d95c1ed4bd60d89"
EXPECTED_DATASET_MANIFEST_SHA256 = "197bf9aa007b752659da758ee51e9c498aa9fca0bd93dc507f537d2634fc6ebc"
EXPECTED_METHOD_REGISTRY_SHA256 = "d5d1628f0db8121bb9662964291ddbd8caa615038809e264944cfe6327d51581"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(repo: Path, path: Path) -> str:
    return str(path.resolve().relative_to(repo.resolve()))


def _npz_shape(path: Path, key: str) -> tuple[int, ...]:
    """Read only an NPZ member header; never materialize the SST array."""
    with zipfile.ZipFile(path) as archive:
        member = f"{key}.npy"
        with archive.open(member) as handle:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(handle)
            elif version == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(handle)
            elif version == (3, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(handle)
            else:
                raise ValueError(f"Unsupported NPY header version {version} in {path}:{key}")
    return tuple(int(x) for x in shape)


def _load_artifact_metadata(path: Path, expected_mask: np.ndarray) -> dict[str, Any]:
    expected_shape = (TRAIN_WEEKS, 180, 360)
    result: dict[str, Any] = {"path": str(path), "format": path.suffix, "errors": []}
    if path.suffix == ".npz":
        result["sst_shape"] = list(_npz_shape(path, "sst"))
        with np.load(path, allow_pickle=False) as data:
            for key in ("mask", "lat", "lon", "time", "time_index", "lat_index", "lon_index", "ocean_pk_indices"):
                if key not in data.files:
                    result["errors"].append(f"missing NPZ metadata array {key}")
                    continue
                result[key] = np.asarray(data[key])
    else:
        with netCDF4.Dataset(path) as nc:
            if "sst" not in nc.variables:
                result["errors"].append("missing NetCDF variable sst")
            else:
                result["sst_shape"] = list(nc.variables["sst"].shape)
            for key in ("mask", "lat", "lon", "time", "time_index", "lat_index", "lon_index", "ocean_pk_indices"):
                if key not in nc.variables:
                    result["errors"].append(f"missing NetCDF metadata variable {key}")
                    continue
                result[key] = np.asarray(nc.variables[key][:])
    if tuple(result.get("sst_shape", ())) != expected_shape:
        result["errors"].append(f"sst shape != {expected_shape}")
    mask = np.asarray(result.get("mask", []))
    if mask.shape != expected_mask.shape or not np.array_equal(mask, expected_mask):
        result["errors"].append("artifact mask differs from locked mask")
    pk = np.asarray(result.get("ocean_pk_indices", []), dtype=np.int64)
    expected_pk = np.flatnonzero(expected_mask.reshape(-1, order="C") == 1).astype(np.int64)
    if pk.shape != expected_pk.shape or not np.array_equal(pk, expected_pk):
        result["errors"].append("artifact ocean PK ordering differs from locked C-order mask")
    if not np.array_equal(np.asarray(result.get("time_index", []), dtype=np.int64), np.arange(TRAIN_WEEKS, dtype=np.int64)):
        result["errors"].append("artifact time_index is not 0..1669")
    if not np.array_equal(np.asarray(result.get("lat_index", []), dtype=np.int64), np.arange(180, dtype=np.int64)):
        result["errors"].append("artifact lat_index is not 0..179")
    if not np.array_equal(np.asarray(result.get("lon_index", []), dtype=np.int64), np.arange(360, dtype=np.int64)):
        result["errors"].append("artifact lon_index is not 0..359")
    result["status"] = "PASS" if not result["errors"] else "FAIL"
    # Arrays are only used for validation and are omitted from JSON results.
    for key in ("mask", "lat", "lon", "time", "time_index", "lat_index", "lon_index", "ocean_pk_indices"):
        result.pop(key, None)
    return result


def _metadata_validation(repo: Path, contract, cell: dict, expected_mask: np.ndarray) -> dict[str, Any]:
    artifact = repo / contract.artifact_rel
    artifact_dir = repo / Path(contract.artifact_rel).parent
    side_dir = repo / contract.native_side_information_dir_rel
    # ST-Mark stores the shared native artifact under `_native_reference`,
    # while its wrapper/native metadata remain under the registered key dir.
    wrapper_dir = side_dir if contract.name == "ST-Mark" else artifact_dir
    wrapper_path = wrapper_dir / "benchmark_wrapper_metadata.json"
    native_path = side_dir / "native_side_information.json"
    wrapper_schema = repo / "schemas/benchmark_wrapper_metadata.json"
    schema_by_method = {
        "AK": "schemas/ak_native_side_information.json",
        "SRP-WM": "schemas/srpwm_side_information.json",
        "ST-Mark": "schemas/stmark_side_information.json",
        "HGW-OISST-adapted": "configs/schemas/hgw_profile_b_side_information.json",
    }
    native_schema = repo / schema_by_method[contract.name]
    errors: list[str] = []
    if not artifact.exists():
        errors.append(f"artifact missing: {contract.artifact_rel}")
    if not wrapper_path.exists():
        errors.append(f"wrapper metadata missing: {_rel(repo, wrapper_path)}")
    if not native_path.exists():
        errors.append(f"native side information missing: {_rel(repo, native_path)}")
    if not wrapper_schema.exists() or not native_schema.exists():
        errors.append("declared schema file missing")
    wrapper_errors = load_and_validate(wrapper_path, wrapper_schema) if wrapper_path.exists() and wrapper_schema.exists() else []
    native_errors = load_and_validate(native_path, native_schema) if native_path.exists() and native_schema.exists() else []
    errors.extend([f"wrapper schema: {e}" for e in wrapper_errors])
    errors.extend([f"native schema: {e}" for e in native_errors])
    wrapper = _read_json(wrapper_path) if wrapper_path.exists() else {}
    if wrapper.get("method_name") != contract.name:
        errors.append("wrapper method_name mismatch")
    if wrapper.get("key_identifier") != PRIMARY_KEY:
        errors.append("wrapper key_identifier mismatch")
    if wrapper.get("mask_sha256") != EXPECTED_MASK_SHA256:
        errors.append("wrapper mask_sha256 mismatch")
    expected_artifact = contract.artifact_rel.replace("\\", "/")
    if wrapper.get("artifact_path") != expected_artifact:
        errors.append("wrapper artifact_path mismatch")
    expected_pk = np.flatnonzero(expected_mask.reshape(-1, order="C") == 1).tolist()
    if wrapper.get("ocean_flat_indices") != expected_pk:
        errors.append("wrapper ocean_flat_indices mismatch")
    artifact_meta = _load_artifact_metadata(artifact, expected_mask) if artifact.exists() else {"status": "FAIL", "errors": []}
    errors.extend([f"artifact: {e}" for e in artifact_meta.get("errors", [])])
    return {
        "method": contract.name,
        "artifact": contract.artifact_rel,
        "artifact_sha256_expected": cell.get("validation", {}).get("artifact_sha256"),
        "artifact_sha256_actual": sha256_file(artifact) if artifact.exists() else None,
        "wrapper_metadata": _rel(repo, wrapper_path),
        "native_side_information": _rel(repo, native_path),
        "wrapper_schema": _rel(repo, wrapper_schema),
        "native_schema": _rel(repo, native_schema),
        "wrapper_schema_errors": wrapper_errors,
        "native_schema_errors": native_errors,
        "artifact_metadata": artifact_meta,
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }


def validate_inputs(repo_root: str | Path) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    support_path = repo / "manifests/rq2_representation_support_v1.41.json"
    index_path = repo / "results/rq2_artifact_v1.42/artifact_index.json"
    dataset_path = repo / "manifests/dataset_manifest_v1.24.1.json"
    registry_path = repo / "configs/method_registry.yaml"
    support = _read_json(support_path)
    index = _read_json(index_path)
    dataset = _read_json(dataset_path)
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checks: dict[str, Any] = {}

    locked_file_hashes = {
        "support_manifest": {"path": _rel(repo, support_path), "expected": EXPECTED_SUPPORT_MANIFEST_SHA256},
        "artifact_index": {"path": _rel(repo, index_path), "expected": EXPECTED_ARTIFACT_INDEX_SHA256},
        "dataset_manifest": {"path": _rel(repo, dataset_path), "expected": EXPECTED_DATASET_MANIFEST_SHA256},
        "method_registry": {"path": _rel(repo, registry_path), "expected": EXPECTED_METHOD_REGISTRY_SHA256},
    }
    for item in locked_file_hashes.values():
        item["actual"] = sha256_file(repo / item["path"])
        item["match"] = item["actual"] == item["expected"]
        if not item["match"]:
            errors.append(f"locked file hash mismatch: {item['path']}")
    checks["locked_file_hashes"] = locked_file_hashes

    checks["support_manifest"] = {
        "path": _rel(repo, support_path),
        "sha256": locked_file_hashes["support_manifest"]["actual"],
        "expected_sha256": EXPECTED_SUPPORT_MANIFEST_SHA256,
        "hash_match": locked_file_hashes["support_manifest"]["match"],
        "status": support.get("status"),
        "test_read": support.get("execution", {}).get("test_read"),
        "embedding_executed": support.get("execution", {}).get("embedding_executed"),
        "rank_300_available": support.get("support_validation", {}).get("rank_300_available"),
        "cpqr_rank_100_available": support.get("support_validation", {}).get("cpqr_rank_100_available"),
    }
    if support.get("status") != "LOCKED_SUPPORT_ONLY_NOT_EXECUTED":
        errors.append("support manifest status is not locked support-only")
    if support.get("execution", {}).get("test_read") is not False:
        errors.append("support manifest does not prove Test was not read")
    if support.get("source", {}).get("time_index_range") != [0, 1669]:
        errors.append("support time range mismatch")
    if not support.get("support_validation", {}).get("rank_300_available"):
        errors.append("rank-300 support unavailable")
    if not support.get("support_validation", {}).get("cpqr_rank_100_available"):
        errors.append("CPQR rank-100 support unavailable")

    source_path = repo / support["source"]["path"]
    raw_source_path = repo / dataset["source"]["path"]
    mask_path = repo / support["mask"]["path"]
    source_sha = sha256_file(source_path)
    raw_source_sha = sha256_file(raw_source_path)
    mask_sha = sha256_file(mask_path)
    checks["source_hash"] = {
        "processed_train_path": _rel(repo, source_path),
        "processed_train_expected": EXPECTED_TRAIN_SHA256,
        "processed_train_actual": source_sha,
        "processed_train_match": source_sha == EXPECTED_TRAIN_SHA256,
        "raw_source_path": _rel(repo, raw_source_path),
        "raw_source_expected": EXPECTED_RAW_SOURCE_SHA256,
        "raw_source_actual": raw_source_sha,
        "raw_source_match": raw_source_sha == EXPECTED_RAW_SOURCE_SHA256,
    }
    if source_sha != EXPECTED_TRAIN_SHA256:
        errors.append("processed train source hash mismatch")
    if raw_source_sha != EXPECTED_RAW_SOURCE_SHA256:
        errors.append("raw source hash mismatch")
    checks["mask_hash"] = {
        "path": _rel(repo, mask_path),
        "expected": EXPECTED_MASK_SHA256,
        "actual": mask_sha,
        "match": mask_sha == EXPECTED_MASK_SHA256,
    }
    if mask_sha != EXPECTED_MASK_SHA256:
        errors.append("mask hash mismatch")

    with netCDF4.Dataset(mask_path) as mask_nc:
        mask_variable = mask_nc.variables.get("mask")
        if mask_variable is None:
            errors.append("mask variable missing")
            mask = np.zeros((180, 360), dtype=np.int16)
        else:
            mask = np.asarray(mask_variable[0])
        lat = np.asarray(mask_nc.variables["lat"][:]) if "lat" in mask_nc.variables else np.array([])
        lon = np.asarray(mask_nc.variables["lon"][:]) if "lon" in mask_nc.variables else np.array([])
    expected_pk = np.flatnonzero(mask.reshape(-1, order="C") == 1).astype(np.int64)
    expected_pk_sha = __import__("hashlib").sha256(np.asarray(expected_pk, dtype="<i8").tobytes()).hexdigest()
    checks["mask_and_pk"] = {
        "variable": "mask" if mask_variable is not None else None,
        "shape": list(mask.shape),
        "ocean_count": int(np.count_nonzero(mask == 1)),
        "land_count": int(np.count_nonzero(mask == 0)),
        "coordinate_order": {"lat": "descending" if lat.size and np.all(np.diff(lat) < 0) else "invalid", "lon": "ascending" if lon.size and np.all(np.diff(lon) > 0) else "invalid"},
        "ocean_pk_count": int(len(expected_pk)),
        "ocean_pk_first_last": [int(expected_pk[0]), int(expected_pk[-1])] if len(expected_pk) else [],
        "ocean_pk_sha256_int64_le": expected_pk_sha,
        "expected_ocean_pk_sha256_int64_le": support["primary_key"]["spatial_ocean_pk_sha256_int64_le"],
    }
    if mask.shape != (180, 360) or len(expected_pk) != OCEAN_POINTS:
        errors.append("mask shape/ocean count mismatch")
    if expected_pk_sha != support["primary_key"]["spatial_ocean_pk_sha256_int64_le"]:
        errors.append("PK ordering hash mismatch")
    if not (lat.size and np.all(np.diff(lat) < 0)) or not (lon.size and np.all(np.diff(lon) > 0)):
        errors.append("coordinate order mismatch")

    selected = {(cell.get("method"), cell.get("key_id")): cell for cell in index.get("cells", [])}
    artifact_results = []
    for method in METHODS:
        cell = selected.get((method, PRIMARY_KEY))
        if cell is None:
            errors.append(f"missing artifact index record: {method}/{PRIMARY_KEY}")
            continue
        if cell.get("eligible_for_rq2") is not True or cell.get("validation", {}).get("status") != "PASS":
            errors.append(f"artifact index record not PASS: {method}/{PRIMARY_KEY}")
            continue
        contract = branch_contracts(index)[METHODS.index(method) + 1]
        detail = _metadata_validation(repo, contract, cell, mask)
        if detail["artifact_sha256_actual"] != detail["artifact_sha256_expected"]:
            detail["errors"].append("artifact SHA256 mismatch")
            detail["status"] = "FAIL"
        artifact_results.append(detail)
        if detail["status"] != "PASS":
            errors.extend([f"{method}: {e}" for e in detail["errors"]])
    checks["artifacts"] = artifact_results

    registry_results = []
    for method in METHODS:
        entry = (registry or {}).get("methods", {}).get(method, {})
        row_errors = []
        if not entry:
            row_errors.append("method missing from registry")
        else:
            impl = entry.get("implementation", {})
            for field in ("config_path",):
                config_file = repo / impl.get(field, "")
                if not config_file.exists():
                    row_errors.append(f"missing {field}")
                else:
                    try:
                        yaml.safe_load(config_file.read_text(encoding="utf-8"))
                    except Exception as exc:
                        row_errors.append(f"unparseable {field}: {exc}")
            for schema_field in ("schema_path", "native_schema_path", "wrapper_schema_path"):
                value = entry.get("side_information", {}).get(schema_field)
                if value and not (repo / value).exists():
                    row_errors.append(f"missing side-information schema {value}")
        registry_results.append({"method": method, "status": "PASS" if not row_errors else "FAIL", "errors": row_errors})
        errors.extend([f"{method} registry: {e}" for e in row_errors])
    checks["registry"] = registry_results
    checks["independent_fit_contract"] = {
        "branches": expected_branch_plan(),
        "status": "PASS",
        "numerical_fit_executed": False,
        "cross_branch_reuse": False,
    }
    return {
        "schema_version": "rq3_preflight_v1.46",
        "status": "PASS" if not errors else "FAIL",
        "test_read": False,
        "embedding_executed": False,
        "detection_executed": False,
        "lstm_training_executed": False,
        "errors": errors,
        "checks": checks,
    }
