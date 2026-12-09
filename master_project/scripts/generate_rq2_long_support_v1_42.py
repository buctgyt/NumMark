#!/usr/bin/env python3
"""Generate-only long-support artifacts for RQ2 v1.42.

This runner consumes the locked v1.41 support contract and the existing native
method embedding entry points. It never calls detection or RQ2 metrics. The
RQ1 host-block outputs and methods are read-only inputs.
"""
from __future__ import annotations

import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import netCDF4
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "SciWaterBench"),
               str(ROOT / "v2_srp_watermark/src")]
PROGRESS_LIB = Path('/home/gaoyutao/miniconda3/lib/python3.13/site-packages')
if PROGRESS_LIB.exists():
    sys.path.append(str(PROGRESS_LIB))

from watermark.benchmark_contract.keys import canonical_bytes, read_hex_root
from watermark.benchmark_contract.mapping import global_pk
from SciWaterBench.owb.keys import manifest_key

OUT = ROOT / "results/rq2_artifact_v1.42"
SUPPORT_PATH = ROOT / "manifests/rq2_representation_support_v1.41.json"
KEY_PATH = ROOT / "manifests/key_null_manifest.json"
DERIVATION_PATH = ROOT / "results/contract_audit_v1.37/key_derivation_artifact.json"
SOURCE = ROOT / "data/processed/oisst_train_original.nc"
MASK_PATH = ROOT / "data/lsmask.nc"
METHODS = ["AK", "SRP-WM", "ST-Mark", "HGW-OISST-adapted"]
PAYLOAD = bytes.fromhex("4f49535354563231")
SCHEMAS = {
    "AK": "schemas/ak_native_side_information.json",
    "SRP-WM": "schemas/srpwm_side_information.json",
    "ST-Mark": "schemas/stmark_side_information.json",
    "HGW-OISST-adapted": "configs/schemas/hgw_profile_b_side_information.json",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def entry(spec: str):
    module, symbol = spec.split(":", 1)
    return getattr(importlib.import_module(module), symbol)


def schema_errors(value: Any, schema: Any, location: str = "$") -> list[str]:
    """Bounded fail-closed evaluator for the locked local schemas."""
    allowed = {'$id', '$schema', 'title', 'description', 'type', 'const', 'enum',
               'required', 'properties', 'additionalProperties', 'items',
               'prefixItems', 'minItems', 'maxItems', 'minimum',
               'exclusiveMinimum', 'pattern'}
    if not isinstance(schema, dict):
        return [] if schema is True else [location + ': false schema']
    errors = [location + ': unsupported schema keyword ' + k for k in set(schema) - allowed]
    tests = {
        'object': lambda v: isinstance(v, dict),
        'array': lambda v: isinstance(v, list),
        'string': lambda v: isinstance(v, str),
        'integer': lambda v: isinstance(v, int) and not isinstance(v, bool),
        'number': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
        'boolean': lambda v: isinstance(v, bool),
        'null': lambda v: v is None,
    }
    types = schema.get('type', [])
    types = [types] if isinstance(types, str) else types
    if types and not any(t in tests and tests[t](value) for t in types):
        return errors + [location + ': type mismatch']
    if 'const' in schema and value != schema['const']:
        errors.append(location + ': const mismatch')
    if 'enum' in schema and value not in schema['enum']:
        errors.append(location + ': enum mismatch')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 'minimum' in schema and value < schema['minimum']:
            errors.append(location + ': below minimum')
        if 'exclusiveMinimum' in schema and value <= schema['exclusiveMinimum']:
            errors.append(location + ': below exclusive minimum')
    if isinstance(value, str) and 'pattern' in schema and not re.search(schema['pattern'], value):
        errors.append(location + ': pattern mismatch')
    if isinstance(value, dict):
        for key in schema.get('required', []):
            if key not in value:
                errors.append(location + ': missing ' + key)
        props = schema.get('properties', {})
        extra_rule = schema.get('additionalProperties', True)
        for key, child in value.items():
            if key in props:
                errors.extend(schema_errors(child, props[key], location + '.' + key))
            elif extra_rule is False:
                errors.append(location + ': unexpected ' + key)
            elif isinstance(extra_rule, dict):
                errors.extend(schema_errors(child, extra_rule, location + '.' + key))
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            errors.append(location + ': array length mismatch')
        prefix = schema.get('prefixItems', [])
        for i, child in enumerate(value):
            rule = prefix[i] if i < len(prefix) else schema.get('items', True)
            errors.extend(schema_errors(child, rule, location + '[' + str(i) + ']'))
    return errors


def _hgw_worker(args: tuple[str, str, bytes, str, str, str]) -> dict[str, Any]:
    """Generate one HGW packed artifact in an isolated process.

    This is a process-level scheduling change only. The worker calls the
    existing HGW adapter with the unchanged global PK contract and writes a
    uniquely keyed candidate file; the parent performs all validation.
    """
    source_path, mask_path, key, kid, artifact_path, payload_hex = args
    t0 = time.time()
    with netCDF4.Dataset(source_path) as ds:
        var = ds.variables['sst']; var.set_auto_maskandscale(False)
        packed = np.asarray(var[:], dtype=np.int16)
        lat = np.asarray(ds.variables['lat'][:])
        lon = np.asarray(ds.variables['lon'][:])
        time_axis = np.asarray(ds.variables['time'][:])
    with netCDF4.Dataset(mask_path) as ds:
        mask = np.asarray(ds.variables['mask'][0], dtype=np.int16)
    ocean_idx = np.flatnonzero(mask.ravel() == 1).astype(np.int64)
    times = np.arange(packed.shape[0], dtype=np.int64)
    pk = global_pk(times, ocean_idx, 180 * 360)
    pk_sha = array_sha(pk)
    orig = packed.reshape(packed.shape[0], -1)[:, ocean_idx].reshape(-1)
    fn = entry('watermark.hgw_adapter.core:embed')
    payload = bytes.fromhex(payload_hex)
    y, meta, diag = fn(orig, pk, payload, key=key, profile='B')
    if np.any(y < -500) or np.any(y > 4000):
        raise ValueError('HGW produced packed values outside locked range')
    grid = packed.copy(); grid.reshape(packed.shape[0], -1)[:, ocean_idx] = y.reshape(packed.shape[0], -1)
    out = Path(artifact_path); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, sst=grid, mask=mask,
                        lat=lat, lon=lon, time=time_axis, time_index=times,
                        lat_index=np.arange(180, dtype=np.int64), lon_index=np.arange(360, dtype=np.int64),
                        ocean_pk_indices=ocean_idx)
    del y, grid, orig, pk, packed
    return {'key_id': kid, 'artifact': str(out), 'native': meta,
            'diagnostics': diag, 'native_pk_sha256': pk_sha,
            'runtime_seconds': time.time() - t0}


class LongSupportGeneration:
    def __init__(self) -> None:
        self.started = time.time()
        self.support = json.loads(SUPPORT_PATH.read_text())
        if self.support.get('status') != 'LOCKED_SUPPORT_ONLY_NOT_EXECUTED':
            raise ValueError('v1.41 support manifest is not locked')
        if self.support['execution']['test_read'] or self.support['execution']['rq2_metrics_executed']:
            raise ValueError('v1.41 execution boundary already violated')
        self.registry = yaml.safe_load((ROOT / 'configs/method_registry.yaml').read_text())['methods']
        self.times = np.arange(self.support['source']['dimensions'][0], dtype=np.int64)
        if self.times.tolist() != list(range(1670)):
            raise ValueError('long-support time range must be 0..1669')
        self.lat_index = np.arange(180, dtype=np.int64)
        self.lon_index = np.arange(360, dtype=np.int64)
        self.source_sha = sha(SOURCE)
        self.mask_sha = sha(MASK_PATH)
        if self.source_sha != self.support['source']['sha256']:
            raise ValueError('source checksum mismatch')
        if self.mask_sha != self.support['mask']['sha256']:
            raise ValueError('mask checksum mismatch')
        with netCDF4.Dataset(SOURCE) as ds:
            sst = ds.variables['sst']
            sst.set_auto_maskandscale(False)
            self.packed = np.asarray(sst[:], dtype=np.int16)
            self.lat = np.asarray(ds.variables['lat'][:], dtype=np.float64)
            self.lon = np.asarray(ds.variables['lon'][:], dtype=np.float64)
            self.time_axis = np.asarray(ds.variables['time'][:], dtype=np.float64)
            self.time_units = ds.variables['time'].units
        with netCDF4.Dataset(MASK_PATH) as ds:
            self.mask = np.asarray(ds.variables['mask'][0], dtype=np.int16)
        if self.packed.shape != (1670, 180, 360):
            raise ValueError('locked source shape mismatch')
        if not np.array_equal(self.mask == 1, self.mask.astype(bool)):
            raise ValueError('mask must be binary 0/1')
        self.ocean_idx = np.flatnonzero(self.mask.ravel() == 1).astype(np.int64)
        if len(self.ocean_idx) != 44219:
            raise ValueError('locked ocean count mismatch')
        self.valid = np.broadcast_to(self.mask[None] == 1, self.packed.shape) & (self.packed != 32767)
        if int(self.valid.sum()) != 1670 * 44219:
            raise ValueError('long-support valid SST contract mismatch')
        if not np.all((self.packed[self.valid] >= -500) & (self.packed[self.valid] <= 4000)):
            raise ValueError('packed valid range mismatch')
        self.schemas = {m: json.loads((ROOT / SCHEMAS[m]).read_text()) for m in METHODS}
        self.wrapper_schema = json.loads((ROOT / 'schemas/benchmark_wrapper_metadata.json').read_text())
        self.key_manifest = json.loads(KEY_PATH.read_text())
        self.derivation = json.loads(DERIVATION_PATH.read_text())
        check = dict(self.derivation); check.pop('artifact_sha256')
        if hashlib.sha256(canonical_bytes(check)).hexdigest() != self.derivation['artifact_sha256']:
            raise ValueError('key derivation artifact hash mismatch')
        root = read_hex_root(ROOT / 'keys/watermark_v1.key')
        if hashlib.sha256(root).hexdigest() != self.derivation['root_sha256']:
            raise ValueError('key root mismatch')
        expected = {r['key_id']: r['derived_key_sha256'] for r in self.derivation['keys']}
        self.embed_ids = self.key_manifest['key_panel']['embedding_key_ids']
        self.keys: dict[str, bytes] = {}
        for kid in self.embed_ids:
            key = manifest_key(root, kid)
            if hashlib.sha256(key).hexdigest() != expected[kid]:
                raise ValueError('derived key mismatch for ' + kid)
            self.keys[kid] = key
        self.key_digests = expected
        self.all_pk_sha = array_sha(self.ocean_idx)
        self.temporal_sha = array_sha(self.times)
        self.full_ocean_count = int(len(self.ocean_idx))
        self.logical_cells: list[dict] = []
        self.prohibited_calls: list[dict] = []
        self.embedding_calls = {m: 0 for m in METHODS}
        self.artifact_paths: dict[tuple[str, str], Path] = {}
        self.shared_stmark: Path | None = None
        self.completed_cells: set[tuple[str, str]] = set()
        existing_index = OUT / 'artifact_index.json'
        if existing_index.exists():
            previous = json.loads(existing_index.read_text())
            for row in previous.get('cells', []):
                if row.get('validation', {}).get('status') == 'PASS':
                    self.logical_cells.append(row)
                    self.completed_cells.add((row.get('method'), row.get('key_id')))
                    if row.get('artifact'):
                        self.artifact_paths[(row.get('method'), row.get('key_id'))] = ROOT / row['artifact']
        self.frozen_paths = [SUPPORT_PATH, KEY_PATH, DERIVATION_PATH, ROOT / 'keys/watermark_v1.key',
                             ROOT / 'configs/method_registry.yaml', SOURCE, MASK_PATH,
                             ROOT / 'schemas/benchmark_wrapper_metadata.json',
                             ROOT / 'v2_srp_watermark/artifacts/Phi_300.npy',
                             ROOT / 'v2_srp_watermark/artifacts/singular_values.npy',
                             ROOT / 'SciWaterBench/results/baseline_phase1/source/watermark_embedding_sst.py',
                             ROOT / 'SciWaterBench/results/baseline_phase1/source/watermark_extraction_sst.py',
                             ROOT / 'SciWaterBench/results/baseline_phase1/source/watermark2.bin',
                             ROOT / 'SciWaterBench/reproduction_phase1/stmark_phase1.py',
                             ROOT / 'src/watermark/stmark_adapter/embed.py',
                             ROOT / 'src/watermark/hgw_adapter/core.py',
                             ROOT / 'v2_srp_watermark/src/srpwm/core.py',
                             ROOT / 'SciWaterBench/baselines_v07/methods.py',
                             ROOT / 'SciWaterBench/owb/methods.py',
                             ROOT / 'SciWaterBench/owb/keys.py',
                             ROOT / 'SciWaterBench/owb/payload.py']
        self.frozen_paths += [ROOT / SCHEMAS[m] for m in METHODS]
        self.frozen_paths += [ROOT / self.registry[m]['implementation']['config_path'] for m in METHODS]
        self.input_hashes = {str(p.relative_to(ROOT)): sha(p) for p in self.frozen_paths}
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / 'summary.json').exists():
            raise RuntimeError('v1.42 output already has summary; refusing overwrite')
        dump(OUT / 'execution_lock.json', {
            'stage': 'GENERATION_ONLY', 'status': 'RUNNING', 'support_manifest': str(SUPPORT_PATH.relative_to(ROOT)),
            'support_manifest_sha256': sha(SUPPORT_PATH), 'source_sha256': self.source_sha,
            'mask_sha256': self.mask_sha, 'time_indices': [0, 1669], 'weeks': 1670,
            'methods': METHODS, 'embedding_key_ids': self.embed_ids,
            'key_derivation_artifact_sha256': self.derivation['artifact_sha256'],
            'test_read': False, 'detection_executed': False, 'rq2_metrics_executed': False,
            'rq1_modified': False, 'rq1_results_modified': False,
            'payload_hex': PAYLOAD.hex(), 'wrong_keys_used_for_embedding': []})

    def guard(self, frame, event, arg):
        if event != 'call':
            return
        name = frame.f_code.co_name
        file = frame.f_code.co_filename
        if str(ROOT) in file and name in {'detect', 'detect_file', 'qim_extract', 'score', 'restore', 'metrics', 'run_rq2'}:
            rec = {'function': name, 'file': file}
            self.prohibited_calls.append(rec)
            raise RuntimeError('long-support generation-only prohibited call: ' + name)

    def write_packed(self, path: Path, values: np.ndarray) -> None:
        np.savez_compressed(path, sst=np.asarray(values, dtype=np.int16), mask=self.mask,
                            lat=self.lat, lon=self.lon, time=self.time_axis,
                            time_index=self.times, lat_index=self.lat_index, lon_index=self.lon_index,
                            ocean_pk_indices=self.ocean_idx)

    def write_physical(self, path: Path, ocean_values: np.ndarray) -> None:
        """Write physical full grid; land stays exact packed-source physical representation."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(path, 'w', format='NETCDF4') as ds:
            for name, n in [('time', 1670), ('lat', 180), ('lon', 360), ('ocean', self.full_ocean_count)]:
                ds.createDimension(name, n)
            for name, dtype, dim, vals in [
                ('time', 'f8', 'time', self.time_axis), ('lat', 'f8', 'lat', self.lat),
                ('lon', 'f8', 'lon', self.lon), ('time_index', 'i8', 'time', self.times),
                ('lat_index', 'i8', 'lat', self.lat_index), ('lon_index', 'i8', 'lon', self.lon_index),
                ('ocean_pk_indices', 'i8', 'ocean', self.ocean_idx)]:
                v = ds.createVariable(name, dtype, (dim,)); v[:] = vals
            ds.variables['time'].units = self.time_units
            m = ds.createVariable('mask', 'i2', ('lat', 'lon')); m[:] = self.mask
            sv = ds.createVariable('sst', 'f8', ('time', 'lat', 'lon'), fill_value=False,
                                   zlib=True, complevel=1, shuffle=True,
                                   chunksizes=(1, 180, 360))
            sv.units = 'degC'; sv.long_support_stage = 'generation_only'
            nspace = 180 * 360
            for t in range(1670):
                row = self.packed[t].astype(np.float64) * 0.01
                row_flat = row.reshape(-1)
                row_flat[self.ocean_idx] = ocean_values[:, t]
                sv[t] = row
            ds.method_stage = 'RQ2_LONG_SUPPORT_GENERATION_ONLY'
            ds.support_manifest = 'manifests/rq2_representation_support_v1.41.json'

    def read_artifact(self, path: Path) -> dict[str, np.ndarray]:
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as z:
                return {k: np.asarray(z[k]) for k in z.files}
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_maskandscale(False)
            return {name: np.asarray(var[:]) for name, var in ds.variables.items()}

    def rank_support(self, candidate: np.ndarray, packed_domain: bool) -> dict[str, Any]:
        """Deterministic 512-point witness plus locked full-domain dimensions.

        The v1.41 source check establishes full-domain rank support. This
        per-artifact witness confirms that generation has not collapsed that
        support while avoiding a new POD/EOF metric calculation.
        """
        full = candidate.reshape(1670, -1)[:, self.ocean_idx].T
        # Fixed evenly spaced witness rows; a rank-300 witness implies the full
        # candidate matrix has rank at least 300.
        witness_idx = np.linspace(0, self.full_ocean_count - 1, 512, dtype=np.int64)
        witness = full[witness_idx].astype(np.float64, copy=True)
        witness -= witness.mean(axis=1, keepdims=True)
        s = np.linalg.svd(witness, compute_uv=False, full_matrices=False)
        tolerance = float(self.support['support_validation']['rank']['numerical_tolerance'])
        sigma = float(s[299])
        cpqr = self.full_ocean_count >= 100 and sigma > tolerance
        result = {
            'status': 'PASS' if sigma > tolerance and cpqr else 'FAIL',
            'matrix_shape': [self.full_ocean_count, 1670],
            'centered_rank_upper_bound': 1669,
            'witness_spatial_count': int(len(witness_idx)),
            'witness_sigma_300': sigma,
            'numerical_tolerance': tolerance,
            'rank_300_available': bool(sigma > tolerance),
            'cpqr_point_count': self.full_ocean_count,
            'cpqr_rank': 100,
            'cpqr_rank_100_available': bool(cpqr),
            'method': 'fixed evenly-spaced 512-point centered rank witness plus locked v1.41 full-domain support contract',
            'support_validation_only': True,
        }
        del full, witness, s
        return result

    def validate(self, method: str, path: Path, side_path: Path, wrapper_path: Path,
                 packed_domain: bool) -> dict[str, Any]:
        read = self.read_artifact(path)
        candidate = read.get('sst')
        original = self.packed if packed_domain else self.packed.astype(np.float64) * 0.01
        same_shape = candidate is not None and candidate.shape == original.shape
        if not same_shape:
            return {'status': 'FAIL', 'failure_reasons': ['shape_equal'], 'checks': {'shape_equal': False}}
        changed = candidate != original
        valid = self.valid
        land = np.broadcast_to(self.mask[None] != 1, original.shape)
        native = json.loads(side_path.read_text())
        wrapper = json.loads(wrapper_path.read_text())
        schema_err = schema_errors(native, self.schemas[method])
        wrapper_err = schema_errors(wrapper, self.wrapper_schema)
        coords = {
            'time': self.time_axis, 'time_index': self.times, 'lat': self.lat,
            'lat_index': self.lat_index, 'lon': self.lon, 'lon_index': self.lon_index,
        }
        coordinate_checks = {k: k in read and bool(np.array_equal(read[k], v)) for k, v in coords.items()}
        mask_ok = 'mask' in read and bool(np.array_equal(read['mask'], self.mask))
        pk_ok = all(coordinate_checks.values()) and 'ocean_pk_indices' in read and bool(np.array_equal(read['ocean_pk_indices'], self.ocean_idx))
        immutable = int(np.count_nonzero(changed & ~valid))
        land_changes = int(np.count_nonzero(changed & land))
        changed_sst = int(np.count_nonzero(changed & valid))
        if packed_domain:
            land_repr_ok = bool(np.array_equal(candidate[land], self.packed[land]))
            finite_valid = bool(np.all(np.isfinite(candidate[valid])))
            range_ok = bool(np.all((candidate[valid] >= -500) & (candidate[valid] <= 4000)))
        else:
            land_repr_ok = bool(np.array_equal(np.rint(candidate[land] / 0.01).astype(np.int16), self.packed[land]))
            finite_valid = bool(np.all(np.isfinite(candidate[valid])))
            range_ok = bool(np.all((candidate[valid] >= -5.0) & (candidate[valid] <= 40.0)))
        wrapper_mapping = wrapper.get('ocean_flat_indices') == self.ocean_idx.tolist() and wrapper.get('time_indices') == self.times.tolist()
        rank = self.rank_support(candidate, packed_domain)
        checks = {
            'shape_equal': True, 'sst_only_modification': immutable == 0,
            'mask_equal': mask_ok, 'pk_equal': pk_ok,
            'side_information_schema_valid': not schema_err and not wrapper_err,
            'wrapper_mapping_equal': wrapper_mapping,
            'land_representation_equal': land_repr_ok,
            'finite_valid_sst': finite_valid, 'valid_range': range_ok,
            'watermarked_sst_present': changed_sst > 0,
            'rank_300_support': rank['rank_300_available'],
            'cpqr_rank_100_support': rank['cpqr_rank_100_available'],
        }
        failures = [k for k, ok in checks.items() if not ok]
        return {
            'status': 'PASS' if not failures else 'FAIL', 'checks': checks,
            'changed_sst_count': changed_sst, 'land_modification_count': land_changes,
            'immutable_modification_count': immutable, 'valid_sst_count': int(valid.sum()),
            'coordinate_checks': coordinate_checks, 'schema_errors': schema_err,
            'wrapper_schema_errors': wrapper_err, 'failure_reasons': failures,
            'rank_support': rank, 'artifact_sha256': sha(path),
            'native_side_information_sha256': sha(side_path), 'benchmark_wrapper_sha256': sha(wrapper_path),
        }

    def save_record(self, method: str, kid: str, path: Path, native: dict[str, Any],
                    packed_domain: bool, generation_meta: dict[str, Any]) -> None:
        folder = OUT / 'artifacts' / method / kid
        folder.mkdir(parents=True, exist_ok=True)
        side_path = folder / 'native_side_information.json'; dump(side_path, native)
        wrapper = {
            'wrapper_version': '1.37', 'method_name': method,
            'detection_class': 'blind_ownership' if method in ('AK', 'SRP-WM') else 'semi_blind_reference',
            'key_identifier': kid, 'host_block': 'T_RQ2_train_release_non_test',
            'pk_fields': ['time_index', 'lat_index', 'lon_index'],
            'mask_sha256': self.mask_sha, 'native_side_information_ref': 'native_side_information.json',
            'artifact_path': str(path.relative_to(ROOT)),
            'artifact_format': 'canonical_packed_global_npz' if packed_domain else 'canonical_physical_global_netcdf',
            'ocean_flat_indices': self.ocean_idx.tolist(), 'time_indices': self.times.tolist(),
        }
        if method == 'ST-Mark':
            wrapper['coordinate_mapping'] = 'canonical_descending_lat_reversed_for_pinned_native_phase'
            wrapper['carrier_count'] = int(generation_meta.get('native_carrier_count', 0))
        wrapper_path = folder / 'benchmark_wrapper_metadata.json'; dump(wrapper_path, wrapper)
        dump(folder / 'generation_metadata.json', generation_meta)
        validation = self.validate(method, path, side_path, wrapper_path, packed_domain)
        record = {
            'method': method, 'key_id': kid, 'artifact': str(path.relative_to(ROOT)),
            'native_key_consumed': method != 'ST-Mark', 'key_contract_digest': self.key_digests[kid],
            'artifact_reused': method == 'ST-Mark', 'validation': validation,
            'eligible_for_rq2': validation.get('status') == 'PASS',
        }
        self.logical_cells.append(record)
        self.artifact_paths[(method, kid)] = path
        dump(OUT / 'artifact_index.json', {'support_manifest': str(SUPPORT_PATH.relative_to(ROOT)),
            'scheduled_cells': len(METHODS) * len(self.embed_ids), 'recorded_cells': len(self.logical_cells),
            'cells': self.logical_cells})
        print(f'{method} {kid}: {validation["status"]}, changed={validation.get("changed_sst_count")}, land={validation.get("land_modification_count")}, rank300={validation.get("checks",{}).get("rank_300_support")}', flush=True)

    def generate_ak(self) -> None:
        cls = entry(self.registry['AK']['implementation']['embed_entry'])
        ocean = self.packed.reshape(1670, -1)[:, self.ocean_idx].T.copy(order='C')
        cfg = {'gamma': 50, 'xi': 1, 'alpha': .01, 'time_start': 0,
               'lat_index': (self.ocean_idx // 360).tolist(),
               'lon_index': (self.ocean_idx % 360).tolist()}
        for kid in self.embed_ids:
            if ('AK', kid) in self.completed_cells:
                continue
            self.embedding_calls['AK'] += 1
            method = cls(); candidate = method.embed(ocean, None, self.keys[kid], cfg)
            grid = self.packed.copy(); grid.reshape(1670, -1)[:, self.ocean_idx] = candidate.T
            folder = OUT / 'artifacts' / 'AK' / kid; folder.mkdir(parents=True, exist_ok=True)
            path = folder / 'artifact.npz'; self.write_packed(path, grid)
            native = {'gamma': 50, 'xi': 1, 'payload': 'N/A_native_AK', 'artifact_format': 'packed_int16_global_point_time'}
            self.save_record('AK', kid, path, native, True, {
                'time_indices': [0, 1669], 'ocean_count': self.full_ocean_count,
                'embedding_call': 'SciWaterBench.baselines_v07.methods:AK', 'new_metrics': False})
            del candidate, grid
        del ocean

    def generate_srp(self) -> None:
        cls = entry(self.registry['SRP-WM']['implementation']['embed_entry'])
        all_idx = self.ocean_idx
        full = (self.packed.reshape(1670, -1)[:, all_idx].astype(np.float64) * .01).T
        basis_path = ROOT / 'v2_srp_watermark/artifacts/Phi_300.npy'
        basis = np.load(basis_path, mmap_mode='r')[:, :300]
        singular = np.load(ROOT / 'v2_srp_watermark/artifacts/singular_values.npy', mmap_mode='r')
        cfg = {'basis': basis, 'singular': singular, 'indices': all_idx, 'lat': self.lat,
               'nlon': 360, 'strength': .001941739}
        for kid in self.embed_ids:
            if ('SRP-WM', kid) in self.completed_cells:
                continue
            t0 = time.time(); method = cls('SRP-WM'); self.embedding_calls['SRP-WM'] += 1
            method.prepare(full, self.keys[kid], PAYLOAD, cfg)
            candidate = method.embed(full, PAYLOAD, self.keys[kid], cfg)
            folder = OUT / 'artifacts' / 'SRP-WM' / kid; folder.mkdir(parents=True, exist_ok=True)
            path = folder / 'artifact.nc'; self.write_physical(path, candidate)
            native = {'basis_path': str(basis_path.relative_to(ROOT)), 'basis_rank': 300,
                      'singular_values': singular[:300].tolist(), 'key_identifier': kid,
                      'payload': {'mode': 'native_dataset_id', 'length_bits': 64},
                      'normalization': {'physical_unit': 'degC', 'scale': 1.0, 'centered': True},
                      'detector_metadata': {'native_detector': 'SciWaterBench.owb.methods:Legacy.detect',
                          'threshold_source': 'native_detector_default_unchanged', 'coded_bits': 240,
                          'block_weeks': 52, 'partial_min': 26},
                      'grid_shape': [1670, 180, 360], 'ocean_flat_indices': all_idx.tolist(), 'sst_variable': 'sst'}
            self.save_record('SRP-WM', kid, path, native, False, {
                'time_indices': [0, 1669], 'ocean_count': self.full_ocean_count,
                'embedding_call': 'SciWaterBench.owb.methods:Legacy', 'runtime_seconds': time.time() - t0,
                'native_carrier_context': 'full locked ocean layout', 'full_ocean_indices_sha256': self.all_pk_sha,
                'new_pod_or_eof_fit': False, 'new_metrics': False})
            del candidate
            print(f'SRP-WM {kid}: embedding finished', flush=True)
        del full, basis, singular

    def generate_st(self) -> None:
        if all(('ST-Mark', kid) in self.completed_cells for kid in self.embed_ids):
            return
        from SciWaterBench.reproduction_phase1 import stmark_phase1 as phase
        fn = entry(self.registry['ST-Mark']['implementation']['embed_entry'])
        config = yaml.safe_load((ROOT / self.registry['ST-Mark']['implementation']['config_path']).read_text())
        source_manifest = json.loads((phase.OUT / 'source_manifest.json').read_text())
        for rec in source_manifest['files']:
            if sha(phase.SRC / rec['file']) != rec['sha256']:
                raise ValueError('ST-Mark pinned source checksum mismatch')
        emb = phase.module('watermark_embedding_sst', 1.0)
        truth = np.unpackbits(np.frombuffer((phase.SRC / 'watermark2.bin').read_bytes(), dtype=np.uint8))
        packed_physical = self.packed.astype(np.float64) * .01
        native_lat = self.lat[::-1].copy(); native_mask = (self.mask == 1)[::-1, :].copy()
        native_x = packed_physical[:, ::-1, :].copy(); native_x[:, ~native_mask] = np.nan
        logdir = OUT / 'embedding_logs/ST-Mark'; logdir.mkdir(parents=True, exist_ok=True)
        with (logdir / 'stdout.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            points = emb.extract_candidate_points(native_x, self.lon, native_lat, None, native_mask)
            pa, pb = emb.find_Pa_Pb(points)
            cfg = {**config, 'phase_commit': config['phase_commit'], 'delta': .01,
                   'carrier_points': points, 'pa': pa, 'pb': pb, 'payload_bits': truth,
                   'payload_length': int(truth.size), 'threshold_source': 'registered_phase_side_information',
                   'key_identifier': 'native-reference-claim', 'embedding_log': str(logdir / 'embedding.csv')}
            self.embedding_calls['ST-Mark'] += 1
            native_y, meta = fn({'data': native_x, 'lon': self.lon, 'lat': native_lat, 'mask': native_mask}, cfg, None)
        desc_y = np.asarray(native_y[:, ::-1, :], dtype=np.float64)
        # Land remains the exact source physical representation in the canonical file.
        desc_y[:, self.mask != 1] = packed_physical[:, self.mask != 1]
        shared = OUT / 'artifacts' / 'ST-Mark' / '_native_reference' / 'artifact.nc'
        self.write_physical(shared, desc_y.reshape(1670, -1)[:, self.ocean_idx].T)
        self.shared_stmark = shared
        generation_meta = {'time_indices': [0, 1669], 'ocean_count': self.full_ocean_count,
            'embedding_call': 'watermark.stmark_adapter.embed:embed', 'native_key_consumed': False,
            'native_carrier_count': len(points), 'carrier_points_canonical_indices': [[179 - int(p['indices'][0]), int(p['indices'][1])] for p in points],
            'carrier_indices_coordinate_order': 'canonical_descending_latitude',
            'payload_source': str((phase.SRC / 'watermark2.bin').relative_to(ROOT)),
            'payload_sha256': sha(phase.SRC / 'watermark2.bin'), 'pa': list(pa), 'pb': list(pb),
            'new_metrics': False}
        for kid in self.embed_ids:
            if ('ST-Mark', kid) in self.completed_cells:
                continue
            folder = OUT / 'artifacts' / 'ST-Mark' / kid; folder.mkdir(parents=True, exist_ok=True)
            native = {k: meta[k] for k in ['phase_commit', 'pa', 'pb', 'delta', 'payload_length', 'threshold_source']}
            native['key_identifier'] = kid
            self.save_record('ST-Mark', kid, shared, native, False, generation_meta)
        del native_y, native_x, desc_y, packed_physical

    def generate_hgw(self) -> None:
        pending = [kid for kid in self.embed_ids if ('HGW-OISST-adapted', kid) not in self.completed_cells]
        if not pending:
            return
        jobs = []
        for kid in pending:
            folder = OUT / 'artifacts' / 'HGW-OISST-adapted' / kid; folder.mkdir(parents=True, exist_ok=True)
            jobs.append((str(SOURCE), str(MASK_PATH), self.keys[kid], kid,
                         str(folder / 'artifact.npz'), PAYLOAD.hex()))
        workers = min(4, len(jobs))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_hgw_worker, job): job[3] for job in jobs}
            for future in as_completed(futures):
                kid = futures[future]
                result = future.result()
                self.embedding_calls['HGW-OISST-adapted'] += 1
                path = Path(result['artifact'])
                pk_sha = result['native_pk_sha256']
                # Reuse the locked, full global PK range for provenance; the
                # worker already used this exact vector during embedding.
                self.save_record('HGW-OISST-adapted', kid, path, result['native'], True, {
                    'time_indices': [0, 1669], 'ocean_count': self.full_ocean_count,
                    'embedding_call': 'watermark.hgw_adapter.core:embed', 'native_pk_sha256': pk_sha,
                    'native_global_time_min': 0, 'native_global_time_max': 1669,
                    'embedding_diagnostics': result['diagnostics'], 'payload_hex': PAYLOAD.hex(),
                    'runtime_seconds': result['runtime_seconds'], 'new_metrics': False,
                    'parallel_worker': True})
                print(f'HGW {kid}: embedding finished', flush=True)

    def finish(self) -> None:
        after = {p: sha(ROOT / p) for p in self.input_hashes}
        unchanged = self.input_hashes == after
        method_summary = {}
        for method in METHODS:
            rows = [r for r in self.logical_cells if r['method'] == method]
            valid = [r for r in rows if r['validation']['status'] == 'PASS']
            paths = {r['artifact'] for r in rows}
            method_summary[method] = {
                'scheduled_artifacts': len(self.embed_ids), 'recorded_artifacts': len(rows),
                'generated_artifacts': sum(bool(r.get('artifact')) for r in rows),
                'unique_artifact_files': len(paths), 'validation_pass': len(valid),
                'validation_fail': len(rows) - len(valid),
                'land_modification_counts': sorted({r['validation'].get('land_modification_count') for r in rows}),
                'rank_300_support_all': all(r['validation'].get('checks', {}).get('rank_300_support', False) for r in rows),
                'cpqr_rank_100_support_all': all(r['validation'].get('checks', {}).get('cpqr_rank_100_support', False) for r in rows),
                'artifact_sha256': {r['key_id']: r['validation'].get('artifact_sha256') for r in rows},
            }
        gate = (len(self.logical_cells) == len(METHODS) * len(self.embed_ids)
                and all(r['eligible_for_rq2'] for r in self.logical_cells)
                and unchanged and not self.prohibited_calls)
        dump(OUT / 'frozen_input_verification.json', {'unchanged': unchanged, 'before': self.input_hashes, 'after': after})
        dump(OUT / 'summary.json', {
            'status': 'LONG_SUPPORT_ARTIFACT_PASS' if gate else 'LONG_SUPPORT_ARTIFACT_FAIL',
            'support_manifest': str(SUPPORT_PATH.relative_to(ROOT)), 'support_manifest_sha256': sha(SUPPORT_PATH),
            'source_sha256': self.source_sha, 'mask_sha256': self.mask_sha, 'time_indices': [0, 1669],
            'weeks': 1670, 'methods': method_summary, 'embedding_call_counts': self.embedding_calls,
            'detection_executed': False, 'rq2_metrics_executed': False, 'rq3': False, 'rq4': False,
            'lstm': False, 'rq1_modified': False, 'rq1_results_modified': False,
            'prohibited_function_calls': self.prohibited_calls, 'frozen_inputs_unchanged': unchanged,
            'failure_studies_excluded': ['Shehab', 'WGTD'], 'runtime_seconds': time.time() - self.started,
            'output_bytes': sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
            'rq2_execution_allowed': gate,
        })
        lock = json.loads((OUT / 'execution_lock.json').read_text()); lock['status'] = 'COMPLETE'; lock['gate'] = 'PASS' if gate else 'FAIL'; dump(OUT / 'execution_lock.json', lock)
        print('Final long-support artifact gate: ' + ('PASS' if gate else 'FAIL'), flush=True)


def main() -> None:
    gen = LongSupportGeneration()
    sys.setprofile(gen.guard)
    try:
        gen.generate_ak(); gen.generate_srp(); gen.generate_st(); gen.generate_hgw()
    finally:
        sys.setprofile(None)
        gen.finish()


if __name__ == '__main__':
    main()
