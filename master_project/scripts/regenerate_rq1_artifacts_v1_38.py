#!/usr/bin/env python3
"""Generation-only RQ1 artifact regeneration; no detector or metric calls.

Invoke with the repository .venv. Existing method sources, keys, thresholds,
host manifest, and schemas are read-only. Output is confined to v1.38.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

import netCDF4
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'SciWaterBench'),
               str(ROOT / 'v2_srp_watermark/src')]
# Use the installed pure-Python progress dependency without installing or
# replacing the pinned source's imports.
PROGRESS_LIB = Path('/home/gaoyutao/miniconda3/lib/python3.13/site-packages')
if PROGRESS_LIB.exists():
    sys.path.append(str(PROGRESS_LIB))

from watermark.benchmark_contract.keys import canonical_bytes, read_hex_root
from watermark.benchmark_contract.mapping import global_pk, global_spatial_indices, stmark_native_view
from SciWaterBench.owb.keys import manifest_key

OUT = ROOT / 'results/rq1_regen_v1.38'
HOST_PATH = ROOT / 'manifests/rq1_formal_host_blocks_v1.34.json'
KEY_PATH = ROOT / 'manifests/key_null_manifest.json'
DERIVATION_PATH = ROOT / 'results/contract_audit_v1.37/key_derivation_artifact.json'
METHODS = ['AK', 'SRP-WM', 'ST-Mark', 'HGW-OISST-adapted']
PAYLOAD = bytes.fromhex('4f49535354563231')
SCHEMAS = {
    'AK': 'schemas/ak_native_side_information.json',
    'SRP-WM': 'schemas/srpwm_side_information.json',
    'ST-Mark': 'schemas/stmark_side_information.json',
    'HGW-OISST-adapted': 'configs/schemas/hgw_profile_b_side_information.json',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


def entry(spec):
    module, symbol = spec.split(':', 1)
    return getattr(importlib.import_module(module), symbol)


def schema_errors(value, schema, location='$'):
    """Check every keyword used by the frozen schemas; fail on unknown rules.

    This is a bounded local evaluator, not a claim to implement arbitrary JSON
    Schema drafts. Validation covers nested types, constants, bounds, regexes,
    prefixItems, required properties, and additionalProperties in these files.
    """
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
        'boolean': lambda v: isinstance(v, bool), 'null': lambda v: v is None,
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
        for k in schema.get('required', []):
            if k not in value:
                errors.append(location + ': missing ' + k)
        props = schema.get('properties', {})
        extra_rule = schema.get('additionalProperties', True)
        for k, v in value.items():
            if k in props:
                errors.extend(schema_errors(v, props[k], location + '.' + k))
            elif extra_rule is False:
                errors.append(location + ': unexpected ' + k)
            elif isinstance(extra_rule, dict):
                errors.extend(schema_errors(v, extra_rule, location + '.' + k))
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            errors.append(location + ': array length mismatch')
        prefix = schema.get('prefixItems', [])
        for i, v in enumerate(value):
            rule = prefix[i] if i < len(prefix) else schema.get('items', True)
            errors.extend(schema_errors(v, rule, location + '[' + str(i) + ']'))
    return errors


class Generation:
    def __init__(self):
        self.started = time.time()
        self.registry = yaml.safe_load((ROOT / 'configs/method_registry.yaml').read_text())['methods']
        self.manifest = json.loads(HOST_PATH.read_text())
        self.times = np.asarray(self.manifest['split']['confirmation']['time_indices'], dtype=np.int64)
        self.source = ROOT / self.manifest['source']['train_original_path']
        self.mask_path = ROOT / self.manifest['mask']['path']
        self.frozen_paths = [HOST_PATH, KEY_PATH, DERIVATION_PATH, ROOT / 'keys/watermark_v1.key',
            ROOT / 'configs/method_registry.yaml', self.source, self.mask_path,
            ROOT / 'docs/Detection_Track_Protocol_v1.26.2.md',
            ROOT / 'docs/OceanWaterBench_Protocol_Clarification_v1.32.md',
            ROOT / 'SciWaterBench/owb/keys.py', ROOT / 'SciWaterBench/owb/methods.py',
            ROOT / 'SciWaterBench/baselines_v07/methods.py',
            ROOT / 'src/watermark/hgw_adapter/core.py',
            ROOT / 'src/watermark/stmark_adapter/embed.py', ROOT / 'src/watermark/stmark_adapter/_phase.py',
            ROOT / 'SciWaterBench/reproduction_phase1/stmark_phase1.py',
            ROOT / 'v2_srp_watermark/src/srpwm/core.py',
            ROOT / 'v2_srp_watermark/artifacts/Phi_300.npy', ROOT / 'v2_srp_watermark/artifacts/singular_values.npy',
            ROOT / 'schemas/benchmark_wrapper_metadata.json']
        self.frozen_paths += [ROOT / SCHEMAS[m] for m in METHODS]
        self.frozen_paths += [ROOT / self.registry[m]['implementation']['config_path'] for m in METHODS]
        self.frozen_paths += [ROOT / 'SciWaterBench/results/baseline_phase1/source' / n
            for n in ['watermark_embedding_sst.py', 'watermark_extraction_sst.py', 'watermark2.bin']]
        self.hashes = {str(p.relative_to(ROOT)): sha(p) for p in self.frozen_paths}
        km = json.loads(KEY_PATH.read_text())
        ka = json.loads(DERIVATION_PATH.read_text())
        check = dict(ka)
        check.pop('artifact_sha256')
        if hashlib.sha256(canonical_bytes(check)).hexdigest() != ka['artifact_sha256']:
            raise ValueError('frozen key artifact hash mismatch')
        root = read_hex_root(ROOT / 'keys/watermark_v1.key')
        if hashlib.sha256(root).hexdigest() != ka['root_sha256']:
            raise ValueError('external root mismatch')
        expected = {r['key_id']: r['derived_key_sha256'] for r in ka['keys']}
        self.embed_ids = km['key_panel']['embedding_key_ids']
        self.keys = {}
        for kid in self.embed_ids + km['key_panel']['wrong_key_ids']:
            key = manifest_key(root, kid)
            if hashlib.sha256(key).hexdigest() != expected[kid]:
                raise ValueError('derived key mismatch for ' + kid)
            self.keys[kid] = key
        self.key_digests = expected
        self.schema = {m: json.loads((ROOT / SCHEMAS[m]).read_text()) for m in METHODS}
        self.wrapper_schema = json.loads((ROOT / 'schemas/benchmark_wrapper_metadata.json').read_text())
        if sha(self.mask_path) != self.manifest['mask']['observed_sha256']:
            raise ValueError('locked mask checksum mismatch')
        with netCDF4.Dataset(self.source) as ds:
            v = ds.variables['sst']; v.set_auto_maskandscale(False)
            self.packed = np.asarray(v[self.times.tolist()], dtype=np.int16)
            self.lat = np.asarray(ds.variables['lat'][:]); self.lon = np.asarray(ds.variables['lon'][:])
            self.time_axis = np.asarray(ds.variables['time'][self.times.tolist()])
            self.time_units = ds.variables['time'].units
        with netCDF4.Dataset(self.mask_path) as ds:
            self.mask = np.asarray(ds.variables['mask'][0], dtype=np.int16)
        if self.packed.shape != (len(self.times), len(self.lat), len(self.lon)):
            raise ValueError('host shape mismatch')
        self.blocks = {}
        for b in self.manifest['spatial_blocks']:
            lo, hi = b['lat_index_bounds']; llo, lhi = b['lon_index_bounds']
            gidx = global_spatial_indices(self.mask == 1, lo, hi, llo, lhi, len(self.lon))
            if not np.array_equal(gidx, b['ocean_pk_indices']):
                raise ValueError('locked block ocean PK mismatch')
            local_mask = self.mask[lo:hi + 1, llo:lhi + 1]
            original = self.packed[:, lo:hi + 1, llo:lhi + 1].copy()
            valid = np.broadcast_to(local_mask == 1, original.shape) & (original != 32767)
            if int(valid.sum()) != b['valid_sst_count']:
                raise ValueError('locked support mismatch')
            self.blocks[b['spatial_id']] = {'definition': b, 'packed': original,
                'mask': local_mask.copy(), 'valid': valid,
                'lat': self.lat[lo:hi + 1], 'lon': self.lon[llo:lhi + 1],
                'lat_index': np.arange(lo, hi + 1, dtype=np.int64),
                'lon_index': np.arange(llo, lhi + 1, dtype=np.int64),
                'gidx': gidx, 'local_ocean': np.flatnonzero(local_mask.ravel() == 1)}
        self.cells = []
        self.prohibited_calls = []
        self.embedding_calls = {m: 0 for m in METHODS}
        dump(OUT / 'execution_lock.json', {'stage': 'GENERATION_ONLY', 'input_hashes': self.hashes,
            'key_derivation_canonical_sha256': ka['artifact_sha256'],
            'verified_key_ids': list(expected), 'verified_derived_key_sha256': expected,
            'methods': METHODS, 'embedding_ids': self.embed_ids,
            'time_indices': self.times.tolist(), 'host_blocks': list(self.blocks),
            'failure_studies_excluded': ['Shehab', 'WGTD'], 'wrong_keys_used_for_embedding': [],
            'operating_point': {'AK': {'gamma': 50, 'xi': 1, 'alpha': .01},
                'SRP-WM': {'strength': .001941739, 'basis_rank': 300, 'carrier_context': 'full locked ocean layout'},
                'ST-Mark': {'delta': .01, 'pa': [1.5, 87.5], 'pb': [357.5, -71.5], 'payload_length': 216},
                'HGW-OISST-adapted': {'profile': 'B', 'payload_bits': 64}},
            'payload_hex': PAYLOAD.hex(), 'physical_mapping': 'packed * 0.01 degC',
            'dataset_split': 'confirmation', 'test_read': False})

    def guard(self, frame, event, arg):
        if event != 'call':
            return
        name = frame.f_code.co_name
        file = frame.f_code.co_filename
        if str(ROOT) in file and name in {'detect', 'detect_file', 'qim_extract', 'score', 'restore', 'verify'}:
            rec = {'function': name, 'file': file}
            self.prohibited_calls.append(rec)
            raise RuntimeError('generation-only prohibited call: ' + name)

    def write_container(self, path, values, b, packed_domain):
        if path.suffix == '.npz':
            np.savez_compressed(path, sst=values, mask=b['mask'], lat=b['lat'], lon=b['lon'],
                time=self.time_axis, time_index=self.times, lat_index=b['lat_index'],
                lon_index=b['lon_index'], ocean_pk_indices=b['gidx'])
        else:
            with netCDF4.Dataset(path, 'w', format='NETCDF4') as ds:
                for d, n in zip(('time', 'lat', 'lon'), values.shape): ds.createDimension(d, n)
                for name, dimension, value in [('time', 'time', self.time_axis), ('lat', 'lat', b['lat']), ('lon', 'lon', b['lon']),
                        ('time_index', 'time', self.times), ('lat_index', 'lat', b['lat_index']), ('lon_index', 'lon', b['lon_index'])]:
                    ds.createVariable(name, 'i8' if name.endswith('_index') else 'f8', (dimension,))[:] = value
                ds.variables['time'].units = self.time_units
                ds.createVariable('mask', 'i2', ('lat', 'lon'))[:] = b['mask']
                sv = ds.createVariable('sst', 'f8', ('time', 'lat', 'lon'), zlib=True, complevel=1, fill_value=False)
                sv.units = 'degC'; sv[:] = values
                ds.method_stage = 'generation_only'

    def read_container(self, path):
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as z:
                return {k: np.array(z[k]) for k in z.files}
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_maskandscale(False)
            return {k: np.array(v[:]) for k, v in ds.variables.items()}

    def validate(self, method, path, side_path, wrapper_path, bid, packed_domain):
        b = self.blocks[bid]; read = self.read_container(path)
        candidate = read['sst']
        original = b['packed'] if packed_domain else b['packed'].astype(np.float64) * .01
        same_shape = candidate.shape == original.shape
        changed = candidate != original if same_shape else None
        valid = b['valid']
        land = np.broadcast_to(b['mask'][None] != 1, original.shape)
        schema_err = schema_errors(json.loads(side_path.read_text()), self.schema[method])
        wrapper = json.loads(wrapper_path.read_text())
        wrapper_err = schema_errors(wrapper, self.wrapper_schema)
        expected_vectors = {'time_index': self.times, 'lat_index': b['lat_index'], 'lon_index': b['lon_index'],
                            'lat': b['lat'], 'lon': b['lon'], 'time': self.time_axis}
        coordinate_checks = {k: k in read and bool(np.array_equal(read[k], v)) for k, v in expected_vectors.items()}
        mask_ok = 'mask' in read and np.array_equal(read['mask'], b['mask'])
        observed_mask = read.get('mask', np.empty(0))
        observed_gidx = (global_spatial_indices(observed_mask == 1, 0, observed_mask.shape[0] - 1,
            0, observed_mask.shape[1] - 1, observed_mask.shape[1]) + b['lat_index'][0] * len(self.lon)) if observed_mask.shape == b['mask'].shape else np.empty(0)
        pk_ok = all(coordinate_checks.values()) and bool(np.array_equal(observed_gidx, b['gidx']))
        if packed_domain:
            pk_ok = pk_ok and bool(np.array_equal(read.get('ocean_pk_indices'), b['gidx']))
        mapping_ok = wrapper.get('ocean_flat_indices') == b['gidx'].tolist() and wrapper.get('time_indices') == self.times.tolist()
        shape_ok = same_shape
        immutable_changes = int(np.count_nonzero(changed & ~valid)) if same_shape else None
        land_changes = int(np.count_nonzero(changed & land)) if same_shape else None
        changed_sst = int(np.count_nonzero(changed & valid)) if same_shape else None
        # Exact equality of physical mapping plus reconstructed packed land:
        # immutable cells do not use tolerance, rounding, or NaN exceptions.
        land_packed_ok = same_shape and bool(np.array_equal(
            candidate[land] if packed_domain else np.rint(candidate[land] / .01).astype(np.int16), b['packed'][land]))
        finite_valid = same_shape and bool(np.all(np.isfinite(candidate[valid])))
        unit_values = candidate[valid] if packed_domain else candidate[valid] / .01
        lower, upper = self.manifest['packing']['valid_range_packed']
        range_ok = same_shape and bool(np.all((unit_values >= lower) & (unit_values <= upper)))
        checks = {'shape_equal': shape_ok, 'mask_equal': bool(mask_ok), 'pk_equal': pk_ok,
                  'side_information_schema_valid': not schema_err and not wrapper_err,
                  'wrapper_mapping_equal': mapping_ok, 'land_packed_representation_equal': land_packed_ok,
                  'immutable_sst_equal': immutable_changes == 0, 'finite_valid_sst': finite_valid,
                  'valid_range': range_ok, 'watermarked_sst_present': changed_sst is not None and changed_sst > 0}
        failures = [k for k, v in checks.items() if not v]
        return {'status': 'PASS' if not failures else 'FAIL', 'checks': checks,
            'changed_sst_count': changed_sst, 'land_modification_count': land_changes,
            'immutable_modification_count': immutable_changes, 'valid_sst_count': int(valid.sum()),
            'coordinate_checks': coordinate_checks, 'schema_errors': schema_err,
            'wrapper_schema_errors': wrapper_err, 'failure_reasons': failures,
            'schema_evaluator': 'all frozen schema keywords; fail closed for unsupported rules',
            'readback_artifact_sha256': sha(path), 'native_side_information_sha256': sha(side_path),
            'benchmark_wrapper_sha256': sha(wrapper_path)}

    def save(self, method, kid, bid, values, native, packed_domain, evidence=None, shared_path=None):
        b = self.blocks[bid]; folder = OUT / 'artifacts' / method / kid / bid
        folder.mkdir(parents=True, exist_ok=True)
        path = shared_path or folder / ('artifact.npz' if packed_domain else 'artifact.nc')
        if shared_path is None: self.write_container(path, values, b, packed_domain)
        side_path = folder / 'native_side_information.json'; dump(side_path, native)
        wrapper = {'wrapper_version': '1.37', 'method_name': method,
            'detection_class': 'blind_ownership' if method in ('AK', 'SRP-WM') else 'semi_blind_reference',
            'key_identifier': kid, 'host_block': bid,
            'pk_fields': ['time_index', 'lat_index', 'lon_index'],
            'mask_sha256': self.hashes[str(self.mask_path.relative_to(ROOT))],
            'native_side_information_ref': 'native_side_information.json',
            'artifact_path': str(path.relative_to(ROOT)),
            'artifact_format': 'canonical_packed_grid_npz' if packed_domain else 'canonical_physical_grid_netcdf',
            'ocean_flat_indices': b['gidx'].tolist(), 'time_indices': self.times.tolist()}
        if method == 'ST-Mark': wrapper['coordinate_mapping'] = 'canonical_descending_lat_reversed_for_pinned_native_phase'
        wrapper_path = folder / 'benchmark_wrapper_metadata.json'; dump(wrapper_path, wrapper)
        if evidence: dump(folder / 'generation_metadata.json', evidence)
        result = self.validate(method, path, side_path, wrapper_path, bid, packed_domain)
        record = {'method': method, 'key_id': kid, 'host_block': bid,
            'artifact': str(path.relative_to(ROOT)), 'native_key_consumed': method != 'ST-Mark',
            'key_contract_digest': self.key_digests[kid], 'artifact_reused': shared_path is not None,
            'validation': result, 'eligible_for_detection': result['status'] == 'PASS'}
        self.cells.append(record); self.checkpoint()
        print(f'{method} {kid} {bid}: {result["status"]}, SST={result["changed_sst_count"]}, land={result["land_modification_count"]}', flush=True)

    def failure(self, method, kid, bid, exc):
        self.cells.append({'method': method, 'key_id': kid, 'host_block': bid, 'artifact': None,
            'eligible_for_detection': False, 'validation': {'status': 'GENERATION_FAILED',
                'failure_reasons': [type(exc).__name__ + ': ' + str(exc)]}})
        self.checkpoint()
        print(f'{method} {kid} {bid}: GENERATION_FAILED {exc}', flush=True)

    def checkpoint(self):
        dump(OUT / 'artifact_index.json', {'scheduled_cells': len(METHODS) * len(self.embed_ids) * len(self.blocks),
            'recorded_cells': len(self.cells), 'cells': self.cells})

    def generate_ak(self):
        method = entry(self.registry['AK']['implementation']['embed_entry'])()
        for bid, b in self.blocks.items():
            orig = b['packed'].reshape(len(self.times), -1)[:, b['local_ocean']].T.copy(order='C')
            cfg = {'gamma': 50, 'xi': 1, 'alpha': .01, 'time_start': int(self.times[0]),
                   'lat_index': (b['gidx'] // len(self.lon)).tolist(), 'lon_index': (b['gidx'] % len(self.lon)).tolist()}
            for kid in self.embed_ids:
                try:
                    self.embedding_calls['AK'] += 1
                    y = method.embed(orig, None, self.keys[kid], cfg)
                    grid = b['packed'].copy(); grid.reshape(len(self.times), -1)[:, b['local_ocean']] = y.T
                    native = {'gamma': 50, 'xi': 1, 'payload': 'N/A_native_AK', 'artifact_format': 'packed_int16_point_time'}
                    self.save('AK', kid, bid, grid, native, True)
                except Exception as exc: self.failure('AK', kid, bid, exc)

    def generate_srp(self):
        cls = entry(self.registry['SRP-WM']['implementation']['embed_entry'])
        all_idx = np.flatnonzero(self.mask.ravel() == 1)
        full = (self.packed.reshape(len(self.times), -1)[:, all_idx].astype(np.float64) * .01).T
        basis_path = ROOT / 'v2_srp_watermark/artifacts/Phi_300.npy'
        basis = np.load(basis_path, mmap_mode='r')[:, :300]
        singular = np.load(ROOT / 'v2_srp_watermark/artifacts/singular_values.npy')
        cfg = {'basis': basis, 'singular': singular, 'indices': all_idx, 'lat': self.lat,
               'nlon': len(self.lon), 'strength': .001941739}
        for kid in self.embed_ids:
            try:
                t0 = time.time(); method = cls('SRP-WM')
                self.embedding_calls['SRP-WM'] += 1
                method.prepare(full, self.keys[kid], PAYLOAD, cfg)
                candidate = method.embed(full, PAYLOAD, self.keys[kid], cfg)
                print(f'SRP-WM {kid}: native embedding completed in {time.time() - t0:.1f}s', flush=True)
                for bid, b in self.blocks.items():
                    positions = np.searchsorted(all_idx, b['gidx'])
                    grid = b['packed'].astype(np.float64) * .01
                    grid.reshape(len(self.times), -1)[:, b['local_ocean']] = candidate[positions].T
                    native = {'basis_path': str(basis_path), 'basis_rank': 300,
                        'singular_values': singular[:300].tolist(), 'key_identifier': kid,
                        'payload': {'mode': 'native_dataset_id', 'length_bits': 64},
                        'normalization': {'physical_unit': 'degC', 'scale': 1.0, 'centered': True},
                        'detector_metadata': {'native_detector': 'SciWaterBench.owb.methods:Legacy.detect',
                            'threshold_source': 'native_detector_default_unchanged', 'coded_bits': 240, 'block_weeks': 52, 'partial_min': 26},
                        'grid_shape': list(grid.shape), 'ocean_flat_indices': b['local_ocean'].tolist(), 'sst_variable': 'sst'}
                    self.save('SRP-WM', kid, bid, grid, native, False, {'native_carrier_context': 'full locked ocean layout',
                        'full_ocean_indices_sha256': array_sha(all_idx), 'native_point_count': int(all_idx.size),
                        'projection_basis_is_loaded': True, 'new_pod_or_eof_fit': False})
            except Exception as exc:
                for bid in self.blocks:
                    if not any(r['method'] == 'SRP-WM' and r['key_id'] == kid and r['host_block'] == bid for r in self.cells):
                        self.failure('SRP-WM', kid, bid, exc)

    def generate_st(self):
        from SciWaterBench.reproduction_phase1 import stmark_phase1 as phase
        fn = entry(self.registry['ST-Mark']['implementation']['embed_entry'])
        config = yaml.safe_load((ROOT / self.registry['ST-Mark']['implementation']['config_path']).read_text())
        source_manifest = json.loads((phase.OUT / 'source_manifest.json').read_text())
        for r in source_manifest['files']:
            if sha(phase.SRC / r['file']) != r['sha256']: raise ValueError('ST pinned source checksum mismatch')
        emb = phase.module('watermark_embedding_sst', 1.0)
        truth = np.unpackbits(np.frombuffer((phase.SRC / 'watermark2.bin').read_bytes(), dtype=np.uint8))
        for bid, b in self.blocks.items():
            try:
                native_packed, native_lat, native_mask = stmark_native_view(self.packed, self.mask == 1, self.lat,
                    int(b['lat_index'][0]), int(b['lat_index'][-1]))
                native_x = native_packed.astype(np.float64) * .01
                # Restrict the native view to the locked valid ocean host.
                native_valid = b['valid'][:, ::-1]
                native_x[~native_valid] = np.nan
                logdir = OUT / 'embedding_logs/ST-Mark' / bid; logdir.mkdir(parents=True, exist_ok=True)
                with (logdir / 'stdout.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    points = emb.extract_candidate_points(native_x, b['lon'], native_lat, None, native_mask)
                    cfg = {**config, 'phase_commit': config['phase_commit'], 'delta': .01,
                        'carrier_points': points, 'pa': [1.5, 87.5], 'pb': [357.5, -71.5],
                        'payload_bits': truth, 'payload_length': int(truth.size),
                        'threshold_source': 'registered_phase_side_information', 'key_identifier': 'native-reference-claim',
                        'embedding_log': str(logdir / 'embedding.csv')}
                    self.embedding_calls['ST-Mark'] += 1
                    y_native, meta = fn({'data': native_x, 'lon': b['lon'], 'lat': native_lat, 'mask': native_mask}, cfg, None)
                grid = b['packed'].astype(np.float64) * .01
                # Preserve native float32 output for every valid ocean cell;
                # restore only cells excluded from the modifiable host.
                grid[b['valid']] = y_native[:, ::-1][b['valid']]
                shared = OUT / 'artifacts/ST-Mark/_native_reference' / bid / 'artifact.nc'
                shared.parent.mkdir(parents=True, exist_ok=True); self.write_container(shared, grid, b, False)
                for kid in self.embed_ids:
                    native = {k: meta[k] for k in ['phase_commit', 'pa', 'pb', 'delta', 'payload_length', 'threshold_source']}
                    native['key_identifier'] = kid
                    self.save('ST-Mark', kid, bid, grid, native, False, {'native_key_consumed': False,
                        'key_panel_alias': True, 'native_carrier_count': len(points),
                        'carrier_points_canonical_indices': [[int(len(b['lat']) - 1 - p['indices'][0]), int(p['indices'][1])] for p in points],
                        'payload_source': str((phase.SRC / 'watermark2.bin').relative_to(ROOT)),
                        'payload_sha256': sha(phase.SRC / 'watermark2.bin'),
                        'valid_ocean_output_unchanged_from_native': bool(np.array_equal(grid[b['valid']], y_native[:, ::-1][b['valid']]))}, shared)
            except Exception as exc:
                for kid in self.embed_ids:
                    if not any(r['method'] == 'ST-Mark' and r['key_id'] == kid and r['host_block'] == bid for r in self.cells):
                        self.failure('ST-Mark', kid, bid, exc)

    def generate_hgw(self):
        fn = entry(self.registry['HGW-OISST-adapted']['implementation']['embed_entry'])
        for bid, b in self.blocks.items():
            orig = b['packed'].reshape(len(self.times), -1)[:, b['local_ocean']].reshape(-1)
            pk = global_pk(self.times, b['gidx'], len(self.lat) * len(self.lon))
            for kid in self.embed_ids:
                try:
                    self.embedding_calls['HGW-OISST-adapted'] += 1
                    y, meta, diag = fn(orig, pk, PAYLOAD, key=self.keys[kid], profile='B')
                    grid = b['packed'].copy(); grid.reshape(len(self.times), -1)[:, b['local_ocean']] = y.reshape(len(self.times), -1)
                    self.save('HGW-OISST-adapted', kid, bid, grid, meta, True, {'native_pk_sha256': array_sha(pk),
                        'native_global_time_min': int(pk.min() // (len(self.lat) * len(self.lon))),
                        'native_global_time_max': int(pk.max() // (len(self.lat) * len(self.lon))),
                        'embedding_diagnostics': diag, 'payload_hex': PAYLOAD.hex()})
                except Exception as exc: self.failure('HGW-OISST-adapted', kid, bid, exc)

    def finish(self):
        after = {p: sha(ROOT / p) for p in self.hashes}
        unchanged = self.hashes == after
        methods = {}
        for method in METHODS:
            rows = [r for r in self.cells if r['method'] == method]
            paths = {r['artifact'] for r in rows if r.get('artifact')}
            valid = [r for r in rows if r['validation']['status'] == 'PASS']
            methods[method] = {'scheduled_cells': len(self.embed_ids) * len(self.blocks), 'recorded_cells': len(rows),
                'generated_cells': sum(r.get('artifact') is not None for r in rows),
                'unique_artifact_files': len(paths), 'validation_pass': len(valid), 'validation_fail': len(rows) - len(valid),
                'land_modification_counts': sorted({r['validation'].get('land_modification_count') for r in rows if 'land_modification_count' in r['validation']}),
                'all_masks_equal': all(r['validation'].get('checks', {}).get('mask_equal', False) for r in rows),
                'all_pk_equal': all(r['validation'].get('checks', {}).get('pk_equal', False) for r in rows),
                'changed_sst_by_block': {bid: {'min': min([r['validation']['changed_sst_count'] for r in rows if r['host_block'] == bid and 'changed_sst_count' in r['validation']], default=None),
                    'max': max([r['validation']['changed_sst_count'] for r in rows if r['host_block'] == bid and 'changed_sst_count' in r['validation']], default=None)} for bid in self.blocks}}
        gate = len(self.cells) == 160 and all(r['eligible_for_detection'] for r in self.cells) and unchanged and not self.prohibited_calls
        dump(OUT / 'frozen_input_verification.json', {'unchanged': unchanged, 'before': self.hashes, 'after': after})
        dump(OUT / 'summary.json', {'status': 'ARTIFACT_REGENERATION_PASS' if gate else 'ARTIFACT_REGENERATION_FAIL',
            'methods': methods, 'embedding_call_counts': self.embedding_calls,
            'detection_stage_allowed': gate, 'detection_executed': False, 'rq1_metrics_executed': False,
            'rq2': False, 'rq3': False, 'rq4': False, 'new_pod_eof_cpqr_lstm': False,
            'prohibited_function_calls': self.prohibited_calls, 'frozen_inputs_unchanged': unchanged,
            'failure_studies_excluded': ['Shehab', 'WGTD'], 'runtime_seconds': time.time() - self.started,
            'output_bytes': sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())})
        print('Final artifact gate: ' + ('PASS' if gate else 'FAIL'), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'artifact_index.json').exists():
        raise RuntimeError('v1.38 output already has cells; refuse to overwrite evidence')
    g = Generation()
    sys.setprofile(g.guard)
    try:
        g.generate_ak(); g.generate_srp(); g.generate_st(); g.generate_hgw()
    finally:
        sys.setprofile(None)
        g.finish()


if __name__ == '__main__':
    main()
