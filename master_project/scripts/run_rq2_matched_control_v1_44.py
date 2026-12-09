#!/usr/bin/env python3
"""Frozen, additive MatchedNoise extension; existing artifacts are read-only.

Lock precedes control generation. Metrics are imported unchanged from v1.43.
Randomness is shared across methods for the same key/window, with one analytic
RMS normalization per fixed temporal partition. No outcome-based fitting.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import netCDF4
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_rq2_representation_v1_43 as metric

OUT = ROOT / 'results/rq2_matched_control_v1.44'
PREV = ROOT / 'results/rq2_v1.43'
SUPPORT = ROOT / 'manifests/rq2_representation_support_v1.41.json'
METHODS = ['AK', 'SRP-WM', 'ST-Mark', 'HGW-OISST-adapted']
NOISE_SEED = 202610020144
ABS_TOL = 1e-10
REL_TOL = 1e-6
WORKERS = 4
sha, dump = metric.sha, metric.dump
G = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def match(target, actual):
    err = abs(actual - target)
    return {'target_rmse': target, 'actual_rmse': actual, 'absolute_error': err,
            'relative_error': err / target if target else (0. if actual == 0. else None),
            'pass': (actual == 0.) if target == 0. else (err <= ABS_TOL and err / target <= REL_TOL)}


def generate_noise(shape, target, key_position, start_index):
    """Time-major draws. Rejections are distribution sampling, never a new seed."""
    seed = [NOISE_SEED, int(key_position), int(start_index)]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    if target == 0.:
        return np.zeros(shape, dtype=np.float64), {'seed_sequence_entropy': seed, 'rejected_draws': 0,
                'raw_rms': None, 'normalization_scale': 0., 'zero_target': True}
    z = np.empty(int(np.prod(shape)), dtype=np.float64)
    filled = rejected = 0
    while filled < z.size:
        batch = rng.standard_normal(z.size - filled)
        keep = np.abs(batch) <= 6.
        rejected += int((~keep).sum())
        good = batch[keep]
        z[filled:filled + len(good)] = good
        filled += len(good)
    raw_rms = rms(z)
    if not np.isfinite(raw_rms) or raw_rms == 0.:
        raise ValueError('INVALID_NOISE_DIRECTION')
    scale = target / raw_rms
    z *= scale
    return z.reshape(shape), {'seed_sequence_entropy': seed, 'rejected_draws': rejected,
                              'raw_rms': raw_rms, 'normalization_scale': scale, 'zero_target': False}


def load_original():
    support = json.loads(SUPPORT.read_text())
    with netCDF4.Dataset(ROOT / support['source']['path']) as ds:
        ds.set_auto_maskandscale(False)
        packed = np.asarray(ds['sst'][:], dtype=np.int16)
        coords = {n: np.asarray(ds[n][:]) for n in ['time', 'lat', 'lon']}
        dates = netCDF4.num2date(coords['time'], ds['time'].units, getattr(ds['time'], 'calendar', 'standard'))
    with netCDF4.Dataset(ROOT / support['mask']['path']) as ds:
        mask = np.asarray(ds['mask'][0])
    ocean = np.flatnonzero(mask.ravel() == 1).astype('<i8')
    coords.update(time_index=np.arange(1670, dtype='<i8'), lat_index=np.arange(180, dtype='<i8'), lon_index=np.arange(360, dtype='<i8'))
    x = packed.reshape(1670, -1)[:, ocean].T.astype(np.float64) * .01
    if packed.shape != (1670, 180, 360) or x.shape != (44219, 1670):
        raise ValueError('SUPPORT_SHAPE_MISMATCH')
    if arr_sha(ocean) != support['primary_key']['spatial_ocean_pk_sha256_int64_le']:
        raise ValueError('OCEAN_PK_MISMATCH')
    if arr_sha(coords['time_index']) != support['primary_key']['temporal_index_sha256_int64_le']:
        raise ValueError('TIME_PK_MISMATCH')
    return support, packed, coords, mask, ocean, x, np.asarray([d.month for d in dates])


def make_lock():
    if OUT.exists():
        raise RuntimeError('Refusing to overwrite existing v1.44 output')
    previous_summary = json.loads((PREV / 'summary.json').read_text())
    if not previous_summary['requested_endpoint_execution_complete']:
        raise RuntimeError('v1.43 endpoint execution not complete')
    before = json.loads((PREV / 'input_integrity.json').read_text())['after']
    for p, h in before.items():
        if sha(ROOT / p) != h:
            raise ValueError('PREVIOUS_PROTECTED_INPUT_CHANGED: ' + p)
    extra = [p for p in PREV.rglob('*') if p.is_file()]
    extra += [SUPPORT, Path(__file__), ROOT/'SciWaterBench/owb/metrics.py',
              ROOT/'data/processed/oisst_train_original.nc', ROOT/'data/lsmask.nc',
              ROOT/'docs/OceanWaterBench_Protocol_Clarification_v1.32.md',
              ROOT/'docs/OceanWaterBench_Experiment_Matrix_v1.22.md',
              ROOT/'docs/RQ2_Representation_v1.43.md']
    for p in extra:
        before[str(p.relative_to(ROOT))] = sha(p)
    support, packed, coords, mask, ocean, x, months = load_original()
    for field in ['source', 'mask']:
        if sha(ROOT / support[field]['path']) != support[field]['sha256']:
            raise ValueError('SOURCE_HASH_MISMATCH')
    previous_lock = json.loads((PREV / 'execution_lock.json').read_text())
    rows = json.loads((PREV / 'cell_index.json').read_text())['cells']
    keys = previous_lock['key_ids']
    windows = previous_lock['spectrum_windows']
    remainder = previous_lock['spectrum_remainders'][0]
    if len(rows) != 80 or {(r['method'], r['key_id']) for r in rows} != {(m,k) for m in METHODS for k in keys}:
        raise ValueError('INCOMPLETE_WATERMARK_PANEL')
    cells = []
    for row in rows:
        if row['status'] != 'ANALYSIS_COMPLETE':
            raise ValueError('INVALID_WATERMARK_CELL')
        partitions = []
        for w in windows:
            wr = next(v for v in row['windows'] if v['block_id'] == w['block_id'])
            partitions.append({**w, 'target_rmse': wr['level1']['rmse'], 'target_provenance': 'v1.43 window Level1'})
        # Read only the immutable candidate's remainder; no metric evaluation.
        a, b = remainder['start_index'], remainder['end_index'] + 1
        path = ROOT / row['artifact']
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as z:
                raw = z['sst'][a:b].copy()
            raw = raw.astype(np.float64) * .01
        else:
            with netCDF4.Dataset(path) as ds:
                ds.set_auto_maskandscale(False)
                raw = np.asarray(ds['sst'][a:b], dtype=np.float64)
        y = raw.reshape(b-a, -1)[:, ocean].T
        rem_rmse = rms(y-x[:, a:b])
        partitions.append({**remainder, 'target_rmse': rem_rmse, 'target_provenance': 'immutable v1.42 remainder SST; match only, spectrum remains N/A'})
        partitions.sort(key=lambda w: w['start_index'])
        time_coverage = [i for p in partitions for i in range(p['start_index'], p['end_index']+1)]
        if time_coverage != list(range(1670)):
            raise ValueError('PARTITION_COVERAGE_MISMATCH')
        target = row['full']['level1']['rmse']
        if not match(target, np.sqrt(sum(p['weeks'] * p['target_rmse']**2 for p in partitions)/1670))['pass']:
            raise ValueError('WINDOW_GLOBAL_TARGET_CONFLICT')
        cells.append({'method':row['method'], 'key_id':row['key_id'], 'key_position':keys.index(row['key_id']),
                      'watermark_artifact':row['artifact'], 'watermark_artifact_sha256':before[row['artifact']],
                      'global_target_rmse':target, 'partitions':partitions})
    cells.sort(key=lambda c:(METHODS.index(c['method']), c['key_position']))
    OUT.mkdir(parents=True)
    lock = {'version':'1.44', 'status':'LOCKED_BEFORE_CONTROL_GENERATION', 'locked_at_utc':now(),
        'authorized_scope':'Observed per-method/key Level1 RMSE MatchedNoise extension; conditional on fixed v1.42 candidates',
        'support_manifest':str(SUPPORT.relative_to(ROOT)), 'support_manifest_sha256':sha(SUPPORT),
        'original_source':support['source'], 'mask':support['mask'], 'key_ids':keys, 'methods':METHODS,
        'noise':{'root_seed':NOISE_SEED, 'bit_generator':'PCG64',
            'seed_sequence_entropy':'[202610020144, zero-based frozen key position, global partition start index]',
            'distribution':'N(0,1) conditional on abs(z)<=6; rejection sampling; fixed stream, no seed retry',
            'ordering':'time-major then ascending locked ocean flat PK inside each partition',
            'shared_directions':'same key/partition random direction across all methods (common random numbers)',
            'normalization':'epsilon = target_RMSE * z / sqrt(mean(z^2)), once per frozen partition; no demeaning',
            'zero_target':'exactly zero perturbation, no random draw',
            'representation':'physical float64 degC, no packing/rounding/clipping',
            'range':'[-5,40] degC; fail cell on violation; no corrective adjustment',
            'statistical_note':'normalized finite vectors are dependent and are not claimed to be strict IID Gaussian'},
        'matching':{'global':True,'existing_52_week_windows':True,'six_week_remainder_for_energy_balance':True,
            'absolute_tolerance_degC':ABS_TOL,'relative_tolerance':REL_TOL,'criterion':'both tolerances; zero target requires actual zero',
            'no_post_hoc_adjustment':True,'MAE_bias_max_histogram_not_matched':True},
        'statistics':{'bootstrap_seed':metric.SEED,'resamples':metric.RESAMPLES,
            'full_support':'paired key clusters; one locked spatial/energy support unit',
            'temporal':'paired keys x split-stratified whole 52-week windows; same v1.43 draws and equal window weights',
            'contrast':'endpoint(W,Original) minus endpoint(Noise,Original); negative distance contrast means less change under W',
            'ST-Mark':'20 independent control streams conditional on ONE fixed watermark artifact; no independent watermark key replication',
            'inference':'descriptive paired 95% percentile bootstrap CIs; no new significance test or superiority/equivalence threshold',
            'multiplicity':'no confirmatory p-values; frozen Holm/BH rules remain applicable to future confirmatory contrasts',
            'claim_boundary':'closes observed-RMSE candidate-versus-noise control gap; does not establish development-frozen cross-method RMSE strata'},
        'metric_entry':'scripts.run_rq2_representation_v1_43:full_metrics, window_metrics, bootstrap_full, bootstrap_temporal',
        'metric_code_sha256':sha(ROOT/'scripts/run_rq2_representation_v1_43.py'),
        'secondary_includes':['CPQR100 overlap/Jaccard','histogram TV','calendar-month climatology','unchanged v1.43 CEV/ACF diagnostics'],
        'scheduled_cells':80,'spectrum_windows':windows,'remainder':remainder,'cells':cells,
        'resource_plan':{'workers':WORKERS,'blas_threads_per_worker':8,'expected_runtime_minutes':[15,60],
                         'expected_storage_GiB':70,'hard_timeout_seconds':14400},
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'netCDF4':netCDF4.__version__},
        'protected_input_hashes':before, 'reembedding':False,'RQ3':False,'RQ4':False,'LSTM':False,'test_read':False}
    dump(OUT/'control_design_lock.json',lock)
    (OUT/'control_design_lock.sha256').write_text(sha(OUT/'control_design_lock.json')+'\n')
    print('LOCKED', len(cells), 'controls;', len(before), 'protected inputs; SHA256', sha(OUT/'control_design_lock.json'), flush=True)


def checked_lock():
    path = OUT/'control_design_lock.json'
    expected = (OUT/'control_design_lock.sha256').read_text().strip()
    if sha(path) != expected:
        raise ValueError('CONTROL_LOCK_CHANGED')
    lock = json.loads(path.read_text())
    for p in [str(Path(__file__).relative_to(ROOT)), 'scripts/run_rq2_representation_v1_43.py',
              'scripts/run_rq2_representation_v1_40.py', 'SciWaterBench/owb/metrics.py',
              'downstream/sdeim_python/src/sdeim/sensors.py']:
        if sha(ROOT/p) != lock['protected_input_hashes'][p]:
            raise ValueError('LOCKED_CODE_CHANGED: '+p)
    return lock


def initialize_worker():
    lock = checked_lock()
    support, packed, coords, mask, ocean, x, months = load_original()
    raw = json.loads((PREV/'original_fit.json').read_text())
    ref = {'u':np.load(PREV/'original_basis_300.npy', mmap_mode='r'), 's':np.asarray(raw['singular_values']),
           'cev':np.asarray(raw['cev']), 'mean':x.mean(axis=1)}
    sensors = np.load(PREV/'original_cpqr_100.npy')
    # Cache only Original spectra already computed in v1.43.
    previous = json.loads((PREV/'cell_index.json').read_text())['cells'][0]
    spectra = {w['block_id']:np.asarray(w['normalized_spectrum_original']) for w in previous['windows']}
    G.update(lock=lock, packed=packed, coords=coords, mask=mask, ocean=ocean, x=x, months=months,
             ref=ref, sensors=sensors, spectra=spectra)
    sys.setprofile(metric.frozen.guard)


def serialize_control(path, y):
    coords, mask, ocean, packed = G['coords'], G['mask'], G['ocean'], G['packed']
    grid = packed.astype(np.float64)*.01
    grid.reshape(1670,-1)[:,ocean] = y.T
    tmp = path.with_suffix('.nc.partial')
    with netCDF4.Dataset(tmp, 'w', format='NETCDF4') as ds:
        for n, size in [('time',1670),('lat',180),('lon',360),('ocean',44219)]:
            ds.createDimension(n,size)
        for n, arr in coords.items():
            dim = n.removesuffix('_index')
            ds.createVariable(n, arr.dtype, (dim,))[:] = arr
        ds['time'].units = 'days since 1800-1-1 00:00:00'
        ds.createVariable('mask', mask.dtype, ('lat','lon'))[:] = mask
        ds.createVariable('ocean_pk_indices','i8',('ocean',))[:] = ocean
        v = ds.createVariable('sst','f8',('time','lat','lon'),fill_value=False)
        v.units = 'degree_Celsius'
        v[:] = grid
        ds.control_design_sha256 = (OUT/'control_design_lock.sha256').read_text().strip()
        ds.role = 'MatchedNoise control; no payload or ownership detector'
    tmp.replace(path)
    del grid
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        mapping = {n:bool(np.array_equal(ds[n][:],v)) for n,v in coords.items()}
        mapping['mask'] = bool(np.array_equal(ds['mask'][:],mask))
        mapping['ocean_pk_indices'] = bool(np.array_equal(ds['ocean_pk_indices'][:],ocean))
        raw = np.asarray(ds['sst'][:],dtype=np.float64)
    original = packed.astype(np.float64)*.01
    valid = np.broadcast_to(mask[None]==1,raw.shape)&(packed!=32767)
    immutable_changed = int(np.count_nonzero(raw[~valid]!=original[~valid]))
    modified_count = int(np.count_nonzero(raw[valid]!=original[valid]))
    readback = raw.reshape(1670,-1)[:,ocean].T.copy()
    bitwise_equal = bool(np.array_equal(readback.view(np.uint64),y.view(np.uint64)))
    report = {'mapping_equalities':mapping, 'land_or_invalid_modification_count':immutable_changed,
              'valid_sst_modified_count':modified_count,'float64_exact_readback':bitwise_equal,
              'in_valid_range':bool(np.isfinite(readback).all() and np.all((readback>=-5)&(readback<=40))),
              'artifact_sha256':sha(path)}
    report['pass'] = all(mapping.values()) and immutable_changed==0 and bitwise_equal and report['in_valid_range']
    if not report['pass']:
        raise ValueError('CONTROL_SERIALIZATION_VALIDATION_FAILED: '+json.dumps(report))
    return readback, report


def run_cell(cell):
    started = time.time()
    method, key = cell['method'], cell['key_id']
    folder = OUT/'controls'/method/key
    folder.mkdir(parents=True,exist_ok=False)
    base = {'method':method,'key_id':key,'watermark_artifact':cell['watermark_artifact'],
            'artifact':str((folder/'control.nc').relative_to(ROOT)), 'control_design_sha256':sha(OUT/'control_design_lock.json')}
    try:
        print(f'START {method} {key} pid={os.getpid()}',flush=True)
        x = G['x']; y = x.copy(); scaling=[]
        for p in cell['partitions']:
            a,b = p['start_index'],p['end_index']+1
            delta, meta = generate_noise((b-a,x.shape[0]),p['target_rmse'],cell['key_position'],a)
            y[:,a:b] += delta.T
            scaling.append({'block_id':p['block_id'],**meta})
        if not np.isfinite(y).all() or np.any((y<-5)|(y>40)):
            raise ValueError('CONTROL_RANGE_REJECTION_NO_REPAIR')
        y, validation = serialize_control(folder/'control.nc',y)
        matches = [{'block_id':p['block_id'],**match(p['target_rmse'],rms(y[:,p['start_index']:p['end_index']+1]-x[:,p['start_index']:p['end_index']+1]))}
                   for p in cell['partitions']]
        global_match = match(cell['global_target_rmse'],rms(y-x))
        if not global_match['pass'] or not all(m['pass'] for m in matches):
            raise ValueError('RMSE_MATCH_FAILED_NO_POST_HOC_ADJUSTMENT')
        dump(folder/'control_metadata.json',{**base,'validation':validation,'global_matching':global_match,
             'partition_matching':matches,'noise_scaling':scaling,'generated_at_utc':now(),
             'scientific_role':'same RMSE random perturbation; MAE/bias/max not matched'})
        print(f'FIT {method} {key}; global RMSE error={global_match["absolute_error"]:.3e}',flush=True)
        fit = metric.pod_fit(y,300)
        full = metric.full_metrics(x,y,G['ref'],fit,G['months'],G['sensors'])
        windows = [metric.window_metrics(x,y,w,G['spectra'][w['block_id']]) for w in G['lock']['spectrum_windows']]
        record = {**base,'status':'ANALYSIS_COMPLETE','full':full,'windows':windows,'validation':validation,
                  'global_matching':global_match,'partition_matching':matches,'noise_scaling':scaling,
                  'runtime_seconds':time.time()-started, 'completed_at_utc':now()}
        dump(folder/'analysis.json',record)
        print(f'DONE {method} {key} {record["runtime_seconds"]:.1f}s',flush=True)
        return {k:record[k] for k in ['method','key_id','artifact','status','runtime_seconds']}
    except Exception as exc:
        record = {**base,'status':'INVALID','reason':type(exc).__name__+': '+str(exc),
                  'traceback':traceback.format_exc(),'runtime_seconds':time.time()-started}
        dump(folder/'analysis.json',record)
        print(f'INVALID {method} {key}: {record["reason"]}',flush=True)
        return record


def execute():
    lock=checked_lock()
    if (OUT/'execution_started.json').exists():
        raise RuntimeError('Refusing automatic retry/resume of control execution')
    for p,h in lock['protected_input_hashes'].items():
        if sha(ROOT/p)!=h:
            raise ValueError('INPUT_CHANGED_SINCE_LOCK: '+p)
    started=time.time()
    dump(OUT/'execution_started.json',{'started_at_utc':now(),'pid':os.getpid(),'workers':WORKERS,
        'hard_timeout_seconds':14400,'control_design_sha256':sha(OUT/'control_design_lock.json'),
        'thread_environment':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}})
    records=[]
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=mp.get_context('spawn'),initializer=initialize_worker) as pool:
        futures={pool.submit(run_cell,c):(c['method'],c['key_id']) for c in lock['cells']}
        for future in as_completed(futures,timeout=14400):
            method,key=futures[future]
            try:
                records.append(future.result())
            except Exception as exc:
                records.append({'method':method,'key_id':key,'status':'INVALID','reason':repr(exc)})
            dump(OUT/'execution_progress.json',{'scheduled':80,'completed':len(records),'records':records,
                 'elapsed_seconds':time.time()-started})
    dump(OUT/'execution_completed.json',{'completed_at_utc':now(),'runtime_seconds':time.time()-started,
        'scheduled':80,'completed':len(records),'invalid':sum(r['status']=='INVALID' for r in records)})
    print('CONTROL EXECUTION FINISHED',len(records),'cells',flush=True)


def contrast_rows(watermarks, controls):
    result=[]
    control_map={(r['method'],r['key_id']):r for r in controls}
    for w in watermarks:
        n=control_map[(w['method'],w['key_id'])]
        if n['status']!='ANALYSIS_COMPLETE':
            result.append({'method':w['method'],'key_id':w['key_id'],'artifact':n['artifact'],'status':'INVALID','reason':n['reason']})
            continue
        def difference(a,b):
            return {k:metric.value(a[k]['value']-b[k]['value']) if a[k]['status']==b[k]['status']=='VALID'
                    else metric.na('PAIRED_ENDPOINT_N/A: '+str(a[k].get('reason') or b[k].get('reason'))) for k in a}
        full={g:difference(w['full'][g],n['full'][g]) for g in ['primary','secondary']}
        windows=[]
        for a,b in zip(w['windows'],n['windows']):
            if a['block_id']!=b['block_id']:
                raise ValueError('PAIRING_WINDOW_MISMATCH')
            windows.append({**a,**{g:difference(a[g],b[g]) for g in ['primary','secondary']}})
        result.append({'method':w['method'],'key_id':w['key_id'],'artifact':n['artifact'],
                       'status':'VALID','full':full,'windows':windows})
    return result


def aggregate(rows,lock,kind):
    stats={}
    for method in METHODS:
        mr=[r for r in rows if r['method']==method];good=[r for r in mr if 'full' in r]
        st={'scheduled_n':20,'valid_n':len(good),'invalid_n':20-len(good),
            'watermark_native_artifacts':1 if method=='ST-Mark' else 20,
            'control_streams':len({r['key_id'] for r in good})}
        for g,target in [('primary','full_primary'),('secondary','full_secondary')]:
            st[target]={}
            if not good:continue
            for endpoint in good[0]['full'][g]:
                v=metric.bootstrap_full(mr,g,endpoint,lock['key_ids'])
                v['ci_scope']='paired key clusters conditional on one full support domain'
                if method=='ST-Mark':
                    v['ci_scope']='control-stream bootstrap conditional on ONE fixed native ST-Mark artifact; no watermark-key replication'
                    v['effective_watermark_n']=1
                st[target][endpoint]=v
        for g,target in [('primary','temporal_primary'),('secondary','temporal_secondary')]:
            st[target]={}
            if not good:continue
            for endpoint in good[0]['windows'][0][g]:
                v=metric.bootstrap_temporal(mr,g,endpoint,lock['key_ids'],lock['spectrum_windows'])
                if method=='ST-Mark':
                    v['ci_scope']='paired control streams x split-stratified 52-week windows conditional on ONE fixed native ST-Mark artifact'
                st[target][endpoint]=v
        stats[method]=st
    return stats


def summarize():
    lock=checked_lock()
    if (OUT/'summary.json').exists():
        raise RuntimeError('Refusing to overwrite summary')
    wm=json.loads((PREV/'cell_index.json').read_text())['cells'];rows=[]
    for c in lock['cells']:
        p=OUT/'controls'/c['method']/c['key_id']/'analysis.json'
        if p.exists():
            rows.append(json.loads(p.read_text()))
        else:
            rows.append({'method':c['method'],'key_id':c['key_id'],'artifact':'MISSING','status':'INVALID','reason':'MISSING_CONTROL_ANALYSIS'})
    contrasts=contrast_rows(wm,rows)
    noise_stats=aggregate(rows,lock,'noise');diff_stats=aggregate(contrasts,lock,'paired_difference')
    matching={}
    for m in METHODS:
        good=[r for r in rows if r['method']==m and r['status']=='ANALYSIS_COMPLETE']
        tests=[r['global_matching'] for r in good];parts=[v for r in good for v in r['partition_matching']]
        matching[m]={'global_pass_n':sum(t['pass'] for t in tests),'scheduled_n':20,
            'partition_pass_n':sum(t['pass'] for t in parts),'partition_scheduled_n':660,
            'max_global_absolute_error':max((t['absolute_error'] for t in tests),default=None),
            'max_partition_absolute_error':max((t['absolute_error'] for t in parts),default=None),
            'max_partition_relative_error':max((t['relative_error'] for t in parts if t['relative_error'] is not None),default=None),
            'target_global_rmse_range':[min(t['target_rmse'] for t in tests),max(t['target_rmse'] for t in tests)] if tests else None,
            'control_global_rmse_range':[min(t['actual_rmse'] for t in tests),max(t['actual_rmse'] for t in tests)] if tests else None,
            'zero_target_partitions':sum(t['target_rmse']==0 for t in parts)}
    before=lock['protected_input_hashes'];after={p:sha(ROOT/p) for p in before}
    changed=[p for p,h in before.items() if after[p]!=h]
    control_hashes={r['artifact']:sha(ROOT/r['artifact']) for r in rows if r['status']=='ANALYSIS_COMPLETE'}
    changed_controls=[r['artifact'] for r in rows if r['status']=='ANALYSIS_COMPLETE' and control_hashes[r['artifact']]!=r['validation']['artifact_sha256']]
    dump(OUT/'input_integrity.json',{'status':'PASS' if not changed and not changed_controls else 'FAIL',
        'tracked_file_count':len(before),'before':before,'after':after,'changed_paths':changed,
        'control_artifact_hashes':control_hashes,'changed_control_paths':changed_controls})
    invalid=[{k:r[k] for k in ['method','key_id','reason']} for r in rows if r['status']!='ANALYSIS_COMPLETE']
    endpoint_na=[{'method':r['method'],'key_id':r['key_id'],'metric':k,'reason':v['reason']}
                 for r in rows if 'full' in r for k,v in r['full']['primary'].items() if v['status']!='VALID']
    complete=not invalid and not endpoint_na and not changed and not changed_controls and all(v['global_pass_n']==20 and v['partition_pass_n']==660 for v in matching.values())
    summary={'status':'MATCHED_NOISE_EXTENSION_COMPLETE' if complete else 'INCOMPLETE',
        'generated_at_utc':now(),'scheduled_controls':80,'valid_controls':80-len(invalid),'invalid_cells':invalid,
        'primary_na_cells':endpoint_na,'control_design_sha256':sha(OUT/'control_design_lock.json'),
        'matching':matching,'noise':noise_stats,'watermark_minus_noise':diff_stats,
        'matched_control_hypothesis_execution_closed':complete,
        'full_original_RQ2_preregistered_design_closed':False,
        'completion_boundary':'Observed per-method/key/window RMSE controls and paired contrasts complete; development-frozen cross-method common-RMSE strata remain absent',
        'remainder_spectrum_na_cells':80,'full_support_blocks':1,'spectrum_blocks':32,
        'inputs_unchanged':not changed,'controls_unchanged_after_generation':not changed_controls,
        'forbidden_stages_executed':[],'test_read':False,'composite_score':False,
        'runtime':json.loads((OUT/'execution_completed.json').read_text())}
    dump(OUT/'summary.json',summary)
    dump(OUT/'control_index.json',{'cells':[{k:r[k] for k in ['method','key_id','artifact','status']} for r in rows]})
    dump(OUT/'paired_contrasts.json',{'definition':'watermark distance minus control distance to same Original','cells':contrasts})
    import csv
    with (OUT/'matching_accuracy.csv').open('w',newline='') as f:
        fields=['method','key_id','unit','target_rmse','actual_rmse','absolute_error','relative_error','pass']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            if 'full' not in r:continue
            writer.writerow({'method':r['method'],'key_id':r['key_id'],'unit':'full_support',**r['global_matching']})
            for v in r['partition_matching']:
                writer.writerow({'method':r['method'],'key_id':r['key_id'],'unit':v['block_id'],**{k:v[k] for k in fields[3:]}})
    with (OUT/'paired_endpoints.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['method','key','unit','group','endpoint','watermark','noise','difference_W_minus_N','status','reason'])
        noise_map={(r['method'],r['key_id']):r for r in rows}
        for w in wm:
            n=noise_map[(w['method'],w['key_id'])]
            if 'full' not in n:
                writer.writerow([w['method'],w['key_id'],'all','all','all','','','','INVALID',n['reason']]);continue
            units=[('full_support',w['full'],n['full'])]+[(a['block_id'],a,b) for a,b in zip(w['windows'],n['windows'])]
            for unit,a,b in units:
                for group in ['primary','secondary']:
                    for k,v in a[group].items():
                        nv=b[group][k];ok=v['status']==nv['status']=='VALID'
                        writer.writerow([w['method'],w['key_id'],unit,group,k,v['value'],nv['value'],v['value']-nv['value'] if ok else '',
                                         'VALID' if ok else 'N/A',v.get('reason') or nv.get('reason')])
            writer.writerow([w['method'],w['key_id'],'development_remainder','primary','spectrum_distance','','','','N/A','INSUFFICIENT_52_WEEK_SPECTRUM_SUPPORT'])
    print('SUMMARY',summary['status'],'protected inputs unchanged:',not changed,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['lock','run','summarize'])
    args=parser.parse_args()
    {'lock':make_lock,'run':execute,'summarize':summarize}[args.phase]()
