"""RQ3 v1.48: 25 fresh independent fits, then Test inference and paired analysis.

Only orchestration is new. Native S-DEIM/LSTM and CommonEvaluator are imported
unchanged. The v1.45 literal 0.01 decode replaces the pilot loader's float32
attribute promotion; no pilot outputs are reused.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import traceback

import netCDF4
import numpy as np
import scipy
import yaml

from .contract import BRANCHES, MODEL_SEEDS, branch_contracts
from .full_statistics import METRICS, draws, paired
from .hashing import sha256_file
from .metrics import CommonEvaluator
from .pilot import _load_sdeim, _load_normalization
from .preflight import _metadata_validation
from .schema import validate_schema

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/rq3_full_v1.48'
TRAIN = ROOT / 'data/processed/oisst_train_original.nc'
TEST = ROOT / 'data/processed/oisst_test_original.nc'
RAW = ROOT / 'data/sst.wkmean.1990-present.nc'
TEST_HASH = '26e1caba3f91d53aa1c83107fdde1194fc2ee0e8ba6d6edb6c575146bfb76b1b'


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class Access:
    """All campaign NetCDF opens route here; Python file opens are audited too."""
    def __init__(self):
        self.stage = 'preflight'
        self.started = time.perf_counter()
        self.events = []
        self.netcdf_reads = []
        self.test_open_events = []
        self.completed = 0

    def event(self, name, **fields):
        row = dict(event=name, stage=self.stage, elapsed_seconds=time.perf_counter()-self.started,
                   utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **fields)
        self.events.append(row)
        dump(OUT/'execution_journal.json', dict(stage=self.stage, completed_training=self.completed,
             events=self.events, netcdf_reads=self.netcdf_reads, test_open_events=self.test_open_events))
        print(json.dumps(row), flush=True)

    def check(self, path):
        path = Path(path).resolve()
        if path == RAW:
            raise PermissionError('RAW_SOURCE_EXCLUDED: contains Test weeks')
        if path == TEST:
            require(self.stage in ('inference', 'integrity') and self.completed == 25,
                    'TEST_READ_BEFORE_ALL_TRAINING')

    def audit(self, name, args):
        if name == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path in (TEST, RAW):
                self.check(path)
                self.test_open_events.append(dict(path=str(path.relative_to(ROOT)), stage=self.stage,
                                                completed_training=self.completed))

    def nc(self, path):
        self.check(path)
        self.netcdf_reads.append(dict(path=str(Path(path).relative_to(ROOT)), stage=self.stage,
                                     completed_training=self.completed))
        return netCDF4.Dataset(path, 'r')


def protected_files(contracts):
    # Method/metric/protocol snapshots do not contain secret key bytes.
    files = set()
    for directory in ('src/watermark', 'SciWaterBench/owb', 'SciWaterBench/baselines_v07',
                      'SciWaterBench/reproduction_phase1', 'downstream/sdeim_python/src/sdeim'):
        files.update((ROOT/directory).rglob('*.py'))
    for directory in ('configs', 'schemas', 'manifests', 'downstream/sdeim_python/configs'):
        files.update(p for p in (ROOT/directory).rglob('*') if p.suffix in ('.yaml', '.json'))
    files.update((ROOT/'docs').glob('*.md'))
    files.update((ROOT/'rq3_campaign_runner').glob('*.py'))
    files.add(TRAIN)
    files.add(ROOT/'data/lsmask.nc')
    files.add(ROOT/'results/rq2_artifact_v1.42/artifact_index.json')
    for c in contracts[1:]:
        files.add(ROOT/c.artifact_rel)
        files.update((ROOT/c.native_side_information_dir_rel).glob('*.json'))
    return sorted(files)


def snapshot(paths):
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}


def preflight(access):
    lock = (ROOT/'docs/RQ3_Execution_Lock_v1.45.md').read_text()
    hashes = re.findall(r'\| `([^`]+)` \| `([a-f0-9]{64})` \|', lock)
    checks = []
    for path, expected in hashes:
        # Only the Appendix has existing repo-relative paths.
        if not (ROOT/path).is_file():
            continue
        actual = sha256_file(ROOT/path)
        checks.append(dict(path=path, expected=expected, actual=actual, match=actual==expected))
    require(len(checks) >= 20 and all(c['match'] for c in checks), 'V145_INPUT_CODE_HASH_MISMATCH')
    support = read(ROOT/'manifests/rq2_representation_support_v1.41.json')
    index = read(ROOT/'results/rq2_artifact_v1.42/artifact_index.json')
    require(support['source']['time_index_range'] == [0,1669], 'SUPPORT_RANGE')
    require(sha256_file(TRAIN)==support['source']['sha256'], 'TRAIN_HASH')
    require(sha256_file(ROOT/'data/lsmask.nc')==support['mask']['sha256'], 'MASK_HASH')
    with access.nc(ROOT/'data/lsmask.nc') as nc:
        mask = np.asarray(nc['mask'][0])
        lat, lon = np.asarray(nc['lat'][:]), np.asarray(nc['lon'][:])
    require(mask.shape==(180,360) and set(np.unique(mask))=={0,1}, 'MASK_DOMAIN')
    pk = np.flatnonzero(mask.ravel(order='C')==1).astype('<i8')
    require(len(pk)==44219 and array_hash(pk)==support['primary_key']['spatial_ocean_pk_sha256_int64_le'], 'PK_HASH')
    require(np.array_equal(lat,np.arange(89.5,-90,-1)) and np.array_equal(lon,np.arange(.5,360,1)), 'COORDINATES')
    contracts = branch_contracts(index)
    details = []
    for c in contracts[1:]:
        cell = next(v for v in index['cells'] if v['method']==c.name and v['key_id']=='embed_001')
        detail = _metadata_validation(ROOT,c,cell,mask)
        require(detail['status']=='PASS' and detail['artifact_sha256_actual']==cell['validation']['artifact_sha256'], 'ARTIFACT_CONTRACT:'+c.name)
        for filename, hashkey in [('native_side_information.json','native_side_information_sha256'),
                                  ('benchmark_wrapper_metadata.json','benchmark_wrapper_sha256')]:
            require(sha256_file(ROOT/c.native_side_information_dir_rel/filename)==cell['validation'][hashkey], 'SIDECAR_HASH')
        details.append(detail)
    baseline = yaml.safe_load((ROOT/'downstream/sdeim_python/configs/baseline.yaml').read_text())
    ab = yaml.safe_load((ROOT/'downstream/sdeim_python/configs/ab.yaml').read_text())
    require(ab['seeds']==list(MODEL_SEEDS), 'SEED_CONTRACT')
    config = dict(baseline['lstm'])
    for key in ('hidden_size','epochs','learning_rate','drop_period','drop_factor','weight_decay','std_ddof','torch_threads'):
        require(config[key]==ab['lstm'][key], 'CONFIG_DISAGREEMENT:'+key)
    dump(OUT/'preflight.json', dict(status='PASS', lock_hash_checks=checks, artifacts=details,
         support_sha256=sha256_file(ROOT/'manifests/rq2_representation_support_v1.41.json'),
         ocean_pk_sha256=array_hash(pk), raw_source='EXCLUDED_CONTAINS_TEST', test_read=False))
    return contracts, pk, (lat,lon), config


def load_matrix(path, pk, coords, access, weeks):
    """Only locked physical domain: packed int16 -> float64 * literal 0.01."""
    path = Path(path)
    out = np.empty((len(pk),weeks), dtype=np.float64)
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as d:
            require(d['sst'].shape==(weeks,180,360) and d['sst'].dtype==np.dtype('int16'), 'NPZ_PACKING')
            raw = d['sst'].reshape(weeks,-1)[:,pk]
            require(np.all((raw>=-500)&(raw<=4000)), 'PACKED_RANGE')
            out[:]=raw.T.astype(np.float64)*0.01
        return out
    with access.nc(path) as nc:
        require(np.array_equal(nc['lat'][:],coords[0]) and np.array_equal(nc['lon'][:],coords[1]), 'LAT_LON_PK')
        var = nc['sst']
        var.set_auto_maskandscale(False)
        require(var.shape==(weeks,180,360) and var.dimensions==('time','lat','lon'), 'SHAPE_ORDER')
        times = np.asarray(nc['time'][:])
        require(np.all(np.diff(times)==7), 'NONWEEKLY_TIME')
        dates = netCDF4.num2date(times,nc['time'].units,calendar=getattr(nc['time'],'calendar','standard'))
        expected = ('2022-01-02','2023-01-29') if weeks==57 else ('1989-12-31','2021-12-26')
        require((dates[0].strftime('%Y-%m-%d'),dates[-1].strftime('%Y-%m-%d'))==expected, 'DATE_BOUNDARY')
        packed = np.issubdtype(var.dtype,np.integer)
        if packed:
            require(var.dtype==np.dtype('int16') and np.isclose(float(var.scale_factor),.01,rtol=1e-7,atol=0)
                    and float(var.add_offset)==0 and int(var.missing_value)==32767, 'NETCDF_PACKING')
        else:
            require(var.dtype==np.dtype('float64') and not hasattr(var,'scale_factor'), 'PHYSICAL_PACKING')
        for tindex in range(weeks):
            values = np.asarray(var[tindex]).ravel(order='C')[pk]
            if packed:
                require(np.all((values>=-500)&(values<=4000)), 'PACKED_RANGE')
            out[:,tindex] = values.astype(np.float64)*(.01 if packed else 1.)
    require(np.isfinite(out).all() and out.min()>=-5 and out.max()<=40, 'INVALID_SST')
    return out


def fit_one(contract, seed, pk, coords, native, config, access):
    started = time.perf_counter()
    directory = OUT/'fits'/contract.name/('seed_'+str(seed))
    directory.mkdir(parents=True, exist_ok=False)
    path = TRAIN if contract.name=='Original' else ROOT/contract.artifact_rel
    x = load_matrix(path,pk,coords,access,1670)
    mean = x.mean(axis=1,dtype=np.float64)
    anomaly = x-mean[:,None]
    del x
    native['set_deterministic'](seed)
    pod_started = time.perf_counter()
    phi_view,s,explained,cev = native['exact_pod'](anomaly,300)
    phi = phi_view.copy()
    del phi_view
    tolerance = np.finfo(np.float64).eps*max(anomaly.shape)*s[0]
    for rank in (100,300):
        require(s[rank-1]>tolerance and s[rank-1]-s[rank]>tolerance,'NUMERICAL_SUPPORT_INVALID')
    sensors = native['cpqr_sensors'](phi,100)
    b,bplus,z = native['build_kernel'](phi,sensors)
    diagnostic = dict(B_rank=int(np.linalg.matrix_rank(b)), Z_shape=list(z.shape),
        phi_error=native['orthonormality_error'](phi),
        z_error=float(np.linalg.norm(z.T@z-np.eye(200),ord=2)),
        bz_error=float(np.linalg.norm(b@z,ord=2)), rank_tolerance=float(tolerance),
        sigma_100=float(s[99]),sigma_300=float(s[299]))
    require(diagnostic['B_rank']==100 and z.shape==(300,200), 'KERNEL_RANK')
    require(all(diagnostic[k]<=1e-10 for k in ('phi_error','z_error','bz_error')), 'KERNEL_ORTHOGONALITY')
    target = native['optimal_coordinates'](phi,z,anomaly)
    inputs = anomaly[sensors]
    require(np.isfinite(target).all() and np.isfinite(inputs).all(),'NONFINITE_NORMALIZATION_INPUT')
    innorm = native['fit_normalization'](inputs,ddof=1)
    outnorm = native['fit_normalization'](target,ddof=1)
    nx = native['normalize'](inputs,innorm)
    ny = native['normalize'](target,outnorm)
    del target,inputs,anomaly
    fit_seconds = time.perf_counter()-pod_started
    access.event('training_started',branch=contract.name,seed=seed)
    train_started = time.perf_counter()
    native['set_deterministic'](seed)
    model,losses,lrs = native['train_lstm_sequence'](nx,ny,
        hidden_size=config['hidden_size'],epochs=config['epochs'],
        learning_rate=config['learning_rate'],drop_period=config['drop_period'],
        drop_factor=config['drop_factor'],weight_decay=config['weight_decay'],
        seed=seed,threads=config['torch_threads'],verbose_every=100)
    training_seconds = time.perf_counter()-train_started
    require(len(losses)==300 and np.isfinite(losses).all(),'INVALID_EPOCH_HISTORY')
    require(all(native['torch'].isfinite(p).all().item() for p in model.parameters()),'NONFINITE_MODEL')
    for name,arr in dict(mean=mean,phi_rank300=phi,sensors=sensors,b=b,b_plus=bplus,z=z,
                         sensor_ocean_flat_indices=pk[sensors],burn_in_inputs_normalized=nx[:,-50:]).items():
        np.save(directory/(name+'.npy'),arr)
    np.savez(directory/'normalization.npz',input_mean=innorm.mean,input_std=innorm.std,
        input_replaced_std_count=innorm.replaced_std_count,target_mean=outnorm.mean,target_std=outnorm.std,
        target_replaced_std_count=outnorm.replaced_std_count)
    np.savez(directory/'pod_spectrum.npz',singular_values=s,explained=explained,cumulative_explained=cev)
    native['torch'].save(dict(epoch=300,seed=seed,branch=contract.name,model_state_dict=model.state_dict()),
                         directory/'checkpoint_epoch_300.pt')
    dump(directory/'training_history.json',dict(epoch_count=300,losses=losses,learning_rates=lrs))
    artifacts = {p.name:sha256_file(p) for p in directory.iterdir()}
    result = dict(branch=contract.name,seed=seed,status='PASS',key_id='embed_001' if contract.name!='Original' else None,
        independent_fit=True,cross_branch_reuse=False,pilot_checkpoint_reused=False,diagnostics=diagnostic,
        directory=str(directory.relative_to(ROOT)),source_path=str(path.relative_to(ROOT)),
        source_sha256=sha256_file(path),output_hashes=artifacts,checkpoint_epoch=300,epochs=300,
        normalization_replaced_std=dict(input=innorm.replaced_std_count,target=outnorm.replaced_std_count),
        final_loss=float(losses[-1]),fit_seconds=fit_seconds,training_seconds=training_seconds,
        total_seconds=time.perf_counter()-started,test_read=False)
    dump(directory/'fit_summary.json',result)
    del model, nx, ny, phi,b,bplus,z
    gc.collect()
    return result


def infer_one(fit,truth,original,native,evaluator,schema,pk):
    started = time.perf_counter()
    directory = ROOT/fit['directory']
    for filename,expected in fit['output_hashes'].items():
        require(sha256_file(directory/filename)==expected,'FIT_HASH:'+filename)
    model = native['KernelLSTM'](100,300,200).to('cpu')
    checkpoint = native['torch'].load(directory/'checkpoint_epoch_300.pt',map_location='cpu',weights_only=True)
    require(checkpoint['epoch']==300 and checkpoint['seed']==fit['seed'] and checkpoint['branch']==fit['branch'],'CHECKPOINT_ID')
    model.load_state_dict(checkpoint['model_state_dict'])
    mean,phi,sensors,bplus,z,burn = [np.load(directory/(name+'.npy')) for name in
        ('mean','phi_rank300','sensors','b_plus','z','burn_in_inputs_normalized')]
    innorm,outnorm = _load_normalization(ROOT,directory/'normalization.npz')
    obs = truth[sensors]-mean[sensors,None]
    xi = native['denormalize'](native['predict_with_burn_in'](model,burn,native['normalize'](obs,innorm)),outnorm)
    prediction = mean[:,None]+native['sdeim'](phi,bplus,z,obs,xi)
    require(prediction.shape==(44219,57) and np.isfinite(prediction).all(),'INVALID_PREDICTION')
    dest = OUT/'predictions'/fit['branch']/('seed_'+str(fit['seed']))
    dest.mkdir(parents=True,exist_ok=False)
    np.save(dest/'prediction_physical.npy',prediction)
    metric = evaluator.evaluate(prediction,truth,original)
    errors = validate_schema(metric,schema)
    require(not errors,'METRIC_SCHEMA:'+str(errors))
    stats = metric['weekly_sufficient_statistics']
    require(all(np.asarray(values).shape==(57,) and np.isfinite(values).all() for values in stats.values()),'WEEKLY_SCHEMA')
    extra = dict(within_1c_count=np.sum(np.abs(prediction-truth)<=1.,axis=0).tolist(),
                 within_1c_ratio=float(np.mean(np.abs(prediction-truth)<=1.)),
                 raw_norm_clamped_weeks=np.flatnonzero(np.asarray(stats['raw_reference_denominator'])<=metric['reference']['epsilon_ref']).tolist())
    record = dict(branch=fit['branch'],seed=fit['seed'],key_id=fit['key_id'],workflow='LSTM-S-DEIM',
        status='PASS',prediction_shape=list(prediction.shape),metrics=metric,additional_diagnostics=extra,
        prediction_sha256=sha256_file(dest/'prediction_physical.npy'),metric_schema='PASS',
        checkpoint_sha256=fit['output_hashes']['checkpoint_epoch_300.pt'],
        ocean_pk_sha256=array_hash(pk),test_global_indices=[1670,1726],
        inference_seconds=time.perf_counter()-started)
    dump(dest/'metrics.json',record)
    # Frozen linear/oracle diagnostics are computed once per branch, never as seed replicates.
    if fit['seed']==0:
        from sdeim.reconstruct import best_fit, qdeim, optimal_sdeim
        anomaly = truth-mean[:,None]
        refs = {}
        for label,values in [('Q-DEIM',qdeim(phi,bplus,obs)),
                             ('Optimal-S-DEIM-oracle',optimal_sdeim(phi,bplus,z,obs,anomaly)),
                             ('POD-best-fit-oracle',best_fit(phi,anomaly))]:
            refs[label] = evaluator.evaluate(values+mean[:,None],truth,original)
        dump(OUT/'linear_diagnostics'/(fit['branch']+'.json'),dict(branch=fit['branch'],
             deterministic_repetitions=1,oracle_is_not_deployable=True,metrics=refs))
    del model,prediction,phi,bplus,z
    gc.collect()
    return record


def statistics(records):
    panel = {(r['branch'],r['seed']):r for r in records}
    seed_positions,starts,weeks = draws()
    np.savez(OUT/'bootstrap_draws.npz',seed_positions=seed_positions,temporal_starts=starts,temporal_weeks=weeks)
    original = [panel['Original',s]['metrics'] for s in MODEL_SEEDS]
    result = {}
    delta_rows = []
    for method in BRANCHES[1:]:
        wm = [panel[method,s]['metrics'] for s in MODEL_SEEDS]
        for o,w in zip(original,wm):
            require(o['reference']==w['reference'] and o['weekly_sufficient_statistics']['reference_denominator']==
                    w['weekly_sufficient_statistics']['reference_denominator'],'COMMON_DENOMINATOR')
        result[method]=paired(original,wm,seed_positions,weeks)
        for seed,o,w in zip(MODEL_SEEDS,original,wm):
            delta_rows.append(dict(method=method,seed=seed,key_id='embed_001',
                **{name:w[name]-o[name] for name in METRICS},
                weekly_RE_delta=(np.asarray(w['weekly_sufficient_statistics']['relative_error'])-
                                 np.asarray(o['weekly_sufficient_statistics']['relative_error'])).tolist()))
    dump(OUT/'paired_deltas.json',delta_rows)
    dump(OUT/'paired_statistics.json',dict(methods=result,protocol=dict(
        n=5,paired_seed_t_df=4,ci=.95,resamples=10000,seed_rng='PCG64(20260929)',
        temporal_rng='PCG64(20260930)',block_length=4,starts_inclusive=[0,53],blocks_per_draw=15,retained_weeks=57,
        temporal_scope='Fixed seeds; per-seed and mean across five paired seeds; not combined with seed CI',
        same_draws_all_methods=True,multiplicity='Pointwise descriptive CIs; no p-values or equivalence claims'),
        bootstrap_draws_sha256=sha256_file(OUT/'bootstrap_draws.npz')))
    with (OUT/'paired_summary.csv').open('w',newline='') as handle:
        columns=['method','metric','n','original_mean','watermarked_mean','mean_delta','t_ci_lower','t_ci_upper',
                 'seed_bootstrap_lower','seed_bootstrap_upper','temporal_lower','temporal_upper']
        writer=csv.DictWriter(handle,fieldnames=columns); writer.writeheader()
        for method,metrics in result.items():
            for name,m in metrics.items():
                writer.writerow(dict(method=method,metric=name,n=m['complete_pairs'],
                    original_mean=m['original_mean'],watermarked_mean=m['watermarked_mean'],mean_delta=m['mean_delta'],
                    t_ci_lower=m['paired_seed_t_ci95'][0],t_ci_upper=m['paired_seed_t_ci95'][1],
                    seed_bootstrap_lower=m['seed_bootstrap_percentile_ci95'][0],seed_bootstrap_upper=m['seed_bootstrap_percentile_ci95'][1],
                    temporal_lower=m['temporal_moving_block_ci95_fixed_five_seed_mean'][0],
                    temporal_upper=m['temporal_moving_block_ci95_fixed_five_seed_mean'][1]))
    return result


def run():
    OUT.mkdir(parents=True,exist_ok=False)
    access=Access()
    sys.addaudithook(access.audit)
    fits=[]; records=[]
    try:
        access.event('preflight_started')
        contracts,pk,coords,config=preflight(access)
        paths=protected_files(contracts)
        before=snapshot(paths)
        dump(OUT/'input_hashes_before.json',before)
        native=_load_sdeim(ROOT)
        native['torch'].set_num_threads(32)
        dump(OUT/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
            torch=native['torch'].__version__,device='cpu',torch_threads=native['torch'].get_num_threads(),
            platform=platform.platform(),executable=sys.executable,
            numerical_backend_env={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            command='downstream/sdeim_python/.venv/bin/python -u -m rq3_campaign_runner.full'))
        schedule=[dict(branch=c.name,seed=s,key='embed_001' if c.name!='Original' else None) for c in contracts for s in MODEL_SEEDS]
        dump(OUT/'execution_lock.json',dict(protocol_sha256=sha256_file(ROOT/'docs/RQ3_Execution_Lock_v1.45.md'),
            config=config,schedule=schedule,expected_training_fits=25,expected_paired_contrasts=20,
            independent_pod_per_fit=True,decode='float64 * literal 0.01 + 0 for packed int16; physical float64 unchanged',
            pilot_outputs_reused=False,common_evaluator_sha256=sha256_file(ROOT/'rq3_campaign_runner/metrics.py'),
            test_policy='All 25 fits complete before any Test read/hash',
            statistics=dict(resamples=10000,seed_bootstrap_seed=20260929,temporal_seed=20260930,block=4)))
        access.stage='training'
        for c in contracts:
            for seed in MODEL_SEEDS:
                access.event('independent_fit_started',branch=c.name,seed=seed)
                try:
                    fit=fit_one(c,seed,pk,coords,native,config,access)
                    fits.append(fit); access.completed+=1
                    access.event('fit_complete',branch=c.name,seed=seed,seconds=fit['total_seconds'])
                except Exception as exc:
                    fits.append(dict(branch=c.name,seed=seed,status='FAIL',reason=repr(exc),traceback=traceback.format_exc()))
                    access.event('fit_failed',branch=c.name,seed=seed,reason=repr(exc))
                dump(OUT/'training_summary.json',dict(scheduled=25,completed=access.completed,fits=fits))
        require(access.completed==25,'INCOMPLETE_TRAINING_PANEL: Test inference blocked')
        access.event('all_training_complete')
        # Reference data is loaded from Original Train; it cannot leak into a WM trainer.
        original=load_matrix(TRAIN,pk,coords,access,1670)
        access.stage='inference'
        access.event('inference_stage_entered')
        require(sha256_file(TEST)==TEST_HASH,'TEST_HASH')
        truth=load_matrix(TEST,pk,coords,access,57)
        access.event('test_loaded',shape=list(truth.shape),sha256=TEST_HASH)
        evaluator=CommonEvaluator()
        schema=read(ROOT/'schemas/rq3_metrics_output_v1.46.json')
        for fit in fits:
            try:
                record=infer_one(fit,truth,original,native,evaluator,schema,pk)
                records.append(record)
                access.event('inference_complete',branch=fit['branch'],seed=fit['seed'])
            except Exception as exc:
                records.append(dict(branch=fit['branch'],seed=fit['seed'],status='FAIL',reason=repr(exc),traceback=traceback.format_exc()))
                access.event('inference_failed',branch=fit['branch'],seed=fit['seed'],reason=repr(exc))
            dump(OUT/'inference_summary.json',dict(scheduled=25,records=records))
        require(all(r['status']=='PASS' for r in records),'INVALID_INFERENCE_PANEL')
        with (OUT/'metrics_per_seed.jsonl').open('w') as handle:
            for row in records:
                handle.write(json.dumps(row,allow_nan=False)+'\n')
        access.stage='statistics'
        statistics(records)
        access.stage='integrity'
        after=snapshot(paths)
        dump(OUT/'input_hashes_after.json',after)
        changed=[p for p in before if before[p]!=after.get(p)]
        require(sha256_file(TEST)==TEST_HASH,'TEST_MUTATED')
        checkpoint_validation=[]
        for fit in fits:
            directory=ROOT/fit['directory']
            for name,h in fit['output_hashes'].items():
                require(sha256_file(directory/name)==h,'FIT_OUTPUT_MUTATED')
            checkpoint_validation.append(dict(branch=fit['branch'],seed=fit['seed'],status='PASS'))
        integrity=dict(status='PASS' if not changed else 'FAIL',protected_files=len(before),
            changed_paths=changed,test_hash_before=TEST_HASH,test_hash_after=sha256_file(TEST),
            checkpoint_validation=checkpoint_validation)
        dump(OUT/'input_integrity.json',integrity)
        require(not changed,'PROTECTED_INPUT_MUTATED')
        access.stage='complete'
        access.event('campaign_complete')
        summary=dict(status='RQ3_PRIMARY_EXECUTION_COMPLETE',training_completed=25,scheduled_training=25,
            complete_pairs=20,pairs_per_method=5,predictions=25,prediction_shape=[44219,57],
            invalid_cells=[],na_cells=[],artifact_integrity='PASS',test_before_training_complete=False,
            train_seconds=sum(r['training_seconds'] for r in fits),
            fit_seconds=sum(r['total_seconds'] for r in fits),
            inference_seconds=sum(r['inference_seconds'] for r in records),
            wall_seconds=time.perf_counter()-access.started,
            primary_RQ3_complete=True,full_key_association_executed=False,utility_pass_declared=False,
            claim='representative downstream scientific workflow only',
            storage_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()))
        dump(OUT/'summary.json',summary)
        print(json.dumps(summary),flush=True)
        return 0
    except Exception as exc:
        access.event('campaign_failed',reason=repr(exc))
        dump(OUT/'summary.json',dict(status='INCOMPLETE',scheduled_training=25,training_completed=access.completed,
            primary_RQ3_complete=False,reason=repr(exc),traceback=traceback.format_exc(),fits=fits,
            invalid_cells=[r for r in fits+records if r.get('status')=='FAIL']))
        raise


if __name__=='__main__':
    raise SystemExit(run())
