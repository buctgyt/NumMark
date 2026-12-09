"""Public WeatherBench2 ERA5 numerical-grid subset and frozen next-6h baseline.

No image conversion, no synthetic fallback, no overlapping input/target windows.
Run with the project Python; download decoding uses an isolated numcodecs install.
"""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, sys, time, urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/scientific_expansion_v3/era5'
DERIVED = ROOT / 'data/derived/scientific_expansion_v3/D18'
OUT = ROOT / 'results/rp1_scientific_expansion_v3/era5'
BASE = 'https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr'
VARIABLES = ['2m_temperature', 'surface_pressure', '10m_u_component_of_wind', '10m_v_component_of_wind', 'mean_sea_level_pressure']
PHASES = {'train': 0, 'development': 1, 'calibration': 2, 'validation': 3}
START, END = '2014-01-01', '2019-01-01'
# Chosen before any task scoring: a continuous 4 x 4 Western Europe grid.
LON_INDICES, LAT_INDICES = np.arange(0, 4), np.arange(22, 26)

def clean(obj):
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    return obj

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2) + '\n')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def fetch(rel):
    path = RAW / 'zarr' / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(BASE + '/' + rel, timeout=90).read()
                temp = path.with_name(path.name + '.download')
                temp.write_bytes(data); temp.replace(path)
                break
            except Exception:
                if attempt == 4: raise
                time.sleep(1 + attempt)
    return path

def decode(rel, description):
    sys.path.insert(0, str(ROOT / 'artifacts/benchmark_stage3_tmp/era5_decode_deps'))
    import numcodecs
    data = fetch(rel).read_bytes()
    compressor = description['compressor']
    if compressor: data = numcodecs.get_codec(compressor).decode(data)
    return np.frombuffer(data, dtype=description['dtype']).reshape(description['chunks'], order=description['order'])

def download():
    metadata = json.loads(fetch('.zmetadata').read_text())['metadata']
    license_url = 'https://storage.googleapis.com/weatherbench2/datasets/era5/LICENSE'
    if not (RAW / 'LICENSE').exists():
        (RAW / 'LICENSE').write_bytes(urllib.request.urlopen(license_url, timeout=60).read())
    epoch = np.datetime64('1959-01-01T00', 'h')
    start = int((np.datetime64(START, 'h') - epoch) / np.timedelta64(6, 'h'))
    end = int((np.datetime64(END, 'h') - epoch) / np.timedelta64(6, 'h'))
    tasks = [f'{v}/{i}.0.0' for v in VARIABLES for i in range(start // 100, (end - 1) // 100 + 1)]
    tasks += ['latitude/0', 'longitude/0']
    time_chunk = metadata['time/.zarray']['chunks'][0]
    tasks += [f'time/{i}' for i in range(start // time_chunk, (end - 1) // time_chunk + 1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for n, _ in enumerate(pool.map(fetch, tasks)):
            if n % 50 == 0: print('downloaded', n + 1, '/', len(tasks), flush=True)
    latitude = decode('latitude/0', metadata['latitude/.zarray'])[:32]
    longitude = decode('longitude/0', metadata['longitude/.zarray'])[:64]
    values = []
    for v in VARIABLES:
        desc = metadata[v + '/.zarray']
        assert metadata[v + '/.zattrs']['_ARRAY_DIMENSIONS'] == ['time', 'longitude', 'latitude']
        chunks = [decode(f'{v}/{i}.0.0', desc)[:, LON_INDICES][:, :, LAT_INDICES] for i in range(start // 100, (end - 1) // 100 + 1)]
        values.append(np.concatenate(chunks)[start % 100:start % 100 + end - start])
    grid = np.stack(values, axis=-1).astype(np.float32)
    times = epoch + np.arange(start, end) * np.timedelta64(6, 'h')
    assert metadata['time/.zattrs']['units'] == 'hours since 1959-01-01'
    actual_hours = np.concatenate([decode(f'time/{i}', metadata['time/.zarray']) for i in range(start // time_chunk, (end - 1) // time_chunk + 1)])
    actual_hours = actual_hours[start % time_chunk:start % time_chunk + end - start]
    assert np.array_equal(times, epoch + actual_hours.astype('timedelta64[h]'))
    assert grid.shape == (len(times), 4, 4, 5) and np.isfinite(grid).all()
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW / 'regional_grid.npz', values=grid, time=times, latitude=latitude[LAT_INDICES], longitude=longitude[LON_INDICES])
    files = sorted((RAW / 'zarr').rglob('*'))
    manifest = dict(source=BASE, accessed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    source_docs=['https://weatherbench2.readthedocs.io/en/latest/data-guide.html', 'https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5'],
                    files={str(p.relative_to(RAW)): {'sha256': sha(p), 'bytes': p.stat().st_size, 'url': BASE + '/' + str(p.relative_to(RAW / 'zarr'))} for p in files if p.is_file()},
                    subset_sha256=sha(RAW / 'regional_grid.npz'), units=[metadata[v + '/.zattrs']['units'] for v in VARIABLES],
                    license={'url': license_url, 'path': 'LICENSE', 'sha256': sha(RAW / 'LICENSE'), 'attribution': 'Contains modified Copernicus Climate Change Service information [2014–2018]; original ERA5 redistributed and conservatively regridded by WeatherBench2.'},
                    version='WeatherBench2 1959-2023_01_10 ERA5, 6h 64x32 equiangular conservative',
                    spatial_preprocessing='Published first-order conservative regridding; this script selects existing cells, without interpolation.')
    write(RAW / 'source_manifest.json', manifest)
    return grid, times, latitude[LAT_INDICES], longitude[LON_INDICES]

def features(values, point_ids):
    # values [blocks, locations, times, variables]; no spatial adjacency is interpreted as time.
    flat = values.reshape(-1, values.shape[-2] * values.shape[-1]).astype(np.float64)
    spatial = np.eye(16, dtype=np.float64)[point_ids.reshape(-1)]
    return np.concatenate([flat, spatial], axis=1)

def metrics(target, prediction, latitudes):
    e = np.asarray(prediction, dtype=float) - target
    weights = np.cos(np.deg2rad(np.tile(latitudes, 4)))
    return {'rmse_K': float(np.sqrt(np.mean(e**2))), 'mae_K': float(np.mean(abs(e))),
            'area_weighted_rmse_K': float(np.sqrt(np.sum(e**2 * weights[None, :]) / (len(e) * weights.sum()))),
            'r2': float(1 - np.sum(e**2) / np.sum((target - target.mean())**2))}

def evaluate(dataset_dir=DERIVED, candidate_values=None, phase='validation'):
    dataset_dir = Path(dataset_dir)
    with np.load(dataset_dir / 'prepared.npz', allow_pickle=False) as z: a = {k: z[k] for k in z.files}
    with np.load(dataset_dir / 'model.npz', allow_pickle=False) as z: model = {k: z[k] for k in z.files}
    values = a['values'] if candidate_values is None else np.asarray(candidate_values)
    if values.shape != a['values'].shape: raise ValueError('Candidate must preserve full [block,location,time,variable] shape')
    mask = a['split'] == PHASES[phase]
    x = features(values[mask], a['point_ids'][mask])
    prediction = (((x - model['mean']) / model['scale']) @ model['weights'] + model['intercept']).reshape(-1, 16)
    raw, marked = a['values'][mask], values[mask]
    def gradients(v):
        grid = v.reshape(-1, 4, 4, 8, 5)[..., 0]
        return np.concatenate([np.diff(grid, axis=1).reshape(-1), np.diff(grid, axis=2).reshape(-1)])
    gradient_delta = gradients(marked) - gradients(raw)
    constraints = dict(finite=bool(np.isfinite(marked).all()),
                       positive_kelvin_pressure=bool(np.all(marked[..., [0, 1, 4]] > 0)),
                       surface_pressure_change_rmse_Pa=float(np.sqrt(np.mean((marked[..., 1] - raw[..., 1])**2))),
                       temperature_adjacent_grid_difference_change_rmse_K=float(np.sqrt(np.mean(gradient_delta**2))),
                       temperature_temporal_increment_change_rmse_K=float(np.sqrt(np.mean((np.diff(marked[..., 0], axis=-1) - np.diff(raw[..., 0], axis=-1))**2))))
    return {'prediction': prediction, 'metrics': metrics(a['target'][mask], prediction, a['latitude']),
            'task_constraints': constraints, 'constraints': constraints, 'indices': np.flatnonzero(mask)}

def prepare():
    grid, times, latitudes, longitudes = download()
    values, target, splits, origins, source_indices = [], [], [], [], []
    # Entire non-overlapping 9-step blocks lie within a calendar year/phase.
    for year in range(2014, 2019):
        idx = np.flatnonzero(times.astype('datetime64[Y]').astype(int) + 1970 == year)
        split = 0 if year <= 2015 else year - 2015
        for start in range(0, len(idx) - 8, 9):
            block = idx[start:start + 9]
            values.append(grid[block[:8]].reshape(8, 16, 5).transpose(1, 0, 2))
            target.append(grid[block[8], ..., 0].reshape(16))
            splits.append(split); origins.append(str(times[block[7]])); source_indices.append(block)
    values, target, splits = np.asarray(values), np.asarray(target), np.asarray(splits, dtype=np.int8)
    point_ids = np.tile(np.arange(16), (len(values), 1))
    assert len(np.unique(np.asarray(source_indices))) == np.asarray(source_indices).size
    DERIVED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DERIVED / 'prepared.npz', values=values, target=target, split=splits,
                        row_ids=np.asarray(origins), eligible=np.ones(len(values), bool), field_names=np.asarray(VARIABLES),
                        latitude=latitudes, longitude=longitudes, point_ids=point_ids,
                        source_time_indices=np.asarray(source_indices), source_time=times)
    train = splits == 0
    x, y = features(values[train], point_ids[train]), target[train].reshape(-1).astype(float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    normalized = (x - mean) / scale
    intercept = y.mean()
    alpha = 10.0  # fixed before fitting; no development, calibration or validation selection
    weights = np.linalg.solve(normalized.T @ normalized + alpha * np.eye(x.shape[1]), normalized.T @ (y - intercept))
    np.savez_compressed(DERIVED / 'model.npz', mean=mean, scale=scale, weights=weights, intercept=intercept, ridge_alpha=alpha)
    metadata = dict(id='D18', name='ERA5 WeatherBench2 regional numerical grid',
                    values_shape=list(values.shape), layout=['independent_time_block', 'longitude_major_grid_location', '6h_time', 'physical_variable'],
                    grid_shape=[4, 4], grid_point_order='longitude major, latitude minor', latitude=latitudes, longitude=longitudes,
                    field_names=VARIABLES, units=['K', 'Pa', 'm s-1', 'm s-1', 'Pa'], integer_fields=[],
                    constraints={'bounds': {VARIABLES[i]: [0, None] for i in [0, 1, 4]}, 'integer_columns': []},
                    rcv_reference_field='surface_pressure', rcv_target_field='mean_sea_level_pressure', task_kind='multioutput_regression',
                    nonnegative_fields=[VARIABLES[i] for i in [0, 1, 4]], sample_interval_seconds=21600,
                    source=BASE, source_manifest=str((RAW / 'source_manifest.json').relative_to(ROOT)),
                    task='Fixed ridge next-6h 2m temperature prediction at each of 16 original grid cells from previous eight 6h steps, with protected location identity',
                    target_units='K', prediction_shape=['phase_blocks', 16],
                    split={'train': ['2014', '2015'], 'development': ['2016'], 'calibration': ['2017'], 'validation': ['2018']},
                    split_blocks={k: int(np.sum(splits == v)) for k, v in PHASES.items()},
                    guards='No repeated timestamp across input/target blocks, no overlap across phases; discarded year-end incomplete blocks.',
                    frozen_model='train-only standardized pooled-location ridge(alpha=10), protected location one-hot; no model tuning',
                    candidate_mode='inference-mark; targets, coordinates, row IDs, split and model immutable',
                    prefit_data_revision='The initially considered 2m_dewpoint_temperature source chunks contained only NaNs in the selected region/time; replaced by finite surface_pressure before any model fitting. Missing-source chunks retained; no imputation.',
                    boundaries=['Regional 4x4 subset of published coarse ERA5 regridding, not global or original 0.25-degree results.',
                                'Chronological non-overlapping blocks remain meteorologically correlated; no claim of independent identically distributed examples.',
                                'Next-6h reanalysis-state prediction is a fixed downstream proxy, not operational forecasting skill or weather-event usability.',
                                'Spatial diagnostic is adjacent-grid temperature difference in K, not distance-normalized physical gradient.',
                                'No application-specific usability tolerance is asserted.'],
                    files={p.name: sha(p) for p in DERIVED.glob('*.npz')})
    write(DERIVED / 'metadata.json', metadata)
    baseline = {}
    for phase in PHASES:
        result = evaluate(DERIVED, phase=phase)
        mask = splits == PHASES[phase]
        persistence = values[mask, :, -1, 0]
        climatology = np.tile(target[train].mean(axis=0), (mask.sum(), 1))
        baseline[phase] = {'fixed_ridge': result['metrics'], 'persistence': metrics(target[mask], persistence, latitudes),
                           'train_point_mean': metrics(target[mask], climatology, latitudes), 'task_constraints': result['constraints'],
                           'blocks': int(mask.sum()), 'prediction_cells': int(mask.sum() * 16)}
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f'{phase}_predictions.npz', prediction=result['prediction'], target=target[mask], persistence=persistence)
    write(OUT / 'baseline.json', baseline)
    write(OUT / 'precheck.json', {'finite': bool(np.isfinite(values).all()), 'target_finite': bool(np.isfinite(target).all()),
        'unique_source_times': int(len(np.unique(np.asarray(source_indices)))), 'total_input_and_target_times': int(np.asarray(source_indices).size),
        'cross_split_input_target_overlap': 0, 'values_shape': values.shape, 'latitude': latitudes, 'longitude': longitudes,
        'split_blocks': metadata['split_blocks'], 'source_manifest_sha256': sha(RAW / 'source_manifest.json')})
    lines = ['# ERA5 数值网格接入与固定任务基线', '',
        '真实来源：WeatherBench 2 发布的 ERA5 6小时、64×32 保守重网格产品；选择预先固定的连续4×4网格，保留5个物理变量。',
        f'经度：{longitudes.tolist()}；纬度：{latitudes.tolist()}。输入形状 {list(values.shape)}，维度为时间块×空间点×8个时间步×5变量。',
        '2014–2015训练，2016开发，2017检测校准，2018正式验证；每块8步输入和下一步目标使用9个不重复时间戳。',
        '', '| 阶段 | 块数 | 固定 Ridge RMSE/K | 持续性 RMSE/K | 训练均值 RMSE/K |', '|---|---:|---:|---:|---:|']
    for phase, record in baseline.items():
        lines.append(f"| {phase} | {record['blocks']} | {record['fixed_ridge']['rmse_K']:.6f} | {record['persistence']['rmse_K']:.6f} | {record['train_point_mean']['rmse_K']:.6f} |")
    lines += ['', '科学诊断同时保留正温度/正压强、地表压强变化、相邻网格温差变化、6小时时间增量变化。其数值并非实际用途容差。',
        '预检修订：初选的2m露点字段在本区域/时期源chunks全为NaN，因此在模型拟合前替换为真实surface_pressure；原缺失chunks保留，无插补或合成。',
        '方法接口可把每个空间点的8步序列独立处理；不得把不同空间点拼接为连续时间。区域、粗网格、固定模型和6小时预测条件限定所有结论。',
        '', '[WeatherBench2 数据说明](https://weatherbench2.readthedocs.io/en/latest/data-guide.html)；[ECMWF ERA5](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5)。',
        '', '复算：`OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/rp1/prepare_era5_v3.py`。原始下载缓存与逐文件URL/SHA256见 data/raw/scientific_expansion_v3/era5/source_manifest.json。']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(clean(baseline), ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
