"""Prepare field-quantized physical records, independent evaluation references."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from watermark.benchmark.common import dump, sha256

OUT = ROOT/'results/rp1_dataset_expansion_v1'
PREP = ROOT/'data/processed/benchmark/dataset_expansion_v1'


def hour_stamp(text):
    return int(np.datetime64(text, 'h').astype(int))


def save_dataset(did, name, values, columns, quantum, units, entity, times, row_ids, split,
                 labels, raw_folder, details, constraints, scenario):
    values = np.asarray(values, float)
    quantum = np.asarray(quantum)
    ticks = np.rint(values/quantum).astype(np.int64)
    quantized = ticks*quantum
    path = PREP/f'{did}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, values=ticks, column_ids=np.asarray(columns),
            physical_quantum=quantum, units=np.asarray(units), entity=np.asarray(entity),
            time_hours=np.asarray(times, np.int64), row_ids=np.asarray(row_ids), split=np.asarray(split))
    reference = PREP/f'{did}_reference.npz'
    with reference.open('xb') as f:
        np.savez_compressed(f, physical_values=values, labels=np.asarray(labels, float))
    preprocessing = []
    for j, c in enumerate(columns):
        delta = quantized[:, j]-values[:, j]
        preprocessing.append(dict(field=c, unit=units[j], quantum=float(quantum[j]),
            changed=int(np.count_nonzero(abs(delta)>1e-10)),
            max_abs=float(np.max(abs(delta))), rmse=float(np.sqrt(np.mean(delta**2)))))
    source_files = {str(p.relative_to(ROOT)):sha256(p) for p in sorted(raw_folder.rglob('*')) if p.is_file()}
    entry = dict(id=did, name=name, kind='npz', path=str(path.relative_to(ROOT)),
        domain='air_quality' if did=='D10' else 'general', axes=['physical_record','numeric_field'],
        encoding=dict(dtype='int64', scale=1.), physical_quantum=quantum.tolist(), physical_units=units,
        coverage_quantum=1., budget_ticks=1,
        value_constraints={c:dict(integer=True, **({'min':0} if constraints[c].get('nonnegative') else {})) for c in columns},
        panel_splits=dict(development='development', calibration='calibration', validation='test' if scenario=='I' else 'train'),
        bounds_ticks=[[0 if constraints[c].get('nonnegative') else -(2**40),2**40] for c in columns],
        task=dict(kind='rolling_raw_record_regression' if scenario=='I' else 'physical_tabular_regression',
                  scenario=scenario, l2=1., reference_path=str(reference.relative_to(ROOT))),
        source_files=source_files)
    if scenario=='I':
        entry['task']['lags_hours']=[1,2,3,24,48,168]
    audit=dict(dataset=did, name=name, raw_sources=source_files, prepared_shape=list(ticks.shape),
        prepared_sha256=sha256(path), reference_sha256=sha256(reference),
        phase_rows=dict(Counter(split)), columns=columns, physical_units=units,
        preprocessing=preprocessing, private_reference_not_passed_to_detector=True, **details)
    dump(OUT/'preparation'/f'{did}.json', audit)
    return entry


def wine():
    raw=ROOT/'data/raw/wine_quality_186'
    rows=[];entities=[]
    for color in ['red','white']:
        with (raw/f'winequality-{color}.csv').open() as f:
            part=list(csv.DictReader(f, delimiter=';'))
        rows.extend(part);entities.extend([color]*len(part))
    columns=list(rows[0])[:-1]
    q=np.array([.01,.001,.01,.01,.001,.1,.1,.000001,.01,.01,.001])
    values=np.array([[float(r[c]) for c in columns] for r in rows])
    ticks=np.rint(values/q).astype(np.int64)
    # Group by model's complete quantized predictors, including protected wine type.
    groups=[hashlib.sha256(t.tobytes()+e.encode()).hexdigest() for t,e in zip(ticks,entities)]
    unique=sorted(set(groups));order=np.random.default_rng(2026102601).permutation(len(unique))
    mapping={unique[k]: ['train','development','calibration','test'][
        sum((rank/len(unique))>=v for v in [.40,.55,.80])] for rank,k in enumerate(order)}
    split=[mapping[g] for g in groups]
    assert not any(len({s for gg,s in zip(groups,split) if gg==g})>1 for g in unique)
    return save_dataset('D08','UCI Wine Quality (red and white)',values,columns,q.tolist(),
        ['source unit']*11,entities,np.arange(len(rows)),[f'{e}:{i}' for i,e in enumerate(entities)],split,
        [float(r['quality']) for r in rows],raw,
        dict(raw_rows=len(rows), red_rows=entities.count('red'), white_rows=entities.count('white'),
             unique_quantized_predictor_groups=len(unique), duplicate_groups_crossing_split=0,
             split_policy='group permutation:40% train,15% development,25% calibration,20% test; fractions are groups',
             selection='all official red and white rows; one dataset family',
             grid_policy='explicit per-field analysis grid, not claimed instrument resolution; alcohol 0.001 rounds repeating decimal source values'),
        {c:dict(nonnegative=True) for c in columns}, 'T')


def power():
    raw=ROOT/'data/raw/household_power_235'
    columns=['Global_active_power','Global_reactive_power','Voltage','Global_intensity',
             'Sub_metering_1','Sub_metering_2','Sub_metering_3']
    values=[];times=[];ids=[];dropped=Counter();count=0;sampled=0
    with (raw/'household_power_consumption.txt').open() as f:
        for r in csv.DictReader(f, delimiter=';'):
            count+=1
            if not r['Time'].endswith(':00:00'):
                continue
            sampled+=1
            if any(r[c] in ('','?') for c in columns):
                dropped['selected_hour_missing_value']+=1;continue
            timestamp=datetime.strptime(r['Date']+' '+r['Time'],'%d/%m/%Y %H:%M:%S').isoformat()
            times.append(hour_stamp(timestamp));ids.append('household:'+timestamp)
            values.append([float(r[c]) for c in columns])
    times=np.array(times)
    split=np.select([times<hour_stamp('2009-01-01'),times<hour_stamp('2009-07-01'),times<hour_stamp('2010-01-01')],
                    ['train','development','calibration'],default='test')
    return save_dataset('D09','UCI Household Power Consumption (exact hourly samples)',values,columns,
        [.001,.001,.01,.1,1.,1.,1.],['kW','kVAR','V','A','Wh per sampled minute','Wh per sampled minute','Wh per sampled minute'],
        ['household']*len(times),times,ids,split,np.asarray(values)[:,0],raw,
        dict(raw_minute_rows=count,exact_hour_candidates=sampled,dropped=dict(dropped),
             selection='all available years, one original observed minute at each exact clock hour; no hourly averaging or filling',
             time_start=str(times.min().astype('datetime64[h]')),time_end=str(times.max().astype('datetime64[h]')),
             unique_series=1,forecast='one-hour-ahead active power, rolling observed past; targets fixed from original data',
             split_policy='train before2009; development2009H1; calibration2009H2; test2010',
             grid_policy='explicit original decimal grids; preprocessing changes reported'),
        {c:dict(nonnegative=True) for c in columns}, 'I')


def air():
    raw=ROOT/'data/raw/beijing_air_501'
    columns=['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']
    values=[];times=[];ids=[];entities=[];dropped=Counter();raw_count=0;selected=0
    with zipfile.ZipFile(raw/'PRSA2017_Data_20130301-20170228.zip') as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.csv'):continue
            with z.open(name) as f:
                for r in csv.DictReader(io.TextIOWrapper(f)):
                    raw_count+=1
                    if r['year']!='2015':continue
                    selected+=1
                    if any(r[c] in ('NA','') for c in columns):
                        dropped['2015_incomplete_numeric_record']+=1;continue
                    timestamp=datetime(2015,int(r['month']),int(r['day']),int(r['hour'])).isoformat()
                    times.append(hour_stamp(timestamp));entities.append(r['station']);ids.append(r['station']+':'+timestamp)
                    values.append([float(r[c]) for c in columns])
    times=np.array(times)
    split=np.select([times<hour_stamp('2015-07-01'),times<hour_stamp('2015-09-01'),times<hour_stamp('2015-11-01')],
                    ['train','development','calibration'],default='test')
    return save_dataset('D10','UCI Beijing Multi-Site Air Quality (2015, all12 stations)',values,columns,
        [.1]*11,['ug/m3']*6+['degC','hPa','degC','mm','m/s'],entities,times,ids,split,np.asarray(values)[:,0],raw,
        dict(raw_all_year_rows=raw_count,selected_2015_candidates=selected,dropped=dict(dropped),
             unique_stations=len(set(entities)),selection='all12 stations, complete numeric hourly records in calendar2015; no interpolation',
             forecast='one-hour-ahead PM2.5 concentration, rolling observed past; targets fixed from original data',
             split_policy='trainJan-Jun; developmentJul-Aug; calibrationSep-Oct; testNov-Dec2015',
             grid_policy='explicit 0.1-unit grids for numeric fields; not a health or scientific usability tolerance'),
        {c:dict(nonnegative=c not in ['TEMP','DEWP']) for c in columns}, 'I')


def prepare():
    OUT.mkdir(exist_ok=False)
    (OUT/'preparation').mkdir()
    PREP.mkdir(exist_ok=False)
    datasets=[wine(),power(),air()]
    dump(OUT/'prepared_datasets.json',datasets)
    for e in datasets:
        print(json.dumps(dict(dataset=e['id'],preparation=json.loads((OUT/'preparation'/f"{e['id']}.json").read_text())),ensure_ascii=False),flush=True)


if __name__=='__main__':
    prepare()
