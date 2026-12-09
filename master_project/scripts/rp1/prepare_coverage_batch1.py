"""Prepare real Bike Sharing lag features and freeze a coverage-only protocol."""
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from watermark.benchmark.common import dump, sha256


def prepare():
    raw = ROOT/'data/raw/uci_bike_sharing_275'
    out = ROOT/'results/rp1_coverage_batch1'
    out.mkdir(exist_ok=False)
    with (raw/'hour.csv').open() as f:
        rows = list(csv.DictReader(f))
    def stamp(r):
        return datetime.fromisoformat(r['dteday']) + timedelta(hours=int(r['hr']))
    lookup = {stamp(r): r for r in rows}
    assert len(lookup) == len(rows) and all(int(r['cnt']) == int(r['casual'])+int(r['registered']) for r in rows)
    lags = [1, 2, 3, 24, 48, 168]
    columns = [f'cnt_lag_{h}h' for h in lags]
    categories = ['hr', 'weekday', 'mnth', 'holiday', 'workingday', 'season']
    boundaries = [datetime(2012,3,1), datetime(2012,5,1), datetime(2012,7,1)]
    prepared, dropped = [], Counter()
    supports = {s:set() for s in ['train','development','calibration','test']}
    for t in sorted(lookup):
        if any(t-timedelta(hours=h) not in lookup for h in lags):
            dropped['missing_exact_lag_timestamp'] += 1
            continue
        ix = sum(t >= b for b in boundaries)
        phase = ['train','development','calibration','test'][ix]
        if ix and t < boundaries[ix-1]+timedelta(hours=168):
            dropped['168h_split_embargo'] += 1
            continue
        r = lookup[t]
        entry = dict(record_id=r['instant'], timestamp=t.isoformat(), target_cnt=r['cnt'], benchmark_split=phase)
        entry.update({c:lookup[t-timedelta(hours=h)]['cnt'] for c,h in zip(columns,lags)})
        entry.update({c:r[c] for c in categories})
        prepared.append(entry)
        supports[phase].update([t, *[t-timedelta(hours=h) for h in lags]])
    overlap = {a+'|'+b:len(supports[a]&supports[b]) for a in supports for b in supports if a < b}
    assert not any(overlap.values())
    path = ROOT/'data/processed/benchmark/D03_bike_hourly_lags.csv'
    with path.open('x', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(prepared[0]));writer.writeheader();writer.writerows(prepared)
    source = dict(url='https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip',
                  metadata_url='https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',
                  citation='Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository. DOI: 10.24432/C5W894.',
                  license='CC BY 4.0', files={str(p.relative_to(ROOT)):sha256(p) for p in sorted(raw.iterdir()) if p.is_file()},
                  actual_hourly_rows=len(rows), website_instances=17389,
                  prepared_rows=len(prepared), prepared_sha256=sha256(path),
                  unique_timestamps=len(lookup), missing_clock_hours=int((max(lookup)-min(lookup)).total_seconds()/3600)+1-len(rows),
                  dropped=dict(dropped), splits=dict(Counter(r['benchmark_split'] for r in prepared)),
                  raw_timestamp_support_overlap=overlap, lags_hours=lags,
                  target_components_excluded=['casual','registered','current cnt'],
                  task='one-hour-ahead rolling-origin count prediction using completed past hours and known calendar',
                  watermark_object='materialized lag-feature table, not original hourly time series',
                  cross_row_lag_consistency_enforced=False,
                  protocol_limit='single chronological split; not independent draws; source feature reuse within each split')
    dump(out/'bike_precheck.json',source)
    old = json.loads((ROOT/'configs/rp1/uci_oisst_pilot_v1/protocol.json').read_text())
    d01, d04 = old['datasets']
    d03 = dict(id='D03',kind='csv',path=str(path.relative_to(ROOT)),domain='general',axes=['record','lag_feature'],
               columns=columns,id_column='record_id',label_column='target_cnt',split_column='benchmark_split',
               protected_columns=['timestamp',*categories],task_context=dict(categorical=categories),
               value_constraints={'*':dict(min=0,integer=True)},encoding=dict(dtype='int64',scale=1),
               task=dict(kind='regression',scenario='T',l2=1.))
    datasets = [d01,d03,d04]
    for entry in datasets:
        scientific = entry['id']=='D04'
        quantum = float(entry.get('encoding',{}).get('scale',1.))
        entry['coverage_quantum'] = quantum
        entry['budget_ticks'] = 3 if scientific else 1
        entry['calibration_selection'] = 'first_8_cells' if scientific else 'calibration'
        entry['validation_selection'] = 'remaining_24_cells' if scientific else 'train'
        entry['projection'] = 'nearest feasible tick within field bounds and per-value budget, before saving and redetection'
        ncols = 457 if scientific else len(entry['columns'])
        bounds=[]
        for name in (range(ncols) if scientific else entry['columns']):
            rule = dict(entry['value_constraints'].get('*',{}));rule.update(entry['value_constraints'].get(name,{}))
            lo = int(np.ceil(rule.get('min',-(2**40))*1./quantum))
            if rule.get('strict_min'):lo=int(np.floor(rule['min']/quantum))+1
            hi = int(np.floor(rule.get('max',2**40)/quantum))
            bounds.append([lo,hi])
        entry['bounds_ticks']=bounds
        s=.02 if scientific else 1.
        entry['methods']=[dict(name='AK',parameters=dict(gamma=1,xi=1,quantum=quantum)),
                          dict(name='QIM',parameters=dict(strength=s)),
                          dict(name='HGW',parameters=dict(quantum=quantum,profile='B')),
                          dict(name='TabularMark',parameters=dict(p=s,nw=256 if scientific else 1024,k=20)),
                          dict(name='TAB-DRW',parameters=dict(fraction=.1,attenuation=.1))]
        entry['methods'] += [dict(name=n,parameters=dict(quantum=quantum,budget_ticks=entry['budget_ticks'],bounds_ticks=bounds))
                             for n in ['Sion','WATERMILL','Shehab']]
    cfg=dict(version='coverage-batch1-v1',seed=2026102302,message_hex=old['message_hex'],datasets=datasets,
             calibration_repeats=1,validation_repeats=3,calibration_families=99,validation_families=199,
             target=.05,confidence=.95,parameter_selection='none; fixed engineering configurations before experiments',
             comparison='same data/phase/representation/max tick budget; group by detection function and Original/side information',
             limits=['conditional key-level errors only','no attack robustness evaluation','no new scientific domain',
                     'D01 and D04 historically exposed','D03 derived lag table not raw-series release',
                     'three keys on one dataset are not independent datasets','no universal usability label'])
    cp=ROOT/'configs/rp1/coverage_batch1/protocol.json';cp.parent.mkdir(exist_ok=False)
    dump(cp,cfg)
    files = [*sorted((ROOT/'src/watermark/benchmark').glob('*.py')),
             *[ROOT/p for p in ['scripts/rp1/prepare_coverage_batch1.py','scripts/rp1/run_coverage_batch1.py',
               'src/watermark/literature_v11.py','src/watermark/literature_v12.py', 'src/watermark/literature_v9.py',
               'SciWaterBench/shehab_v083/method.py','SciWaterBench/owb/methods.py','SciWaterBench/owb/payload.py',
               'SciWaterBench/owb/keys.py','scripts/rp1/tabularmark_v3.py','scripts/rp1/daily_mhw_dhw_v1.py']]]
    files += list((ROOT/'src/watermark/hgw_adapter').glob('*.py'))
    lock=dict(configuration_sha256=sha256(cp),code={str(p.relative_to(ROOT)):sha256(p) for p in files},
              inputs={e['path']:sha256(ROOT/e['path']) for e in datasets},frozen_before_embedding=True)
    for e in datasets:
        if 'reference_path' in e['task']:
            p=e['task']['reference_path'];lock['inputs'][p]=sha256(ROOT/p)
    dump(out/'execution_lock.json',lock)
    print(json.dumps(source,ensure_ascii=False))


if __name__=='__main__':prepare()
