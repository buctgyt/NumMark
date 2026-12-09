#!/usr/bin/env python3
"""Resolve auxiliary-field findings without changing the initial inspection.

This accepts the archive for SST-based studies, not for complete sea-ice use.
Only explicitly recognized auxiliary missing values may pass this review.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path
import urllib.request

import netCDF4
import numpy as np
import check_copy_daily_oisst_v21 as base

INITIAL = base.OUT
OUT = INITIAL / 'sst_use_review'
DATES = ('1987-12-06', '2016-01-07', '2016-04-18', '2017-01-07',
         '2020-08-30', '2020-12-17', '2018-01-08', '2023-07-28')


def publisher():
    """Compare one date per ice gap and the two anomaly extrema with NOAA."""
    OUT.mkdir(parents=True, exist_ok=True)
    def one(d):
        stamp = d.replace('-', '')
        filename = f'oisst-avhrr-v02r01.{stamp}.nc'
        url = ('https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/'
               f'v2.1/access/avhrr/{stamp[:6]}/{filename}')
        dest = OUT / 'publisher_samples' / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            dest.write_bytes(data)
        local = base.SOURCE / stamp[:4] / filename
        remote_hash, local_hash = base.sha(dest), base.sha(local)
        return dict(date=d, url=url, downloaded_file=str(dest),
                    publisher_sha256=remote_hash, local_sha256=local_hash,
                    byte_identical=remote_hash == local_hash)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(one, DATES))
    base.dump(OUT/'publisher_comparison.json', dict(samples=rows,
        all_match=all(r['byte_identical'] for r in rows),
        scope='Eight selected dates only; not publisher verification of every file'))
    print(json.dumps(rows, indent=2))


def review():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'check_summary.json').exists():
        raise RuntimeError('review already exists; do not replace it')
    initial = json.loads((INITIAL/'check_summary.json').read_text())
    assert base.sha(INITIAL/'files_checked.jsonl') == initial['source_manifest_sha256']
    assert not initial['missing_dates'] and initial['duplicate_dates'] == 0
    assert initial['final_files'] == initial['files']
    for name in ('sst', 'err'):
        f = initial['fields'][name]
        assert f['files_outside_declared_valid_range'] == 0
        assert f['missing_on_sst_cells'] == 0 and f['mask_variants'] == 1
    pub = json.loads((OUT/'publisher_comparison.json').read_text())
    assert pub['all_match'] and len(pub['samples']) == len(DATES)
    rows = [json.loads(line) for line in (INITIAL/'files_checked.jsonl').read_text().splitlines()]
    ice_dates = []
    for row in rows:
        p = base.SOURCE/row['relative_path']
        stat = p.stat()
        assert (stat.st_size, stat.st_mtime_ns) == (row['bytes'], row['mtime_ns'])
        if row['errors']:
            assert row['errors'] == ['ValueError: ice entirely missing'], row
            assert all(n in row['fields'] for n in ('sst', 'anom', 'err'))
            with netCDF4.Dataset(p) as ds:
                v = ds['ice']; v.set_auto_maskandscale(False)
                a = np.asarray(v[:]); assert np.all(a == v._FillValue)
                row['fields']['ice'] = dict(valid_count=0, missing_count=int(a.size),
                    entirely_missing=True, fill_value=int(v._FillValue), units=str(v.units))
            row['initial_errors'] = row['errors']
            row['errors'] = []
            row['notes'].append('Entire ice field missing: excludes sea-ice use on this date; SST/err pass')
            row['sha256'] = base.sha(p)
            ice_dates.append(row['date'])
        assert len(row['sha256']) == 64
    ranges = []
    for d in map(date.fromisoformat, ice_dates):
        if ranges and d == ranges[-1][1]+timedelta(days=1): ranges[-1][1] = d
        else: ranges.append([d,d])
    with (OUT/'files_checked.jsonl').open('w') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False)+'\n')
    summary = dict(initial)
    summary.update(status='PASS_FOR_SST_USE_WITH_AUXILIARY_LIMITATIONS', errors=[],
        source_manifest_sha256=base.sha(OUT/'files_checked.jsonl'),
        initial_check_status=initial['status'],
        initial_check_sha256=base.sha(INITIAL/'check_summary.json'),
        review_script_sha256=base.sha(Path(__file__)),
        ice_missing_days=len(ice_dates),
        ice_missing_ranges=[dict(start=str(a),end=str(b),days=(b-a).days+1) for a,b in ranges],
        publisher_comparison_sha256=base.sha(OUT/'publisher_comparison.json'),
        decision='Copy unchanged raw files for SST-based research; SST and err fully readable with fixed ocean mask. Initial all-fields completeness check remains FAIL.',
        limitations=['171 dates lack the entire ice field; do not interpret fill as ice-free water',
            'Some anomalies exceed metadata valid range or equal fill; recompute from SST and a specified study climatology',
            '2026 coverage stops on June 18',
            'Only eight selected dates compared byte-for-byte with NOAA, not every published file',
            'File integrity does not certify scientific suitability or define watermark tolerances'])
    base.dump(OUT/'check_summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('fields',)},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['publisher','review','copy'])
    args = parser.parse_args()
    if args.stage == 'publisher': publisher()
    elif args.stage == 'review': review()
    else:
        base.OUT = OUT
        base.copy()
