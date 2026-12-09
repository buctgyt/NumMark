#!/usr/bin/env python3
"""Fresh annual presence validation. Frozen v1-v3 and raw data stay read-only."""
from __future__ import annotations
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import platform
import shutil
import sys
import traceback
import netCDF4
import numpy as np
from scipy.stats import beta
import daily_mhw_dhw_v1 as science
import run_core_evaluation_v1 as core
import run_targeted_validation_v2 as previous
import run_daily_watermarks_v1 as water
import evaluate_use_cases_v3 as use

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/rp1/presence_validation_v4/protocol.json'
REF = ROOT/'results/rp1_daily_mhw_dhw_v1'
RAW = ROOT/'data/raw/oisst_v2_1_daily'
read, dump, sha, write_csv = core.read, core.dump, core.sha, core.write_csv


def utc():
    return datetime.now(timezone.utc).isoformat()


def key_for(root, domain, index):
    base = hmac.new(root, f'RP1-presence-validation-v4/{domain}/{index:03d}'.encode(), hashlib.sha256).digest()
    return water.derived_key(base, 'RP1-daily-v1/year/2022')


def bounds(k, n):
    if n <= 0 or not 0 <= k <= n:
        raise ValueError('Invalid counts')
    return dict(failures=k, trials=n, observed_failure_fraction=k/n,
                failure_lower95=0. if k == 0 else float(beta.ppf(.05, k, n-k+1)),
                failure_upper95=1. if k == n else float(beta.ppf(.95, k+1, n-k)))


def constraints(original, marked, err):
    delta = marked.astype(np.int64)-original.astype(np.int64)
    changed = delta != 0
    missing = int(np.sum(changed & (err < 0)))
    violated = int(np.sum(changed & (err >= 0) & (abs(delta) >= err)))
    invalid = int(np.sum((marked < -300) | (marked > 4500)))
    return dict(input_constraints_met=not (missing or violated or invalid),
                err_unknown_modified=missing, err_violations=violated, invalid_range=invalid)


def decode(p, marked, key, dates, coords, scale, original=None):
    """AK never receives Original; TabularMark explicitly requires aligned Original."""
    if p['method'] == 'AK':
        start = int((dates[0]-np.datetime64('1982-01-01'))/np.timedelta64(1, 'D'))
        z = water.AK().detect(np.ascontiguousarray(marked.T), key, water.akcfg(p, coords, start))
        score = -1. if z['score_z'] is None else float(z['score_z'])
        result = dict(score=score, samples=z['n'], matches=z['m'])
    else:
        if original is None or original.shape != marked.shape:
            raise ValueError('TabularMark needs aligned Original')
        z = water.tm.detect(np.ascontiguousarray(original.T, dtype=float)*scale,
                            np.ascontiguousarray(marked.T, dtype=float)*scale,
                            p['p'], p['nw'], key, 'daily/2022', p['k'])
        result = dict(score=z['z'], samples=z['key_cells'], matches=z['green_count'])
    return dict(result, threshold=p['detection_threshold'], accepted=result['score'] >= p['detection_threshold'])


def extract_year(arg):
    year, coords, expected, scale = arg
    dates = np.arange(f'{year}-01-01', f'{year+1}-01-01', dtype='datetime64[D]')
    packed = np.empty((len(dates), len(coords['indices'])), np.int16)
    err = np.empty_like(packed)
    records = []
    for i, day in enumerate(dates):
        rel = f'{year}/oisst-avhrr-v02r01.{str(day).replace("-", "")}.nc'
        path = RAW/rel
        digest = sha(path)
        core.require_equal(digest, expected[rel], 'raw import hash '+rel)
        with netCDF4.Dataset(path) as ds:
            if ds['sst'].shape != (1, 1, 720, 1440):
                raise ValueError('Unexpected grid '+rel)
            time = netCDF4.num2date(ds['time'][0], ds['time'].units)
            core.require_equal(str(time)[:10], str(day), 'raw date')
            np.testing.assert_array_equal(ds['lat'][:][coords['indices']//1440], coords['lat'])
            np.testing.assert_array_equal(ds['lon'][:][coords['indices']%1440], coords['lon'])
            for name, dest in [('sst', packed), ('err', err)]:
                v = ds[name]; v.set_auto_maskandscale(False)
                core.require_equal(float(v.scale_factor), scale, name+' scale')
                core.require_equal(float(v.add_offset), 0., name+' offset')
                if v.dtype != np.dtype('int16'):
                    raise ValueError('Native dtype required')
                a = np.asarray(v[:]).reshape(-1)[coords['indices']]
                if np.any(a == v._FillValue):
                    raise ValueError('Missing selected data '+name+' '+rel)
                if np.any((a < v.valid_min) | (a > v.valid_max)):
                    raise ValueError('Raw valid range '+name+' '+rel)
                dest[i] = a
        records.append(dict(date=str(day), path=str(path.relative_to(ROOT)), sha256=digest))
    return year, packed, err, records


def init_worker(out):
    global STATE
    out = Path(out)
    cfg = read(out/'protocol.json')
    d = np.load(out/'data/dates.npy')
    a = np.load(out/'data/original_packed.npy')
    q = read(out/'data/extraction.json')['scale_factor']
    c = dict(np.load(REF/'coordinates.npz'))
    cl = dict(np.load(REF/'mhw_climatology.npz'))
    ref = dict(np.load(out/'reference/arrays.npz'))
    ev = (d >= np.datetime64('2022-01-01')) & (d <= np.datetime64('2022-12-31'))
    STATE = dict(out=out, cfg=cfg, dates=d, packed=a, x=a.astype(float)*q, scale=q, coords=c,
                 climatology=cl, mmm=np.load(REF/'dhw_climatology.npz')['mmm'], ev=ev,
                 trop=np.isin(c['region_id'], [2, 3]), ref=ref,
                 events=read(out/'reference/events.json'), err=np.load(out/'data/err_packed.npy'),
                 root=water.read_hex_root(ROOT/'keys/watermark_v1.key'))


def evaluate_science(s, saved, folder=None):
    d, ev, trop = s['dates'], s['ev'], s['trop']
    y = s['x'].copy(); y[ev] = saved.astype(float)*s['scale']
    nm, nc, ne = science.mhw_events(d, y, s['climatology']['seasonal'], s['climatology']['threshold'])
    nh, nd, nl, nl7 = science.dhw_metrics(y, s['mmm'])
    om, oc, od, ol, ol7 = [s['ref'][k] for k in ('membership', 'category', 'dhw', 'level', 'level7')]
    # Exclude complete overlap components before selecting events touching score year.
    aa, bb, _, _ = core.old.complete_catalogs(s['events'], ne)
    relevant = lambda e: e['start'] <= '2022-12-31' and e['end'] >= '2022-01-01'
    no = sum(map(relevant, s['events']))-sum(map(relevant, aa))
    nn = sum(map(relevant, ne))-sum(map(relevant, bb))
    stats, pairs, lost, new = science.compare_catalog(aa, bb, '2022-01-01', '2022-12-31')
    r = dict(MHW_changes=int(np.sum(nm[ev] != om[ev])), MHW_denominator=int(nm[ev].size),
             MHW_additions=int(np.sum(nm[ev] & ~om[ev])), MHW_losses=int(np.sum(om[ev] & ~nm[ev])),
             MHW_category_changes=int(np.sum(nc[ev] != oc[ev])),
             excluded_original=no, excluded_candidate=nn,
             MHW_context_changes=int(np.sum(nm[~ev] != om[~ev])),
             DHW_changes=int(np.sum(nl[ev][:, trop] != ol[ev][:, trop])),
             DHW7_changes=int(np.sum(nl7[ev][:, trop] != ol7[ev][:, trop])),
             DHW_denominator=int(nd[ev][:, trop].size),
             DHW_max_abs_C_weeks=float(np.max(abs(nd[ev][:, trop]-od[ev][:, trop]))),
             DHW_MAE_C_weeks=float(np.mean(abs(nd[ev][:, trop]-od[ev][:, trop]))),
             **stats)
    for threshold in (4, 8):
        a, b = od[ev][:, trop] >= threshold, nd[ev][:, trop] >= threshold
        r[f'DHW_ge{threshold}_changes'] = int(np.sum(a != b))
        r[f'DHW_ge{threshold}_additions'] = int(np.sum(b & ~a))
        r[f'DHW_ge{threshold}_losses'] = int(np.sum(a & ~b))
    if folder is not None:
        # Save all changed labels, not just selected examples; unchanged cells stay derivable.
        arrays = {}
        for name, a, b, scope in [('MHW', om, nm, ev), ('DHW4', od >= 4, nd >= 4, ev[:, None] & trop),
                                  ('DHW8', od >= 8, nd >= 8, ev[:, None] & trop)]:
            mask = scope[:, None] if scope.ndim == 1 else scope
            ti, ci = np.where((a != b) & mask)
            arrays.update({name+'_time': ti, name+'_cell': ci, name+'_original': a[ti, ci], name+'_candidate': b[ti, ci]})
        np.savez_compressed(folder/'changed_decisions.npz', **arrays)
        altered = [p for p in pairs if any(p[k] != 0 for k in ('start_shift_days', 'end_shift_days', 'peak_change_C', 'mean_change_C', 'cumulative_change_C_days')) or p['original_category'] != p['candidate_category']]
        dump(folder/'events.json', dict(summary=stats, excluded_original=no, excluded_candidate=nn,
             changed_one_to_one_pairs=altered, lost=lost, new=new,
             unchanged_pairs_omitted=True, full_catalog_recomputable=True))
    return r


def run_one(arg):
    p, i = arg
    s = STATE; ev = s['ev']; orig = s['packed'][ev]; dd = s['dates'][ev]; q = s['scale']
    folder = s['out']/'repetitions'/p['id']/f'r{i:03d}'
    folder.mkdir(parents=True, exist_ok=False)
    key = key_for(s['root'], 'embed', i)
    mat = np.ascontiguousarray(orig.T)
    diagnostics = {}
    if p['method'] == 'AK':
        start = int((dd[0]-np.datetime64('1982-01-01'))/np.timedelta64(1, 'D'))
        ac = water.akcfg(p, s['coords'], start)
        marked, diagnostics = water.AK().embed_prepared(mat, water.AK().prepare(mat, key, ac), ac)
        marked = marked.T
    else:
        y = water.tm.embed(mat.astype(float)*q, p['p'], p['nw'], key, 'daily/2022', p['k'])
        marked = np.rint(y.T/q).astype(np.int64)
    if marked.min() <= -32768 or marked.max() >= 32767:
        raise ValueError('Integer overflow; never clip or repair')
    saved = previous.save_host(folder/'host.nc', marked.astype(np.int16), dd, s['coords'], q)
    delta = saved.astype(np.int64)-orig.astype(np.int64)
    con = constraints(orig, saved, s['err'][ev])
    detrows = []
    for stage, k in [('correct_key', key), ('paired_wrong_key', key_for(s['root'], 'paired_wrong', i))]:
        for name, a in [('marked', saved), ('Original', orig)]:
            r = decode(p, a, k, dd, s['coords'], q, orig if p['method'] == 'TabularMark' else None)
            detrows.append(dict(point=p['id'], repeat=i, stage=stage, host=name, **r))
    pos, original = detrows[:2]
    gate = bool(con['input_constraints_met'] and pos['accepted'] and not original['accepted'])
    r = dict(point=p['id'], method=p['method'], repeat=i, year=2022,
             original_required=p['method'] == 'TabularMark', information_bits=0, coded_bits=0,
             detection_function='presence', side_information='public time/grid and parameters',
             **con, detected=pos['accepted'], original_accepts=original['accepted'],
             observed_input_detection_gate=gate, input_RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*q),
             max_abs_C=float(abs(delta).max()*q), changed_values=int(np.count_nonzero(delta)),
             **evaluate_science(s, saved, folder))
    verdicts = []
    for req in s['cfg']['requirements']:
        status, failure, missing = use.judge(r, req, gate)
        science_status, _, _ = use.judge(r, req, True)
        r[req['id']] = status
        verdicts.append(dict(point=p['id'], repeat=i, purpose=req['id'], verdict=status,
                             science_only=science_status, failure=failure, missing=missing))
    dump(folder/'metadata.json', dict(parameters=p, repeat=i, key_sha256=hashlib.sha256(key).hexdigest(),
         host_sha256=sha(folder/'host.nc'), diagnostics=diagnostics, payload=None,
         raw_host_context='only 2022 marked; 2021 and 2023 Original', native_roundtrip_exact=True))
    dump(folder/'metrics.json', r); dump(folder/'detection.json', detrows); dump(folder/'verdicts.json', verdicts)
    return r


def run_null(arg):
    p, i = arg
    s = STATE; ev = s['ev']; orig = s['packed'][ev]; dd = s['dates'][ev]
    saved, q = core.read_host(s['out']/'repetitions'/p['id']/'r000/host.nc', dd, s['coords']['indices'])
    key = key_for(s['root'], 'fixed_null', i)
    return [dict(point=p['id'], family=i, host=name, **decode(p, a, key, dd, s['coords'], q,
            orig if p['method'] == 'TabularMark' else None)) for name, a in [('Original', orig), ('marked_r000', saved)]]


class Run:
    def __init__(self, out, workers):
        self.out = Path(out).resolve(); self.workers = workers; self.cfg = read(CONFIG)
        if not self.out.is_relative_to(ROOT/'results'):
            raise ValueError('Output must be under results')

    def sources(self):
        for rel, h in self.cfg['source_sha256'].items():
            core.require_equal(sha(ROOT/rel), h, 'frozen source '+rel)

    def initialize(self):
        if self.out.exists():
            raise FileExistsError('Fresh output required')
        self.sources(); self.out.mkdir(parents=True)
        shutil.copy2(CONFIG, self.out/'protocol.json')
        shutil.copy2(CONFIG.parent/'prior_use_audit.json', self.out/'prior_use_audit.json')
        root = water.read_hex_root(ROOT/'keys/watermark_v1.key')
        keys = [dict(domain=d, index=i, sha256=hashlib.sha256(key_for(root, d, i)).hexdigest())
                for d in ('embed', 'paired_wrong', 'fixed_null') for i in range(self.cfg['repeats'])]
        if len({k['sha256'] for k in keys}) != len(keys):
            raise ValueError('Duplicate derived keys')
        dump(self.out/'keys_before_scoring.json', dict(created_utc=utc(), root_key_sha256=hashlib.sha256(root).hexdigest(),
             key_material_disclosed=False, paired_across_configurations=True, keys=keys))
        dump(self.out/'provenance.json', dict(created_utc=utc(), source_sha256=self.cfg['source_sha256'],
             protocol_sha256=sha(CONFIG), environment=dict(python=platform.python_version(), numpy=np.__version__, netCDF4=netCDF4.__version__)))
        dump(self.out/'status.json', dict(status='INITIALIZED', created_utc=utc()))

    def execute(self, stage):
        if stage == 'initialize':
            return self.initialize()
        self.sources(); core.require_equal(sha(CONFIG), sha(self.out/'protocol.json'), 'protocol')
        rec = self.out/'execution'/f'{stage}.json'
        if rec.exists():
            raise FileExistsError('Stage already attempted; preserve failed/completed receipts')
        dump(rec, dict(status='RUNNING', started_utc=utc(), script_sha256=sha(__file__)))
        try:
            getattr(self, stage)()
            self.sources()
            folder = self.out/stage
            manifest = {str(p.relative_to(self.out)): sha(p) for p in sorted(folder.rglob('*')) if p.is_file()}
            dump(rec, dict(status='COMPLETE', finished_utc=utc(), script_sha256=sha(__file__), output_sha256=manifest))
            print('COMPLETE', stage, flush=True)
        except Exception:
            dump(rec, dict(status='FAILED', failed_utc=utc(), script_sha256=sha(__file__), traceback=traceback.format_exc()))
            raise

    def data(self):
        folder = self.out/'data'; folder.mkdir()
        expected = {r['relative_path']: r['sha256'] for r in map(json.loads,
                    (ROOT/'results/oisst_v21_import_v1/sst_use_review/files_copied.jsonl').read_text().splitlines())}
        c = dict(np.load(REF/'coordinates.npz')); q = read(REF/'extraction.json')['scale_factor']
        aa, ee, records = [], [], []
        with ProcessPoolExecutor(max_workers=min(self.workers, 3)) as pool:
            for year, a, e, rr in pool.map(extract_year, [(yr, c, expected, q) for yr in (2021, 2022, 2023)]):
                aa.append(a); ee.append(e); records += rr
                print('Extracted checked native SST/err', year, a.shape, flush=True)
        packed, err = np.concatenate(aa), np.concatenate(ee)
        dates = np.array([r['date'] for r in records], dtype='datetime64[D]')
        science.calendar(dates)
        old_dates = np.load(REF/'dates.npy'); old = np.load(REF/'original_packed.npy', mmap_mode='r')
        np.testing.assert_array_equal(packed[dates < np.datetime64('2022-01-01')], old[old_dates >= np.datetime64('2021-01-01')])
        np.save(folder/'dates.npy', dates); np.save(folder/'original_packed.npy', packed); np.save(folder/'err_packed.npy', err)
        (folder/'raw_sources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        dump(folder/'extraction.json', dict(status='COMPLETE', files=len(records), shape=list(packed.shape),
             scale_factor=q, start=str(dates[0]), end=str(dates[-1]), grid_and_dates_checked=True,
             raw_hashes_match_import=True, context_2021_matches_frozen_extract=True,
             err_min_ticks=int(err.min()), err_max_ticks=int(err.max()),
             err_zero_values=int(np.sum(err == 0)), missing_sst=0, missing_err=0))

    def reference(self):
        folder = self.out/'reference'; folder.mkdir()
        d = np.load(self.out/'data/dates.npy'); pack = np.load(self.out/'data/original_packed.npy')
        q = read(self.out/'data/extraction.json')['scale_factor']; x = pack.astype(float)*q
        cl = dict(np.load(REF/'mhw_climatology.npz')); mmm = np.load(REF/'dhw_climatology.npz')['mmm']
        m, c, events = science.mhw_events(d, x, cl['seasonal'], cl['threshold'])
        hs, dhw, level, level7 = science.dhw_metrics(x, mmm)
        np.savez_compressed(folder/'arrays.npz', membership=m, category=c, hotspot=hs, dhw=dhw, level=level, level7=level7)
        dump(folder/'events.json', events)
        coords = dict(np.load(REF/'coordinates.npz')); ev = (d >= np.datetime64('2022-01-01')) & (d <= np.datetime64('2022-12-31'))
        regions = read(ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json')['regions']; support = []
        for j, region in enumerate(regions):
            mask = coords['region_id'] == j; a = m[ev][:, mask]; b = dhw[ev][:, mask]
            relevant = [e for e in events if mask[e['cell']] and e['start'] <= '2022-12-31' and e['end'] >= '2022-01-01']
            support.append(dict(region=region['id'], cells=int(mask.sum()), days=int(ev.sum()),
                 MHW_member_days=int(a.sum()), MHW_nonmember_days=int((~a).sum()),
                 complete_events=sum(not e['censored'] for e in relevant), censored_events=sum(e['censored'] for e in relevant),
                 DHW_applicable=region['dhw'], DHW_ge4_days=int(np.sum(b >= 4)), DHW_ge8_days=int(np.sum(b >= 8))))
        write_csv(folder/'support.csv', support)
        dump(folder/'reference.json', dict(climatologies_refitted=False, score_dates=['2022-01-01', '2022-12-31'],
             context_dates=[str(d[0]), str(d[-1])], scope='OISST regional research adaptation; not official reef monitoring',
             censored_events_overlapping_score=sum(r['censored_events'] for r in support)))

    def repetitions(self):
        todo = [(p, i) for p in self.cfg['configurations'] for i in range(self.cfg['repeats'])]
        with ProcessPoolExecutor(max_workers=self.workers, initializer=init_worker, initargs=(str(self.out),)) as pool:
            for j, r in enumerate(pool.map(run_one, todo)):
                print(f'{j+1}/{len(todo)} {r["point"]} r{r["repeat"]:03d} detect={r["detected"]} gate={r["observed_input_detection_gate"]} DHW4={r["DHW_ge4_changes"]} DHW8={r["DHW_ge8_changes"]} MHW={r["MHW_changes"]}', flush=True)

    def nulls(self):
        folder = self.out/'nulls'; folder.mkdir()
        todo = [(p, i) for p in self.cfg['configurations'] for i in range(self.cfg['null_families'])]
        records = []
        with ProcessPoolExecutor(max_workers=self.workers, initializer=init_worker, initargs=(str(self.out),)) as pool:
            for j, rr in enumerate(pool.map(run_null, todo)):
                records += rr
                if (j+1) % 59 == 0:
                    print('Fixed-host null families checked', j+1, '/', len(todo), flush=True)
        write_csv(folder/'fixed_host_nulls.csv', records)
        joint = sum(any(r['accepted'] for r in records if r['family'] == i) for i in range(self.cfg['null_families']))
        dump(folder/'joint.json', dict(**bounds(joint, self.cfg['null_families']),
             family='any acceptance over six fixed r000 hosts and Original; fresh wrong-key family',
             not_scope='not all repeats/years, adversarial attacks, operational prevalence or message recovery'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--stage', required=True, choices=['initialize', 'data', 'reference', 'repetitions', 'nulls'])
    args = ap.parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError('Use 1..4 workers')
    Run(args.output, args.workers).execute(args.stage)


if __name__ == '__main__':
    main()
