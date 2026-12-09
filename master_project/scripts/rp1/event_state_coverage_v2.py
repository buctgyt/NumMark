"""Extend frozen weekly event definitions to every archived complete 364-week candidate.

No embedding, refitting, threshold selection, new continuous metric or RP2 work.
Regional/proxy results are explicitly reused; the other three tasks are recomputed.
"""
import os
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '2'
import json
from pathlib import Path
import numpy as np
import event_state_completion_v1 as m

b, prior, ROOT = m.b, m.prior, m.ROOT
OUT = ROOT / 'results/rp1_event_state_coverage_v2'
REG = ROOT / 'configs/rp1/rp1_event_state_coverage_v2.json'
START, STOP = m.START, m.STOP


def catalog():
    points = []
    for p in prior.points():
        folder = prior.OUT / 'points' / p['point_id']
        r = prior.read(folder / 'nino34.json')
        points.append(dict(**p, science_dir=str(folder.relative_to(ROOT)),
                           sources=r['source_files'], detection_by_host=r['detection_by_host']))
    for path, science in [
        ('results/rp1_baseline_expansion_v3/tabularmark/saved_candidates.json',
         'results/rp1_baseline_expansion_v3/tabularmark/science'),
        ('results/rp1_method_science_v4/saved_candidates.json', 'results/rp1_method_science_v4/science')]:
        rows = prior.read(ROOT / path)
        for pid in dict.fromkeys(r['point_id'] for r in rows):
            rr = sorted([r for r in rows if r['point_id'] == pid], key=lambda r: r['host'][0])
            assert sorted(r['host'][0] for r in rr) == list(range(START, STOP, 52))
            method = rr[0].get('method', 'TabularMark')
            points.append(dict(point_id=pid, method=method, science_dir=f'{science}/{pid}',
                               parameters={k: rr[0][k] for k in ['p_C', 'n_w', 'k', 'n_pairs', 'group_weeks', 'm', 'max_delta_C'] if k in rr[0]},
                               sources=[dict(file=r['file'], sha256=r['sha256'], host=r['host']) for r in rr],
                               detection_by_host=[r['positive']['accepted'] for r in rr]))
    assert len(points) == 72 and len({p['point_id'] for p in points}) == 72
    return points


def load_candidate(p, ds):
    if p['method'] == 'SRP-WM':
        s, = p['sources']; path = ROOT / s['file']; assert b.sha(path) == s['sha256']
        with b.netCDF4.Dataset(path) as nc:
            z = np.asarray(nc['sst'][-364:]).reshape(364, -1)[:, ds[START]['idx']]
        assert np.isfinite(z).all()
        return z
    parts = []
    for s, start in zip(p['sources'], range(START, STOP, 52)):
        assert s.get('host', [start, start+52]) == [start, start+52]
        path = ROOT / s['file']; assert b.sha(path) == s['sha256']
        before = b.START, b.STOP; b.START, b.STOP = start, start+52
        packed = p['method'] in ['AK', 'HGW-OISST-adapted']
        try:
            z = b.read_nc(path, ds[start], packed=packed, ascending=p['method'] == 'ST-Mark').T
        finally:
            b.START, b.STOP = before
        parts.append(z.astype(float)*.01 if packed else z)
    return np.concatenate(parts)


def event_records(events, axis, low, high, unit):
    return [dict(**e, start_date=str(axis[e['start']]), end_date=str(axis[e['end']]),
                 confirmed_date=str(axis[e['confirmed_at']]),
                 fully_marked_interval=bool(axis[e['start']] > low and axis[e['end']] < high), unit=unit)
            for e in events if axis[e['end']] >= low and axis[e['start']] <= high]


def run():
    OUT.mkdir(exist_ok=True)
    points = catalog()
    inputs = [m.REG, m.OUT/'grid_reference.npz', m.OUT/'relative_reference.npz',
              prior.OUT/'Original_reference.json', ROOT/'data/processed/oisst_train_original.nc',
              Path(m.__file__), Path(prior.__file__), ROOT/'scripts/rp1/science_extensions_v5.py',
              ROOT/'scripts/rp1/scan_baseline_parameters_v3.py', ROOT/'scripts/rp1/evaluate_detection_science_v3.py']
    inputs += [ROOT/p['science_dir']/(r['id']+'.json') for p in points for r in prior.REGIONS]
    cfg = dict(created_at=prior.stamp(), points=points, eval_indices=[START, STOP],
               inputs={str(p.relative_to(ROOT)): b.sha(p) for p in inputs},
               script_sha256=b.sha(__file__), frozen_definition_config=str(m.REG.relative_to(ROOT)),
               selection='All 72 existing full-period candidates; preserve detection failures. No result-based exclusion.',
               grid_primary='Direct SST minus frozen climatology, direct sum of four trailing anomalies, strict > frozen q90.',
               DMI_context='Original outside marked period; report all 364 and fully dependent interior 350 weeks (exclude first/last 7).',
               reused_tasks=['regional_weekly_warm', 'nino34_weekly_proxy'],
               recomputed_tasks=['relative_nino_persistence', 'IOD_persistence', 'grid_weekly_warm'],
               new_continuous_metrics=False, RP2=False,
               detection='Reuse recorded fixed-threshold detections; this run provides no new FPR or embedding-key evidence.')
    assert not REG.exists(), 'Preserve prior run; use a new output version'
    m.dump(REG, cfg)
    ref = prior.read(prior.OUT/'Original_reference.json')
    dates, weeks = np.array(ref['dates']), np.array(ref['iso_weeks'])
    grid, rel = np.load(m.OUT/'grid_reference.npz'), np.load(m.OUT/'relative_reference.npz')
    ds = {a: prior.old.load_data(a, a+52) for a in range(START, STOP, 52)}
    original = np.concatenate([ds[a]['x'].T for a in ds])
    history = prior.old.load_data(START-3, START)['x'].T
    fixed = grid['climatology'][weeks[START-3:STOP]-1]
    threshold = grid['threshold'][weeks[START:STOP]-1]
    def classify(y):
        a = np.concatenate([history, y])-fixed
        return m.rolling(a, 4)[3:] > threshold
    np.testing.assert_array_equal(classify(original), grid['labels'])
    lat, lon = grid['lat'], grid['lon']; w = np.cos(np.deg2rad(lat))
    sels = [(abs(lat)<=5)&(lon>=190)&(lon<=240), abs(lat)<=20]
    months = np.array([d[:7] for d in dates]); groups = [np.flatnonzero(months==s) for s in rel['months']]
    aa = rel['monthly']-rel['climatology'][np.array([int(s[5:])-1 for s in rel['months']])]
    eligible = rel['eligible']; centers = rel['centers']
    odmi = np.array(ref['regions']['wtio']['anomaly'])-np.array(ref['regions']['setio']['anomaly'])
    ol, oc, oe = m.sustained_dmi(odmi)
    m.dump(OUT/'Original_IOD_events.json', event_records(oe, dates, dates[START], dates[STOP-1], 'week'))
    stats, changes, episodes, point_rows = [], [], [], []
    regions = [dict(id='global', lat=[-90,90], lon=[0,360])]+prior.REGIONS
    for p in points:
        pid, method = p['point_id'], p['method']; y = load_candidate(p, ds)
        delta = y-original; metadata = dict(point=pid, method=method, detectable=all(p['detection_by_host']))
        rows = []
        def score(task, region, a, z, subset='all'):
            r = dict(**metadata, task=task, region=region, subset=subset, **m.state_metrics(a,z))
            rows.append(r)
            return r
        anoms = {}
        for reg in prior.REGIONS:
            r = prior.read(ROOT/p['science_dir']/(reg['id']+'.json'))
            ev = r['event']; score('regional_weekly_warm', reg['id'], np.array(ev['original_event_labels'], int), np.array(ev['candidate_event_labels'], int))
            anoms[reg['id']] = np.array(r['regional']['candidate_anomaly'])
            if reg['id'] == 'nino34':
                def proxy(a): return np.where(a>.5,1,np.where(a<-.5,-1,0))
                score('nino34_weekly_proxy', 'nino34', proxy(np.array(r['regional']['original_anomaly'])), proxy(anoms['nino34']))
        dn = np.zeros((len(dates),2))
        for k, sel in enumerate(sels): dn[START:STOP,k] = delta[:,sel]@w[sel]/w[sel].sum()
        dm = np.array([dn[g].mean(axis=0) for g in groups]); tri = m.rolling(aa+dm,3)[2:]
        values = (tri[:,0]-tri[:,1])*float(rel['scale']); ll, cc, ee = m.sustained_dmi(values,.5,5)
        for kind, a, z in [('retrospective',rel['labels'],ll),('confirmed',rel['confirmed'],cc)]:
            score('relative_nino_'+kind, 'nino34_minus_tropics', a[eligible], z[eligible], 'fully_marked_72_months')
            for i in np.flatnonzero(eligible&(a!=z)):
                changes.append(dict(**metadata, task='relative_nino_'+kind, date=str(centers[i]), Original=int(a[i]), candidate=int(z[i]), original_value=float(rel['relative'][i]), candidate_value=float(values[i])))
        episodes.append(dict(**metadata, task='relative_nino', events=event_records(ee, centers, '2014-03','2020-10','season_center_month')))
        cdmi = odmi.copy(); cdmi[START:STOP] = anoms['wtio']-anoms['setio']
        dl, dc, de = m.sustained_dmi(cdmi)
        for kind,a,z in [('retrospective',ol,dl),('confirmed',oc,dc)]:
            score('IOD_'+kind, 'wtio_minus_setio', a[START:STOP],z[START:STOP])
            score('IOD_'+kind, 'wtio_minus_setio', a[START+7:STOP-7],z[START+7:STOP-7], 'fully_marked_350_weeks')
            for i in np.flatnonzero(a[START:STOP]!=z[START:STOP])+START:
                changes.append(dict(**metadata,task='IOD_'+kind,date=str(dates[i]),Original=int(a[i]),candidate=int(z[i]),original_value=float(odmi[i]),candidate_value=float(cdmi[i])))
        episodes.append(dict(**metadata,task='IOD', events=event_records(de,dates,dates[START],dates[STOP-1],'week')))
        labels = classify(y)
        for reg in regions:
            sel = (lat>=reg['lat'][0])&(lat<=reg['lat'][1])&prior.lonmask(lon,reg['lon'])
            a,z = grid['labels'][:,sel].astype(int), labels[:,sel].astype(int)
            score('grid_weekly_warm',reg['id'],a,z)
            score('grid_weekly_warm',reg['id'],a[3:],z[3:],'fully_marked_361_weeks')
        comps = np.array([m.spatial_components(a,grid['indices'],grid['areas_km2']) for a in labels])
        np.savez_compressed(OUT/f'{pid}.npz',grid_labels=labels, component_count=comps[:,0],largest_component_area_km2=comps[:,1],
                            relative=values,relative_labels=ll,relative_confirmed=cc,monthly_delta=dm,
                            DMI=cdmi,IOD_labels=dl,IOD_confirmed=dc)
        stats.extend(rows); m.dump(OUT/'points'/f'{pid}.json',dict(**p,results=rows))
        primary=[r for r in rows if r['subset'] in ['all','fully_marked_72_months']]
        point_rows.append(dict(**metadata, strict_weekly_label_status='不满足' if any(r['changes'] for r in primary) else '证据不足' if any(r['label_status']=='证据不足' for r in primary) else '满足',
                               regional_changes=sum(r['changes'] for r in rows if r['task']=='regional_weekly_warm'),
                               relative_changes=next(r['changes'] for r in rows if r['task']=='relative_nino_retrospective'),
                               IOD_changes=next(r['changes'] for r in rows if r['task']=='IOD_retrospective'),
                               global_grid_changes=next(r['changes'] for r in rows if r['task']=='grid_weekly_warm' and r['region']=='global')))
        print(pid,method,point_rows[-1],flush=True)
    m.savecsv(OUT/'state_results.csv',stats);m.savecsv(OUT/'point_summary.csv',point_rows)
    m.dump(OUT/'persistent_label_changes.json',changes);m.dump(OUT/'candidate_events.json',episodes)
    m.dump(OUT/'completion.json',dict(status='COMPLETE',points=len(points),methods=len({p['method'] for p in points}),
        saved_files_checked=sum(len(p['sources']) for p in points),config_sha256=b.sha(REG),script_sha256=b.sha(__file__),
        outputs={str(p.relative_to(OUT)):b.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix in ['.json','.csv','.npz']},
        new_continuous_metrics=False,RP2=False))

if __name__ == '__main__': run()
