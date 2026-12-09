#!/usr/bin/env python3
"""Read-only evidence checks; write checks only to the new experiment directory."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import evaluate_detection_science_v3 as e
cal=e.cal;b=e.b;OUT=e.OUT

def read(path):return json.loads(Path(path).read_text())

def controls():
    alpha=read(OUT/'thresholds.json')['AK_alpha'];rows=[]
    root=b.read_hex_root(b.ROOT/'keys/watermark_v1.key')
    key=b.manifest_key(root,'embed_001');wrong=b.manifest_key(root,'wrong_001')
    for start in [1305,1357]:
        points=e.eligible();folder=OUT/f'extension_{start}_{start+52}'
        for p in [p for p in points if p['method']!='SRP-WM']:
            r=read(folder/'short/points'/p['point_id']/'result.json')
            accept=lambda d:bool(d['native_p']<alpha) if p['method']=='AK' else bool(d['claim_accept'])
            rows.append(dict(point_id=p['point_id'],method=p['method'],start=start,
                original_accepted=accept(r['detection']['original']),wrong_accepted=accept(r['detection']['wrong'])))
        srps=[p for p in points if p['method']=='SRP-WM'];d=e.load_data(start+52-676,start+52)
        arrays=[d['x']];recs=[]
        for p in srps:
            path=folder/'long/points'/p['point_id'];r=read(path/'result.json');recs.append(r)
            assert b.sha(path/'candidate_676.nc')==r['full_host_sha256']
            with b.netCDF4.Dataset(path/'candidate_676.nc') as nc:
                arrays.append(np.asarray(nc['sst'][:]).reshape(676,-1)[:,d['idx']].T.copy())
        positive=cal.srp_decode_many(arrays,key);negative=cal.srp_decode_many(arrays[1:],wrong)
        for p,r,po,ne in zip(srps,recs,positive[1:],negative):
            assert po['coded_bits']==r['detection']['marked']['coded_bits']
            rows.append(dict(point_id=p['point_id'],method=p['method'],start=start,
                original_accepted=bool(cal.matched(positive[0])),wrong_accepted=bool(cal.matched(ne)),
                native_positive_all_coded_bits_equal=True))
        print('extension negative controls',start,'completed',flush=True)
    b.dump(OUT/'extension_negative_controls.json',dict(status='COMPLETE',points=rows,
        judgments=len(rows)*2,false_accepts=sum(r['original_accepted']+r['wrong_accepted'] for r in rows),
        scope='one correct-key Original and one fixed wrong-key/reference check per extension candidate; descriptive checks, not a fresh 60-draw error-rate bound'))

def final():
    checks=[];protocol=cal.protocol();alpha=read(OUT/'thresholds.json')['AK_alpha']
    assert b.sha(OUT/'thresholds.json')==(OUT/'thresholds.sha256').read_text().strip()
    assert b.sha(b.ROOT/'configs/rp1/rp1_confirmation_registry_v2.json')==protocol['scientific_registry_sha256']
    checks.append('fixed protocol, detector thresholds and scientific tolerances unchanged')
    ds={s:[read(p) for p in sorted((OUT/'draws'/s).glob('*.json'))] for s in ['calibration','validation']}
    assert len(ds['calibration'])==20 and len(ds['validation'])==60
    all_draws=ds['calibration']+ds['validation'];assert len({d['key_id'] for d in all_draws})==80
    assert len({d['key_sha256'] for d in all_draws})==80
    accept=lambda v:bool(v['p']<alpha) if 'p' in v else bool(v['accept'])
    k=sum(any(accept(v) for p in d['points'].values() for v in p.values()) for d in ds['validation'])
    det=read(OUT/'detection_summary.json');assert k==det['trial_any_false_accept']['k']
    assert cal.upper(k,60)==det['trial_any_false_accept']['upper95']
    assert (OUT/'thresholds.json').stat().st_mtime<min(p.stat().st_mtime for p in (OUT/'draws/validation').glob('*.json'))
    checks.append('20 calibration and 60 disjoint validation draws; frozen threshold precedes validation; group-wise error bound recomputed')
    assert read(OUT/'equivalence.json')['status']=='PASS' and read(OUT/'integration_tests.json')['status']=='PASS'
    checks.append('native detector equivalence and meaningful integration checks pass')
    generation_hash=b.sha(OUT/'generation_source_snapshot.py');count=0
    for start in [1305,1357]:
        for branch in ['short','long']:
            folder=OUT/f'extension_{start}_{start+52}'/branch
            assert b.sha(folder/'protocol.json')==(folder/'protocol.sha256').read_text().strip()
            assert read(folder/'protocol.json')['source_sha256']==generation_hash
            for rp in sorted((folder/'points').glob('*/result.json')):
                r=read(rp);assert r['status']=='COMPLETE' and r['roundtrip_exact']
                assert b.sha(rp.parent/'candidate.nc')==r['candidate_sha256']
                if branch=='long':assert b.sha(rp.parent/'candidate_676.nc')==r['full_host_sha256']
                count+=1
    assert count==104;checks.append('104 saved extension candidates, 6 full SRP hosts and generation source verified')
    science=read(OUT/'scientific_summary.json');assert len(science['points'])==52
    assert science['weeks']==156 and science['complete_seasons']==11
    assert science['original_warm_weeks']==53 and science['original_non_warm_weeks']==103
    for p in science['points']:
        assert p['T3']['episode_durations_original']==[53]
        assert p['T4']['complete_season_count']==11
        assert p['statuses']==e.scientific_status(p['T2'],p['T3'],p['T4'],read(b.ROOT/'configs/rp1/rp1_confirmation_registry_v2.json')['tasks'])
        if p['method']=='SRP-WM':assert p['scientific_source']['rule']=='one coherent long-host candidate'
    identity=read(OUT/'scientific_identity.json');assert identity['status']=='PASS'
    assert identity['T2']['regional_anomaly_mae']==0 and identity['T3']['label_disagreement_count']==0 and identity['T4']['seasonal_anomaly_mae']==0
    checks.append('52 scientific rows; identical Original has zero change; 156 weeks, 11 complete seasons and one full 53-week event; classifications recomputed')
    control=read(OUT/'extension_negative_controls.json');assert control['judgments']==208
    checks.append('208 extension negative spot checks retained separately from formal calibration')
    pilot=read(OUT/'pilot_preservation_manifest.json')
    assert len(pilot)==504
    assert all((b.ROOT/p).exists() and b.sha(b.ROOT/p)==h for p,h in pilot.items())
    historical=read(OUT/'historical_preservation_check.json');assert historical['status']=='PASS' and historical['preserved_file_count']==4138
    checks.append('504 pilot files and 4138 historical low-distortion files unchanged')
    csvrows=list(csv.DictReader((OUT/'all_parameter_results.csv').open()));assert len(csvrows)==64
    assert {r['point_id'] for r in csvrows}=={f'p{i:03d}' for i in range(1,65)}
    checks.append('all 64 original parameter points retained, including nondetectable points')
    b.dump(OUT/'final_verification.json',dict(status='PASS',checks=checks,extension_negative_false_accepts=control['false_accepts'],rp2_started=False))
    paths=[Path(__file__),Path(e.__file__),Path(cal.__file__),Path(__file__).with_name('report_detection_science_v3.py')]
    paths += [OUT/n for n in ['protocol.json','thresholds.json','scientific_summary.json','detection_summary.json','all_parameter_results.csv','science_window_amendment.json','scientific_series_rule.json','final_verification.json']]
    paths += [b.ROOT/p for p in ['configs/rp1/rp1_detection_science_execution_v3.json','docs/RP1_Detection_and_Scientific_Results_v3.0.md','docs/RP1_Detection_and_Scientific_Evaluation_v3.0.md']]
    b.dump(OUT/'final_source_and_result_manifest.json',{str(p.relative_to(b.ROOT)):b.sha(p) for p in paths})
    print('Final verification PASS',len(checks),'checks; extension negative false accepts',control['false_accepts'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['controls','final']);args=parser.parse_args()
    {'controls':controls,'final':final}[args.stage]()
