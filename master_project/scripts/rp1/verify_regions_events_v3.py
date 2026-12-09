#!/usr/bin/env python3
"""Verify saved outputs without changing prior research artifacts."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import expand_regions_events_v3 as m
OUT=m.OUT;b=m.b

def controls():
    alpha=m.read(m.REGISTRY)['detection_thresholds']['AK_alpha'];rows=[]
    for start in range(1409,m.STOP,52):
        for p in [p for p in m.points() if p['method']!='SRP-WM']:
            r=m.read(m.source(p,start)/'result.json');accept=lambda z:bool(z['native_p']<alpha) if p['method']=='AK' else bool(z['claim_accept'])
            rows.append(dict(point_id=p['point_id'],method=p['method'],host=[start,start+52],positive=accept(r['detection']['marked']),
               original_accepted=accept(r['detection']['original']),wrong_accepted=accept(r['detection']['wrong'])))
    pp=[p for p in m.points() if p['method']=='SRP-WM'];d=m.old.load_data(m.STOP-676,m.STOP);arrays=[d['x']];recs=[]
    for p in pp:
        folder=OUT/'srp_final_676/long/points'/p['point_id'];r=m.read(folder/'result.json');recs.append(r)
        assert b.sha(folder/'candidate_676.nc')==r['full_host_sha256']
        with b.netCDF4.Dataset(folder/'candidate_676.nc') as nc:arrays.append(np.asarray(nc['sst'][:]).reshape(676,-1)[:,d['idx']].T.copy())
    root=b.read_hex_root(m.ROOT/'keys/watermark_v1.key')
    pos=m.cal.srp_decode_many(arrays,b.manifest_key(root,'embed_001'));neg=m.cal.srp_decode_many(arrays[1:],b.manifest_key(root,'wrong_001'))
    for p,r,po,ne in zip(pp,recs,pos[1:],neg):
        assert po['coded_bits']==r['detection']['marked']['coded_bits']
        rows.append(dict(point_id=p['point_id'],method=p['method'],host=[m.STOP-676,m.STOP],positive=bool(m.cal.matched(po)),
           original_accepted=bool(m.cal.matched(pos[0])),wrong_accepted=bool(m.cal.matched(ne)),native_coded_bits_equal=True))
    b.dump(OUT/'extension_negative_controls.json',dict(status='COMPLETE',rows=rows,positive_accepted=sum(r['positive'] for r in rows),positive_total=len(rows),
        judgments=2*len(rows),false_accepts=sum(r['original_accepted']+r['wrong_accepted'] for r in rows),
        scope='fixed correct-key Original and wrong_001/swapped-reference checks; not a new distributional FPR estimate'))
    print('Controls complete',len(rows),'positive files',sum(r['positive'] for r in rows),'detected',flush=True)

def final():
    checks=[];reg=m.read(m.REGISTRY);assert b.sha(m.REGISTRY)==(OUT/'registry.sha256').read_text().strip()
    assert b.sha(m.ROOT/reg['source'])==reg['source_sha256'];assert b.sha(m.PRIOR/'thresholds.json')==reg['detection_thresholds_sha256']
    assert b.sha(m.ROOT/'configs/rp1/rp1_confirmation_registry_v2.json')==reg['threshold_source_sha256']
    assert m.read(OUT/'integration_tests.json')['status']=='PASS'
    checks.append('region registry, Original file, fixed detector/scientific thresholds and integration checks verified')
    folders=[OUT/f'block_{s}_{s+52}' for s in range(1409,m.STOP,52)]+[OUT/'srp_final_676/long']
    generation_hash=b.sha(OUT/'generation_source.py');count=0
    for folder in folders:
        assert b.sha(folder/'protocol.json')==(folder/'protocol.sha256').read_text().strip()
        protocol=m.read(folder/'protocol.json');assert protocol['source_sha256']==generation_hash
        assert protocol['reference_sha256']==b.sha(OUT/'Original_reference.json')
        assert protocol['old_generation_source_sha256']==b.sha(Path(m.old.__file__))
        assert protocol['baseline_source_sha256']==b.sha(Path(b.__file__))
        for p in protocol['points']:
            path=folder/'points'/p['point_id'];r=m.read(path/'result.json');assert r['parameters']==p['parameters']
            assert r['status']=='COMPLETE' and r['roundtrip_exact'];assert b.sha(path/'candidate.nc')==r['candidate_sha256']
            if p['method']=='SRP-WM':assert b.sha(path/'candidate_676.nc')==r['full_host_sha256']
            count+=1
    assert count==199;checks.append('196 new short candidates plus 3 coherent SRP hosts: parameters, source versions, hashes, save/read exactness verified')
    ref=m.read(OUT/'Original_reference.json');support=m.read(OUT/'Original_support.json');catalog=m.read(OUT/'Original_event_catalog.json')
    assert sum(s['complete_events'] for s in support)==48 and sum(s['complete_events_at_least4weeks'] for s in support)==24
    assert all(s['positive_weeks']+s['non_event_weeks']==364 and s['complete_seasons']==27 for s in support)
    assert all(e['complete'] for e in catalog)
    assert (OUT/'prepared.json').stat().st_mtime<min((folder/'protocol.json').stat().st_mtime for folder in folders)
    checks.append('Original-only sample/reference saved before generation; 7 regions, 48 full intervals, 24 at least 4 weeks, all non-event weeks retained')
    identity=m.read(OUT/'identity_check.json');assert len(identity)==7 and all(x['zero_change'] for x in identity)
    summary=m.read(OUT/'scientific_summary.json');assert len(summary['rows'])==364 and len(summary['DMI'])==52
    assert len({(r['point_id'],r['region']) for r in summary['rows']})==364
    for r in summary['rows']:
        a,s,e=r['regional'],r['seasonal'],r['event'];orig=np.array(a['original_anomaly']);candidate=np.array(a['candidate_anomaly'])
        assert abs(np.mean(abs(candidate-orig))-a['regional_anomaly_mae'])<1e-14
        assert s['complete_season_count']==27
        oo=np.array(e['original_event_labels']);cc=np.array(e['candidate_event_labels']);assert np.sum(oo!=cc)==e['label_disagreement_count']
        assert np.sum(oo)==e['original_positive_support']
        assert ((np.array(e['rolling_anomaly_candidate'])>np.array(e['frozen_threshold'])).astype(int)==cc).all()
        assert e['frozen_threshold']==ref['regions'][r['region']]['Original_event_metrics']['frozen_threshold']
        assert r['event_intervals']['complete_original_events']==next(x['complete_events'] for x in support if x['region']==r['region'])
        assert r['statuses']['regional']==('满足' if a['regional_anomaly_mae']<=.05 and abs(a['regional_anomaly_bias'])<=.05 and a['regional_anomaly_correlation']>=.99 and (r['region']!='nino34' or a['warm_neutral_cold_state_disagreement']==0) else '不满足')
    checks.append('364 point-region rows and 52 secondary DMI results; metrics and labels recomputed; identical Original yields zero change')
    intervals=list(csv.DictReader((OUT/'event_interval_results.csv').open()));assert len(intervals)==52*48
    table=list(csv.DictReader((OUT/'all_parameter_results.csv').open()));assert len(table)==64
    assert {r['point_id'] for r in table}=={f'p{i:03d}' for i in range(1,65)}
    controls=m.read(OUT/'extension_negative_controls.json');assert controls['positive_total']==199 and controls['judgments']==398
    checks.append('2496 complete interval comparisons, 64 original parameter points and 398 new-host negative checks retained')
    preserved=m.read(OUT/'prior_preservation_manifest.json');changed=[p for p,h in preserved.items() if not (m.ROOT/p).exists() or b.sha(m.ROOT/p)!=h]
    assert not changed,changed
    historical=m.read(OUT/'historical_preservation_check.json');assert historical['status']=='PASS'
    checks.append(f'{len(preserved)} prior scan/calibration/science files and {historical["preserved_file_count"]} historical low-distortion files unchanged')
    b.dump(OUT/'final_verification.json',dict(status='PASS',checks=checks,positive_detected=controls['positive_accepted'],negative_false_accepts=controls['false_accepts'],RP2=False))
    paths=[Path(m.__file__),Path(__file__),Path(__file__).with_name('report_regions_events_v3.py'),Path(__file__).with_name('test_regions_events_v3.py'),m.REGISTRY]
    paths += [OUT/p for p in ['Original_reference.json','Original_event_catalog.json','scientific_summary.json','all_parameter_results.csv','regional_results.csv','changed_labels.csv','event_interval_results.csv','final_verification.json']]
    paths += [m.ROOT/'docs'/p for p in ['RP1_Regions_and_Events_Expansion_v3.0.md','RP1_Regions_and_Events_Results_v3.0.md']]
    b.dump(OUT/'final_manifest.json',{str(p.relative_to(m.ROOT)):b.sha(p) for p in paths});print('Final verification PASS',len(checks),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['controls','final']);args=ap.parse_args();{'controls':controls,'final':final}[args.stage]()
