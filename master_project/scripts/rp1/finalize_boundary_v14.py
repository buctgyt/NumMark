"""Cross-check counts, tables, TIN numerical repair, unchanged prior assets."""
from pathlib import Path
from collections import Counter
import re
import numpy as np
import boundary_validation_v14 as b
import generation_adapters_v14 as a
g=b.g;OUT=b.OUT
MUTABLE=['README.md','docs/README.md','results/README.md','docs/Project_Architecture.md','docs/RP1_Research_Overview.md','docs/RP1_Experimental_Results_Overview.md','docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md','configs/project_layout.json','configs/rp1/rp1_current_baseline_scope.json']

def main():
    for cfg in [g.read(g.CFG),g.read(b.CFG),g.read(a.OUT/'protocol.json')]:
        for name,h in cfg['source_sha256'].items():assert g.sha(g.ROOT/name)==h,name
    prior=g.read(g.OUT/'delivery_manifest.json');changed=[]
    for name,record in prior['files'].items():
        if g.sha(g.ROOT/name)!=record['sha256']:changed.append(name)
    assert set(changed)<=set(MUTABLE),changed
    assert g.read(OUT/'prior_delivery_before_index_update.json')['mismatches']==[]
    reports=[g.read(OUT/'verification_candidates.json'),g.read(OUT/'verification_reconstruction_weekly_2019.json'),g.read(a.OUT/'verification.json')]
    assert all(r['status']=='VERIFIED' for r in reports)
    counts={'all_trials.csv':763,'main23_boundaries.csv':23,'purpose_comparison.csv':3052,'reconstruction_all.csv':1012,'repeat_summary.csv':12,'controls_comparison.csv':96,'mechanism_trace_all23.csv':138,'literature_progress.csv':33}
    tables={name:g.core.rows(OUT/name) for name in counts}
    for name,n in counts.items():assert len(tables[name])==n,(name,len(tables[name]),n)
    assert Counter(r['batch'] for r in tables['all_trials.csv'])=={'v13':483,'v14':280}
    assert len({r['method'] for r in tables['main23_boundaries.csv']})==23
    trials={(r['batch'],r['dataset'],r['point'],r['repeat']):r for r in tables['all_trials.csv']}
    for r in tables['purpose_comparison.csv']:
        source=trials[(r['batch'],r['dataset'],r['point'],r['repeat'])]
        for field in ('method','detected','observed_gate','information_bits','side_bytes','artifact_path','constraint_status'):assert r[field]==source[field],(r,field)
        if r['task'] in ('MHW_membership','MHW_category','DHW_ge4','DHW_ge8'):
            target=(r['observed_gate']=='True' and int(r['changes'])==0);assert (r['joint_requirement_met']=='True')==target
    for r in tables['repeat_summary.csv']:
        rr=[g.read(p) for p in (OUT/'runs'/r['dataset']/r['point']).glob('r*/metrics.json')];assert len(rr)==int(r['n'])
        assert sum(x['observed_gate'] for x in rr)==int(r['gate'])
        if r['dataset'].startswith('daily'):
            assert sum(x['observed_gate'] and x['MHW_changes']==0 for x in rr)==int(r['MHW_joint'])
            assert sum(x['observed_gate'] and x['DHW_ge4_changes']==x['DHW_ge8_changes']==0 for x in rr)==int(r['DHW48_joint'])
    for file in list((a.OUT/'runs').glob('*/*/*/r*/detection.json'))+list((a.OUT/'timewak/runs').glob('*/r*/detection.json')):
        d=g.read(file)
        if 'scores' in d:
            for k,v in d['scores'].items():assert d['accepted'][k]==(v>=d['threshold'])
        else:
            assert d['accepted']['marked']==(d['BER']==0);assert d['unmarked_registry_matches']==[0]
    norm=np.load(a.OUT/'timewak/normalization.npz')
    for key,end in [('train_starts','2007-01-01'),('validation_starts','2011-01-01')]:assert np.all(norm[key].astype('datetime64[D]')+np.timedelta64(479,'D')<np.datetime64(end))
    # Regenerate all480 TIN test fingerprints, then verify the numerical repair.
    import tin_scale_boundary_v14 as t
    import tin_numerical_audit_v14 as tn
    old=t.old;cal=g.read(old.OUT/'TIN/calibration.json');coords=dict(np.load(g.core.REF/'coordinates.npz'));scale=g.read(g.core.REF/'extraction.json')['scale_factor'];saved=np.load(t.OUT/'fingerprints.npz');n=0
    for zscale in (.1,1.,10.):
        for year in (2024,2025):
            q=np.load(g.OUT/'data'/f'daily_{year}'/'original.npy');ix=np.linspace(0,len(q)-1,20,dtype=int)
            for region in range(4):
                tri=old.triangles(coords,region);actual=np.array([old.fingerprint(q[i].astype(float)*scale,coords,tri,cal['mean'],cal['std']/zscale)[0] for i in ix]);np.testing.assert_array_equal(actual,saved[f'z{zscale}_{year}_r{region}']);n+=len(actual)
                assert all(tn.nc(fp,fp)==1. for fp in actual)
    thresholds={float(r['zscale']):r['threshold'] for r in g.read(tn.OUT/'calibration.json')}
    tinrows=g.core.rows(tn.OUT/'detections.csv');assert len(tinrows)==1440
    for r in tinrows:
        zz=float(r['zscale']);yy=int(r['year']);region=int(r['region']);j=int(r['index']);fp=saved[f'z{zz}_{yy}_r{region}'][j]
        other=fp if r['kind']=='self' else saved[f'z{zz}_{yy}_r{region}'][(j+1)%20] if r['kind']=='other_date' else saved[f'z{zz}_{yy}_r{(region+1)%4}'][j]
        score=tn.nc(fp,other);assert float(r['score'])==score;assert (r['calibrated_accepted']=='True')==(score>=thresholds[zz])
    assert all(v>1 for v in thresholds.values())
    # Plot uses a separate pre-existing environment; no experiment dependencies changed.
    assert (OUT/'figures/conditional_repeat_success.png').stat().st_size>1000
    test=(OUT/'test_results.txt').read_text();assert '33 passed' in test and 'failed' not in test
    record=dict(status='VERIFIED',created_utc=g.base.now(),scope='Conditional boundary evidence for main23;independent4generation andTIN;5evidence gaps retained',
        new_candidates=reports[0],new_reconstruction=reports[1],generation=reports[2],TIN_test_fingerprints_replayed=n,TIN_numerical_detections_checked=1440,
        table_rows=counts,tests_passed=33,previous_delivery_files=prior['file_count'],previous_delivery_unchanged_before_navigation=True,
        changed_prior_navigation_only=changed,old_scientific_assets_and_sources_unchanged=True,actual_business_usability='not evaluated',source_sha256=g.sha(__file__))
    g.dump(OUT/'verification.json',record)
    docs=[OUT/'README.md',OUT/'report.md',OUT/'boundary_report.md',a.OUT/'report.md',g.ROOT/'docs/RP1_Boundary_Validation_and_Generative_Adapters_v14.0.md']
    bad=[]
    for p in docs:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in link or link.startswith('#'):continue
            target=link.split('#')[0]
            if target.endswith('delivery_manifest.json'):continue
            if not (p.parent/target).exists():bad.append((str(p),link))
    assert not bad,bad
    g.dump(OUT/'navigation_verification.json',dict(status='VERIFIED',new_documents_checked=len(docs),broken_links=bad))
    paths=set(p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json')
    paths.update(g.ROOT/name for name in MUTABLE);paths.add(g.ROOT/'docs/RP1_Boundary_Validation_and_Generative_Adapters_v14.0.md');paths.add(b.CFG)
    paths.update((g.ROOT/'scripts/rp1').glob('*v14.py'));paths.add(g.ROOT/'tests/test_boundary_generation_v14.py')
    files={str(p.relative_to(g.ROOT)):dict(sha256=g.sha(p),bytes=p.stat().st_size) for p in sorted(paths)}
    g.dump(OUT/'delivery_manifest.json',dict(status='VERIFIED_DELIVERY',created_utc=g.base.now(),file_count=len(files),prior_manifest_sha256=g.sha(g.OUT/'delivery_manifest.json'),files=files))
    print('VERIFIED',len(files),'files',counts,flush=True)

if __name__=='__main__':main()
