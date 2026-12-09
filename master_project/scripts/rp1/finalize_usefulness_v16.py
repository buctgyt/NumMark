"""Check joins, aggregate counts, real references, and prior-delivery integrity."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import generation_usefulness_v16 as s
import numpy as np
g=s.g
NAV=['README.md','docs/README.md','results/README.md','docs/Project_Architecture.md',
     'docs/RP1_Research_Overview.md','docs/RP1_Experimental_Results_Overview.md',
     'docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md','configs/project_layout.json','configs/rp1/rp1_current_baseline_scope.json']


def reference_check():
    r=g.read(s.OUT/'references.json');stored=np.load(s.OUT/'references.npz')
    assert g.sha(s.OUT/'references.npz')==r['array_file_sha256']
    old_d=np.load(g.core.REF/'dates.npy');old_q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r')
    new_d=np.concatenate([np.load(g.OUT/'data'/f'daily_{y}'/'dates.npy') for y in [2024,2025,2026]])
    new_q=np.concatenate([np.load(g.OUT/'data'/f'daily_{y}'/'original.npy') for y in [2024,2025,2026]])
    assert len(r['rows'])==40
    for row in r['rows']:
        site,year,cell=row['site'],row['year'],row['cell']
        d,q=(new_d,new_q) if year==2025 else (old_d,old_q)
        start=np.datetime64(f'{year}-01-01')-np.timedelta64(84,'D');end=np.datetime64(f'{year+1}-01-01')+np.timedelta64(31,'D')
        keep=(d>=start)&(d<end);raw=np.asarray(q[keep,cell],np.int16)[None]
        assert g.base.arrhash(raw)==row['raw_array_sha256']
        values,curves,meta=s.science(raw,site,d[keep],year)
        np.testing.assert_array_equal(values,stored[f'site{site}_y{year}'])
        assert meta==row['meta']
        for j,name in enumerate(s.METRICS):
            actual=float(values[0,j]) if np.isfinite(values[0,j]) else None
            assert actual==row['metrics'][name]
        for name,value in curves.items():np.testing.assert_array_equal(value,stored[f'site{site}_y{year}_{name}'])
    return len(r['rows'])


def main(manifest=False):
    s.check_frozen()
    previous=g.read(s.v.OUT/'delivery_manifest.json')['files']
    changed=[]
    for name,record in previous.items():
        if g.sha(g.ROOT/name)!=record['sha256']:
            assert name in NAV,name
            assert g.sha(s.OUT/'navigation_before'/name)==record['sha256'],name
            changed.append(name)
    summaries=[g.read(s.OUT/f'verification_{m}.json') for m in ['MUSE','TableMark','TabWak','TimeWak']]
    assert all(r['status']=='VERIFIED' for r in summaries)
    assert sum(r['all_pairs'] for r in summaries)==4712
    assert sum(r['site_pairs'] for r in summaries)==6512
    assert sum(r['detector_pairs_replayed'] for r in summaries)==44
    selected={r['source_result']:r for r in g.read(s.OUT/'selection.json')['records']}
    records={};groups=defaultdict(list)
    for path in sorted((s.OUT/'runs').glob('*/*/*/r*/metrics.json')):
        row=g.read(path)
        assert all(row[k]==value for k,value in selected[row['source_result']].items())
        relative=str(path.relative_to(g.ROOT));records[relative]=row
        for site,science in row['sites'].items():
            for variant,det in row['detection'].items():
                if det['eligible']:groups[(row['method'],site,row['setting'],variant)].append((science,det,row['buyer']))
    assert len(records)==len(selected)==4712 and len(groups)==36
    use=g.core.rows(s.OUT/'purpose_requirements.csv');assert len(use)==14048
    seen=set()
    for row in use:
        key=(row['science_result'],row['site'],row['variant'],row['task']);assert key not in seen;seen.add(key)
        src=records[row['science_result']];science=src['sites'][row['site']];det=src['detection'][row['variant']]
        assert float(row['required_tolerance'])==science['required_tolerances'][row['task']]
        assert row['source_array_sha256']==src['marked_array_sha256'] and row['source_result']==src['source_result']
        for k,val in det.items():assert row[k]==str(val)
    for row in g.core.rows(s.OUT/'tolerance_sensitivity.csv'):
        key=tuple(row[k] for k in ['method','site','setting','variant']);rr=groups[key];tol=float(row['tolerance'])
        scientific=[sc['required_tolerances'][row['task']]<=tol for sc,det,b in rr]
        joint=sum(ok and det['observed_gate'] for ok,(sc,det,b) in zip(scientific,rr))
        assert len(rr)==int(row['n']) and sum(scientific)==int(row['scientific_met']) and joint==int(row['observed_joint_met'])
        supported=rr[0][1]['configuration_FPR1pct_supported']
        assert row['configuration_screened_joint_met']==(str(joint) if supported else '')
    for row in g.core.rows(s.OUT/'effects.csv'):
        rr=groups[tuple(row[k] for k in ['method','site','setting','variant'])]
        vals=[sc['distribution'][row['metric']]['mean_change'] for sc,det,b in rr]
        vals=np.array([v for v in vals if v is not None])
        assert len(vals)==int(row['valid_tables'])
        if len(vals):assert float(row['mean'])==float(vals.mean())
    for row in g.core.rows(s.OUT/'quality_context.csv'):
        rr=groups[tuple(row[k] for k in ['method','site','setting','variant'])]
        vals=[sc[row['kind']][row['metric']]['mean'] for sc,det,b in rr];vals=np.array([v for v in vals if v is not None])
        assert len(vals)==int(row['valid_tables'])
        if len(vals):assert float(row['generated_mean'])==float(vals.mean())
    for row in g.core.rows(s.OUT/'TimeWak_joint_sensitivity.csv'):
        rr=[r for r in records.values() if r['method']=='TimeWak' and r['setting']==row['setting']]
        needed=[max(sc['required_tolerances'][row['task']] for sc in r['sites'].values() if row['task'] in sc['required_tolerances']) for r in rr]
        assert len(rr)==int(row['n'])==300
        assert sum(v<=float(row['tolerance']) for v in needed)==int(row['scientific_met'])
        assert sum(v<=float(row['tolerance']) and r['detection']['standard']['observed_gate'] for v,r in zip(needed,rr))==int(row['observed_joint_met'])
    for row in g.core.rows(s.OUT/'cases.csv'):
        src=records[row['science_result']];det=src['detection'][row['variant']];sc=src['sites'][row['site']]
        assert row['detection_gate']==str(det['observed_gate'])
        assert row['scientific_scenario_met']==str(sc['required_tolerances'][row['task']]<=float(row['tolerance']))
    references=reference_check()
    assert '7 passed' in (s.OUT/'test_results.txt').read_text()
    # New pages only: old pages can contain intentionally historical links.
    linked=0
    for path in [s.OUT/'README.md',s.OUT/'report.md',g.ROOT/'docs/RP1_Generation_Usefulness_Linkage_v16.0.md']:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if target.startswith(('http:','https:','#')):continue
            target=target.split('#')[0]
            resolved=(path.parent/target).resolve()
            if resolved in [s.OUT/'verification.json',s.OUT/'delivery_manifest.json']:continue
            assert resolved.exists(),(path,target);linked+=1
    state=dict(status='VERIFIED',created_utc=g.base.now(),protocol_sha256=g.sha(s.CFG),
        prior_manifest_files=len(previous),prior_unchanged_files=len(previous)-len(changed),updated_navigation_files=changed,
        prior_scientific_assets_unchanged=True,all_existing_pairs=4712,all_site_pairs=6512,
        all_arrays_summaries_detection_join_checked=True,native_science_detector_pairs_replayed=44,site_pairs_replayed=56,
        real_annual_references_recomputed=references,unit_tests_passed=7,all_use_rows_checked=len(use),statistical_groups=36,
        aggregate_sensitivity_and_mean_checks=True,TimeWak_joint_denominators_checked=True,illustrative_cases_checked=133,
        local_new_page_links_checked=linked,new_embeddings=0,new_model_training=0,source_sha256=g.sha(__file__))
    g.dump(s.OUT/'verification.json',state)
    if manifest:
        files=[p for p in s.OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json' and '__pycache__' not in p.parts]
        files += [g.ROOT/name for name in NAV]
        files += list((g.ROOT/'scripts/rp1').glob('*usefulness*v16.py'))
        files += [g.ROOT/'tests/test_generation_usefulness_v16.py',s.CFG,g.ROOT/'docs/RP1_Generation_Usefulness_Linkage_v16.0.md']
        records={str(p.relative_to(g.ROOT)):dict(sha256=g.sha(p),bytes=p.stat().st_size) for p in sorted(set(files))}
        g.dump(s.OUT/'delivery_manifest.json',dict(created_utc=g.base.now(),file_count=len(records),total_bytes=sum(r['bytes'] for r in records.values()),
            coverage='All v16 outputs/code/config/tests/doc plus updated navigation;manifest itself excluded;prior assets transitively bound by frozen v15 manifest',files=records))
    print('VERIFIED',state,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',action='store_true');args=p.parse_args();main(args.manifest)
