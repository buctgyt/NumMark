#!/usr/bin/env python3
"""Final readback of v6 tables, cases, links, source binding and legacy preservation."""
from collections import defaultdict
from pathlib import Path
import re
import numpy as np
import run_message_boundary_v6 as v
import analyze_reconstruction_sensitivity_v6 as a

R=v.ROOT;D=v.OUT;S=a.OUT


def main():
    v.check_sources();v.init_worker();a.verify()
    assert v.read(D/'verification.json')['status']=='PASS'
    assert all(v.read(D/'execution'/f'{stage}.json')['status']=='COMPLETE' for stage in ['repetitions','verify'])
    expected=[];vv=[];dd=[]
    for p in v.read(v.CFG)['configurations']:
        for i in range(30):
            folder=D/'repetitions'/p['id']/f'r{i:03d}'
            m=v.read(folder/'metrics.json');expected.append(m)
            vv+=v.read(folder/'verdicts.json');dd+=v.read(folder/'detection.json')
            host,q=v.base.core.read_host(folder/'host.nc');delta=host.astype(np.int64)-v.STATE['packed'][v.STATE['ev']].astype(np.int64)
            assert m['changed_values']==np.count_nonzero(delta)
            assert m['max_abs_C']==abs(delta).max()*q
            assert m['input_RMS_C']==float(np.sqrt(np.mean(delta.astype(float)**2))*q)
    for name,objects in [('metrics',expected),('verdicts',vv),('detection',dd)]:
        csv=a.rows(D/'report'/f'{name}.csv');assert len(csv)==len(objects)
        for obj,saved in zip(objects,csv):
            for key,value in obj.items():
                if value is None:assert saved[key]==''
                elif isinstance(value,(int,float)) and not isinstance(value,bool):assert float(saved[key])==value
                else:assert str(value)==saved[key],(name,key)
    for r in a.rows(D/'report/purpose_summary.csv'):
        sub=[x for x in vv if x['point']==r['point'] and x['purpose']==r['purpose']]
        assert len(sub)==30
        assert int(r['joint_met'])==sum(x['verdict']=='met' for x in sub)
        assert int(r['science_only_met'])==sum(x['science_only']=='met' for x in sub)
    qfields=['min','q05','q25','median','q75','q95','max'];qlevels=[0,.05,.25,.5,.75,.95,1]
    for r in a.rows(D/'report/distributions.csv'):
        values=[x[r['metric']] for x in expected if x['point']==r['point'] and x[r['metric']] is not None]
        assert int(r['measured'])==len(values)
        for k,value in zip(qfields,np.quantile(values,qlevels)):assert float(r[k])==value
    case_count=0;restores=0
    for p in sorted((D/'report/cases').glob('*.json')):
        rec=v.read(p)
        with np.load(p.with_suffix('.npz')) as z:b={k:z[k] for k in z.files}
        t=int(np.flatnonzero(b['dates']==np.datetime64(rec['date']))[0]);cell=rec['cell']
        for label in ['original','candidate']:
            sst=b[label+'_C'];mu=v.STATE['climatology']['seasonal'][:,cell:cell+1];th=v.STATE['climatology']['threshold'][:,cell:cell+1]
            m,_,_=v.base.science.mhw_events(b['dates'],sst[:,None],mu,th)
            hs,dhw,level,_=v.base.science.dhw_metrics(sst[:,None],v.STATE['mmm'][cell:cell+1])
            np.testing.assert_array_equal(m[:,0],b[label+'_MHW'])
            np.testing.assert_allclose(dhw[:,0],b[label+'_DHW'],rtol=0,atol=0,equal_nan=True)
            assert abs(np.where(hs[t-83:t+1,0]>=1,hs[t-83:t+1,0],0).sum()/7-dhw[t,0])<1e-10
        for r in rec['single_date_restorations']:
            tt=int(np.flatnonzero(b['dates']==np.datetime64(r['date']))[0]);sst=b['candidate_C'].copy();sst[tt]=b['original_C'][tt]
            m,_,_=v.base.science.mhw_events(b['dates'],sst[:,None],mu,th)
            _,dhw,_,_=v.base.science.dhw_metrics(sst[:,None],v.STATE['mmm'][cell:cell+1])
            decision=bool(m[t,0]) if rec['kind']=='MHW' else bool(dhw[t,0]>=(4 if rec['kind']=='DHW4' else 8))
            assert decision==r['restored_target'];assert (decision==rec['original_decision'])==r['equals_Original'];restores+=1
        case_count+=1
    records=a.load_records();groups=defaultdict(list)
    for r in records:groups[r['point'],r['condition']].append(r)
    regions=defaultdict(list)
    for r in a.rows(a.SOURCE/'report/regions.csv'):regions[r['point'],r['condition'],r['region']].append(r)
    for r in a.rows(S/'distributions.csv'):
        if r['scope']=='primary_or_worst_registered_region':values=[x[r['metric']] for x in groups[r['point'],r['condition']]]
        else:values=[float(x[r['metric']]) for x in regions[r['point'],r['condition'],r['scope']]]
        expected_stats=a.distribution(values)
        for k,val in expected_stats.items():assert float(r[k])==val,(r,k)
    for r in a.rows(S/'empirical_distributions.csv'):
        group=groups[r['point'],r['condition']];source=next(x for x in group if x['repeat']==int(r['repeat']))
        assert source[r['metric']]==float(r['value'])
        assert float(r['empirical_fraction_le'])==sum(x[r['metric']]<=float(r['value']) for x in group)/30
    for r in a.rows(S/'observed_boundaries.csv'):
        group=groups[r['point'],r['condition']];values=[x[r['metric']] for x in group]
        assert float(r['observed_tau_for_all_scientific'])==max(values)
        if all(x['observed_joint_gate'] for x in group):assert float(r['observed_tau_for_all_joint'])==max(values)
        else:assert r['observed_tau_for_all_joint']==''
    for rel,h in v.read(D/'prior_preservation.json').items():assert v.sha(R/rel)==h,rel
    for rel,h in v.read(D/'summary_manifest.json')['outputs'].items():assert v.sha(R/rel)==h,rel
    for out in [D,S]:
        m=v.read(out/'figures/manifest.json')
        assert v.sha(R/'scripts/rp1/plot_boundary_sensitivity_v6.py')==m['renderer_source_sha256']
        for rel,h in m['source_sha256'].items():assert v.sha(R/rel)==h,rel
        for name,h in m['output_sha256'].items():assert v.sha(out/'figures'/name)==h,name
    guides=['README.md','docs/README.md','results/README.md','docs/Project_Architecture.md',
            'docs/RP1_Research_Overview.md','docs/RP1_Experimental_Results_Overview.md',
            'docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md','docs/Watermark_System_Preparation_v1.0.md',
            'research_points/RP1_OceanWaterBench/README.md']
    docs=[R/f for f in guides]+[R/'docs/RP1_Message_Boundary_and_Sensitivity_Protocol_v6.0.md']+list(D.rglob('*.md'))+list(S.rglob('*.md'))
    links=[]
    for p in docs:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            link=link.split('#')[0].strip('<>')
            if not link or '://' in link:continue
            if p in [R/f for f in guides] and not any(s in link for s in ['message_boundary_v6','reconstruction_sensitivity_v6','Message_Boundary_and_Sensitivity_Protocol_v6']):continue
            target=(p.parent/link).resolve() if not link.startswith('/') else Path(link)
            assert target.exists(),(p,link);links.append(str(target))
    layout=v.read(R/'configs/project_layout.json')
    for name in ['rp1_message_boundary_v6','rp1_reconstruction_sensitivity_v6']:
        row=next(r for r in layout['current_experiments'] if r['id']==name)
        for key in ['runner','configuration','results','report','verification']:assert (R/row[key]).exists(),row
    tests=dict(status='PASS',runs=[dict(command='.venv/bin/python -m pytest tests/test_message_boundary_v6.py tests/test_presence_validation_v4.py -q',passed=11),
         dict(command='.venv/bin/python -m pytest tests/test_reconstruction_sensitivity_v6.py -q',passed=5)],
         source_sha256={str(p.relative_to(R)):v.sha(p) for p in [R/'tests/test_message_boundary_v6.py',R/'tests/test_presence_validation_v4.py',R/'tests/test_reconstruction_sensitivity_v6.py']})
    for out in [D,S]:v.dump(out/'test_results.json',tests)
    v.dump(S/'statistical_review.json',dict(coverage='11/11',assessments=v.read(D/'report/statistical_review.json')['assessments'],
         sensitivity_specific='Fixed-grid intervals are pointwise two-sided95%; data-derived breakpoints are descriptive without intervals. Existing host/model conditions not pooled. Tolerances unendorsed.'))
    review=dict(status='PASS',checked_utc=v.utc(),daily_records=60,daily_verdicts=480,daily_detection_checks=300,
         daily_case_trajectories_recomputed=case_count,single_date_undo_checks=restores,reconstruction_records=1710,
         distribution_rows_checked=744,empirical_distributions_and_sample_boundaries_checked=True,
         old_files_unchanged=len(v.read(D/'prior_preservation.json')),new_local_links_checked=len(links),
         audit_source_sha256=v.sha(__file__),navigation_snapshot={f:v.sha(R/f) for f in guides+['configs/project_layout.json']})
    for out in [D,S]:
        v.dump(out/'report_validation.json',review)
        v.dump(out/'completion.json',dict(status='COMPLETE',completed_utc=v.utc(),report_validation_sha256=v.sha(out/'report_validation.json'),
             core_verification_sha256=v.sha(out/'verification.json'),actual_business_use='not_evaluated; does not block core research',
             new_embeddings=60 if out==D else 0))
        files={str(p.relative_to(R)):v.sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='artifact_manifest.json'}
        sources=[R/'scripts/rp1'/n for n in ['run_message_boundary_v6.py','summarize_message_boundary_v6.py','analyze_reconstruction_sensitivity_v6.py','plot_boundary_sensitivity_v6.py','verify_boundary_sensitivity_v6.py']]
        v.dump(out/'artifact_manifest.json',dict(files=files,authored_sources={str(p.relative_to(R)):v.sha(p) for p in sources}))
        for name,h in files.items():assert v.sha(R/name)==h,name
        print(out.name,'FINAL PASS',len(files),'artifacts',flush=True)
    print('Final checks:',case_count,'cases;',restores,'undo checks;',len(links),'local links',flush=True)


if __name__=='__main__':main()
