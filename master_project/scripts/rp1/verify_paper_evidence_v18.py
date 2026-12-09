"""Validate paper evidence against frozen source rows and independent scalar identities."""
from pathlib import Path
from collections import Counter
import json,csv,math,re
import numpy as np
from scipy.stats import beta
import grouped_budget_v13 as g
ROOT=g.ROOT;OUT=ROOT/'reports/rp1_paper_evidence_v18';SRC=ROOT/'results/rp1_generation_controls_v17'
def rows(p):return g.core.rows(p)
def near(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),(a,b)
def main():
    sources=g.read(OUT/'source_manifest.json')['sources']
    for name,h in sources.items():assert g.sha(ROOT/name)==h,name
    original=rows(ROOT/'results/rp1_boundary_validation_v14/all_trials.csv')
    panels=rows(OUT/'tables/T2_all23_observed.csv');assert len(panels)==23
    for p in panels:
        dd=[r for r in original if r['method']==p['implementation'] and r['batch']=='v13' and r['dataset'] in ['daily_2024','daily_2025']]
        ww=[r for r in original if r['method']==p['implementation'] and r['batch']=='v13' and r['dataset']=='weekly_2022']
        assert len(dd)==int(p['n_daily'])==6
        for field,count in [('daily_detected',sum(r['detected']=='True' for r in dd)),
            ('daily_gate',sum(r['observed_gate']=='True' for r in dd)),
            ('MHW_joint',sum(r['observed_gate']=='True' and r['MHW_changes']=='0' for r in dd)),
            ('DHW48_joint',sum(r['observed_gate']=='True' and r['DHW_ge4_changes']==r['DHW_ge8_changes']=='0' for r in dd)),
            ('n_weekly2022',len(ww)),('weekly2022_gate',sum(r['observed_gate']=='True' for r in ww)),
            ('weekly2022_input_insufficient',sum(r['constraint_status']=='insufficient' for r in ww))]:
            assert int(p[field])==count,(p['method'],field)
        reps=[r for r in rows(ROOT/'results/rp1_boundary_validation_v14/repeat_summary.csv') if r['method']==p['implementation']]
        for y in [2024,2025]:
            selected=[r for r in reps if r['dataset']==f'daily_{y}']
            assert p[f'repeated_{y}_MHW']==(selected[0]['MHW_joint']+'/'+selected[0]['n'] if selected else 'not repeated')
    rr=rows(OUT/'tables/T2b_repeats.csv');assert len(rr)==8 and sum(int(x['n']) for x in rr)==240
    for r in rr:
        for name in ['MHW','MHW_category','DHW48']:
            k=int(r[name+'_joint']);n=int(r['n']);lo=0 if k==0 else beta.ppf(.025,k,n-k+1);hi=1 if k==n else beta.ppf(.975,k+1,n-k)
            near(lo,r[name+'_success_CP95_lower']);near(hi,r[name+'_success_CP95_upper'])
    recon=rows(OUT/'tables/T3_reconstruction.csv');assert len(recon)==124
    assert sum(int(x['n']) for x in recon)==484
    assert Counter(x['stage'] for x in recon)=={'frozen_selection_test':108,'supplementary_validation':16}
    assert all(r['default_joint_scientific_requirement']=='not_assigned' for r in recon)
    assert len({r['method'] for r in recon})==23
    source_gen=rows(SRC/'control_summary.csv');gen=rows(OUT/'tables/T4_generation.csv');assert len(gen)==len(source_gen)==72
    for src,row in zip(source_gen,gen):
        for k,val in src.items():
            if k!='interval_scope':assert row[k]==val,(k,row)
        if row['method']=='TimeWak':assert int(row['n_tables'])==300 and row['detector_unit'].startswith('joint')
    timeline=rows(OUT/'cases/full_context_timelines.csv');assert len(timeline)==2192
    for cell in ['598','650']:
        rr=[r for r in timeline if r['cell']==cell];assert len(rr)==1096
        days=np.array([r['date'] for r in rr],dtype='datetime64[D]');assert np.all(np.diff(days)==np.timedelta64(1,'D'))
        for label in ['original','marked','restore_MHW','restore_DHW']:
            sst=np.array([float(r[label+'_SST_C']) for r in rr]);mmm=np.array([float(r['MMM_C']) for r in rr])
            hs=np.maximum(sst-mmm,0);heat=np.where(hs>=1,hs,0)
            np.testing.assert_allclose(heat,[float(r[label+'_heat']) for r in rr],rtol=0,atol=0)
            assert all(r[label+'_dhw']=='' for r in rr[:83])
            for t in range(83,len(rr)):
                near(heat[t-83:t+1].sum()/7,rr[t][label+'_dhw'])
    key=rows(OUT/'cases/key_dates.csv');assert len(key)==4
    a=next(r for r in key if r['cell']=='598')
    assert float(a['original_SST_C'])<=float(a['MHW_threshold_C'])<float(a['marked_SST_C'])
    assert (a['original_member'],a['marked_member'],a['restore_MHW_member'])==('0.0','1.0','0.0')
    for date,threshold in [('2024-02-05',4),('2024-02-25',8)]:
        a=next(r for r in key if r['cell']=='650' and r['date']==date)
        assert float(a['original_dhw'])<threshold<=float(a['marked_dhw'])
        near(a['original_dhw'],a['restore_DHW_dhw'])
    p=rows(OUT/'cases/preserved_case.csv')[0]
    assert p['observed_gate']=='True' and p['MHW_changes']==p['DHW_ge4_changes']==p['DHW_ge8_changes']=='0' and p['MHW_category_changes']=='1'
    c=rows(OUT/'cases/all96_controls.csv');assert len(c)==96 and all(r['baseline_member']=='False' for r in c)
    assert sum(r['detected']=='False' for r in c if r['control'].startswith('shift'))==48
    missing=Counter(r['dataset'] for r in original if r['constraint_status']=='insufficient');assert dict(missing)=={'weekly_2020':28,'weekly_2022':12}
    bad_nested=[r for r in rows(SRC/'benchmark/main23_summary.csv') if int(r['v14_additional_n'])>0 and not json.loads(r['v14_repeats_separate'])]
    assert len(bad_nested)==5
    rp=rows(ROOT/'results/rp1_boundary_validation_v14/repeat_summary.csv')
    assert sum(r['method'] in {x['method'] for x in bad_nested} for r in rp)==8
    pre=g.read(OUT/'supplement_preflight.json');assert g.sha(ROOT/pre['mask_source'])==pre['mask_sha256']
    m=np.load(ROOT/pre['mask_source']);names=list(pre['individual'])
    assert int(np.logical_and.reduce([m[n] for n in names]).sum())==pre['triple_intersection']==27
    plan=g.read(OUT/'supplement_plan.json');assert len(plan['plans'])==6
    for n,pct in [(59,.05),(299,.01)]:
        assert 1-.05**(1/n)<pct and 1-.05**(1/(n-1))>=pct
    prior=g.read(SRC/'delivery_manifest.json');mutable=set(g.read(SRC/'navigation_changes.json')['files'])
    unchanged=0
    for name,record in prior['files'].items():
        if name not in mutable:assert g.sha(ROOT/name)==record['sha256'],name;unchanged+=1
    g.dump(OUT/'verification.json',dict(status='VERIFIED',created_utc=g.base.now(),checks=dict(
        source_files=len(sources),full_method_rows=23,main_daily_test=138,main_weekly2022_test=81,
        repeat_rows=8,repeat_intervals_checked=24,reconstruction_test_and_supplement_rows=484,
        generation_use_rows=72,complete_timeline_rows=2192,explicit_84day_sums_checked=2*4*(1096-83),
        reused_interventions=96,missing_input_records_development=28,missing_input_records_test=12,
        old_nested_repeat_rows_corrected_in_new_tables=8,old_v17_non_navigation_files_unchanged=unchanged,
        proposed_followups=6,followup_experiments_run=0),new_independent_experiments=0,
        interpretation='Verified source linkage,scalar replay and presentation. No new model/algorithm validity or business acceptance guarantee.',
        script_sha256=g.sha(__file__)))
    print('VERIFIED paper material',g.read(OUT/'verification.json')['checks'],flush=True)
if __name__=='__main__':main()
