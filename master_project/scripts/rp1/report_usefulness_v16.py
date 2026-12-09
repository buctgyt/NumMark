"""Same-product use conditions, conditional uncertainty, and quality context."""
from collections import defaultdict
import hashlib
import generation_usefulness_v16 as s
import numpy as np
g=s.g


def bootstrap(values,buyers,group):
    x=np.asarray(values,float);valid=np.isfinite(x);x=x[valid];buyers=np.asarray(buyers)[valid]
    if len(x)==0:
        return dict(mean=None,CI95_low=None,CI95_high=None,valid_tables=0)
    seed=16041+int(hashlib.sha256(str(group).encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    if group[0]=='TableMark':
        draws=np.sum([np.sum(buyers==b)/len(x)*rng.choice(x[buyers==b],(1000,np.sum(buyers==b)),replace=True).mean(1) for b in np.unique(buyers)],axis=0)
    else:
        draws=rng.choice(x,(1000,len(x)),replace=True).mean(1)
    return dict(mean=float(x.mean()),CI95_low=float(np.quantile(draws,.025)),CI95_high=float(np.quantile(draws,.975)),valid_tables=len(x))


def main():
    s.check_frozen();refs=g.read(s.OUT/'references.json')['rows'];groups=defaultdict(list);requirements=[];artifact_joint=[];cases=[];source_rows=[]
    for path in sorted((s.OUT/'runs').glob('*/*/*/r*/metrics.json')):
        r=g.read(path);source_rows.append(r)
        for variant,det in r['detection'].items():
            for site,science in r['sites'].items():
                key=(r['method'],int(site),r['setting'],variant)
                row=dict(index=r['index'],buyer=r['buyer'],detection=det,science=science,path=str(path.relative_to(g.ROOT)),source=r['source_result'])
                groups[key].append(row)
                for task,value in science['required_tolerances'].items():
                    requirements.append(dict(method=r['method'],site=int(site),setting=r['setting'],variant=variant,index=r['index'],buyer=r['buyer'],
                        task=task,required_tolerance=value,**det,source_result=r['source_result'],science_result=str(path.relative_to(g.ROOT)),
                        source_array_sha256=r['marked_array_sha256'],tolerance_source='hypothetical research profile;not domain/operational acceptance',
                        registered_identities=16 if variant=='original16' else 15 if variant=='restricted15' else 0,
                        function='registered identity' if r['method']=='TableMark' else 'presence/key pattern'))
            if r['method']=='TimeWak':
                for task in ['MHW_distribution_days','DHW_states_days','DHW_peak_C_weeks']:
                    value=max(sc['required_tolerances'][task] for sc in r['sites'].values() if task in sc['required_tolerances'])
                    artifact_joint.append(dict(method='TimeWak',setting=r['setting'],index=r['index'],task=task,required_tolerance=value,
                        **det,scope='all4MHWsites or both2DHWsites in SAME joint table;one trial',source_result=r['source_result']))
    assert len(source_rows)==4712
    effects=[];sensitivities=[];quality=[];patterns=[];det_summaries=[]
    for key,rows_all in sorted(groups.items()):
        method,site,setting,variant=key;rows=[r for r in rows_all if r['detection']['eligible']]
        head=dict(method=method,site=site,setting=setting,variant=variant)
        buyers=[r['buyer'] if r['buyer'] is not None else -1 for r in rows]
        gates=np.array([r['detection']['observed_gate'] for r in rows]);supported=rows[0]['detection']['configuration_FPR1pct_supported']
        det_summaries.append(dict(**head,n=len(rows),ineligible=len(rows_all)-len(rows),detected=sum(r['detection']['positive'] for r in rows),
            negative_accepted=sum(r['detection']['negative'] for r in rows),observed_gate=int(gates.sum()),configuration_FPR1pct_supported=supported))
        ref2025=next(r['metrics'] for r in refs if r['site']==site and r['year']==2025)
        history=[r['metrics'] for r in refs if r['site']==site and r['year']!=2025]
        for metric in s.METRICS:
            if metric.startswith('DHW') and site not in [2,3]:
                continue
            delta=[r['science']['distribution'][metric]['mean_change'] for r in rows]
            vals=np.array([np.nan if x is None else x for x in delta])
            stats=bootstrap(vals,buyers,key+(metric,));w1=[r['science']['distribution'][metric]['W1'] for r in rows]
            w1=np.array([np.nan if x is None else x for x in w1]);ww=w1[np.isfinite(w1)]
            effects.append(dict(**head,metric=metric,n=len(rows),**stats,W1_median=float(np.median(ww)) if len(ww) else None,
                W1_q95=float(np.quantile(ww,.95)) if len(ww) else None,W1_max=float(ww.max()) if len(ww) else None,
                interval_unit='table;TableMark stratified identity;pointwise,not equivalence assurance'))
            historical=np.array([h[metric] if h[metric] is not None else np.nan for h in history]);historical=historical[np.isfinite(historical)]
            for kind in ['unmarked','marked']:
                vv=np.array([r['science'][kind][metric]['mean'] if r['science'][kind][metric]['mean'] is not None else np.nan for r in rows]);finite=vv[np.isfinite(vv)]
                quality.append(dict(**head,kind=kind,metric=metric,n_tables=len(rows),valid_tables=len(finite),
                    generated_mean=float(finite.mean()) if len(finite) else None,generated_table_q10=float(np.quantile(finite,.1)) if len(finite) else None,
                    generated_table_q90=float(np.quantile(finite,.9)) if len(finite) else None,
                    real2025=ref2025[metric],historical_years=len(historical),historical_mean=float(historical.mean()) if len(historical) else None,
                    historical_min=float(historical.min()) if len(historical) else None,historical_max=float(historical.max()) if len(historical) else None,
                    interpretation='Actual2012-2020annual context and2025one realization;different climate periods,not iid quality truth or tolerance'))
        tasks=list(rows[0]['science']['required_tolerances'])
        for task in tasks:
            needed=np.array([r['science']['required_tolerances'][task] for r in rows]);grid=s.PEAK_TOLERANCES if task.endswith('C_weeks') else s.DAY_TOLERANCES
            for tol in grid:
                scientific=needed<=tol;joint=scientific&gates
                entry=dict(**head,task=task,tolerance=tol,n=len(rows),scientific_met=int(scientific.sum()),observed_detection_gate=int(gates.sum()),
                    observed_joint_met=int(joint.sum()),configuration_FPR1pct_supported=supported,
                    configuration_screened_joint_met=int(joint.sum()) if supported else None,
                    configuration_evidence_status='pointwise_FPR_bound_supported' if supported else 'insufficient_for_FPR1pct_claim',
                    requirement_origin='hypothetical research scenario;zero=empirical distribution equality;not operational usability')
                if method!='TableMark':
                    ci=s.v.binomial(int(joint.sum()),len(rows));entry.update(joint_CP95_low=ci['CP95_low'],joint_CP95_high=ci['CP95_high'])
                else:
                    entry.update(joint_CP95_low=None,joint_CP95_high=None)
                sensitivities.append(entry)
            # Four quadrants, using an explicitly hypothetical grid point. Keep
            # both detection success/failure; illustrative cases are post-analysis.
            illustration_tol=.1 if task.endswith('C_weeks') else 1.
            for dg in [False,True]:
                for sg in [False,True]:
                    keep=(gates==dg)&((needed<=illustration_tol)==sg)
                    patterns.append(dict(**head,task=task,tolerance=illustration_tol,detection_gate=dg,scientific_scenario_met=sg,n=int(keep.sum()),total=len(rows)))
                    ix=np.flatnonzero(keep)
                    if len(ix) and site in [2,3]:
                        # Fixed first index for each nonempty quadrant, not a
                        # representative random population sample.
                        chosen=next(i for i in range(len(rows)) if keep[i])
                        c=rows[chosen];cases.append(dict(**head,task=task,tolerance=illustration_tol,detection_gate=dg,scientific_scenario_met=sg,
                            required_tolerance=float(needed[chosen]),index=c['index'],buyer=c['buyer'],science_result=c['path'],source_result=c['source'],
                            selection='first index in a nonempty post-analysis quadrant;illustrative,not independent confirmation'))
    joint_sens=[]
    for setting in ['h8','h16']:
        for task in ['MHW_distribution_days','DHW_states_days','DHW_peak_C_weeks']:
            rows=[r for r in artifact_joint if r['setting']==setting and r['task']==task]
            assert len(rows)==300
            for tol in (s.PEAK_TOLERANCES if task.endswith('C_weeks') else s.DAY_TOLERANCES):
                scientific=sum(r['required_tolerance']<=tol for r in rows)
                joint=sum(r['observed_gate'] and r['required_tolerance']<=tol for r in rows)
                joint_sens.append(dict(setting=setting,task=task,tolerance=tol,n=300,scientific_met=scientific,observed_joint_met=joint,
                    configuration_FPR1pct_supported=rows[0]['configuration_FPR1pct_supported'],**{k:val for k,val in s.v.binomial(joint,300).items() if k.startswith('CP95')}))
    outputs={'effects.csv':effects,'tolerance_sensitivity.csv':sensitivities,'quality_context.csv':quality,'purpose_requirements.csv':requirements,
        'detection_by_scientific_stratum.csv':det_summaries,'joint_patterns.csv':patterns,'cases.csv':cases,
        'TimeWak_joint_requirements.csv':artifact_joint,'TimeWak_joint_sensitivity.csv':joint_sens}
    for name,rows in outputs.items():g.write_csv(s.OUT/name,rows)
    g.dump(s.OUT/'summary.json',dict(created_utc=g.base.now(),reused_v15_holdout_pairs=len(source_rows),
        site_pairs=sum(len(r['sites']) for r in source_rows),science_site_datasets=2*sum(len(r['sites']) for r in source_rows),
        method_pairs={method:sum(r['method']==method for r in source_rows) for method in ['MUSE','TableMark','TabWak','TimeWak']},
        retrieval_counts={mode:sum(r['retrieval']==mode for r in source_rows) for mode in ['read_retained','regenerated_existing_pair']},
        statistical_groups=len(groups),tables={name:len(rows) for name,rows in outputs.items()},new_embeddings=0,new_model_training=0,
        protocol_sha256=g.sha(s.CFG),source_sha256=g.sha(__file__)))
    print('REPORTED',len(source_rows),'pairs',len(requirements),'use rows',len(groups),'groups',flush=True)


if __name__=='__main__':main()
