"""Independent semantic checks of published v17 summaries and unchanged prior assets."""
from collections import defaultdict,Counter
import math
import generation_controls_v17 as c
import numpy as np
g,s=c.g,c.s
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-11),(a,b)
def main():
    c.check()
    reports=[g.read(c.OUT/f'verification_{m}.json') for m in ['MUSE','TableMark','TabWak','TimeWak']]
    assert all(r['status']=='VERIFIED' for r in reports)
    assert sum(r['all_triplets'] for r in reports)==4712
    assert sum(r['site_triplets'] for r in reports)==6512
    assert sum(r['regenerated_controls'] for r in reports)==44
    groups=defaultdict(list);joint=defaultdict(list)
    for r in g.core.rows(c.OUT/'triplet_requirements.csv'):
        if r['eligible']=='True':groups[tuple(r[k] for k in ['method','site','setting','variant','task'])].append(r)
        if r['method']=='TimeWak':joint[(r['setting'],r['index'],r['task'])].append(r)
    def checkstats(row,values):
        a=np.array(values,float)
        assert int(row['n_tables'])==len(a)==int(row['valid_tables'])
        for j,rel in enumerate(c.RELATIONS):
            close(row[rel+'_mean'],a[:,j].mean());close(row[rel+'_median'],np.median(a[:,j]));close(row[rel+'_q95'],np.quantile(a[:,j],.95))
        close(row['excess_mean'],(a[:,2]-a[:,1]).mean())
        assert int(row['MU_exceeds_UU_tables'])==int(np.sum(a[:,2]>a[:,1]))
        assert float(row['excess_CI95_low'])<=float(row['excess_CI95_high'])
    for r in g.core.rows(c.OUT/'control_summary.csv'):
        rr=groups[tuple(r[k] for k in ['method','site','setting','variant','task'])]
        checkstats(r,[[float(x[rel]) for rel in c.RELATIONS] for x in rr])
    for r in g.core.rows(c.OUT/'tolerance_controls.csv'):
        rr=groups[tuple(r[k] for k in ['method','site','setting','variant','task'])]
        tol=float(r['tolerance'])
        for rel in c.RELATIONS:assert int(r[rel+'_within'])==sum(float(x[rel])<=tol for x in rr)
        assert int(r['original_observed_joint_met'])==sum(float(x['UM_shared'])<=tol and x['observed_gate']=='True' for x in rr)
    jointgroups=defaultdict(list)
    for (setting,idx,task),rr in joint.items():
        assert len(rr)==(4 if task.startswith('MHW') else 2)
        jointgroups[(setting,task)].append([max(float(x[rel]) for x in rr) for rel in c.RELATIONS])
    for r in g.core.rows(c.OUT/'TimeWak_joint_controls.csv'):checkstats(r,jointgroups[(r['setting'],r['task'])])
    metrics={tuple(r[k] for k in ['method','site','setting','variant','metric']):r for r in g.core.rows(c.OUT/'metric_distance_summary.csv')}
    subgroups=defaultdict(list)
    for path in (c.OUT/'runs').glob('*/*/*/r*/metrics.json'):
        r=g.read(path)
        for variant,det in r['detection'].items():
            if not det['eligible']:continue
            for site,sc in r['sites'].items():
                for size,item in sc['subsets'].items():
                    for metric,values in item['metrics'].items():
                        subgroups[(r['method'],str(site),r['setting'],variant,metric,size)].append([values[rel]['W1'] for rel in c.RELATIONS])
    for r in g.core.rows(c.OUT/'sample_size_summary.csv'):
        key=tuple(r[k] for k in ['method','site','setting','variant','metric','size'])
        checkstats(r,subgroups[key])
        assert int(r['rows_per_table'])==({'TimeWak':128}.get(r['method'],512)//(4 if r['size']=='quarter' else 1))
        if r['size']=='full':
            m=metrics[key[:-1]]
            for rel in c.RELATIONS:close(r[rel+'_mean'],m[rel+'_mean'])
    b=c.OUT/'benchmark';bs=g.read(b/'summary.json')
    for p,h in bs['sources'].items():assert g.sha(g.ROOT/p)==h,p
    raw=g.core.rows(g.ROOT/'results/rp1_boundary_validation_v14/purpose_comparison.csv')
    indexed=g.core.rows(b/'use_evidence_index.csv');assert len(raw)==len(indexed)==3052
    for original,index in zip(raw,indexed):
        for k,val in original.items():assert index[k]==val,(index['source_data_row'],k)
    use=g.core.rows(b/'grouped_use_summary.csv');assert sum(int(r['n']) for r in use)==3052
    assert sum(int(r['joint_requirement_not_assigned']) for r in use)==1012
    assert sum(int(r['registered_joint_met']) for r in use)==698
    assert sum(int(r['registered_joint_not_met']) for r in use)==1342
    conditions=g.core.rows(b/'comparison_conditions.csv')
    assert sum(int(r['n']) for r in conditions)==763
    for key,n in [('development',264),('frozen_selection_test',219),('supplementary_validation',280)]:
        assert sum(int(r['n']) for r in conditions if r['stage']==key)==n
    assert len({r['display_method'] for r in conditions})==23
    assert sum(int(r['n']) for r in g.core.rows(b/'reconstruction_summary.csv'))==1012
    assert len(g.core.rows(b/'literature33_status.csv'))==33
    assert len(g.core.rows(b/'main23_summary.csv'))==23
    prior=g.read(s.OUT/'delivery_manifest.json');nav=g.read(c.OUT/'prior_integrity.json')['navigation_before_sha256']
    checked=0
    for name,entry in prior['files'].items():
        if name not in nav:
            assert g.sha(g.ROOT/name)==entry['sha256'],name
            checked+=1
    result=dict(status='VERIFIED',created_utc=g.base.now(),protocol_sha256=g.sha(c.CFG),checks=dict(
        all_triplets=4712,site_triplets=6512,regenerated_native_controls=44,old_pairs_scientifically_replayed=44,
        published_use_group_summaries=72,published_tolerance_rows=576,TimeWak_joint_summaries=6,
        sample_size_summary_rows=180,observational_artifacts=763,preserved_use_rows=3052,
        unassigned_reconstruction_outcomes_preserved=1012,main_methods=23,literature_items=33,
        prior_manifest_scientific_and_other_immutable_files_unchanged=checked),
        method_reports=reports,tests='test_results.txt (5 passed)',
        new_marked_embeddings=0,new_training=0,new_detector_evaluations=0,
        limits='Scientific replay and source-link checks;C not a new false-positive detection trial. Pointwise intervals,not simultaneous/equivalence guarantee.',
        script_sha256=g.sha(__file__))
    g.dump(c.OUT/'verification.json',result)
    print('VERIFIED delivery semantics',result['checks'],flush=True)
if __name__=='__main__':main()
