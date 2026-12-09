"""Summarize full-census independent controls; no recalibration or ranking."""
from collections import defaultdict
import hashlib
import generation_controls_v17 as c
import numpy as np
g,s,v=c.g,c.s,c.v

def stats(rows,key):
    # Each row is (UM_shared,UU_independent,MU_independent,buyer).
    vals=np.array([r[:3] for r in rows],float);valid=np.isfinite(vals).all(1)
    vals=vals[valid];buyers=np.array([r[3] if r[3] is not None else -1 for r in rows])[valid]
    result=dict(n_tables=len(rows),valid_tables=len(vals))
    if not len(vals):
        return dict(result,excess_mean=None,excess_CI95_low=None,excess_CI95_high=None)
    for j,name in enumerate(c.RELATIONS):
        x=vals[:,j];result.update({name+'_mean':float(x.mean()),name+'_median':float(np.median(x)),name+'_q95':float(np.quantile(x,.95))})
    x=vals[:,2]-vals[:,1]
    rng=np.random.default_rng(17041+int(hashlib.sha256(str(key).encode()).hexdigest()[:8],16))
    if key[0]=='TableMark':
        boot=sum(np.mean(buyers==b)*rng.choice(x[buyers==b],(1000,np.sum(buyers==b)),replace=True).mean(1) for b in np.unique(buyers))
    else:
        boot=rng.choice(x,(1000,len(x)),replace=True).mean(1)
    result.update(excess_mean=float(x.mean()),excess_CI95_low=float(np.quantile(boot,.025)),excess_CI95_high=float(np.quantile(boot,.975)),
        MU_exceeds_UU_tables=int(np.sum(x>0)),interval_scope='pointwise paired-triplet descriptive;TableMark within-identity bootstrap;not equivalence or causal decomposition')
    return result

def main():
    c.check();groups=defaultdict(list);all_records=[];requirements=[];joint=defaultdict(list)
    for path in sorted((c.OUT/'runs').glob('*/*/*/r*/metrics.json')):
        r=g.read(path);old=g.read(g.ROOT/r['v16_result']);all_records.append(r)
        for variant,det in r['detection'].items():
            for site,science in r['sites'].items():
                original=old['sites'][site]
                key=(r['method'],int(site),r['setting'],variant)
                if det['eligible']:
                    groups[key].append((science,original,r['buyer'],det))
                for task,um in original['required_tolerances'].items():
                    requirements.append(dict(method=r['method'],site=int(site),setting=r['setting'],variant=variant,index=r['index'],buyer=r['buyer'],task=task,
                        UM_shared=um,UU_independent=science['UU_independent']['required_tolerances'][task],
                        MU_independent=science['MU_independent']['required_tolerances'][task],**det,
                        v16_result=r['v16_result'],v17_result=str(path.relative_to(g.ROOT)),control_array_sha256=r['control_array_sha256'],
                        meaning='Independent reference distances are controls,not replacement of original shared-pair usage requirements'))
        if r['method']=='TimeWak':
            for task in ['MHW_distribution_days','DHW_states_days','DHW_peak_C_weeks']:
                values=[max(sc['required_tolerances'][task] for sc in old['sites'].values() if task in sc['required_tolerances'])]
                values += [max(sc[rel]['required_tolerances'][task] for sc in r['sites'].values() if task in sc[rel]['required_tolerances']) for rel in c.RELATIONS[1:]]
                joint[(r['setting'],task)].append((*values,None))
    assert len(all_records)==4712
    summary=[];metric_summary=[];sample=[];tol=[]
    for key,rows in sorted(groups.items()):
        method,site,setting,variant=key;head=dict(method=method,site=site,setting=setting,variant=variant)
        for task in rows[0][1]['required_tolerances']:
            rr=[(old['required_tolerances'][task],sc['UU_independent']['required_tolerances'][task],sc['MU_independent']['required_tolerances'][task],buyer) for sc,old,buyer,det in rows]
            summary.append(dict(**head,task=task,**stats(rr,key+(task,))))
            for threshold in (s.PEAK_TOLERANCES if task.endswith('C_weeks') else s.DAY_TOLERANCES):
                entry=dict(**head,task=task,tolerance=threshold,n_tables=len(rows),origin='v16 hypothetical research grid;natural variability is not an acceptance standard')
                for i,rel in enumerate(c.RELATIONS):entry[rel+'_within']=sum(r[i]<=threshold for r in rr)
                entry['original_observed_joint_met']=sum(r[0]<=threshold and row[3]['observed_gate'] for r,row in zip(rr,rows))
                tol.append(entry)
        for metric in s.METRICS:
            if metric.startswith('DHW') and site not in [2,3]:continue
            rr=[]
            for sc,old,buyer,det in rows:
                vv=[old['distribution'][metric]['W1']]+[sc[rel]['distribution'][metric]['W1'] for rel in c.RELATIONS[1:]]
                rr.append(tuple(np.nan if x is None else x for x in vv)+(buyer,))
            metric_summary.append(dict(**head,metric=metric,**stats(rr,key+(metric,))))
        for size in ['full','quarter']:
            for metric in rows[0][0]['subsets'][size]['metrics']:
                rr=[tuple(sc['subsets'][size]['metrics'][metric][rel]['W1'] for rel in c.RELATIONS)+(buyer,) for sc,old,buyer,det in rows]
                sample.append(dict(**head,size=size,rows_per_table=rows[0][0]['subsets'][size]['rows'],metric=metric,**stats(rr,key+(size,metric)),
                    scope='Annual metric W1 only;subset is not a new table-generation/detection trial'))
    joint_summary=[dict(setting=setting,task=task,scope='One joint table,all4MHW or2DHW sites',**stats(rows,('TimeWak',setting,task))) for (setting,task),rows in sorted(joint.items())]
    outputs={'triplet_requirements.csv':requirements,'control_summary.csv':summary,'metric_distance_summary.csv':metric_summary,
        'sample_size_summary.csv':sample,'tolerance_controls.csv':tol,'TimeWak_joint_controls.csv':joint_summary}
    for name,rows in outputs.items():g.write_csv(c.OUT/name,rows)
    g.dump(c.OUT/'summary.json',dict(created_utc=g.base.now(),existing_marked_pairs=4712,new_unmarked_controls=len(all_records),
        site_triplets=sum(len(r['sites']) for r in all_records),new_marked_embeddings=0,new_model_training=0,
        retained_native_controls=sum(r['native_retained'] for r in all_records),statistical_groups=len(groups),
        method_controls={m:sum(r['method']==m for r in all_records) for m in ['MUSE','TableMark','TabWak','TimeWak']},
        table_rows={name:len(rr) for name,rr in outputs.items()},protocol_sha256=g.sha(c.CFG),script_sha256=g.sha(__file__)))
    print('SUMMARIZED',len(all_records),'new unmarked controls',flush=True)

if __name__=='__main__':main()
