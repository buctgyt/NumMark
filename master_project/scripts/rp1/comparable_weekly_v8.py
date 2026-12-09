"""Reconcile 79 weekly configurations and select task-specific scanned minima.

Daily parameters are never substituted for weekly parameters. Old null-test
coverage remains explicit: a 52-week null test is not a 364-week validation.
"""
import comparable_best_v8 as b
ROOT=b.ROOT;OUT=b.OUT

def detection_evidence():
    out={}
    j=b.read(ROOT/'results/rp1_detection_science_v3/detection_summary.json')
    for r in j['points']:
        out[r['point_id']]=dict(null_families=60,false_families=max(c['accepted'] for c in r['controls']),upper95=max(c['upper95'] for c in r['controls']),null_host_scope='pilot_52_weeks',source='results/rp1_detection_science_v3/detection_summary.json')
    for folder in ['rp1_baseline_expansion_v3/tabularmark','rp1_method_expansion_v4']:
        rr=b.read(ROOT/'results'/folder/'validation.json')
        for pid in {c['point_id'] for r in rr for c in r['checks']}:
            k=sum(any(c['accepted'] for c in r['checks'] if c['point_id']==pid) for r in rr)
            out[pid]=dict(null_families=len(rr),false_families=k,upper95=b.cp_upper(k,len(rr)),null_host_scope='pilot_52_weeks',source=f'results/{folder}/validation.json')
    folder='rp1_three_adapted_v4/weekly';j=b.read(ROOT/'results'/folder/'detection/summary.json')
    for r in j['points']:
        out[r['id']]=dict(null_families=j['validation_families'],false_families=r['validation_false_families'],upper95=b.cp_upper(r['validation_false_families'],j['validation_families']),null_host_scope='all_7x52_weeks',source=f'results/{folder}/detection/summary.json')
    folder='rp1_weekly_detection_repair_v3';j=b.read(ROOT/'results'/folder/'detection.json')
    for r in j['points']:
        out[r['point']]=dict(null_families=j['validation_families'],false_families=r['validation_false_families'],upper95=b.cp_upper(r['validation_false_families'],j['validation_families']),null_host_scope='all_7x52_weeks',source=f'results/{folder}/detection.json')
    folder='rp1_weekly_b2_completion_v3';j=b.read(ROOT/'results'/folder/'detection.json')
    for pid in ['b2_100','b2_1000','b2_10000']:
        # Joint bound over all three B2 configurations is conservative per point.
        out[pid]=dict(null_families=j['validation_families'],false_families=j['validation_false_families'],upper95=b.cp_upper(j['validation_false_families'],j['validation_families']),null_host_scope='all_7x52_weeks_joint_three_B2',source=f'results/{folder}/detection.json')
    return out

def run():
    pars={}
    for fn in ['rp1_event_state_coverage_v2.json','rp1_weekly_b2_events_v3.json','rp1_weekly_detection_repair_events_v3.json','rp1_three_adapted_weekly_events_v4.json']:
        for p in b.read(ROOT/'configs/rp1'/fn)['points']:pars[p['point_id']]=p['parameters']
    for p in b.read(ROOT/'configs/rp1/rp1_method_expansion_registry_v4.json')['points']:
        if p['point_id'] in pars:pars[p['point_id']]=p
    det=detection_evidence();local={r['point']:r for r in b.rows(ROOT/'results/rp1_common_completion_v6/science/local.csv')};ls={r['point']:r for r in b.rows(ROOT/'results/rp1_gpu_completion_v7/lstm/point_summary.csv')}
    table=[]
    for r in b.rows(ROOT/'results/rp1_current_baseline_scope_v1/weekly_point_results.csv'):
        pid=r['point'];e=det[pid];l=ls[pid];positive=int(r['positive_hosts'])==int(r['host_count'])==7
        table.append(dict(**r,**b.metadata(r['method'],pars[pid]),parameters=b.json.dumps(pars[pid],sort_keys=True),
            reconciled_null_families=e['null_families'],reconciled_false_families=e['false_families'],false_upper95=e['upper95'],null_host_scope=e['null_host_scope'],detection_source=e['source'],
            eligible_observed_conditions=positive and e['upper95']<=.05,
            input_RMS_C=float(local[pid]['field_RMS_C']),input_max_C=float(local[pid]['field_max_C']),
            lstm_output_RMS_C=float(l['mean_output_RMS_C']),lstm_relative_error_change=float(l['mean_relative_error_change']),lstm_task_RMSE_change_C=float(l['mean_task_RMSE_change_C'])))
    assert len(table)==79
    lookup={r['point']:r for r in table};taskrows=[]
    for r in table:
        taskrows.append(dict(point=r['point'],method=r['method'],cohort=r['cohort'],task='LSTM_SDEIM',condition='100_fixed_sensors_10_model_seeds',model='LSTM_SDEIM',region='global',output_RMS_C=r['lstm_output_RMS_C'],task_RMSE_change_C=r['lstm_task_RMSE_change_C'],task_relative_error_change=r['lstm_relative_error_change'],eligible=r['eligible_observed_conditions']))
    for fn in ['results/rp1_common_completion_v6/cpu_downstream/metrics.csv','results/rp1_gpu_completion_v7/dsovt_v7_1/metrics.csv']:
        for r in b.rows(ROOT/fn):
            if r['region']!='global':continue
            p=lookup[r['point']]
            taskrows.append(dict(point=r['point'],method=p['method'],cohort=p['cohort'],task=r['task'],condition=r['condition'],model=r['model'],region='global',output_RMS_C=float(r['output_RMS_C']),task_RMSE_change_C=float(r['task_RMSE_change_C']),original_RMSE_C=float(r['original_RMSE_C']),eligible=p['eligible_observed_conditions']))
    # An individual configuration can be best for one task and not another.
    groups={}
    for r in taskrows:
        if r['eligible']:groups.setdefault(tuple(r[k] for k in ['method','cohort','task','condition','model']),[]).append(r)
    best=[]
    for key,rs in groups.items():
        chosen=min(rs,key=lambda r:(r['output_RMS_C'],lookup[r['point']]['input_RMS_C'],r['point']))
        q=lookup[chosen['point']]
        best.append(dict(**chosen,input_RMS_C=q['input_RMS_C'],null_host_scope=q['null_host_scope'],parameters=q['parameters'],scanned_eligible_configurations=len(rs)))
    save=b.savecsv;save(OUT/'weekly_all_configurations.csv',table);save(OUT/'weekly_all_task_results.csv',taskrows);save(OUT/'weekly_task_specific_best.csv',best)
    # For a single reviewable panel choose each method/cohort's LSTM minimum and
    # show every OTHER task for that same parameter. Never mix different settings.
    chosen={r['point'] for r in best if r['task']=='LSTM_SDEIM'}
    save(OUT/'weekly_LSTM_selected_all_tasks.csv',[r for r in taskrows if r['point'] in chosen]);save(OUT/'weekly_LSTM_representatives.csv',[r for r in table if r['point'] in chosen])
    for name in ['indices','regional','seasons','temporal','trend','front','local']:
        source=ROOT/f'results/rp1_common_completion_v6/science/{name}.csv'
        save(OUT/f'weekly_selected_science_{name}.csv',[r for r in b.rows(source) if r['point'] in chosen])
    b.dump(OUT/'weekly_complete.json',dict(status='COMPLETE',configurations=79,methods=len({r['method'] for r in table}),eligible_observed_conditions=sum(r['eligible_observed_conditions'] for r in table),representatives=len(chosen),task_specific_rows=len(best),
        reliable_detection_placeholder_resolved=True,full_period_new_nulls=False,scope='Existing inference results and historical conditional null checks; pilot-only null evidence is explicitly identified and not upgraded. No new GPU run, no retraining, no equivalence verdict without scientific margins.'))
    print('weekly complete',len(table),'eligible',sum(r['eligible_observed_conditions'] for r in table),'representatives',len(chosen),flush=True)

if __name__=='__main__':run()
