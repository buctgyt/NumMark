"""Best verified weekly results with identical saved-data reuse, no fake inference."""
import native_precision_weekly_v9 as w
b=w.b;OUT=w.OUT

def run():
    constraints=b.rows(OUT/'constraints.csv');old={r['point']:r for r in b.rows(w.a.ROOT/'results/rp1_comparable_best_v8/weekly_all_configurations.csv')}
    pos={r['point']:r for r in b.read(OUT/'detection/positive_summary.json')};rows=[]
    for r in constraints:
        pid=r['point'];same=r['candidate_equal_to_historical']=='True';passed=r['limit2']=='满足' and r['limit1']=='True' and same and r['historical_detection_reusable_by_exact_values']=='True'
        z=dict(r,eligible=passed,detection_status=pos[pid]['status'],positive_hosts=pos[pid]['positive_hosts'],detection_reused=same,
          false_upper95=old[pid]['false_upper95'] if same else '',null_host_scope=old[pid]['null_host_scope'] if same else 'no new nulls: prerequisite not met',
          task_evidence='Exact same saved values: historical scientific/task results reused' if passed else 'not promoted as satisfying new conditions')
        if passed:z.update({k:old[pid][k] for k in ['regional_changes','relative_changes','IOD_changes','global_grid_changes','lstm_output_RMS_C','lstm_task_RMSE_change_C']})
        if z['cohort'].startswith('message_64_repeated_'):z['cohort']='message_64'
        rows.append(z)
    new=[r['point'] for r in rows if r['limit2']=='满足' and r['candidate_equal_to_historical']!='True' and pos[r['point']]['positive_hosts']==7]
    assert not new,new
    b.dump(OUT/'new_eligible_ids.json',[]);b.savecsv(OUT/'results.csv',rows)
    ids={r['point'] for r in rows if r['eligible']};lookup={r['point']:r for r in rows}
    tasks=[dict(r,cohort=lookup[r['point']]['cohort'],eligible=True,evidence='Exact saved SST value identity; historical model output reused') for r in b.rows(w.a.ROOT/'results/rp1_comparable_best_v8/weekly_all_task_results.csv') if r['point'] in ids]
    b.savecsv(OUT/'all_task_results.csv',tasks)
    # Best output preservation per task, and one consistent LSTM-selected panel.
    groups={}
    for r in tasks:groups.setdefault(tuple(r[k] for k in ['method','cohort','task','condition','model']),[]).append(r)
    best=[]
    for key,rr in groups.items():best.append(min(rr,key=lambda r:(float(r['output_RMS_C']),float(lookup[r['point']]['input_RMS_C']),r['point'])))
    b.savecsv(OUT/'task_specific_best.csv',best);selected={r['point'] for r in best if r['task']=='LSTM_SDEIM'}
    b.savecsv(OUT/'LSTM_selected_all_tasks.csv',[r for r in tasks if r['point'] in selected]);b.savecsv(OUT/'representatives.csv',[r for r in rows if r['point'] in selected])
    for name in ['indices','regional','seasons','temporal','trend','front','local']:
        b.savecsv(OUT/f'science_{name}.csv',[dict(r,evidence='Exact saved SST value identity') for r in b.rows(w.a.ROOT/f'results/rp1_common_completion_v6/science/{name}.csv') if r['point'] in ids])
    b.dump(OUT/'summary.json',dict(status='BEST_MEASURED_COMPARISON_COMPLETE_WITH_EXPLICIT_UNCERTAINTY_GAPS',configurations=79,methods=13,
        input_constraints_pass=sum(r['limit2']=='满足' for r in rows),input_constraints_fail=sum(r['limit2']=='不满足' for r in rows),input_constraints_insufficient=sum(r['limit2']=='证据不足' for r in rows),eligible=len(ids),eligible_methods=sorted({r['method'] for r in rows if r['eligible']}),
        exact_value_reuse=True,new_model_inference=False,CPU_neural_fallback=False,representatives=len(selected),task_rows=len(tasks),
        limits=['37 of16095716 uncertainty positions unresolved; configurations changing any of these not promoted','Historical null coverage retained: AK/HGW pilot52weeks, GAHSW full7x52weeks; no new weekly FPR guarantee','Changed native candidates have no configuration both uncertainty-qualified and positive7/7, so no new task inference triggered','This is the measured finite grid, not impossibility or overall method superiority']))
    print('weekly complete',len(ids),'eligible,',len(selected),'representatives, tasks',len(tasks),flush=True)
if __name__=='__main__':run()
