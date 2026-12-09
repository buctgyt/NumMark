"""Summarize every registered parameter and preserve experiment evidence."""
import block_controls_v1 as v


def run():
    b,r,out=v.b,v.r,v.OUT
    if (out/'completion.json').exists():raise RuntimeError('Already complete')
    cfg=b.read(v.REG);verification=b.read(out/'verification.json');det=b.read(out/'detection.json')
    assert verification['status']=='PASS' and det['status']=='COMPLETE'
    false_check=b.read(out/'false_accept_verification.json')
    assert false_check['status']=='PASS' and false_check['source_sha256']==b.sha(out/'false_accepts.json')
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    for record in ['generation.json','verification.json','detection.json']:
        for path,digest in b.read(out/record).get('hashes',{}).items():assert b.sha(out/path)==digest
    hosts=b.rows(out/'hosts.csv');positive=b.rows(out/'positive_detection.csv');summary=[];failed=[]
    for method in cfg['methods']:
        name=method['id'];hh=[z for z in hosts if z['method']==name]
        pp=[z for z in positive if z['method']==name and z['host']=='marked']
        month=[z for z in pp if z['region']!='-1' and z['time_scale']=='month']
        null=next(z for z in det['per_method'] if z['method']==name)
        science=lambda z:z['all_target_states_preserved']=='True' and all(int(z[k])==0 for k in z if k.startswith('event_'))
        ok_science=sum(science(z) for z in hh);recovery=sum(z['recovered_and_accepted']=='True' for z in month)
        row=dict(method=name,hosts=len(hh),monthly_queries=len(month),
            monthly_payload_correct=sum(z['payload_recovered']=='True' for z in month),monthly_recovered_and_accepted=recovery,
            all_queries=len(pp),all_queries_recovered_and_accepted=sum(z['recovered_and_accepted']=='True' for z in pp),
            science_preserved_hosts=ok_science,physical_pass_hosts=sum(z['input_conditions_pass']=='True' for z in hh),
            changed_min=min(int(z['changed']) for z in hh),changed_max=max(int(z['changed']) for z in hh),
            RMS_min_C=min(float(z['RMS_C']) for z in hh),RMS_max_C=max(float(z['RMS_C']) for z in hh),
            max_change_C=max(float(z['max_change_C']) for z in hh),
            decoder_aux_min_bytes=min(int(z['decoder_aux_bytes']) for z in hh),decoder_aux_max_bytes=max(int(z['decoder_aux_bytes']) for z in hh),
            restoration_exact_hosts=sum(z['restoration_exact']=='True' for z in hh) if method['kind']=='HGW' else None,
            correct_key_original_accepts=sum(z['detector_accept']=='True' for z in positive if z['method']==name and z['host']=='Original'),
            **{k:val for k,val in null.items() if k!='method'})
        row['per_method_requirements']=bool(recovery==len(month) and ok_science==len(hh) and row['physical_pass_hosts']==len(hh)
            and null['upper95']<=.01 and row['correct_key_original_accepts']==0 and row['all_queries_recovered_and_accepted']==len(pp))
        row['joint_comparison_false_accept_target_met']=det['joint_upper95']<=.01
        row['all_registered_requirements']=row['per_method_requirements'] and row['joint_comparison_false_accept_target_met']
        summary.append(row);failed.extend(z for z in pp if z['recovered_and_accepted']!='True')
    b.savecsv(out/'summary.csv',summary)
    if failed:b.savecsv(out/'failed_queries.csv',failed)
    b.dump(out/'research_decision.json',dict(
        simple_controls_satisfying_all_registered_requirements=[z['method'] for z in summary if z['all_registered_requirements']],
        complex_joint_method_started=False,
        conclusion='Current fixed region/month development scope must first be judged against the repeated simple controls. Parameter failures are not proof of scientific infeasibility. No independent-year or arbitrary-crop guarantee.',
        detection=det,summary=summary))
    for row in hosts:
        path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
        if row['decoder_aux_sha256']:assert b.sha(path.parent/'decoder_aux.json')==row['decoder_aux_sha256']
    for row in b.read(out/'saved_crops.json'):assert b.sha(r.ROOT/row['path'])==row['sha256']
    files=[p for p in out.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.nc']]
    b.dump(out/'completion.json',dict(status='COMPLETE_SIMPLE_BLOCK_CONTROLS',hosts=len(hosts),methods=len(summary),
        independent_confirmation=False,neural_task=False,
        finalizer_sha256=b.sha(r.Path(__file__)),hashes={str(p.relative_to(out)):b.sha(p) for p in files}))
    for row in summary:print(row['method'],row['monthly_recovered_and_accepted'],'/288',row['science_preserved_hosts'],'/6 science',row['false_families'],'false families',flush=True)


if __name__=='__main__':run()
