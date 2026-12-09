"""Combine evidence by information condition; do not manufacture a universal winner."""
import strong_controls_v1 as s


def run():
    b,r,out=s.b,s.r,s.OUT
    if (out/'completion.json').exists():raise RuntimeError('Completed comparison exists')
    verification=b.read(out/'verification.json');detection=b.read(out/'detection.json')
    assert verification['status']=='PASS'
    assert b.sha(out/'hgw_results.csv')==detection['candidates_sha256']==b.read(out/'generation.json')['results_sha256']
    qp=s.a.OUT
    old=b.read(qp/'completion.json');assert old['status']=='COMPLETE_DEVELOPMENT_COMPARISON'
    assert b.sha(qp/'results.csv')==old['evidence_sha256']['results.csv']
    decisions=b.rows(out/'positive_detection.csv');rows=[]
    science_keys=['MHW_membership_changes','MHW_category_changes','DHW_daily_level_changes','DHW_7day_level_changes',
                  'DHW_ge4_changes','DHW_ge8_changes','event_new','event_disappeared','event_original_split',
                  'event_candidate_merged','event_one_to_one_boundary_changed','event_one_to_one_category_changed']
    for rr in b.rows(out/'hgw_results.csv'):
        dec=next(d for d in decisions if d['year']==rr['year'] and d['case']==rr['case'] and d['method']==rr['method'] and d['host']=='marked')
        row=dict(year=int(rr['year']),case=rr['case'],method=rr['method'],payload_bits=64,coded_bits=int(rr['coded_bits']),
            payload_recovered=rr['payload_recovered']=='True',ownership_accept=dec['ownership_accept']=='True',
            unknown_message_accept=dec['unknown_message_accept']=='True' if dec['unknown_message_accept'] else 'not_defined',
            changed=int(rr['changed']),RMS_C=float(rr['RMS_C']),max_change_C=float(rr['max_change_C']),
            decoder_aux_bytes=int(rr['decoder_aux_bytes']),input_conditions_pass=rr['input_conditions_pass']=='True',
            restoration_exact=rr['restoration_exact']=='True',host_path=rr['host_path'],host_sha256=rr['host_sha256'],
            null_evidence='new_300_HGW_families',matched_QIM_per_bit_scores='not_comparable',
            **{k:int(rr[k]) for k in science_keys})
        row['all_event_states_preserved']=all(row[k]==0 for k in science_keys)
        rows.append(row)
    labels={'none':'QIM_full','integer_no_task':'QIM_integer_no_task','integer_local':'QIM_integer_local','integer_window':'QIM_integer_window'}
    for rr in b.rows(qp/'results.csv'):
        if not ((rr['group']=='ablation' and rr['method']=='none') or rr['group']=='reduction'):continue
        row=dict(year=int(rr['year']),case=rr['case'],method=labels[rr['method']],payload_bits=64,coded_bits=240,
            payload_recovered=rr['payload_recovered']=='True',unknown_message_accept=rr['detector_accept']=='True',
            ownership_accept=rr['payload_recovered']=='True' and rr['detector_accept']=='True',
            changed=int(rr['changed']),RMS_C=float(rr['RMS_C']),max_change_C=float(rr['max_change_C']),
            decoder_aux_bytes=0,input_conditions_pass=rr['input_conditions_pass']=='True',restoration_exact='not_supported',
            host_path=rr['host_path'],host_sha256=rr['host_sha256'],null_evidence='reused_previous_300_QIM_families',
            matched_QIM_per_bit_scores=rr['matched_bit_margin']=='True',**{k:int(rr[k]) for k in science_keys})
        row['all_event_states_preserved']=all(row[k]==0 for k in science_keys)
        rows.append(row)
    assert len(rows)==54
    b.savecsv(out/'comparison.csv',rows)
    summaries=[]
    for name in dict.fromkeys(v['method'] for v in rows):
        rr=[v for v in rows if v['method']==name];assert len(rr)==6
        record=dict(method=name,hosts=len(rr),payload_recovered=sum(v['payload_recovered'] for v in rr),
            ownership_accepted=sum(v['ownership_accept'] for v in rr),
            unknown_message_accepted=sum(v['unknown_message_accept'] is True for v in rr) if rr[0]['coded_bits']==240 else None,
            all_event_states_preserved=sum(v['all_event_states_preserved'] for v in rr),
            inputs_pass=sum(v['input_conditions_pass'] for v in rr))
        for k in ['changed','RMS_C','decoder_aux_bytes',*science_keys]:record[k+'_range']=[min(v[k] for v in rr),max(v[k] for v in rr)]
        summaries.append(record)
    b.dump(out/'method_summary.json',summaries)
    pairs=[]
    for local in [v for v in rows if v['method']=='QIM_integer_local']:
        peers={v['method']:v for v in rows if v['year']==local['year'] and v['case']==local['case']}
        full,uncon,window=(peers[k] for k in ['QIM_full','QIM_integer_no_task','QIM_integer_window'])
        hg=peers['HGW240_local']
        pairs.append(dict(year=local['year'],case=local['case'],
            QIM_selection_count_reduction=1-uncon['changed']/full['changed'],
            QIM_selection_RMS_reduction=1-uncon['RMS_C']/full['RMS_C'],
            QIM_task_constraint_extra_changes=local['changed']-uncon['changed'],
            QIM_window_minus_local_changes=window['changed']-local['changed'],
            HGW_framing_count_reduction_vs_128=1-peers['HGW240']['changed']/peers['HGW128']['changed'],
            HGW_local_count_fraction_of_QIM_local=hg['changed']/local['changed'],
            HGW_local_RMS_fraction_of_QIM_local=hg['RMS_C']/local['RMS_C'],
            HGW_local_decoder_aux_bytes=hg['decoder_aux_bytes']))
    b.dump(out/'contributions.json',pairs)
    admissible=[v for v in rows if v['decoder_aux_bytes']==0 and v['all_event_states_preserved'] and v['ownership_accept'] and v['input_conditions_pass'] and v['matched_QIM_per_bit_scores'] is True]
    local=[v for v in admissible if v['method']=='QIM_integer_local']
    assert len(local)==6
    for v in local:
        peers=[p for p in admissible if p['year']==v['year'] and p['case']==v['case']]
        assert v['changed']==min(p['changed'] for p in peers)
    decision=dict(status='DEVELOPMENT_CANDIDATE_SELECTED_NOT_NOVELTY_ESTABLISHED',
        selected_no_per_file_auxiliary_candidate='QIM_integer_local',
        reason='All six development cases satisfy saved-file input rules, message detection, event/catalog equality and matched bit margins; window ties in edit count, prefer simpler local constraint.',
        retain_auxiliary_information_control='HGW240_local',
        baseline_status='internal event-constrained and common-framing adaptation; not exact external HGW',
        no_universal_minimum_distortion_claim=True,algorithmic_superiority_over_simple_constraints=False,
        rationale_for_information_cohorts='No per-file auxiliary data was specified before this comparison; HGW is retained and not disqualified by that condition.',
        independent_confirmation=False,machine_learning_tasks=False,
        implementation='scripts/rp2_events/reduce_changes.py::reduce(mode=local)',
        fixed_parameters=dict(strength_C=0.006,payload_bits=64,coded_bits=240,choices_ticks=[-1,1],
            tasks=['mhw','dhw'],guard_C_days=1e-8,
            targets='same-host same-key same-message full saved ordinary QIM signed score for each coded bit',
            threshold_source='results/rp2_events_pilot_v1/calibrated_detection_v1/threshold.json'),
        evidence_sha256={name:b.sha(out/name) for name in ['comparison.csv','detection.json','verification.json','method_summary.json','contributions.json']},
        implementation_sha256={name:b.sha(r.ROOT/name) for name in ['scripts/rp2_events/reduce_changes.py','scripts/rp2_events/constraints.py','scripts/rp2_events/run_pilot_v1.py']})
    b.dump(out/'algorithm_selection.json',decision)
    b.dump(out/'completion.json',dict(status='COMPLETE_DEVELOPMENT_STRONG_CONTROL_COMPARISON',new_HGW_hosts=30,reused_QIM_hosts=24,
        matched_cases=6,new_wrong_key_families=300,prior_QIM_wrong_key_families_reused=300,
        source_hashes_unchanged=True,algorithmic_novelty_established=False,selection_sha256=b.sha(out/'algorithm_selection.json'),
        evidence_sha256={name:b.sha(out/name) for name in ['comparison.csv','generation.json','detection.json','verification.json','method_summary.json','contributions.json']}))
    print('COMPLETE: 30 new HGW controls + 24 verified QIM hosts; simple candidate selected; no universal superiority claim')


if __name__=='__main__':run()
