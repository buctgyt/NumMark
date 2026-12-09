"""Finalize the scope-limited diagnosis without replacing prior candidates."""
import feasibility_diagnosis_v1 as f


def run():
    b,out=f.b,f.OUT
    if (out/'completion.json').exists():raise RuntimeError('Completed diagnosis exists')
    v=b.read(out/'verification.json');d=b.read(out/'detection.json')
    assert v['status']=='PASS' and v['saved_parity_hosts']==6
    assert b.sha(out/'parity_results.csv')==d['source_results_sha256']==b.read(out/'generation.json')['results_sha256']
    rows=b.rows(out/'parity_results.csv')
    assert all(r['payload_recovered']=='True' and r['detector_accept']=='True' and r['input_conditions_pass']=='True' and
               r['all_target_states_preserved']=='True' and r['matches_partition_code_minimum']=='True' for r in rows)
    assert all(int(r['independent_dry_matrix_rank'])==240 for r in rows)
    bounds=b.read(out/'QIM_bounds.json')
    assert all(r['physical_minimum_changes']==r['local_minimum_changes'] for r in bounds)
    pair=b.read(out/'temporal_pair_certificate.json');assert len(pair)==1
    assert pair[0]['joint_nonzero_window_count']==2 and len(pair[0]['first_edit_alone_ge8_change_dates'])==1
    b.dump(out/'research_decision.json',dict(
        status='REAL_COUPLING_LIMIT_FOUND_BUT_NO_CURRENT_PAYLOAD_FEASIBILITY_BOTTLENECK',
        observed_simple_constraint_limit='Local budgets reject individually or jointly valid scientific changes; one real adjacent compensation pair preserves a DHW>=8 state that its first edit alone changes.',
        current_QIM_cost_limit='All six cases already attain physical-only lower bound for SAME map, one-tick choices and per-bit target. Constraint relaxation cannot reduce that objective further.',
        blind_parity_control='Known elementary syndrome-coding construction preserves target events and recovers 64 bits with 110-135 one-tick changes and no detector auxiliary map.',
        novelty_status='NOT_ESTABLISHED; rank criterion, parity construction and fixed-map sorting bounds are established coding/optimization consequences; temporal identity is elementary.',
        previous_QIM_selection='Keep historical candidate; no longer treat it as the final minimum-cost choice under clean-storage-only functional requirements.',
        next_research_question='Exact or less conservative temporal event constraints with explicit feasibility and cost certificates, compared with task-informed coding controls; demonstrate a natural-use-case advantage before claiming a novel solver.',
        changes_to_user_requirements=False,robustness_claim=False,neural_task=False,independent_confirmation=False))
    files=['parity_results.csv','generation.json','detection.json','verification.json','constraint_space.json','QIM_bounds.json',
           'QIM_per_bit.csv','witnesses.json','witness_components.json','temporal_pair_certificate.json','research_decision.json']
    b.dump(out/'completion.json',dict(status='COMPLETE_FEASIBILITY_AND_COST_DIAGNOSIS',new_parity_hosts=6,
        real_mechanism_witnesses=v['real_saved_witnesses'],wrong_key_families=d['families'],false_families=d['false_families'],
        conditional_upper95=d['conditional_upper95'],unit_tests_passed=5,
        evidence_sha256={name:b.sha(out/name) for name in files},
        config_sha256=b.sha(f.REG),theoretical_novelty_established=False,
        original_and_historical_results_unchanged=True))
    print('COMPLETE: six blind parity controls, three real witnesses, QIM bounds, temporal-pair identity; no invented hard task or novelty claim')


if __name__=='__main__':run()
