"""Check every greedy answer, aggregate evidence, and close this study."""
import collections
import numpy as np
import exact_constraint_study_v1 as s


def run():
    b,out=s.b,s.OUT
    if (out/'completion.json').exists():raise RuntimeError('Completed study exists')
    start=b.read(out/'start.json')
    for path,digest in start['hashes'].items():assert b.sha(s.r.ROOT/path)==digest,path
    verification=b.read(out/'verification.json');assert verification['status']=='PASS'
    rows=b.rows(out/'syndrome_results.csv'); models={}; checked=0
    for row in rows:
        block=row['block']
        if block not in models:models[block]=dict(np.load(out/'blocks'/block/'model.npz'))
        m=models[block];size=m['point'].shape[1]
        groups=np.arange(size) if row['mapping']=='identity8' else np.arange(size)//2
        target=int(row['syndrome'])
        candidates=[]
        for reverse,plus,retry in [(False,False,False),(False,False,True),(False,True,True),(True,False,True),(True,True,True)]:
            d,_=s.core.greedy(target,groups,m['point'],m['matrix'],m['lower'],m['upper'],reverse,plus,retry)
            candidates.append(d)
            if d is None:continue
            # Explicit XOR and direct Original-reference bin checks.
            syndrome=0
            for i in np.flatnonzero(d):
                syndrome^=1<<int(groups[i]);assert m['point'][int(d[i]>0),i]
            assert syndrome==target
            change=np.sum(m['matrix']*d[None,:],axis=1)
            new=m['sums']+float(m['scale'])*change
            assert ((new>=m['lower_C'])&(new<m['upper_C'])).all()
            assert np.count_nonzero(d)>=int(row['exact_cost'])>=0
            checked+=1
        costs=[-1 if d is None else int(np.count_nonzero(d)) for d in candidates]
        assert costs[0]==int(row['single_pass_cost']) and costs[1]==int(row['retry_cost'])
        feasible=[v for v in costs[1:] if v>=0]
        assert (min(feasible) if feasible else -1)==int(row['portfolio_cost'])
    summary=b.rows(out/'block_summary.csv'); totals=collections.Counter(); strata={}
    columns=['targets','exact_feasible','local_feasible','single_pass_feasible','retry_feasible',
             'portfolio_feasible','local_missed','retry_missed','portfolio_missed',
             'exact_more_cost_than_physical','local_cost_gap','portfolio_cost_gap']
    for row in summary:
        key=f"{row['year']}/{row['stratum']}/{row['mapping']}"
        counts=strata.setdefault(key,collections.Counter());counts['blocks']+=1
        for name in columns: counts[name]+=int(row[name]);totals[name]+=int(row[name])
    annual=b.rows(out/'annual_results.csv');detection=b.read(out/'detection.json')
    assert detection['annual_results_sha256']==b.sha(out/'annual_results.csv')
    assert all(v['detector_accept']=='True' and v['payload_recovered']=='True' and
               v['all_target_states_preserved']=='True' and v['input_conditions_pass']=='True' and
               int(v['changed'])==int(v['decoder_specific_lower_bound']) for v in annual)
    b.dump(out/'aggregate.json',dict(totals=dict(totals),strata={k:dict(v) for k,v in strata.items()},
        annual_changed_range=[min(int(v['changed']) for v in annual),max(int(v['changed']) for v in annual)],
        annual_RMS_range=[min(float(v['RMS_C']) for v in annual),max(float(v['RMS_C']) for v in annual)],
        greedy_feasible_answers_checked=checked,block_targets_are_not_independent_samples=True))
    b.dump(out/'research_decision.json',dict(
        current_question='Quantify the extra modification cost of preserving events under a fixed decoder, and distinguish mathematical infeasibility from algorithmic failure.',
        annual_result='All six cases attain the physical lower bound for the SAME partition/majority decoder; zero event-preservation cost under the one-tick edit space.',
        block_result='Independent masks and single-order greedy miss valid answers. Four order/sign retry variants equal the exact optimum on every feasible tested syndrome.',
        real_science_conflict='One restricted identity syndrome has only two signed choices, both fail actual registered scientific labels. Changing permitted positions removes the obstacle.',
        stop='Do not develop a large joint optimizer or claim minimum-cost improvement for the current annual setting; do not attribute familiar coding to a novel method.',
        next='Generalize and test the event-preservation cost criterion on independently chosen real release units. Any new per-subset recovery or robustness requirement must be justified and agreed, not silently added to defeat baselines.',
        theoretical_novelty_established=False,solver_advantage_established=False,
        changed_scientific_tolerances=False,independent_confirmation=False,neural_or_attack_experiments=False))
    evidence=['start.json','generation.json','annual_results.csv','selected_blocks.json','block_summary.csv',
              'syndrome_results.csv','examples.json','saved_mechanisms.json','impossible_target_components.json',
              'event_conflict_details.json','detection.json','wrong_keys.csv','verification.json','aggregate.json','research_decision.json']
    for path in sorted((out/'blocks').rglob('*')):
        if path.is_file():evidence.append(str(path.relative_to(out)))
    b.dump(out/'completion.json',dict(status='COMPLETE_EXACT_CONSTRAINT_AND_DECODER_COST_STUDY',
        annual_hosts=len(annual),blocks=len(models),syndrome_cases=len(rows),unit_tests_passed=5,
        correct_recovery_and_events=sum(v['all_target_states_preserved']=='True' and v['payload_recovered']=='True' for v in annual),
        false_families=detection['false_families'],wrong_key_families=detection['families'],
        evidence_sha256={name:b.sha(out/name) for name in evidence},finalizer_sha256=b.sha(s.r.Path(__file__)),
        historical_results_unchanged=True,theoretical_novelty_established=False))
    print('COMPLETE',len(annual),'annual candidates',len(models),'blocks',len(rows),'syndromes',checked,'greedy answers checked')


if __name__=='__main__':run()
