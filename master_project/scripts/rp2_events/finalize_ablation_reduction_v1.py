"""Summarize verified evidence without rewriting any prior experiment."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp2_events_ablation_reduction_v1'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    if (OUT/'completion.json').exists():raise RuntimeError('Completed experiment exists')
    rows=list(csv.DictReader((OUT/'results.csv').open()))
    verification=read(OUT/'verification.json');detection=read(OUT/'detection.json')
    assert verification['status']=='PASS' and verification['saved_hosts']==len(rows)==42
    assert sha(OUT/'results.csv')==detection['candidates_sha256']==read(OUT/'generation.json')['results_sha256']
    assert all(row['payload_recovered']=='True' and row['input_conditions_pass']=='True' and row['detector_accept']=='True' for row in rows)
    constrained=[row for row in rows if row['group']=='reduction' and row['method'] in ['integer_local','integer_window']]
    assert len(constrained)==12 and all(row['all_joint_requirements']=='True' for row in constrained)
    matched=[]
    for row in constrained:
        baseline=next(v for v in rows if v['group']=='ablation' and v['method']=='none' and v['year']==row['year'] and v['case']==row['case'])
        matched.append(dict(year=int(row['year']),case=row['case'],method=row['method'],baseline_count=int(baseline['changed']),
            reduced_count=int(row['changed']),count_reduction_fraction=1-int(row['changed'])/int(baseline['changed']),
            RMS_reduction_fraction=1-float(row['RMS_C'])/float(baseline['RMS_C'])))
    bounds=read(OUT/'restricted_lower_bounds.json')
    assert len(bounds)==6 and all(set(v['methods_attaining_bound'])=={'integer_no_task','integer_local','integer_window'} for v in bounds)
    summary=dict(status='COMPLETE_DEVELOPMENT_COMPARISON',ablation_hosts=24,reduction_hosts=18,
        payload_recovered_hosts=42,task_preserving_reduced_hosts=12,matched_signed_bit_margins=True,
        wrong_key_families=detection['families'],wrong_key_false_families=detection['false_families'],conditional_upper95=detection['conditional_upper95'],
        paired_reductions=matched,restricted_lower_bound_attained_all_six_cases=True,
        window_algorithm_advantage_established=False,independent_scientific_confirmation=False,machine_learning_tasks_run=False,
        evidence_sha256={name:sha(OUT/name) for name in ['results.csv','generation.json','detection.json','verification.json','restricted_lower_bounds.json']},
        config_sha256=sha(ROOT/'configs/rp2_events/ablation_reduction_v1.json'),
        report='docs/RP2_Task_Ablation_and_Edit_Reduction_v1.0.md')
    (OUT/'completion.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('COMPLETE: 24 ablations, 18 reductions; 12/12 constrained reduced hosts pass all matched conditions')


if __name__=='__main__':run()
