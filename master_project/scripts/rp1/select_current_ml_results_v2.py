"""Select saved total-effect ML results under the 2026-11-08 user revision.
No fitting, inference, embedding, or changes to frozen experiment files.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
from collections import defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_ppt_results_revision_v2'
SOURCES = {}


def read_text(name):
    p = ROOT / name
    SOURCES[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p.read_text(encoding='utf-8-sig')


def rows(name):
    return list(csv.DictReader(read_text(name).splitlines()))


def write_csv(name, data):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def main():
    primary_source = 'reports/rp1_stage_results_review_v1/all_machine_learning_results.csv'
    supplement_source = 'reports/rp1_recovery_evaluation_v1/supplementary_models_peaks_clusters.csv'
    primary = rows(primary_source)
    supplementary = rows(supplement_source)
    shuttle_baseline = json.loads(read_text('results/rp1_task_model_validation_v1/baselines/D12/record.json'))
    gas_baseline = json.loads(read_text('results/rp1_task_model_validation_v1/baselines/D22/record.json'))
    assert shuttle_baseline['selected_model'] == 'extra_trees_balanced'
    assert not shuttle_baseline['new']['zero_recall_classes']
    assert gas_baseline['old']['zero_recall_classes'] and gas_baseline['new']['zero_recall_classes']
    by_method = defaultdict(list)
    for row in supplementary:
        if row['dataset'] == 'D12' and row['comparison'] == 'total':
            by_method[row['method']].append(row)
    expected = {r['method'] for r in primary if r['dataset'] == 'D12'}
    assert set(by_method) == expected
    assert len({(r['dataset'], r['method']) for r in primary}) == len(primary)
    output = []
    for row in primary:
        if row['dataset'] == 'D22':
            continue
        result = {k: row[k] for k in ['dataset', 'dataset_name', 'method', 'message_bits', 'input_rows', 'input_shape', 'primary_metric']}
        result.update(comparison='original_to_final_watermarked',
                      mean_task_change=float(row['total_task_change']),
                      min_task_change='', max_task_change='',
                      model_status='unchanged_reference_model',
                      clean_macro_f1=row['macro_f1_before'],
                      source=primary_source, detail_source=row['source'],
                      limitations='Descriptive full-validation results; no new independent validation; no composite ranking recomputed.')
        if row['dataset'] == 'D12':
            reps = by_method[row['method']]
            assert len(reps) == 3 and len({r['repeat'] for r in reps}) == 3
            changes = []
            for rep in reps:
                original, marked = json.loads(rep['reference']), json.loads(rep['watermarked'])
                assert not original['zero_recall_classes']
                assert math.isclose(original['macro_f1'], shuttle_baseline['new']['macro_f1'], abs_tol=1e-12)
                delta = 100 * (original['macro_f1'] - marked['macro_f1'])
                assert math.isclose(delta, float(rep['macro_f1_drop_pp']), abs_tol=1e-9)
                changes.append(delta)
            result.update(mean_task_change=mean(changes), min_task_change=min(changes), max_task_change=max(changes),
                          model_status='ExtraTrees_replaces_excluded_Ridge',
                          clean_macro_f1=shuttle_baseline['new']['macro_f1'],
                          source=supplement_source,
                          detail_source='results/rp1_task_model_validation_v1/baselines/D12/record.json',
                          limitations='Frozen ExtraTrees; 3 credential repeats; rare classes have only 4 and 2 validation records; existing task-informed embeddings were not optimized for this replacement model.')
        assert math.isfinite(result['mean_task_change'])
        output.append(result)
    assert len(output) == 457 and len(expected) == 22
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv('machine_learning_total_effect.csv', output)
    decisions = [
        dict(dataset='D12', model='original_Ridge', decision='exclude_from_primary_ML_and_scores', reason='four_classes_zero_recall', baseline_macro_f1=shuttle_baseline['old']['macro_f1']),
        dict(dataset='D12', model='extra_trees_balanced', decision='use_as_primary_ML_reference', reason='all_seven_classes_have_nonzero_recall; retain_rare_class_limit', baseline_macro_f1=shuttle_baseline['new']['macro_f1']),
        dict(dataset='D22', model='original_logistic', decision='exclude_from_primary_ML_and_scores', reason='class_5_zero_recall', baseline_macro_f1=gas_baseline['old']['macro_f1']),
        dict(dataset='D22', model='extra_trees_balanced', decision='exclude_from_primary_ML_and_scores', reason='class_5_still_zero_recall; science_results_remain', baseline_macro_f1=gas_baseline['new']['macro_f1']),
    ]
    write_csv('model_decisions.csv', decisions)
    summary = dict(verification_status='ANALYZED', old_ml_configurations=len(primary),
                   retained_ml_configurations=len(output), retained_ml_datasets=len({r['dataset'] for r in output}),
                   shuttle_replaced_configurations=len(expected), shuttle_reused_repeat_rows=66,
                   gas_ml_excluded_configurations=22, gas_science_excluded=False,
                   comparison='original_to_final_watermarked_including_required_adaptation',
                   conversion_only_analysis=False, new_training=0, new_inference=0, new_embedding=0,
                   composite_scores_recomputed=False, source_sha256=SOURCES)
    (OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
