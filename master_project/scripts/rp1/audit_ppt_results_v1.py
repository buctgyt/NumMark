"""Audit existing evidence for PPT research contents; no experiment execution.

Run: python scripts/rp1/audit_ppt_results_v1.py
Writes only reports/rp1_ppt_results_audit_v1/{dataset_coverage,numerical_checks,
source_manifest}.csv/json. The authored results_master.csv is an input.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_ppt_results_audit_v1'
SOURCES = {}
CHECKS = []


def track(name):
    p = ROOT / name
    SOURCES[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def rows(name):
    with track(name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def js(name):
    return json.loads(track(name).read_text())


def check(name, condition, detail):
    CHECKS.append(dict(check=name, passed=bool(condition), detail=detail))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cov = rows('reports/rp1_conditional_comparison_v3/experiment1_compatibility_all.csv')
    counts = Counter(r['status'] for r in cov)
    check('coverage_partition', counts == {'saved_BER_zero':529, 'input_incompatible':109, 'BER_not_applicable':242}, dict(counts))
    check('coverage_unique', len({(r['dataset'],r['method']) for r in cov}) == len(cov) == 880, {'methods':len({r['method'] for r in cov}), 'datasets':len({r['dataset'] for r in cov})})
    success = [r for r in cov if r['status']=='saved_BER_zero']
    check('registered_clean_BER', all(float(r['BER_max'])==0 for r in success), '529 selected configurations; this is not an independent detection-rate estimate')
    check('registered_source_files_exist', all((ROOT/r['source']).is_file() for r in success), len(success))
    zero = rows('reports/rp1_metrics_presentation_v2/zero_watermark_coverage.csv')
    zcounts = Counter(r['status'] for r in zero)
    check('zero_registry', len(zero)==132 and sum(n for s,n in zcounts.items() if s=='evaluated_including_failures')==124, dict(zcounts))
    stats = rows('reports/rp1_stage_results_review_v1/statistics_all_configurations.csv')
    check('statistics_scope_not_new_configurations', len(stats)==1058 and len({(r['dataset'],r['method']) for r in stats})==529, dict(Counter(r['scope'] for r in stats)))
    rep = rows('reports/rp1_stage_results_review_v1/representation_vs_watermark_distortion.csv')
    check('representation_difference_scope', len(rep)==735 and len({(r['dataset'],r['method']) for r in rep})==245, {'product_rows':len(rep),'configurations':len({(r['dataset'],r['method']) for r in rep})})
    ml = rows('reports/rp1_stage_results_review_v1/all_machine_learning_results.csv')
    check('fixed_ML_coverage', len(ml)==479 and len({r['dataset'] for r in ml})==20, {'rows':len(ml),'datasets':len({r['dataset'] for r in ml})})
    science = rows('reports/rp1_recovery_evaluation_v1/scientific_metrics.csv')
    summary = js('reports/rp1_recovery_evaluation_v1/summary.json')
    # OISST and DEM science primary results are stored in task, not science.
    science_pairs = {(r['dataset'],r['method']) for r in science}
    science_pairs |= {(r['dataset'],r['method']) for r in success if r['dataset'] in {'D04','D25'}}
    check('science_coverage', len(science_pairs)==summary['science_pairs']==298, {'pairs':len(science_pairs),'datasets':len({d for d,m in science_pairs})})
    attack = rows('reports/rp1_recovery_evaluation_v1/robustness_details.csv')
    attacked = [r for r in attack if r['attack']!='none']
    unsupported = rows('reports/rp1_recovery_evaluation_v1/robustness_unsupported.csv')
    check('attack_observation_count', len(attacked)==49050, {'all_rows_with_clean':len(attack),'attack_rows':len(attacked),'status':dict(Counter(r['status'] for r in attacked))})
    check('unsupported_not_failures', sum(int(r['planned_points']) for r in unsupported)==7200, {'unsupported_conditions':len(unsupported),'planned_unexecuted_points':sum(int(r['planned_points']) for r in unsupported)})
    bad = [r for r in attacked if r['error']]
    check('decoder_errors_separate', len(bad)==180, {'decoder_errors':len(bad)})
    pairs = rows('reports/rp1_conditional_comparison_v3/distortion_task_pairs_complete.csv')
    relations = Counter(r['relation'] for r in pairs)
    check('distortion_task_pairs', relations=={'agree':251,'reverse':97,'tie':277}, dict(relations))
    check('pairs_loss_definition', all(close(r['task_harm_difference'], max(0,float(r['task_a']))-max(0,float(r['task_b']))) for r in pairs), 'max(0, mean signed task change), not raw signed task differences')
    rn = rows('reports/rp1_stage_results_review_v1/rnaseq_all_current_methods.csv')
    rchecks = []
    for method in ['Li2005-adapted','Sion','Zhang2011-numeric-adapted']:
        row = next(r for r in rn if r['method']==method)
        record = js(row['source'])
        loss = mean(100*(1-c['science']['watermark']['top20_overlap']['mean']) for c in record['checks'])
        f1 = mean(c['task']['watermark']['primary'] for c in record['checks'])
        rchecks.append({'method':method,'top20_loss_percent':loss,'F1_drop_pp':f1,'repeats':len(record['checks'])})
        check('RNA_record_'+method, close(loss,row['top20_loss_percent']) and close(f1,row['F1_drop_pp']), rchecks[-1])
    check('RNA_shared_conditions', len({(r['input_shape'],r['message_bits'],r['n_scored']) for r in rn if r['method'] in {'Li2005-adapted','Sion','Zhang2011-numeric-adapted'}})==1, '801x512 embedding input; 64 bits; 120 scored samples')
    params = rows('reports/rp1_shehab_parameter_extension_v2/parameter_summary.csv')
    products = rows('reports/rp1_shehab_parameter_extension_v2/product_metrics.csv')
    detail = rows('reports/rp1_shehab_parameter_extension_v2/attack_details.csv')
    agg = rows('reports/rp1_shehab_parameter_extension_v2/attack_summary.csv')
    byparam = defaultdict(list)
    for r in products: byparam[float(r['parameter'])].append(r)
    check('Shehab_products', len(products)==15 and all(len(v)==3 for v in byparam.values()) and all(float(r['clean_ber'])==0 for r in products), {'parameters':sorted(byparam),'products':len(products)})
    check('Shehab_parameter_means', all(all(close(mean(float(x[k]) for x in byparam[float(r['parameter'])]),r[k]) for k in ['nrmse','macro_f1_drop_pp','clean_ber']) for r in params), 'recomputed from 15 product metrics')
    ber_field = 'ber' if 'ber' in detail[0] else 'BER'
    groups = defaultdict(list)
    for r in detail: groups[(float(r['parameter']),r['attack'],float(r['level']))].append(float(r[ber_field]))
    check('Shehab_attack_means', len(detail)==11250 and all(len(groups[(float(r['parameter']),r['attack'],float(r['level']))])==90 and close(mean(groups[(float(r['parameter']),r['attack'],float(r['level']))]),r['mean_ber']) for r in agg), {'observations':len(detail),'aggregates':len(agg)})
    panel = rows('reports/rp1_utility_score_v1/panel_rankings.csv')
    stability = rows('reports/rp1_utility_score_v1/ranking_stability.csv')
    check('composite_formula', all(close(float(r['ML'])*.5+float(r['SCI'])*.5,r['combined']) for r in panel), {'panel_rows':len(panel),'panels':len({r['panel'] for r in panel}),'methods':len({r['method'] for r in panel})})
    check('weight_sensitivity_formula', all(close(float(r['ML'])*float(r['setting'])+float(r['SCI'])*(1-float(r['setting'])),r['combined']) for r in stability if r['variant']=='weight'), dict(Counter(r['variant'] for r in stability)))
    changes = rows('reports/rp1_use_selection_v1/candidate_changes.csv')
    use_counts = {str(k):dict(v) for k,v in _group_counts(changes).items()}
    check('selection_cases_available', len(changes)==130 and len(rows('reports/rp1_use_selection_v1/threshold_sensitivity.csv'))==38, use_counts)
    cases = js('reports/system_maintenance/web_purpose_v11/real_cases.json')['cases']
    check('new_data_empty_candidates', len(cases)==2 and all(next(s for s in c['comparison'] if s['strategy']=='ber')['selected_count']==1 and next(s for s in c['comparison'] if s['strategy']=='purpose')['selected_count']==0 and next(s for s in c['comparison'] if s['strategy']=='distortion')['selected_count']==0 for c in cases), [{ 'case':c['name'],'strategies':c['comparison']} for c in cases])
    audit = js('reports/system_maintenance/web_purpose_v11/preservation_and_domain_audit.json')
    spam = next(c for c in audit['cases'] if c['name']=='spambase')
    check('initial_domain_failure_retained', len(spam['negative_carrier_files'])==8 and spam['minimum_saved_watermarked_value']==-14, {'files':len(spam['negative_carrier_files']),'minimum':spam['minimum_saved_watermarked_value']})
    inventory=[]
    for d in sorted({r['dataset'] for r in cov}):
        c=[r for r in cov if r['dataset']==d]; z=[r for r in zero if r['dataset']==d]
        inventory.append(dict(dataset=d,dataset_name=c[0]['dataset_name'],registered=len(c),message_BER_zero=sum(r['status']=='saved_BER_zero' for r in c),message_input_incompatible=sum(r['status']=='input_incompatible' for r in c),score_only_current_implementations=5,zero_registered=len(z),zero_evaluated_including_failures=sum(r['status']=='evaluated_including_failures' for r in z),fixed_ML_configurations=sum(r['dataset']==d for r in ml),science_configurations=sum(a==d for a,b in science_pairs),current_Forest_attack_methods=len({r['method'] for r in attacked}) if d=='D24' else 0))
    with (OUT/'dataset_coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(inventory[0]));w.writeheader();w.writerows(inventory)
    master=rows('reports/rp1_ppt_results_audit_v1/results_master.csv')
    for row in master:
        for src in row['sources'].split(';'):
            track(src)
    check('master_unique_rows',len({r['id'] for r in master})==len(master),len(master))
    check('master_status_labels',all(r['status'] in ['可直接使用','需重新分析','需补实验','降低结论强度'] for r in master),dict(Counter(r['status'] for r in master)))
    result=dict(verification_status='ANALYZED',scope='Existing CSV/JSON consistency and selected record-level recalculation; no rerun of embedding, decoding, inference, attacks or system tests',checks=CHECKS,all_checks_passed=all(c['passed'] for c in CHECKS),new_experiments=0)
    (OUT/'numerical_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (OUT/'source_manifest.json').write_text(json.dumps(dict(files=SOURCES),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checks':len(CHECKS),'passed':sum(c['passed'] for c in CHECKS),'sources':len(SOURCES),'master_rows':len(master),'dataset_rows':len(inventory)},ensure_ascii=False))
    for c in CHECKS:
        if not c['passed']:print('FAILED:',c['check'],c['detail'])
    if not result['all_checks_passed']:raise SystemExit(1)


def _group_counts(changes):
    grouped=defaultdict(Counter)
    for r in changes:grouped[(r['case'],r['step'])][r['status']]+=1
    return grouped


if __name__=='__main__':
    main()
