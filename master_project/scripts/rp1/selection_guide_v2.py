"""Read-only evidence synthesis for guide v2; never embeds, trains or attacks.

Native verification and payload recovery are separate requirements, not method
quality classes. Old frozen protocols/results remain unchanged.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv, json, hashlib, statistics, math

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_selection_guide_v2'
AUD=ROOT/'reports/rp1_full_comparison_audit_v1'
SOURCES={}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def source(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    SOURCES[str(p.relative_to(ROOT))]=sha(p)
    return p

def load(p): return json.loads(source(p).read_text())
def table(p): return list(csv.DictReader(source(p).open(encoding='utf-8-sig')))
def num(v):
    try:
        f=float(v);return f if math.isfinite(f) else None
    except (ValueError,TypeError):return None

def dumps(v):return json.dumps(v,ensure_ascii=False,sort_keys=True)
def write(name,rows):
    if not rows:raise ValueError(name)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for r in rows:w.writerow({k:dumps(v) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

def avg(v):return statistics.mean(v) if v else None

def native(j):
    p=j.get('positive',{});v=j.get('detection_validation',j.get('validation',{}))
    return p,v

def requirement(row,goal,tolerance):
    if row['function']=='zero':return 'separate_zero_protocol',['零水印按核验目标比较']
    if not row.get('native_records'):return 'not_evaluated',['尚未评价，不视为失败']
    reasons=[]
    if goal=='provided_message':
        if row['payload_mode']!='provided_payload':return 'function_not_requested',['当前接口不接收独立指定消息；不表示不能检测水印']
        if num(row.get('information_bits'))!=64: reasons.append('本示例要求64信息位；当前消息长度不同')
        if num(row.get('ber_max'))!=0:reasons.append('所存凭据未全部完整恢复消息')
    elif not row['native_accept_all']:reasons.append('至少一份成品未通过原冻结核验阈值')
    if not row['constraints_all']:reasons.append('字段或预算检查失败/缺失')
    if tolerance is None:reasons.append('用途单位未设假设容差')
    elif num(row.get('loss_max')) is None:reasons.append('缺用途变化数值')
    elif max(0,float(row['loss_max']))>tolerance+1e-15:reasons.append('用途变化超过本示例容差')
    return ('eligible_observed' if not reasons else 'excluded_observed'),reasons


def tolerance_for(metric,level):
    return {'macro_f1':[0,.1,1], 'rmse':[0,1,5], 'rmse_K':[0,1,5], 'rmse_Wh':[0,1,5],
            'mhw_membership_change_fraction':[0,.001,.01], 'slope_change_rmse_degrees':[0,.5,1],
            'dhw_change_rmse_C_weeks':[0,.01,.1]}.get(metric,[None]*3)[level]


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    caps=load('configs/rp1/selection_guide_v2/method_capabilities.json')['methods'];caps={x['method']:x for x in caps}
    for c in caps.values():
        assert sha(source(c['code']))==c['code_sha256']
        if c['paper']:source(c['paper'])
    old=table(AUD/'all_combinations.csv');prs=table(AUD/'primary_records.csv');uses=table(AUD/'use_evidence.csv')
    assert len(old)==880 and len(caps)==40 and len(prs)==1917
    by=defaultdict(list); details=[];mismatch=[]
    for r in prs:
        p=source(r['source_record']);assert sha(p)==r['source_sha256'],p
        j=json.loads(p.read_text());pos,v=native(j);s=num(pos.get('score'));thr=num(v.get('threshold'));accepted=v.get('positive_accepted')
        if s is not None and thr is not None:
            # Historical decision has claim/valid gates in addition to threshold.
            recomputed=bool(s>=thr and pos.get('claim_valid',True)) if 'detection_validation' in j else bool(s>=thr)
            if recomputed!=accepted:mismatch.append(dict(source_record=r['source_record'],saved=accepted,recomputed=recomputed))
        matches=num(pos.get('matches'));n=num(pos.get('samples'))
        d=dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],source_record=r['source_record'],source_sha256=r['source_sha256'],
            native_score=s,frozen_threshold=thr,score_minus_threshold=s-thr if s is not None and thr is not None else None,
            saved_positive_accepted=accepted,score_threshold_pass=bool(s>=thr) if s is not None and thr is not None else None,decision_rule='claim_valid AND score>=threshold' if 'detection_validation' in j else 'score>=threshold',valid=pos.get('valid',True),claim_valid=pos.get('claim_valid',True),
            keyed_mark_match_fraction=matches/n if matches is not None and n else None,
            keyed_mark_mismatch_fraction=1-matches/n if matches is not None and n else None,
            tested_mark_positions=n,information_bits=r['information_bits'],message_ber=num(r['ber']),
            field_pass=r['field_pass']=='True',budget_pass=r['budget_pass']=='True',
            historical_correctness_pass=r['detection_checks_pass']=='True',native_score_comparison='within detector/protocol only',
            historical_checks={k:v[k] for k in ['detection_checks_pass','unmarked_correct_key_accepted','unmarked_accepted','other_data_accepted','conditional_rate_supported','conditional_rate_upper','conditional_upper95','target','paper_exact_fingerprint_pass'] if k in v},
            mismatch_denominator='AK keyed tested mark positions; NOT arbitrary payload bits' if r['method']=='AK' else '')
        details.append(d);by[(r['dataset'],r['method'])].append(d)
    write('native_verification_records.csv',details)
    write('decision_recompute_exceptions.csv',mismatch or [dict(source_record='',saved='',recomputed='',note='no exceptions')])
    combos=[]
    for o in old:
        c=caps[o['method']];dd=by[(o['dataset'],o['method'])]
        r=dict(o,payload_mode=c['payload_mode'],application_goal=c['application_goal'],receiver_requirements=c['receiver_requirements'],implementation_limits=c['implementation_limits'],
            native_records=len(dd),native_accept_all=bool(dd) and all(x['saved_positive_accepted'] is True for x in dd),
            score_threshold_all=bool(dd) and all(x['score_threshold_pass'] is True for x in dd),decision_rules=sorted({x['decision_rule'] for x in dd}),
            native_accept_any=any(x['saved_positive_accepted'] is True for x in dd),constraints_all=bool(dd) and all(x['field_pass'] and x['budget_pass'] for x in dd),
            native_margin_min=min([x['score_minus_threshold'] for x in dd if x['score_minus_threshold'] is not None],default=None),
            native_margin_max=max([x['score_minus_threshold'] for x in dd if x['score_minus_threshold'] is not None],default=None),
            mark_mismatch_mean=avg([x['keyed_mark_mismatch_fraction'] for x in dd if x['keyed_mark_mismatch_fraction'] is not None]),
            historical_correctness_concern=bool(dd) and not all(x['historical_correctness_pass'] for x in dd),
            cost_join='separate input/configuration; see cost_profiles.csv; not measured for this row',
            attack_join='separate Forest artifacts; see robustness_native.csv; not measured for this row',
            input_generalization='observed input only; not a guarantee for new input')
        if dd:
            cond=json.loads(o['conditions']);cond.pop('function',None);cond.pop('information_bits',None);cond['acceptance_rule']=r['decision_rules']
            r['verification_condition_group']=o['dataset']+'-'+hashlib.sha256(dumps(cond).encode()).hexdigest()[:12]
        else:r['verification_condition_group']=''
        combos.append(r)
    write('all_method_dataset_evidence.csv',combos)
    scenarios=[]
    for c in combos:
        if c['function']=='zero':continue
        for goal in ['native_verification','provided_message']:
            for level in range(3):
                tol=tolerance_for(c['task_metric'],level);status,reasons=requirement(c,goal,tol)
                scenarios.append(dict(dataset=c['dataset'],dataset_name=c['dataset_name'],method=c['method'],goal=goal,tolerance_level=level,
                    task_metric=c['task_metric'],task_tolerance=tol,loss_unit=c['loss_unit'],worst_task_change=c['loss_max'],status=status,reasons=reasons,
                    comparison_group=c.get('verification_condition_group') if goal=='native_verification' else c['condition_group'],
                    information_bits=c['information_bits'],coded_bits=c['coded_bits'],reference_access=c['reference_access'],auxiliary_bytes=c['auxiliary_bytes'],
                    nrmse_mean=c['nrmse_mean'],ber_mean=c['ber_mean'],ber_max=c['ber_max'],native_margin_min=c['native_margin_min'],
                    payload_mode=c['payload_mode'],application_goal=c['application_goal'],historical_correctness_concern=c['historical_correctness_concern'],
                    evidence_scope='retrospective observed-input screening; not independent validation',source_records=c['source_records']))
    # Keep all feasible choices; compute a two-dimensional frontier ONLY inside a common-condition group.
    buckets=defaultdict(list)
    for s in scenarios:
        if s['status']=='eligible_observed':buckets[(s['goal'],s['tolerance_level'],s['comparison_group'])].append(s)
    for s in scenarios:
        s['on_task_distortion_frontier']=False
        if s['status']!='eligible_observed':continue
        x=(num(s['nrmse_mean']),max(0,float(s['worst_task_change'])))
        if x[0] is None:continue
        peers=[p for p in buckets[(s['goal'],s['tolerance_level'],s['comparison_group'])] if p['historical_correctness_concern']==s['historical_correctness_concern']]
        s['on_task_distortion_frontier']=not any(num(p['nrmse_mean']) is not None and
             num(p['nrmse_mean'])<=x[0] and max(0,float(p['worst_task_change']))<=x[1] and
             (num(p['nrmse_mean'])<x[0] or max(0,float(p['worst_task_change']))<x[1]) for p in peers)
    write('scenario_candidates.csv',scenarios)
    dsrows=[]
    for did in sorted({r['dataset'] for r in combos}):
        r=next(r for r in combos if r['dataset']==did)
        for goal in ['native_verification','provided_message']:
            pool=[s for s in scenarios if s['dataset']==did and s['goal']==goal and s['tolerance_level']==1]
            elig=[s for s in pool if s['status']=='eligible_observed']
            dsrows.append(dict(dataset=did,name=r['dataset_name'],goal=goal,observed_candidates=len(elig),
                candidates=[s['method'] for s in elig],frontier=[s['method'] for s in elig if s['on_task_distortion_frontier']],
                comparison_groups=len({s['comparison_group'] for s in elig}),without_known_correctness_concern=[s['method'] for s in elig if not s['historical_correctness_concern']],
                scope='union of distinct groups, NOT a pooled ranking; inspect per-method rows and conditions'))
    write('dataset_shortlists.csv',dsrows)
    # Recompute cost medians from timing records, not an old mixed-scale presentation table.
    costs=[]
    for path in sorted((ROOT/'results/rp1_cost_scale_v1/execution').glob('*/*/record.json')):
        j=load(path)
        timing=defaultdict(list)
        for t in j.get('timings',[]):timing[t['stage']].append(t['wall_seconds']*1000)
        stage1='registration' if j.get('kind')=='zero' else 'embedding';stage2='verification' if j.get('kind')=='zero' else 'detection'
        p=j.get('positive_results',[])
        private_access={'Medical-CP':'original_equivalent_side_information','Huang2009-cluster-adapted':'four_private_original_center_vectors','ECGMetadata':'original_derived_magnitude_statistics'}
        access=private_access.get(j['method'],'original_reference' if j.get('original_access') else 'no_original_reference')
        cost_group=dumps([j.get('kind'),access,j.get('information_bits'),j.get('input_sha256'),j.get('field_budget_ticks')])
        costs.append(dict(method=j['method'],dataset='D24',rows=j['rows'],fields=j.get('fields'),status=j['status'],kind=j['kind'],
            comparable_cost_group=hashlib.sha256(cost_group.encode()).hexdigest()[:12],reference_access=access,information_bits=j.get('information_bits'),
            parameters=j.get('parameters'),input_sha256=j.get('input_sha256'),field_budget_ticks=j.get('field_budget_ticks'),
            embed_or_register_ms=statistics.median(timing[stage1]) if timing[stage1] else None,
            detect_or_verify_ms=statistics.median(timing[stage2]) if timing[stage2] else None,
            initialization_ms=statistics.median(timing['embedding_initialization']) if timing['embedding_initialization'] else None,
            receiver_initialization_ms=statistics.median(timing['receiver_initialization']) if timing['receiver_initialization'] else None,
            modified_fraction=j.get('modified_fraction'),side_bytes=j.get('side_bytes',j.get('certificate_bytes')),
            original_reference_bytes=j.get('original_reference_bytes'),training_fit_bytes=j.get('training_fit_bytes'),
            process_peak_rss_bytes=j.get('process_peak_rss_bytes'),
            positive_score=avg([num(x.get('score')) for x in p if num(x.get('score')) is not None]),
            threshold_scope=j.get('threshold_scope','not a detection calibration experiment'),
            processing_counts=j.get('embedding_diagnostics',{}),source_record=str(path.relative_to(ROOT)),
            limitation='same group only; native redundancy, side data and processing caps still differ; cost is not a success guarantee'))
    write('cost_profiles.csv',costs)
    cg=[]
    for m in caps:
        r=sorted([x for x in costs if x['method']==m and x['embed_or_register_ms'] is not None],key=lambda x:x['rows'])
        if not r:cg.append(dict(method=m,cost_status='not_measured_in_Forest',scope='not imputed from other methods'));continue
        a,b=r[0],r[-1]
        cg.append(dict(method=m,cost_status='observed',kind=b['kind'],first_rows=a['rows'],last_rows=b['rows'],information_bits=b['information_bits'],
            embed_or_register_ms=b['embed_or_register_ms'],detect_or_verify_ms=b['detect_or_verify_ms'],
            first_ms=a['embed_or_register_ms'],embed_growth=b['embed_or_register_ms']/a['embed_or_register_ms'],
            detect_growth=b['detect_or_verify_ms']/a['detect_or_verify_ms'] if a['detect_or_verify_ms'] else None,
            first_processing_counts=a['processing_counts'],last_processing_counts=b['processing_counts'],
            cost_group=b['comparable_cost_group'],source_record=b['source_record'],side_bytes=b['side_bytes']))
    write('cost_summary.csv',cg)
    # Native positive detection scores already exist for AK; no new negative trials or attacks.
    attackb=defaultdict(list);attack_sources=defaultdict(set);robustmethods=set();total_observations=0
    for path in sorted((ROOT/'results/rp1_covertype_robustness_repeated_v2/execution').glob('*/*.json')):
        j=load(path);robustmethods.add(j['method']);threshold=j['threshold']
        for o in j['observations']:
            assert o['detected']==(o['score']>=threshold)
            attackb[(j['method'],o['attack'],o['level'])].append(dict(o,threshold=threshold,credential=j['credential']))
            attack_sources[(j['method'],o['attack'],o['level'])].add(str(path.relative_to(ROOT)))
            total_observations+=1
    attacks=[]
    import numpy as np
    for (m,a,l),rr in sorted(attackb.items()):
        scores=[x['score'] for x in rr];ber=[x['ber'] for x in rr if x['ber'] is not None]
        attacks.append(dict(method=m,dataset='D24',attack=a,level=l,observations=len(rr),credentials=len({x['credential'] for x in rr}),attack_seeds=len({x['attack_seed'] for x in rr}),
            native_score_mean=avg(scores),native_score_q10=float(np.quantile(scores,.1)),native_score_q90=float(np.quantile(scores,.9)),
            frozen_threshold_min=min(x['threshold'] for x in rr),frozen_threshold_max=max(x['threshold'] for x in rr),
            score_margin_mean=avg([x['score']-x['threshold'] for x in rr]),positive_detection_percent=100*avg([int(x['detected']) for x in rr]),
            ber_mean=avg(ber),ber_q10=float(np.quantile(ber,.1)) if ber else None,ber_q90=float(np.quantile(ber,.9)) if ber else None,
            source_records=sorted(attack_sources[(m,a,l)]),baseline_selection='only fixed preattack-qualified credentials; not all method parameters',
            scope='same512 Forest rows;30 shared attack seeds; not population probability or independent datasets'))
    write('robustness_native.csv',attacks)
    # Additional science/ML evidence remains separate unless source records exactly match.
    supplemental=table('reports/rp1_experiment2_systematic_v1/scientific_metric_details.csv')
    primary_paths={r['source_record'] for r in prs};science=[]
    for s in supplemental:
        rr=dict(s);p=s.get('source_record','');rr['source_file_exists']=bool(p) and (ROOT/p).is_file();rr['exact_primary_record_match']=p in primary_paths
        rr['selection_rule']='no implicit join to primary BER or other task/model; units and scoring scope retained'
        science.append(rr)
    write('scientific_evidence_index.csv',science)
    write('supplementary_use_index.csv',[dict(x,selection_rule='separate evidence; matching artifact required before joint suitability claim') for x in uses if x['module']!='primary'])
    # Zero-watermark evaluation: distinguish input equality, self acceptance and discrimination.
    zeros=[]
    for o in old:
        if o['function']!='zero':continue
        records=[]
        for p in json.loads(o['source_records'] or '[]'):
            j=load(p);v=j.get('validation',{}); outcomes=j.get('outcomes',{})
            same=v.get('same_accepted',v.get('self_accepted'));other=v.get('other_accepted');changed=v.get('changed_cell_accepted',v.get('one_cell_accepted'))
            if isinstance(outcomes,list):outcomes={x['case']:x for x in outcomes if 'case' in x}
            if same is None and isinstance(outcomes,dict):
                same=outcomes.get('same_data',outcomes.get('self',{})).get('accepted');other=outcomes.get('different_values_same_ids',outcomes.get('other_data_same_ids',{})).get('accepted');changed=outcomes.get('one_cell_change',outcomes.get('single_cell_1q',{})).get('accepted')
            records.append(dict(source_record=p,modified_cells=j.get('modified_cells',0 if j.get('original_unchanged') is True else None),same_accepted=same,other_accepted=other,changed_cell_accepted=changed,
                certificate_bytes=j.get('certificate_bytes'),registered_shape=j.get('support_shape',j.get('source_support_shape')),
                registration_scope=j.get('registration_scope',j.get('task_policy','registered subset only'))))
        zeros.append(dict(dataset=o['dataset'],dataset_name=o['dataset_name'],method=o['method'],status=o['status'],purpose=caps[o['method']]['application_goal'],
            input_unchanged=bool(records) and all(r['modified_cells']==0 for r in records),
            same_accepted_all=bool(records) and all(r['same_accepted'] is True for r in records),
            known_other_accept=any(r['other_accepted'] is True for r in records),
            missing_self_acceptance=any(r['same_accepted'] is None for r in records),
            native_scores=o['native_scores'],feature_scores=o['feature_scores'],certificate_bytes=o['certificates_bytes'],
            record_details=records,source_records=o['source_records'],limits=caps[o['method']]['implementation_limits'],
            robustness='not required in current project; no new zero-watermark attacks',
            recommendation='review goal and feature collisions; unchanged input is NOT sufficient verification evidence'))
    write('zero_scenarios.csv',zeros)
    # Full-method audit with all three experiment coverage columns.
    audits=[]
    for m,c in caps.items():
        cr=[r for r in combos if r['method']==m];dd=[r for r in cr if r['native_records']]
        audits.append(dict(c,registered_datasets=len(cr),evaluated_primary_datasets=len(dd),
            zero_evaluated_datasets=sum(bool(json.loads(r['source_records'] or '[]')) and 'degenera' not in r['coverage_category'] for r in cr) if not c['modifies_data'] else 0,
            native_threshold_pass_all_datasets=sum(r['native_accept_all'] for r in dd),
            exact_message_all_datasets=sum(num(r['ber_max'])==0 for r in dd) if c['payload_mode']=='provided_payload' else None,
            legacy_reference_access=sorted(set(r['reference_access'] for r in dd)),
            observed_information_bits=sorted({int(float(r['information_bits'])) for r in dd if num(r['information_bits']) is not None}),
            cost_status='Forest scale results' if any(x['method']==m for x in costs) else 'not measured in formal scale experiment',
            repeated_attack_status='existing native score and threshold reused' if m in robustmethods else 'zero exempt' if not c['modifies_data'] else 'not in qualified repeated-attack pool; not declared incompatible',
            use_modules=sorted({x['module'] for x in uses if x['method']==m}),
            scientific_metric_rows=sum(x['method']==m for x in science),
            audit_scope='all implementations registered and source-linked; paper completeness is row-specific'))
    write('method_function_audit.csv',audits)
    # Same-input requirements comparison: native verification vs exact64 message.
    eligible_native={(r['dataset'],r['method']) for r in scenarios if r['goal']=='native_verification' and r['tolerance_level']==1 and r['status']=='eligible_observed'}
    eligible_msg={(r['dataset'],r['method']) for r in scenarios if r['goal']=='provided_message' and r['tolerance_level']==1 and r['status']=='eligible_observed'}
    summary=dict(registered_methods=len(caps),registered_datasets=len({x['dataset'] for x in old}),registered_pairs=len(old),primary_pairs=sum(bool(v) for v in by.values()),primary_records=len(details),
        native_methods=sum(c['payload_mode']=='no_independent_payload' for c in caps.values()),
        native_positive_all_pairs=sum(x['native_accept_all'] for x in combos),
        native_primary_pairs=len([x for x in combos if x['native_records'] and x['payload_mode']=='no_independent_payload']),
        native_function_candidates_mid=len(eligible_native),message64_candidates_mid=len(eligible_msg),
        native_not_message_pairs=len(eligible_native-eligible_msg),native_not_message_presence=sum(caps[m]['payload_mode']=='no_independent_payload' for d,m in eligible_native-eligible_msg),
        cost_records=len(costs),cost_complete=sum(x['status']=='complete' for x in costs),cost_methods=len({x['method'] for x in costs}),
        repeated_attack_methods=len(robustmethods),reused_attack_observations=total_observations,attack_curve_points=len(attacks),
        ak_attack_observations=sum(x['observations'] for x in attacks if x['method']=='AK'),science_metric_rows=len(science),
        scientific_exact_primary_rows=sum(x['exact_primary_record_match'] for x in science),zero_pairs=len(zeros),decision_recompute_exceptions=len(mismatch),
        new_embeddings=0,new_decoder_calls=0,new_training=0,new_attacks=0,
        independent_validation='v1 preserved; v2 all-method screening is retrospective and NOT independently proven superior')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    source('scripts/rp1/selection_guide_v2.py')
    source('scripts/rp1/select_watermark_v2.py')
    source('scripts/rp1/selection_guide_v2_report.py')
    for p in sorted((ROOT/'configs/rp1/selection_guide_v2/examples').glob('*.json')):source(p)
    (OUT/'source_manifest.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':build()
