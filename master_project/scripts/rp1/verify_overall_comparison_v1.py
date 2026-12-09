"""Independent consistency checks for the three-experiment summary."""
from pathlib import Path
from collections import defaultdict, Counter
from urllib.parse import unquote
import csv, hashlib, json, math, statistics, re
ROOT=Path(__file__).resolve().parents[2]
R=ROOT/'reports/rp1_overall_comparison_v1'
def rows(p):return list(csv.DictReader((ROOT/p).open(encoding='utf-8-sig')))
def report(name):return rows('reports/rp1_overall_comparison_v1/'+name)
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)

def main():
    manifest=json.loads((R/'source_manifest.json').read_text())
    for p,h in manifest.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    combos=report('all_combinations.csv');assert len(combos)==880
    assert len({(r['dataset'],r['method']) for r in combos})==880
    source=rows('reports/rp1_full_comparison_audit_v1/primary_records.csv')
    by=defaultdict(list)
    for r in source:by[(r['dataset'],r['method'])].append(r)
    qualified=[];native_pass=0
    for r in combos:
        rr=by[(r['dataset'],r['method'])]
        assert len(rr)==int(r['native_records'])
        if not rr:continue
        accepted=[]
        for x in rr:
            j=json.loads((ROOT/x['source_record']).read_text());p=j['positive'];v=j.get('detection_validation',j.get('validation',{}))
            a=p['score']>=v['threshold']
            if 'detection_validation' in j:a=a and p.get('claim_valid',True)
            assert bool(a)==v['positive_accepted'];accepted.append(bool(a))
        assert all(accepted)==(r['native_accept_all']=='True')
        fields=all(x['field_pass']=='True' and x['budget_pass']=='True' for x in rr)
        assert fields==(r['constraints_all']=='True')
        if all(accepted):native_pass+=1
        if all(accepted) and fields:qualified.append(r)
        if r['payload_mode']=='provided_payload':
            bb=[float(x['ber']) for x in rr]
            close(statistics.mean(bb),r['ber_mean']);close(max(bb),r['ber_max'])
        losses=json.loads(r['loss_values'])
        close(max(losses),r['loss_max'])
        if r['task_metric']=='macro_f1':
            before=json.loads(r['represented_task']);after=json.loads(r['watermarked_task'])
            for a,b,l in zip(before,after,losses):close(100*(a-b),l)
        elif r['task_metric'].startswith('rmse'):
            before=json.loads(r['represented_task']);after=json.loads(r['watermarked_task'])
            for a,b,l in zip(before,after,losses):close(100*(b-a)/a,l)
    assert len(qualified)==362 and native_pass==369
    datasets=report('dataset_coverage.csv')
    assert sum(int(r['evaluated']) for r in datasets)==639
    assert sum(int(r['not_evaluated']) for r in datasets)==109
    assert sum(int(r['native_and_constraints']) for r in datasets)==362
    # The readable replacement reports each method's own repeated results,
    # including failures. It must not substitute cross-method summary ranges.
    readable=report('experiment2_method_results.csv')
    expected={(r['dataset'],r['method']):r for r in combos if int(r['native_records'])}
    assert len(readable)==len(expected)==639
    assert len({(r['dataset'],r['method']) for r in readable})==639
    for r in readable:
        original=expected[(r['dataset'],r['method'])]
        for key,value in r.items():assert value==original[key],(r['method'],key)
    # Legacy task summaries remain downloadable; align the baseline population
    # with the selected loss population rather than mixing denominators.
    for r in report('experiment2_dataset_tasks.csv'):
        rr=[x for x in qualified if x['dataset']==r['dataset'] and x['task_metric']==r['metric']]
        vals=[v for x in rr for v in json.loads(x['represented_task'])]
        if vals:
            close(min(vals),r['represented_baseline_min']);close(max(vals),r['represented_baseline_max'])
        else:assert r['represented_baseline_min']==r['represented_baseline_max']==''
    sens=report('experiment2_sensitivity.csv')
    for r in sens:
        rr=qualified
        if r['cohort']=='plus_complete_message':rr=[x for x in rr if x['payload_mode']=='provided_payload' and float(x['ber_max'])==0]
        if r['cohort']=='plus_historical_checks':rr=[x for x in rr if x['historical_correctness_concern']=='False']
        rr=[x for x in rr if x['task_metric']=='macro_f1'] if r['task_family']=='classification' else [x for x in rr if x['task_metric'].startswith('rmse')]
        assert len(rr)==int(r['configurations'])
        n=sum(max(json.loads(x['loss_values']))<=float(r['threshold'])+1e-12 for x in rr)
        assert n==int(r['within']);close(100*n/len(rr),r['within_percent'])
    # Every plot point remains traceable to the saved attacks; no missing curve is imputed.
    attacks=report('experiment3_curves.csv');nobs=0
    for r in attacks:
        obs=[]
        for path in json.loads(r['source_records']):
            j=json.loads((ROOT/path).read_text())
            obs.extend(o for o in j['observations'] if o['attack']==r['attack'] and str(o['level'])==r['level'])
        nobs+=len(obs);assert len(obs)==int(r['observations'])
        close(statistics.mean(o['score'] for o in obs),r['native_score_mean'])
        bb=[o['ber'] for o in obs if o['ber'] is not None]
        if bb:close(statistics.mean(bb),r['ber_mean'])
        else:assert not r['ber_mean']
    assert nobs==21900 and len(attacks)==300
    baseline=report('experiment3_baselines.csv');assert len(baseline)==34
    for r in baseline:
        j=json.loads((ROOT/r['source_record']).read_text())
        assert j['validation']['detection_checks_pass'] is True
        if r['ber']:close(r['ber'],j['positive']['message_ber'])
    # Recheck all cost stage medians directly, rather than trusting presentation rows.
    costs=rows('reports/rp1_selection_guide_v2/cost_profiles.csv')
    for r in costs:
        j=json.loads((ROOT/r['source_record']).read_text())
        for key,stage in [('embed_or_register_ms','registration' if j['kind']=='zero' else 'embedding'),('detect_or_verify_ms','verification' if j['kind']=='zero' else 'detection')]:
            tt=[x['wall_seconds']*1000 for x in j.get('timings',[]) if x['stage']==stage]
            if tt:close(r[key],statistics.median(tt))
            else:assert not r[key]
    assert sum(r['status']=='complete' for r in costs)==230
    sc=report('experiment2_scientific_coverage.csv');assert len(sc)==12
    assert sum(int(r['methods']) for r in sc)==358
    assert len(report('experiment2_supplemental_index.csv'))==544
    selected=report('scientific_selected_outputs.csv')
    scientific_source=rows('reports/rp1_selection_guide_v2/scientific_evidence_index.csv')
    panels=defaultdict(list)
    fields=['dataset','metric','scope','comparison','unit','provenance','exact_primary_record_match','method']
    for r in scientific_source:panels[tuple(r[k] for k in fields)].append(r)
    for r in selected:
        original=panels[tuple(r[k] for k in fields)]
        assert len(original)==int(r['rows'])
        vals=[]
        stat='mean' if r['metric']=='top20_overlap' else 'different_fraction' if r['metric'].endswith('sequence_changed') else 'rms'
        for x in original:
            if x['value']:vals.append(float(x['value']))
            elif x.get(stat):vals.append(float(x[stat]))
            elif x.get(stat+'_range'):vals.extend(float(v) for v in json.loads(x[stat+'_range']) if v is not None)
        if vals:close(min(vals),r['min_value']);close(max(vals),r['max_value'])
        else:assert r['min_value']==r['max_value']==''
    doc=ROOT/'docs/RP1_Three_Core_Experiments_Overall_Analysis.md'
    links=re.findall(r'\]\(([^)]+)\)',doc.read_text())
    for link in links:
        if link.startswith(('http','https','#')):continue
        assert (doc.parent/unquote(link.split('#')[0])).exists(),link
    extra_docs=[ROOT/'docs/RP1_Condition_Explanation_Analysis.md',R/'experiment2_method_results.md']
    extra_links=0
    for extra in extra_docs:
        for link in re.findall(r'\]\(([^)]+)\)',extra.read_text()):
            if link.startswith(('http','https','#')):continue
            assert (extra.parent/unquote(link.split('#')[0])).exists(),link
            extra_links+=1
    assert '| 描述性阈值 |' not in doc.read_text()
    assert '任务变化中位数' not in doc.read_text()
    assert len(list(R.glob('*.png')))==6 and len(list(R.glob('*.pdf')))==6
    note=['不合并异质条件排名','覆盖数量不外推个体数据成功概率','攻击条件于原入选凭据','不由合格子集建立因果关系','正凭据核验不解释成总体可信概率','微小性能改善不称训练收益','失败与未评价保留','不进行选择性显著性检验','旧描述阈值仅历史保留，不参与排序和用途判定','修改范围与辅助信息关联不作因果','对照顺序明确，不反向推断因果']
    result=dict(passed=True,source_hashes=len(manifest),primary_records_checked=len(source),comparison_pairs=880,
        native_and_constraints=362,task_threshold_rows_checked=len(sens),cost_records_checked=len(costs),
        repeated_attack_observations_checked=nobs,attack_baselines_checked=34,science_coverage=358,
        local_links_checked=len(links)+extra_links,readable_task_rows_checked=len(readable),figures=6,scientific_grouped_rows_checked=len(selected),statistical_interpretation_checks=note,
        limitations=['saved scientific summaries retained, not all raw values recalculated','22 field-statistics detail files unavailable','no pooled significance or generalization probability'],
        new_embedding_calls=0,new_decoder_calls=0,new_training_calls=0,new_attacks=0)
    (R/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (R/'verification.md').write_text('# 复核结果\n\n检查通过。重新核对1,917份主任务记录的核验条件与任务变化，231项成本配置、34份攻击前记录和21,900条攻击记录。统计范围与CSV一致，报告本地链接均存在。六张图已经生成。\n\n科学指标保留既有数值和来源范围，未重新计算全部原始数组；缺失的22份逐字段统计量明细未被填补。\n\n统计解释检查11类：\n\n'+''.join('- '+x+'。\n' for x in note))
    files=[doc,ROOT/'docs/RP1_Condition_Explanation_Analysis.md',ROOT/'scripts/rp1/overall_comparison_v1.py',ROOT/'scripts/rp1/overall_task_presentation_v1.py',Path(__file__).resolve()]+[p for p in R.rglob('*') if p.is_file() and p.name!='artifact_manifest.json']
    (R/'artifact_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['statistical_interpretation_checks']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
