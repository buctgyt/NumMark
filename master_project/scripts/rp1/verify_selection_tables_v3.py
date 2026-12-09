"""Check the two selection tables against their saved source records."""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,statistics as st,math,re
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_selection_tables_v3'
def rows(p):return list(csv.DictReader((ROOT/p).open(encoding='utf-8-sig')))
def res(p):return rows('reports/rp1_selection_tables_v3/'+p)
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=1e-10),(a,b)
def candidate(r):return r['native_accept_all']=='True' and r['constraints_all']=='True' and (r['payload_mode']!='provided_payload' or float(r['ber_max'])==0)


def main():
    manifest=json.loads((OUT/'source_manifest.json').read_text())
    for p,h in manifest.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    bases=res('owner_attack_baselines.csv');assert len(bases)==34
    for b in bases:
        raw=json.loads((ROOT/b['baseline_record']).read_text()); src=json.loads((ROOT/b['watermark_record']).read_text())
        assert hashlib.sha256((ROOT/b['watermark_record']).read_bytes()).hexdigest()==raw['source_sha256']
        assert json.loads(b['parameters'])==(raw.get('method_parameters') or src.get('method_parameters') or src.get('parameters'))
        assert b['control_record']==raw['control_record']
        close(b['task_before'],raw['task_control']['macro_f1']);close(b['task_after'],raw['task_marked']['macro_f1'])
        close(b['f1_loss_pp'],100*(float(b['task_before'])-float(b['task_after'])))
        assert (b['field_and_budget']=='True')==(src.get('field_constraints_pass') is True and src.get('budget_pass') is True)
        if b['ber']:close(b['ber'],raw['positive']['message_ber'])
        else:assert raw['positive'].get('message_ber') is None
    assert sum(b['recovered_parameters']=='True' for b in bases)==15
    owner=res('owner_methods.csv');assert len(owner)==40
    cost={(r['method'],r['rows']):r for r in rows('reports/rp1_selection_guide_v2/cost_profiles.csv')}
    for r in owner:
        if r['cost_embed_ms']:
            c=cost[(r['method'],'65536')];close(r['cost_embed_ms'],c['embed_or_register_ms']);close(r['cost_detect_ms'],c['detect_or_verify_ms'])
        bb=[b for b in bases if b['method']==r['method']]
        assert json.loads(r['same_attack_artifact_f1_loss_pp'])==[float(b['f1_loss_pp']) for b in bb]
        if bb and r['same_parameters_as_cost']:
            c=cost[(r['method'],'65536')]
            assert (r['same_parameters_as_cost']=='True')==all(json.loads(b['parameters'])==json.loads(c['parameters']) for b in bb)
        assert r['timing_is_same_attack_input']=='False'
    for m in ['Gort2017-adapted','ATBaM-adapted']:
        r=next(x for x in owner if x['method']==m)
        assert r['same_parameters_as_cost']=='True' and r['attack_baseline_function_met']=='True'
    source=rows('reports/rp1_overall_comparison_v1/all_combinations.csv')
    index={(r['dataset'],r['method']):r for r in source if int(r['native_records'])}
    users=res('user_results.csv');assert len(users)==len(index)==639
    groups=defaultdict(list)
    for r in users:groups[r['condition_group']].append(r)
    assert len(groups)==256 and len({r['dataset'] for r in users})==22
    for r in users:
        x=index[(r['dataset'],r['method'])]
        for k,val in x.items():assert r[k]==val,(r['method'],k)
        assert (r['candidate']=='True')==candidate(x)
        close(r['absolute_task_change_mean'],st.mean(abs(v) for v in json.loads(x['loss_values'])))
        close(r['task_before_mean'],st.mean(json.loads(x['represented_task'])))
        close(r['task_after_mean'],st.mean(json.loads(x['watermarked_task'])))
        eligible=[z for z in groups[r['condition_group']] if z['candidate']=='True']
        if r['candidate']=='True' and len(eligible)>1:
            assert int(r['preservation_position'])==1+sum(float(z['absolute_task_change_mean'])<float(r['absolute_task_change_mean']) for z in eligible)
            if x['task_metric']=='macro_f1' or x['task_metric'].startswith('rmse'):
                assert int(r['performance_position'])==1+sum(float(z['task_change_mean'])<float(r['task_change_mean']) for z in eligible)
        else:assert r['preservation_position']==r['performance_position']==''
    selection=res('user_selection_table.csv');assert len(selection)==10
    for r in selection:
        rr=[x for x in users if x['display_group']==r['group'] and x['candidate']=='True']
        field='absolute_task_change_mean' if r['goal']=='preservation' else 'task_change_mean'
        best=[x for x in rr if float(x[field])==min(float(y[field]) for y in rr)]
        assert set(json.loads(r['methods']))=={x['method'] for x in best}
        assert json.loads(r['parameters'])==[json.loads(x['parameters']) for x in best]
        assert json.loads(r['before'])==[z for x in best for z in json.loads(x['represented_task'])]
        assert json.loads(r['after'])==[z for x in best for z in json.loads(x['watermarked_task'])]
        assert json.loads(r['changes'])==[z for x in best for z in json.loads(x['loss_values'])]
        assert all(float(x['ber_max'])==0 for x in best)
    old=rows('reports/rp1_overall_comparison_v1/experiment3_curves.csv'); curves=res('owner_attack_curves.csv')
    assert len(curves)==300
    oldindex={(r['method'],r['attack'],r['level']):r for r in old}
    for r in curves:
        for k,v in oldindex[(r['method'],r['attack'],r['level'])].items():assert r[k]==v
    # Verify concrete comparisons appearing in the main owner table.
    lookup={(r['method'],r['attack'],r['level']):r for r in curves}
    for attack in ['delete','update','zero']:
        vals=[float(r['ber_mean']) for r in curves if r['attack']==attack and r['level']=='50' and r['ber_mean']]
        close(lookup[('Gort2017-adapted',attack,'50')]['ber_mean'],min(vals))
    vals=[float(r['ber_mean']) for r in curves if r['attack']=='update' and r['level']=='90' and r['ber_mean']]
    close(lookup[('QIM','update','90')]['ber_mean'],min(vals))
    assert math.isclose(min(vals)*100,36.41,abs_tol=.005)
    for m,op,val in [('Gort2017-adapted','delete',.57),('ATBaM-adapted','delete',4.06),('Gort2017-adapted','update',3.44),('QIM','update',6.42),('ATBaM-adapted','update',14.30),('Gort2017-adapted','zero',.57),('QIM','zero',7.24)]:
        assert math.isclose(100*float(lookup[(m,op,'50')]['ber_mean']),val,abs_tol=.005)
    docs=[ROOT/'docs/RP1_Watermark_Selection_Tables.md',OUT/'owner_all_methods.md',OUT/'user_all_datasets.md',OUT/'README.md']
    nlinks=0
    for p in docs:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            path,_,anchor=link.partition('#');target=p.parent/path
            assert target.exists(),link
            if anchor:assert f'id="{anchor}"' in target.read_text(),link
            nlinks+=1
    # Whitelisted extracted fields must not leak raw credential data.
    for p in OUT.glob('*.csv'):
        assert 'key_hex' not in p.read_text() and 'payload_hex' not in p.read_text(),p
    result=dict(passed=True,source_hashes=len(manifest),owner_methods=40,user_results=639,
        datasets=22,groups=256,matched_attack_baselines=34,recovered_parameters=15,
        owner_scenarios=7,user_examples=10,curve_points=300,local_links_and_anchors=nlinks,new_experiments=0,
        limitations=['observed within-group order, not significance','scale cost is not timing on attack artifacts','native redundancy and credentials differ','incomplete scientific scoring alignment not auto-ranked'])
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (OUT/'verification.md').write_text('# 选择表复核\n\n通过：核对40项方法、639项用途记录的分组与数值次序、34份攻击前记录的原参数及同成品任务结果、300个曲线点，正文引用与参数定位链接均存在。15份旧空参数已从原嵌入记录还原，哈希一致。\n\n没有新增实验；不能据此声称在新输入上独立验证了推荐。成本采用独立规模参考，未伪装为攻击成品计时。所有输出排除密钥和消息内容。\n')
    files=docs+[ROOT/'scripts/rp1/selection_tables_v3.py',Path(__file__)]+[p for p in OUT.iterdir() if p.is_file() and p.name!='artifact_manifest.json']
    (OUT/'artifact_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
