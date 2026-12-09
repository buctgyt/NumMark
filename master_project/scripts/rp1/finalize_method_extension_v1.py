"""Audit24 added combinations and publish current16-method navigation."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import method_extension as panel
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.coverage3_methods import NAMES
from watermark.benchmark.datasets import load_dataset
from report_method_extension_v1 import write_report

OUT=ROOT/'results/rp1_method_extension_v1'
CFG=ROOT/'configs/rp1/method_extension_v1/protocol.json'
NAV=['README.md','docs/README.md','docs/RP1_Benchmark_Master_Plan.md',
     'docs/RP1_Experimental_Results_Overview.md','docs/RP1_Benchmark_Stage2_Candidates.md',
     'docs/RP1_Benchmark_Stage3_Framework.md','docs/RP1_Benchmark_Method_Registry.md',
     'docs/Project_Architecture.md','configs/project_layout.json',
     'configs/rp1/benchmark_redesign_v1/stage2_candidates.json']


def card(rel,body):
    p=ROOT/rel;txt=p.read_text();start='<!-- method-extension-v1-current -->';end='<!-- /method-extension-v1-current -->'
    block=start+'\n'+body+'\n'+end
    if start in txt:txt=re.sub(re.escape(start)+r'.*?'+re.escape(end),lambda _:block,txt,count=1,flags=re.S)
    else:
        heading,rest=txt.split('\n',1);txt=heading+'\n\n'+block+'\n'+rest
    p.write_text(txt)


def replace_once(rel,old,new):
    p=ROOT/rel;txt=p.read_text()
    if old in txt:
        assert txt.count(old)==1,(rel,old);p.write_text(txt.replace(old,new,1))
    else:assert new in txt,(rel,old)


def preserve():
    result=[]
    for base in ['results/rp1_common_panel_v1','results/rp1_dataset_expansion_v1']:
        m=panel.read(ROOT/base/'manifest.json');counts={}
        for section in ['artifacts','protocol','postprocessing_code']:
            for p,h in m[section].items():assert sha256(ROOT/p)==h,p
            counts[section]=len(m[section])
        lock=panel.read(ROOT/base/'execution_lock.json')
        for section in ['code','inputs']:
            for p,h in lock[section].items():assert sha256(ROOT/p)==h,p
        result.append(dict(directory=base,unchanged=True,counts=counts))
    dump(OUT/'preservation.json',dict(unchanged=True,historical_evidence=result,
        navigation_hashes_remain_historical_snapshots=True,old_manifests_not_rewritten=True))


def shared_conditions(cfg,records):
    audits=[]
    for e in cfg['datasets']:
        data=load_dataset(e)
        for ph in panel.PHASES:
            previous=panel.read(ROOT/e['parent_results']/ph/'summary.json')
            mask=panel.row_mask(data,ph);v=panel.method_view(data,mask)
            assert v.raw is None and set(v.config)=={'id','domain','kind'}
            assert set(v.metadata)<={'row_ids','column_ids','entity','time_hours'}
            if e['id']=='D08':assert 'time_hours' not in v.metadata
            for rep in range(cfg['repeats'][ph]):
                old=next(r for r in previous if r['dataset']==e['id'] and r['method']=='AK' and r['repeat']==rep)
                rs=[r for r in records[ph] if r['dataset']==e['id'] and r['repeat']==rep]
                assert len(rs)==4
                for r in rs:
                    assert r['key_sha256']==old['key_sha256'] and r['message_hex']==old['message_hex']
                    assert r['embedding_shape']==old['embedding_shape']==list(v.values.shape)
                    assert r['embedding_rows']==old['embedding_rows']==int(mask.sum())
                    assert r['budget_ticks']==old['budget_ticks']==e['budget_ticks']
                    assert r['original_access'] is False and r['detector_original_array_bytes']==0
                    if ph!='development':
                        a=panel.read(OUT/r['folder']/'null_trials.json')
                        b=panel.read(ROOT/e['parent_results']/old['folder']/'null_trials.json')
                        assert [(z['family'],z['input'],z['key_sha256']) for z in a]==[(z['family'],z['input'],z['key_sha256']) for z in b]
                audits.append(dict(dataset=e['id'],phase=ph,repeat=rep,shared_keys_messages_support_budget_and_null_keys=True))
        task=panel.task_for(e,data)
        assert task.baseline==panel.read(ROOT/e['parent_results']/'preflight'/f"{e['id']}_baseline.json")['metrics']
    dump(OUT/'shared_conditions_audit.json',dict(verified=True,groups=len(audits),
        task_baselines_identical=True,private_reference_and_targets_excluded_from_method_interface=True,
        interface_separation_not_operating_system_sandbox=True,audits=audits))


def interpret():
    checks={
      'Simpson':'Compare within dataset, task, function and Original-access group; no pooled ranking.',
      'ecological':'Three keys/messages do not constitute three datasets or independent physical systems.',
      'Berkson':'Source subsets and complete-record filters retained; results limited to prepared records.',
      'collider':'Task scoring precedes detection checks; failed detection is retained.',
      'base_rate':'Wrong-key conditional upper bounds are not population FPR or ownership posterior.',
      'regression_to_mean':'All fixed instances retained; no best-key selection.',
      'survivorship':'All168 new records and all96 grouped rows retained; old incompatible rows preserved.',
      'look_elsewhere':'Per-artifact bounds are not simultaneous guarantees; no task-delta significance claims.',
      'forking_paths':'Code and parameters frozen before runs; thresholds frozen before validation; no retuning.',
      'correlation_causation':'Pair methods do not prove physical conservation or general task-level causation.',
      'reverse_causality':'Public real-pair maps use no task labels; raw-sequence tasks retain exact past same-entity windows.'}
    dump(OUT/'interpretation_audit.json',dict(reviewed=True,origin_skill='academic-research-suite',checks=checks,
        scientific_utility_label_assigned=False,three_repeat_range_not_confidence_interval=True,
        exact_paper_reproduction_claim=False))


def publish(stats):
    desc=(f"已新增Farfoura-PEE、GAHSW、SCPW、PKF，共16/33方法、6数据集、96个组合；新增168条记录、"
          f"{stats['new_validation_task_outputs']}份验证任务成品，累计{stats['validation_task_outputs']}份。"
          '新增组合复用原划分、密钥／消息、预算、精度和任务基线。58项相关测试及全部新增记录回放通过。')
    report='[16方法扩展报告](../results/rp1_method_extension_v1/report.md)'
    table='[96组合主表](../results/rp1_method_extension_v1/main_table_16methods_6datasets.csv)'
    card('README.md','**最新完成（2026-10-22）：**'+desc+
         '[报告](results/rp1_method_extension_v1/report.md)；[96组合主表](results/rp1_method_extension_v1/main_table_16methods_6datasets.csv)；'
         '[协议](docs/RP1_Method_Extension_Protocol_v1.md)。下方12方法批次为历史截点。')
    for rel in ['docs/README.md','docs/RP1_Benchmark_Master_Plan.md','docs/RP1_Experimental_Results_Overview.md',
                'docs/RP1_Benchmark_Stage2_Candidates.md','docs/RP1_Benchmark_Method_Registry.md']:
        card(rel,'**当前范围（2026-10-22）：**'+desc+report+'；'+table+'。'
             '下方12方法／72组合表述保留对应批次含义；剩余17项未完成共同接口接入，EuroSAT／PDEBench继续并列候选。')
    card('docs/RP1_Benchmark_Stage3_Framework.md','新增适配在[coverage3_methods.py](../src/watermark/benchmark/coverage3_methods.py)，'
         '评测在[method_extension.py](../src/watermark/benchmark/method_extension.py)，'
         '入口[method_extension_v1.py](../scripts/rp1/method_extension_v1.py)，独立回放[verify_method_extension_v1.py](../scripts/rp1/verify_method_extension_v1.py)。'
         +desc+report+'；'+table+'。')
    card('docs/Project_Architecture.md','本轮四方法源码在`src/watermark/benchmark/coverage3_methods.py`；'
         '协议在`configs/rp1/method_extension_v1/`，成品／侧信息／任务数组在`results/rp1_method_extension_v1/{development,calibration,validation}/`。'
         +desc+report+'；'+table+'。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md','版本：1.8。','版本：1.9。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '**当前研究与实施的统一入口。** 已完成两批覆盖扩展及针对性对照，三个数据集完成用途评分，12项方法已接入批次接口；12项方法共同协议主表已完成，全33项正式实验尚未完成。',
        '**当前研究与实施的统一入口。** 现有6数据集完成16方法、96组合登记，91个兼容组合完成各3次验证任务；剩余17项尚未接入当前共同协议，全33项正式实验尚未完成。')
    replace_once('docs/RP1_Experimental_Results_Overview.md','结果版本1.41。','结果版本1.42。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '**当前优先级是覆盖扩展：**首批新增3数据集已完成，接下来按输入结构和领域补充独立数据，并批量接入其余21项方法。失败先保留简要状态，疑似工程错误排除，详细机制分析与参数／攻击曲线围绕代表结果安排。EuroSAT与PDEBench继续并列保留、暂不排序。新Power／Air使用原始记录一致性协议，Bike旧派生表结果保持原义。',
        '**当前优先级是覆盖扩展：**6数据集已扩至16方法、96个组合；接下来按输入条件推进剩余17项，补充独立领域数据。失败保留简要状态，详细机制分析与参数／攻击曲线围绕代表结果安排。EuroSAT与PDEBench继续并列保留、暂不排序。Power／Air使用原始记录一致性协议，Bike旧派生表结果保持原义。')
    item=dict(id='rp1_method_extension_v1',implementation='src/watermark/benchmark/coverage3_methods.py',
        evaluation='src/watermark/benchmark/method_extension.py',entry='scripts/rp1/method_extension_v1.py',
        independent_verifier='scripts/rp1/verify_method_extension_v1.py',configuration=str(CFG.relative_to(ROOT)),
        results=str(OUT.relative_to(ROOT)),report='results/rp1_method_extension_v1/report.md',
        main_table='results/rp1_method_extension_v1/main_table_16methods_6datasets.csv',
        capabilities='results/rp1_method_extension_v1/method_capabilities.csv',
        verification='results/rp1_method_extension_v1/verification.json',
        acceptance='results/rp1_method_extension_v1/delivery_validation.json',
        connected_methods=16,registered_methods=33,remaining_methods=17,datasets=['D01','D03','D04','D08','D09','D10'],
        all_combinations=96,new_combinations=24,new_records=168,new_validation_artifacts=stats['new_validation_task_outputs'],
        all_validation_artifacts=stats['validation_task_outputs'],full_33_method_benchmark_complete=False)
    p=ROOT/'configs/project_layout.json';layout=panel.read(p);b=layout['benchmark_framework']
    b['connected_adapters']=list(dict.fromkeys(b['connected_adapters']+list(NAMES)))
    assert len(b['connected_adapters'])==16;b['remaining_registered_methods']=17
    b['scope']='16 connected methods on6 datasets; fixed parameters and shared per-dataset conditions; remaining17 and attacks pending'
    b['formal_experiment_scope']='96 fixed-configuration combinations registered; full33-method benchmark remains incomplete'
    b['method_extension_v1']=item
    if not any(i.get('id')==item['id'] for i in layout['current_experiments']):layout['current_experiments'].append(item)
    dump(p,layout)
    p=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';c=panel.read(p)
    c['version']='1.8';c['method_extension_executed']=item
    c['stage2_status']='16-method fixed-configuration comparison on6 datasets; full33 and other candidates pending'
    for d in c['datasets']:
        if d['id'] in item['datasets']:
            d['status']='real_data_precheck_baseline_and_16_method_comparison_registered'
            d['current_evidence']='results/rp1_method_extension_v1/report.md'
    c['next_work']='Expand remaining17 methods and independent dataset coverage; retain short failure states. D06/D07 both retained without priority; current fixed configurations establish no universal utility or optimality.'
    dump(p,c)


def finalize():
    cfg=panel.locked(CFG,OUT);verify=panel.read(OUT/'verification.json')
    assert verify['verified'] and verify['cases']==168 and verify['exact_replay']
    assert verify['task_arrays_recomputed']==72 and verify['null_calls_replayed']==42912
    controls=panel.read(OUT/'implementation_controls.json')
    assert controls['passed'] and controls['no_parameters_or_thresholds_changed']
    assert len(controls['independent_scipy_floating_mean_psd_all18_pkf_validation_artifacts'])==18
    records={ph:panel.read(OUT/ph/'summary.json') for ph in panel.PHASES}
    for ph,rows in records.items():
        assert len(rows)==(24 if ph=='development' else 72)
        assert len({(r['dataset'],r['method'],r['repeat']) for r in rows})==len(rows)
        for r in rows:
            assert r==panel.read(OUT/r['folder']/'record.json')
            assert r['status']=='evaluated',r
            assert r['input_validity']['valid'] and r['budget_pass'] and r['precision_pass']
            assert r['protected_fields_and_unselected_rows_preserved']
            assert r['task_completed']==(ph=='validation')
    thresholds=panel.read(OUT/'thresholds.json')
    assert len(thresholds)==24 and all(t['calibration_instances']==3 and t['negative_key_families']==297 and t['positive_scores_not_used'] for t in thresholds.values())
    tests=(ROOT/'artifacts/method_extension_v1_tests.log').read_text();assert '58 passed' in tests
    (OUT/'tests.log').write_text(tests)
    preserve();shared_conditions(cfg,records);interpret();write_report()
    groups=panel.read(OUT/'main_table_16methods_6datasets.json');stats=panel.read(OUT/'coverage_summary.json')
    old=panel.read(ROOT/'results/rp1_dataset_expansion_v1/main_table_6datasets.json')
    assert all(all(g[k]==v for k,v in previous.items()) for g,previous in zip(groups[:72],old))
    assert stats['new_validation_task_outputs']==72 and stats['validation_task_outputs']==273
    assert stats['compatible_combinations']==91
    receipt='configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json';prior_decision=sha256(ROOT/receipt)
    publish(stats);assert sha256(ROOT/receipt)==prior_decision;panel.locked(CFG,OUT)
    links=0
    for p in [OUT/'report.md',ROOT/'docs/RP1_Method_Extension_Protocol_v1.md']:
        for raw in re.findall(r'\[[^\]]+\]\(([^)]+)\)',p.read_text()):
            if raw.startswith(('https:','http:','#')):continue
            target=unquote(raw.strip('<>').split('#',1)[0])
            if target in ['delivery_validation.json','final_audit.json','manifest.json']:continue
            assert (p.parent/target).exists(),(str(p),target)
            links+=1
    exclude={'manifest.json','delivery_validation.json','final_audit.json','finalization.log'}
    manifest=dict(schema='rp1-method-extension-delivery-v1',
        excluded_operational_log='results/rp1_method_extension_v1/finalization.log',
        artifacts={str(p.relative_to(ROOT)):sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in exclude},
        protocol={str(CFG.relative_to(ROOT)):sha256(CFG)},
        postprocessing_code={p:sha256(ROOT/p) for p in ['scripts/rp1/report_method_extension_v1.py','scripts/rp1/finalize_method_extension_v1.py','scripts/rp1/check_method_extension_controls_v1.py']},
        navigation={p:sha256(ROOT/p) for p in NAV+['docs/RP1_Method_Extension_Protocol_v1.md']})
    dump(OUT/'manifest.json',manifest)
    result=dict(accepted=True,methods=16,registered_methods=33,remaining_methods=17,datasets=6,grouped_rows=96,
        compatible_combinations=91,new_planned_records=168,new_validation_task_outputs=72,all_validation_task_outputs=273,
        full_replay_cases=168,task_arrays_recomputed=72,null_detector_calls_replayed=42912,tests_passed=58,
        shared_parent_keys_messages_support_and_null_draws_verified=True,
        field_precision_and_max_budget_verified=True,old_evidence_preserved=True,
        scientific_candidates_priority_unchanged=True,full_33_method_benchmark_complete=False,
        universal_utility_judgment=False,local_links_checked=links,manifest_sha256=sha256(OUT/'manifest.json'))
    dump(OUT/'delivery_validation.json',result)
    for section in ['artifacts','protocol','postprocessing_code','navigation']:
        assert all(sha256(ROOT/p)==h for p,h in manifest[section].items()),section
    dump(OUT/'final_audit.json',dict(passed=True,all_manifest_hashes_verified=True,
        manifest_sha256=sha256(OUT/'manifest.json'),delivery_validation_sha256=sha256(OUT/'delivery_validation.json'),
        frozen_execution_lock_still_valid=True))
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':finalize()
