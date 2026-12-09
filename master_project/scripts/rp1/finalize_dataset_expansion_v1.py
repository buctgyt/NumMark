"""Validate expanded evidence and update current navigation, preserving history."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import dataset_expansion as panel
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.expansion_tasks import ExpansionTask
from report_dataset_expansion_v1 import write_report,META,csvwrite

OUT=ROOT/'results/rp1_dataset_expansion_v1'
CFG=ROOT/'configs/rp1/dataset_expansion_v1/protocol.json'
NAV=['README.md','docs/README.md','docs/RP1_Benchmark_Master_Plan.md',
     'docs/RP1_Experimental_Results_Overview.md','docs/RP1_Benchmark_Stage2_Candidates.md',
     'docs/RP1_Benchmark_Stage3_Framework.md','docs/RP1_Benchmark_Method_Registry.md',
     'docs/Project_Architecture.md','configs/project_layout.json',
     'configs/rp1/benchmark_redesign_v1/stage2_candidates.json']


def card(rel,body):
    p=ROOT/rel;txt=p.read_text();start='<!-- dataset-expansion-v1-current -->';end='<!-- /dataset-expansion-v1-current -->'
    block=start+'\n'+body+'\n'+end
    if start in txt:
        txt=re.sub(re.escape(start)+r'.*?'+re.escape(end),lambda _:block,txt,count=1,flags=re.S)
    else:
        heading,rest=txt.split('\n',1);txt=heading+'\n\n'+block+'\n'+rest
    p.write_text(txt)


def replace_once(rel,old,new):
    p=ROOT/rel;text=p.read_text()
    if old in text:
        assert text.count(old)==1,(rel,old)
        p.write_text(text.replace(old,new,1))
    else:assert new in text,(rel,old)


def preservation():
    old=ROOT/'results/rp1_common_panel_v1';m=panel.read(old/'manifest.json');counts={}
    # Navigation evolves. Its old hashes remain an honest historical snapshot.
    for section in ['artifacts','protocol','postprocessing_code']:
        for p,h in m[section].items():assert sha256(ROOT/p)==h,p
        counts[section]=len(m[section])
    for p,h in panel.read(old/'execution_lock.json')['code'].items():assert sha256(ROOT/p)==h,p
    for p,h in panel.read(old/'execution_lock.json')['inputs'].items():assert sha256(ROOT/p)==h,p
    dump(OUT/'preservation.json',dict(unchanged=True,counts=counts,
        scope='all common-panel-v1 experimental artifacts, protocol, postprocessing, source and data; navigation intentionally evolves',
        previous_preservation='results/rp1_common_panel_v1/preservation.json',
        old_document_hashes_not_rewritten=True))


def interpret():
    checks={
      'Simpson':'Stratify datasets, task scenarios, detector functions and Original access; no pooled ranking.',
      'ecological':'Key/message repeats are not independent datasets, households, years or stations.',
      'Berkson':'Complete-record selection and exact-hour sampling limit target population; no imputed missing values.',
      'collider':'Tasks are scored regardless of detection success; failures remain visible.',
      'base_rate':'Conditional wrong-key rates are not ownership posterior probabilities or population FPR.',
      'regression_to_mean':'All fixed configurations/repeats reported; no best-key selection.',
      'survivorship':'All252 planned new records and72 grouped combinations retained, including incompatible cases.',
      'look_elsewhere':'Per-artifact upper bounds are not simultaneous guarantees; no significance claim from tiny task deltas.',
      'forking_paths':'Source/config frozen before runs, all thresholds before validation, no test-driven retuning.',
      'correlation_causation':'Paired numerical observations in a fixed pipeline; no general physical or algorithm causal claim.',
      'reverse_causality':'Features use exact past same-entity timestamps; fixed targets are private; target and feature supports stay in one split.'}
    dump(OUT/'interpretation_audit.json',dict(reviewed=True,origin_skill='academic-research-suite',checks=checks,
        scientific_utility_label_assigned=False,range_type='min/max of three key/message instances, not confidence interval',
        cross_protocol_scope='old three datasets retained; new three explicitly use field grids and raw-record I/T tasks'))


def publish(cfg,validation,groups):
    result='[首批数据集扩展报告](../results/rp1_dataset_expansion_v1/report.md)'
    table='[6数据集主表](../results/rp1_dataset_expansion_v1/main_table_6datasets.csv)'
    n=sum(r['task_completed'] for r in validation)
    text=(f'已完成Wine Quality6497条、Household Power34152条整点记录、Beijing2015年12站点99896条完整记录的扩展。'
          f'新增252项开发／校准／验证记录，{n}份验证成品完成任务与完整复算；41项相关测试通过。'
          '累计6数据集、12项方法、72个组合均登记，方法接入仍为12/33。')
    card('README.md','**最新完成（2026-10-22）：**'+text+
         '[报告](results/rp1_dataset_expansion_v1/report.md)；[72组合主表](results/rp1_dataset_expansion_v1/main_table_6datasets.csv)；'
         '[协议](docs/RP1_Dataset_Expansion_Protocol_v1.md)。下方共同协议及覆盖批次保留各自历史范围。')
    card('docs/README.md','- '+result+'、'+table+'、[协议](RP1_Dataset_Expansion_Protocol_v1.md)：'+text)
    card('docs/RP1_Benchmark_Master_Plan.md','**最新交付（2026-10-22）：**'+text+result+'；'+table+'。'
         '新增序列采用原始记录嵌入后再生成窗口；与旧Bike派生特征表分别登记。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md','版本：1.7。','版本：1.8。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '**下一步围绕主表缺口补证据：**对检测不稳、容量不足和字段投影影响分别设置针对性对照，补预算／消息量曲线及处理后检测，不把当前固定参数点当作最优结果。余下21项按机制和输入条件接入共同接口。EuroSAT与PDEBench继续并列保留、暂不排序。Bike Sharing当前仍为派生特征表，原始时间序列发布的一致性协议另行登记。',
        '**当前优先级是覆盖扩展：**首批新增3数据集已完成，接下来按输入结构和领域补充独立数据，并批量接入其余21项方法。失败先保留简要状态，疑似工程错误排除，详细机制分析与参数／攻击曲线围绕代表结果安排。EuroSAT与PDEBench继续并列保留、暂不排序。新Power／Air使用原始记录一致性协议，Bike旧派生表结果保持原义。')
    card('docs/RP1_Experimental_Results_Overview.md','**首批数据集扩展完成：**'+text+result+'、'+table+'。'
         '原三数据集复用冻结结果，新三数据集另行开发／校准／验证；每行记录协议来源。序列为下一小时滚动预测，任务与检测分开，未赋予通用科学可用性标签。')
    replace_once('docs/RP1_Experimental_Results_Overview.md','结果版本1.40。','结果版本1.41。')
    card('docs/RP1_Benchmark_Stage2_Candidates.md','> 最新已执行范围：D01／D03／D04加D08 Wine、D09 Power、D10 Air，共6数据集。'
         +result+'和'+table+'提供全部兼容、不兼容与检测未通过记录。'
         'D08使用完整红白记录，D09为整点观测子集，D10为2015全部12站点子集；精度、划分、任务与预算见[新协议](RP1_Dataset_Expansion_Protocol_v1.md)。'
         'D06／D07继续并列候选，下方7候选表和未冻结表述是历史截点，机器候选登记已增加D08—D10。')
    card('docs/RP1_Benchmark_Stage3_Framework.md','> 新数据侧模块：[dataset_expansion.py](../src/watermark/benchmark/dataset_expansion.py)与'
         '[expansion_tasks.py](../src/watermark/benchmark/expansion_tasks.py)。支持字段刻度表、私有任务参考及原始时间序列到一致预测窗口。'
         '入口[dataset_expansion_v1.py](../scripts/rp1/dataset_expansion_v1.py)，独立复算[verify_dataset_expansion_v1.py](../scripts/rp1/verify_dataset_expansion_v1.py)。'
         +result+'已验收；旧CLI／源码与历史实验未改写。')
    card('docs/RP1_Benchmark_Method_Registry.md','> 最新数据覆盖：12项已接入方法完成6数据集的'+table+'。'
         '方法仍为12/33，新增数据不计新增算法。逐组合实现、原件依赖、容量与检测状态见'+result+'；历史33项CSV保持来源核查截点。')
    card('docs/Project_Architecture.md','最新扩展：'+result+'、'+table+'。'
         '源码在`src/watermark/benchmark/{dataset_expansion,expansion_tasks}.py`，配置在`configs/rp1/dataset_expansion_v1/`；'
         '原始数据在`data/raw/{wine_quality_186,household_power_235,beijing_air_501}/`，处理数组与私有任务参考在`data/processed/benchmark/dataset_expansion_v1/`。'
         '新增成品／侧信息／任务数组在`results/rp1_dataset_expansion_v1/{development,calibration,validation}/数据集/方法重复/`；未搬移历史目录。')
    p=ROOT/'configs/project_layout.json';layout=panel.read(p);b=layout['benchmark_framework']
    item=dict(id='rp1_dataset_expansion_v1',implementation='src/watermark/benchmark/dataset_expansion.py',
        tasks='src/watermark/benchmark/expansion_tasks.py',entry='scripts/rp1/dataset_expansion_v1.py',
        configuration=str(CFG.relative_to(ROOT)),results=str(OUT.relative_to(ROOT)),
        report='results/rp1_dataset_expansion_v1/report.md',main_table='results/rp1_dataset_expansion_v1/main_table_6datasets.csv',
        verification='results/rp1_dataset_expansion_v1/verification.json',
        acceptance='results/rp1_dataset_expansion_v1/delivery_validation.json',
        preparation='scripts/rp1/prepare_dataset_expansion_v1.py',
        raw_data=['data/raw/wine_quality_186','data/raw/household_power_235','data/raw/beijing_air_501'],
        prepared_data='data/processed/benchmark/dataset_expansion_v1',
        datasets=['D08','D09','D10'],new_planned_records=252,new_validation_artifacts=n,
        datasets_with_comparison=6,all_combinations=72,connected_methods=12,registered_methods=33,
        full_33_method_benchmark_complete=False)
    b['dataset_expansion_v1']=item
    b['scope']='12 connected methods on6 datasets; fixed parameters and per-dataset budgets; remaining21 and attacks pending'
    b['formal_experiment_scope']='full registered33-method benchmark remains incomplete; fixed-configuration comparison on6 datasets is complete'
    b['datasets_with_comparison']=['D01','D03','D04','D08','D09','D10']
    if not any(i.get('id')==item['id'] for i in layout['current_experiments']):layout['current_experiments'].append(item)
    dump(p,layout)
    p=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';candidates=panel.read(p)
    candidates['version']='1.7';candidates['dataset_expansion_executed']=item
    candidates['stage2_status']='12-method fixed-configuration protocols executed on6 datasets; full33 and other candidates pending'
    for e in cfg['datasets']:
        row=dict(id=e['id'],name=e['name'],use_group=META[e['id']][1],structure=META[e['id']][2],
            origin='measurement',task=e['task']['kind'],task_scenario=e['task']['scenario'],task_protocol=e['task'],
            metrics=['rmse','mae','r2','prediction_change','per_field_input_error'],
            source_url={'D08':'https://archive.ics.uci.edu/dataset/186/wine+quality',
                        'D09':'https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption',
                        'D10':'https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data'}[e['id']],
            status='real_data_precheck_baseline_and_12_method_comparison_complete',
            evidence='results/rp1_dataset_expansion_v1/report.md',source_files=e['source_files'])
        found=next((i for i,x in enumerate(candidates['datasets']) if x['id']==e['id']),None)
        if found is None:candidates['datasets'].append(row)
        else:candidates['datasets'][found]=row
    candidates['next_work']='Expand remaining21 compatible methods and independent dataset coverage; preserve short failure states. D06/D07 both retained with no priority; fixed current comparisons do not establish optimality or universal utility.'
    dump(p,candidates)
    compatibility=[dict(dataset=g['dataset'],method=g['method'],adapter=g['adapter'],
        source_protocol=g['source_protocol'],evaluated_instances=g['evaluated_instances'],
        detection_checked_instances=g['detection_checked_instances'],task_instances=g['task_instances'],
        status_counts=g['status_counts'],reasons=g['reasons']) for g in groups]
    csvwrite(OUT/'compatibility_6datasets.csv',compatibility)


def finalize():
    cfg=panel.locked(CFG,OUT);verify=panel.read(OUT/'verification.json')
    assert verify['verified'] and verify['cases']==252 and verify['exact_replay']
    assert verify['task_arrays_recomputed']==99 and verify['null_calls_replayed']==59004
    all_rows=[];status={}
    for ph in panel.PHASES:
        rows=panel.read(OUT/ph/'summary.json');all_rows.extend(rows)
        assert len(rows)==(36 if ph=='development' else 108)
        assert len({(r['dataset'],r['method'],r['repeat']) for r in rows})==len(rows)
        for r in rows:
            assert r==panel.read(OUT/r['folder']/'record.json')
            if r['status']!='evaluated':
                assert r['status']=='incompatible'
                assert r['method']=='HGW' or (ph=='development' and r['dataset']=='D08' and r['method']=='Shehab')
                continue
            assert r['input_validity']['valid'] and r['budget_pass'] and r['precision_pass']
            assert r['protected_fields_and_unselected_rows_preserved']
            assert r['task_completed']==(ph=='validation')
            if ph=='validation' and r['dataset']!='D08':assert r['task']['raw_record_consistency']
        for e in cfg['datasets']:
            for rep in range(cfg['repeats'][ph]):
                rs=[r for r in rows if r['dataset']==e['id'] and r['repeat']==rep]
                assert len(rs)==12 and len({r['key_sha256'] for r in rs})==1
                assert len({r['message_hex'] for r in rs})==1
                assert {r['budget_ticks'] for r in rs}=={1}
                assert len({tuple(r['embedding_shape']) for r in rs if r['status']=='evaluated'})==1
        status[ph]=dict(Counter(r['status'] for r in rows))
    assert status==dict(development={'evaluated':32,'incompatible':4},calibration={'evaluated':99,'incompatible':9},validation={'evaluated':99,'incompatible':9})
    thresholds=panel.read(OUT/'thresholds.json')
    assert len(thresholds)==33 and all(t['calibration_instances']==3 and t['negative_key_families']==297 and t['positive_scores_not_used'] for t in thresholds.values())
    assert '41 passed' in (OUT/'tests.log').read_text()
    task_audits=[]
    for e in cfg['datasets']:
        d=load_dataset(e);task=ExpansionTask(e,d)
        assert set(panel.selected_table(d,panel.row_mask(d,'validation')).metadata)=={'row_ids','column_ids'}
        if task.lags:
            assert np.all(task.split[task.inputs]==task.split[task.targets,None])
            assert np.all(d.metadata['entity'][task.inputs]==d.metadata['entity'][task.targets,None])
            assert np.all(d.metadata['time_hours'][task.inputs]<d.metadata['time_hours'][task.targets,None])
            assert np.array_equal(task.y,task.original[task.targets,0])
        else:
            groups={}
            for i,row in enumerate(d.values):
                key=(row.tobytes(),str(d.metadata['entity'][i]))
                groups.setdefault(key,set()).add(task.split[i])
            assert all(len(s)==1 for s in groups.values())
        task_audits.append(dict(dataset=e['id'],train_targets=int(task.fit_rows.sum()),
            score_targets=int(task.score.sum()),causal_and_same_entity_same_split=True,
            reference_and_targets_excluded_from_method_interface=True))
    dump(OUT/'task_support_audit.json',dict(verified=True,datasets=task_audits))
    preservation();interpret();write_report()
    groups=panel.read(OUT/'main_table_6datasets.json');assert len(groups)==72
    assert len({(g['dataset'],g['method']) for g in groups})==72
    assert sum(g['task_instances'] for g in groups)==201
    validation=panel.read(OUT/'validation/summary.json');publish(cfg,validation,groups)
    panel.locked(CFG,OUT)
    link_count=0
    for p in [OUT/'report.md',ROOT/'docs/RP1_Dataset_Expansion_Protocol_v1.md']:
        for raw in re.findall(r'\[[^\]]+\]\(([^)]+)\)',p.read_text()):
            if raw.startswith(('https:','http:','#')):continue
            target=unquote(raw.strip('<>').split('#',1)[0])
            # These delivery files are created immediately below.
            if target in ['delivery_validation.json','final_audit.json']:continue
            assert (p.parent/target).exists(),(str(p),target)
            link_count+=1
    helpers=['scripts/rp1/report_dataset_expansion_v1.py','scripts/rp1/finalize_dataset_expansion_v1.py']
    # The command's console log can grow after the manifest has been written.
    # It is operational output, never frozen scientific evidence.
    exclude={'manifest.json','delivery_validation.json','final_audit.json','finalization.log'}
    manifest=dict(schema='rp1-dataset-expansion-delivery-v1',
        excluded_operational_log='results/rp1_dataset_expansion_v1/finalization.log',
        artifacts={str(p.relative_to(ROOT)):sha256(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in exclude},
        protocol={str(CFG.relative_to(ROOT)):sha256(CFG)},
        postprocessing_code={p:sha256(ROOT/p) for p in helpers},
        navigation={p:sha256(ROOT/p) for p in NAV+['docs/RP1_Dataset_Expansion_Protocol_v1.md']})
    dump(OUT/'manifest.json',manifest)
    result=dict(accepted=True,datasets_with_comparison=6,methods=12,registered_methods=33,grouped_rows=72,
        new_planned_records=252,new_status_counts=status,new_validation_task_outputs=99,
        all_validation_task_outputs=201,full_replay_cases=252,null_detector_calls_replayed=59004,
        task_arrays_recomputed=99,tests_passed=41,old_evidence_preserved=True,
        field_precision_and_max_budget_verified=True,raw_record_window_consistency_verified=True,
        private_target_and_reference_interface_separation_verified=True,all_three_calibration_instances_required=True,
        preprocessing_baselines_separated=True,local_evidence_links_checked=link_count,
        manifest_sha256=sha256(OUT/'manifest.json'),scientific_candidates_priority_unchanged=True,
        full_33_method_benchmark_complete=False,universal_utility_judgment=False)
    dump(OUT/'delivery_validation.json',result)
    for section in ['artifacts','protocol','postprocessing_code','navigation']:
        assert all(sha256(ROOT/p)==h for p,h in manifest[section].items()),section
    dump(OUT/'final_audit.json',dict(passed=True,all_manifest_hashes_verified=True,
        manifest_sha256=sha256(OUT/'manifest.json'),delivery_validation_sha256=sha256(OUT/'delivery_validation.json'),
        frozen_execution_lock_still_valid=True))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':finalize()
