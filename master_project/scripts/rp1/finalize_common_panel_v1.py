"""Validate and publish navigation for the completed fixed 12-method panel.

Does not modify any frozen experiment input, algorithm, or prior result.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from watermark.benchmark import common_panel as panel
from watermark.benchmark.common import dump, sha256
from report_common_panel_v1 import report

OUT = ROOT / 'results/rp1_common_panel_v1'
CFG = ROOT / 'configs/rp1/common_panel_v1/protocol.json'
NAV = [
    'README.md', 'docs/README.md', 'docs/RP1_Benchmark_Master_Plan.md',
    'docs/RP1_Experimental_Results_Overview.md',
    'docs/RP1_Benchmark_Stage3_Framework.md', 'docs/RP1_Benchmark_Stage2_Candidates.md',
    'docs/Project_Architecture.md', 'docs/RP1_Benchmark_Method_Registry.md',
    'configs/project_layout.json',
    'configs/rp1/benchmark_redesign_v1/stage2_candidates.json',
]


def current_card(rel, content):
    p = ROOT / rel
    text = p.read_text()
    start = '<!-- common-panel-v1-current -->'
    end = '<!-- /common-panel-v1-current -->'
    block = start + '\n' + content + '\n' + end
    if start in text:
        text = re.sub(re.escape(start) + r'.*?' + re.escape(end),
                      lambda _: block, text, count=1, flags=re.S)
    else:
        heading, body = text.split('\n', 1)
        text = heading + '\n\n' + block + '\n' + body
    p.write_text(text)


def replace_once(rel, old, new):
    p = ROOT / rel
    text = p.read_text()
    if old in text:
        assert text.count(old) == 1, (rel, old)
        p.write_text(text.replace(old, new, 1))
    else:
        assert new in text, (rel, old)


def publish_navigation():
    completion = ('12项方法×3个现有数据集的共同协议比较已完成；36个组合全部登记，'
                  '34个兼容、2个HGW表格组合受实现限制。252项开发／校准／验证记录、'
                  '102份验证成品的任务评分完成完整复算，61项相关测试通过。'
                  '7项消息方法均为64信息位，5项存在性方法分组展示；失败保留。')
    report_link = '[共同协议报告](../results/rp1_common_panel_v1/report.md)'
    table_link = '[36行主表](../results/rp1_common_panel_v1/main_table.csv)'
    current_card('docs/RP1_Benchmark_Master_Plan.md',
                 '**本轮交付（2026-10-22）：**' + completion + report_link + '；' + table_link +
                 '；[协议](RP1_Common_12_Method_Protocol_v1.md)。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '正式12方法同协议主表仍待统一冻结。',
        '该批为历史配置；本轮同协议主表见上方最新交付。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md', '版本：1.6。', '版本：1.7。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '正式12方法同协议主表尚待统一。',
        '12项方法共同协议主表已完成，全33项正式实验尚未完成。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '**下一步优先统一比较条件：**整理12项已接入方法的共同开发、校准、验证支持与预算，形成同协议主表；第二批对照已完成，原失败配置继续保留。余下21项按机制和输入条件接入。EuroSAT与PDEBench已有真实小样本预检，本轮依用户决定并列保留、暂不排序。Bike Sharing当前仍为派生特征表，原始时间序列发布的一致性协议另行登记。',
        '**下一步围绕主表缺口补证据：**对检测不稳、容量不足和字段投影影响分别设置针对性对照，补预算／消息量曲线及处理后检测，不把当前固定参数点当作最优结果。余下21项按机制和输入条件接入共同接口。EuroSAT与PDEBench继续并列保留、暂不排序。Bike Sharing当前仍为派生特征表，原始时间序列发布的一致性协议另行登记。')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '| 2 协议 | 数据—任务—指标表、兼容性矩阵、预算与划分 | 数据预检、模型基线、资源估算完成，运行协议冻结 | UCI预检与基线完成，试运行配置已冻结；正式协议仍待完善 |',
        '| 2 协议 | 数据—任务—指标表、兼容性矩阵、预算与划分 | 数据预检、模型基线、资源估算完成，运行协议冻结 | 已冻结并执行12方法×3数据集共同协议；全33项／攻击协议待扩展 |')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '| 3 框架 | 统一适配器、评分器、配置和结果结构 | 同一命令可运行完整流程并记录失败 | v0.2支持保护字段参与任务、输入约束与完整检测复算；5项方法已接入 |',
        '| 3 框架 | 统一适配器、评分器、配置和结果结构 | 同一命令可运行完整流程并记录失败 | 12项接入共同协议运行器；历史通用CLI保留5项 |')
    replace_once('docs/RP1_Benchmark_Master_Plan.md',
        '| 5 正式实验 | 全部兼容方法与重复／攻击结果 | 分组覆盖清楚、失败保留、结果可复算 | 待实施 |',
        '| 5 正式实验 | 全部兼容方法与重复／攻击结果 | 分组覆盖清楚、失败保留、结果可复算 | 已有12方法固定参数主表；其余21项及攻击／曲线未完成 |')

    current_card('README.md', '**本轮完成：**' + completion +
        '[主报告](results/rp1_common_panel_v1/report.md)；'
        '[统一主表CSV](results/rp1_common_panel_v1/main_table.csv)；'
        '[共同协议](docs/RP1_Common_12_Method_Protocol_v1.md)。')
    replace_once('README.md', '正式12方法同协议主表仍待统一冻结。',
                 '此处是第二批历史截点；当前主表见上方本轮交付。')
    replace_once('README.md', '正式12方法同协议主表尚待统一。',
                 '12方法共同协议主表已完成，全33项比较仍待扩展。')
    current_card('docs/README.md', '- ' + report_link + '、' + table_link +
        '、[协议](RP1_Common_12_Method_Protocol_v1.md)：12方法×3数据集，252项记录及102份验证任务成品完整复算。')
    replace_once('docs/README.md',
        '[两类科学数据预检](../results/rp1_scientific_precheck_v1/report.md)等待接入顺序选择。',
        '[两类科学数据预检](../results/rp1_scientific_precheck_v1/report.md)已完成；依用户决定并列保留、暂不排序。')

    current_card('docs/RP1_Experimental_Results_Overview.md',
        '**12方法共同协议结果：**' + report_link + '、' + table_link + '。' + completion +
        '本批信用卡／单车／OISST检测检查通过次数：AK为3/3、3/3、2/3；'
        'QIM与WATERMILL均3/3；HGW仅OISST兼容且3/3；TabularMark为3/3、2/3、0/3；'
        'NSHGW为0/3、3/3、3/3；SDHSW为3/3、3/3、0/3；WGTD为1/3、0/3、2/3；'
        'TAB-DRW稳定变体、Sion、Shehab、B2Mark均0/3。'
        'OISST中QIM／WATERMILL的MHW成员改变16—27／1—14个网格点日，不能将检测通过等同任务保持。'
        '以下第二批、第一批及v2数值仍按各自历史协议理解。')
    replace_once('docs/RP1_Experimental_Results_Overview.md', '结果版本1.39。', '结果版本1.40。')

    current_card('docs/RP1_Benchmark_Stage3_Framework.md',
        '> 当前共同协议运行器：[common_panel.py](../src/watermark/benchmark/common_panel.py)，'
        '入口[common_panel_v1.py](../scripts/rp1/common_panel_v1.py)，'
        '复算[verify_common_panel_v1.py](../scripts/rp1/verify_common_panel_v1.py)。'
        '复用两批适配器运行12项方法；同一配置依次执行prepare、preflight、development、calibration、validation。'
        '[共同协议](RP1_Common_12_Method_Protocol_v1.md)及' + report_link +
        '登记当前12项身份，61项测试及252项复算通过。下文v0.1工程截点与5项通用CLI仍保留历史范围。')
    current_card('docs/RP1_Benchmark_Stage2_Candidates.md',
        '> 当前已冻结并执行D01／D03／D04上12项方法的[共同协议](RP1_Common_12_Method_Protocol_v1.md)，'
        + report_link + '提供主表与全部失败。此完成范围不等于33项或全部候选数据的正式协议完成。'
        'D06与D07依用户再次确认继续并列保留、暂不排序，无需等待选择才能推进现有数据的比较。'
        '下文旧试运行和未冻结表述保留其历史截点。')
    current_card('docs/Project_Architecture.md',
        '最新同协议主表：编排模块为[common_panel.py](../src/watermark/benchmark/common_panel.py)，'
        '命令入口为[common_panel_v1.py](../scripts/rp1/common_panel_v1.py)，'
        '配置在[common_panel_v1/protocol.json](../configs/rp1/common_panel_v1/protocol.json)。'
        '成品、侧信息、检测负例与任务数组位于`results/rp1_common_panel_v1/{development,calibration,validation}/数据集/方法重复/`；'
        + report_link + '、' + table_link + '提供统一入口。'
        '生成表格用report_common_panel_v1.py，完整复算用verify_common_panel_v1.py；未搬移历史源码或实验。')
    current_card('docs/RP1_Benchmark_Method_Registry.md',
        '> 当前执行补充：12项方法已完成D01／D03／D04的' + report_link + '；'
        '[共同协议§3](RP1_Common_12_Method_Protocol_v1.md#3-12项实现身份)逐项登记本轮适配、64位／存在性功能、'
        'Original及辅助信息。其余21项尚未接入新共同运行器。下文33项文献表与机器CSV保留原来源核查截点；'
        '“未重新运行”描述该登记整理，不否认后续已执行的12方法结果。')

    p = ROOT / 'configs/project_layout.json'
    layout = panel.read(p)
    b = layout['benchmark_framework']
    b['scope'] = '12-method common fixed-parameter panel complete on D01/D03/D04; remaining 21 adapters and attack protocol pending'
    b['common_panel_v1'] = dict(
        implementation='src/watermark/benchmark/common_panel.py',
        entry='scripts/rp1/common_panel_v1.py',
        independent_verifier='scripts/rp1/verify_common_panel_v1.py',
        report_builder='scripts/rp1/report_common_panel_v1.py',
        protocol='configs/rp1/common_panel_v1/protocol.json',
        documentation='docs/RP1_Common_12_Method_Protocol_v1.md',
        report='results/rp1_common_panel_v1/report.md',
        main_table='results/rp1_common_panel_v1/main_table.csv',
        verification='results/rp1_common_panel_v1/verification.json',
        acceptance='results/rp1_common_panel_v1/delivery_validation.json',
        combinations=36, compatible_combinations=34, planned_records=252,
        validation_artifacts=102, full_33_method_benchmark_complete=False,
        scope='same fixed parameter points, shared per-dataset max budget; conditional key/message validation')
    dump(p, layout)
    p = ROOT / 'configs/rp1/benchmark_redesign_v1/stage2_candidates.json'
    candidates = panel.read(p)
    candidates['version'] = '1.6'
    candidates['stage2_status'] = 'common_12_method_D01_D03_D04_protocol_frozen_and_executed; full_33_and_other_candidates_pending'
    candidates['common_12_method_protocol_executed'] = True
    candidates['common_panel'] = b['common_panel_v1']
    candidates['formal_protocol_scope'] = 'formal_protocol_executed remains false for the full registered 33 methods, attack protocol and additional datasets'
    candidates['next_work'] = ('Use the common main table to design capacity, projection and threshold controls; extend remaining 21 adapters and register message/budget and processing experiments. '
                               'D06/D07 both retained without priority by explicit user decision; no new selection blocks current work.')
    for e in candidates['datasets']:
        if e['id'] in ['D01', 'D03', 'D04']:
            e['common_panel_evidence'] = 'results/rp1_common_panel_v1/report.md'
            e['common_12_method_protocol_executed'] = True
    dump(p, candidates)


def interpretation_audit():
    checks = {
        'Simpson': 'Stratify by dataset, function and Original access; no pooled all-dataset ranking.',
        'ecological': 'Three key/message instances are not three independent datasets; no cross-domain population claim.',
        'Berkson': 'Bike lagged sample excludes unavailable lag rows; conclusions limited to materialized eligible feature table.',
        'collider': 'No observational causal adjustment or claim based on selecting successful detection; all failures remain.',
        'base_rate': 'Conditional wrong-key rates are not posterior ownership probabilities or population FPR.',
        'regression_to_mean': 'Fixed parameters, all registered repeats retained; no test-selected best repeat.',
        'survivorship': 'All 252 planned records retained; tasks scored for all 102 saved validation artifacts including detection failures.',
        'look_elsewhere': 'Per-artifact 95% bounds are not simultaneous guarantees; exploratory comparisons not significance claims.',
        'forking_paths': 'Config/source locks precede all embeddings and thresholds precede all validation; historical variants not substituted.',
        'correlation_causation': 'Input and task changes are paired fixed-pipeline observations; no untested physical or general algorithm causal claim.',
        'reverse_causality': 'Bike inputs are past counts only; targets/test records protected; no task labels given to detector.',
    }
    dump(OUT / 'interpretation_audit.json', dict(
        reviewed=True, origin_skill='academic-research-suite', checks=checks,
        interpretation='engineering evidence for explicit fixed adapters; no optimality, universal utility or independent-data stability claim',
        key_limitations=['three positive instances only', 'reused previously examined datasets',
                         'fixed parameter/max-budget point, not matched achieved distortion',
                         'no attacks or additional scientific field in this panel',
                         'Bike materialized lag-feature table, not consistent raw-series release',
                         'fixed artifact/key-model bounds only; no simultaneous guarantee']))


def finalize():
    cfg = panel.locked(CFG, OUT)
    v = panel.read(OUT / 'verification.json')
    assert v['verified'] and v['exact_replay'] and v['cases'] == 252
    assert v['task_arrays_recomputed'] == 102 and v['null_calls_replayed'] == 60792
    assert v['all_three_calibration_instances_recomputed'] and v['code_and_input_locks_verified']
    rows = {ph: panel.read(OUT / ph / 'summary.json') for ph in panel.PHASES}
    expected = {('D01', 'HGW'), ('D03', 'HGW')}
    counts = {}
    for ph, rs in rows.items():
        nr = 1 if ph == 'development' else 3
        assert len(rs) == 36 * nr
        assert len({(r['dataset'], r['method'], r['repeat']) for r in rs}) == len(rs)
        assert {r['method'] for r in rs} == set(panel.METHOD_NAMES)
        for r in rs:
            assert r == panel.read(OUT / r['folder'] / 'record.json')
            assert r['information_bits'] == (64 if r['function'] == 'message' else 0)
            if r['status'] != 'evaluated':
                assert r['status'] == 'incompatible'
                assert ((r['dataset'], r['method']) in expected or
                        (ph == 'development' and r['dataset'] == 'D03' and r['method'] == 'Shehab'))
                continue
            assert all(r[k] for k in ['budget_pass', 'precision_pass', 'protected_fields_and_unselected_rows_preserved'])
            assert r['input_validity']['valid']
            assert r['task_completed'] == (ph == 'validation')
        for did in ['D01', 'D03', 'D04']:
            for rep in range(nr):
                a = [r for r in rs if r['dataset'] == did and r['repeat'] == rep]
                assert len(a) == 12 and len({r['key_sha256'] for r in a}) == 1
                assert len({r['message_hex'] for r in a}) == 1
                assert len({r['budget_ticks'] for r in a}) == 1
                assert len({r['physical_max_abs_budget'] for r in a}) == 1
                shapes = {tuple(r['embedding_shape']) for r in a if r['status'] == 'evaluated'}
                assert len(shapes) == 1
        for rep in range(nr):
            assert len({r['message_hex'] for r in rs if r['repeat'] == rep}) == 1
        counts[ph] = dict(Counter(r['status'] for r in rs))
    t = panel.read(OUT / 'thresholds.json')
    assert len(t) == 34 and all(x['calibration_instances'] == 3 and x['negative_key_families'] == 297 and x['positive_scores_not_used'] for x in t.values())
    assert panel.read(OUT / 'threshold_lock.json')['frozen_before_all_validation']
    assert panel.read(OUT / 'preservation.json')['unchanged']
    assert '61 passed' in (OUT / 'tests.log').read_text()
    sdhsw = [r for r in rows['validation'] if r['dataset'] == 'D04' and r['method'] == 'SDHSW']
    assert (min(r['embedding']['covered_bits'] for r in sdhsw), max(r['embedding']['covered_bits'] for r in sdhsw)) == (14, 16)
    interpretation_audit()
    report()
    main = panel.read(OUT / 'main_table.json')
    assert len(main) == 36 and sum(g['task_instances'] for g in main) == 102
    assert len(list(csv.DictReader((OUT / 'main_table.csv').open()))) == 36
    assert len(list(csv.DictReader((OUT / 'all_configurations.csv').open()))) == 108
    publish_navigation()
    panel.locked(CFG, OUT)
    link_count = 0
    for p in [OUT / 'report.md', ROOT / 'docs/RP1_Common_12_Method_Protocol_v1.md']:
        for raw in re.findall(r'\[[^\]]+\]\(([^)]+)\)', p.read_text()):
            if raw.startswith(('http:', 'https:', '#')):
                continue
            target = unquote(raw.strip('<>').split('#', 1)[0])
            assert (p.parent / target).exists(), (p, target)
            link_count += 1
    helpers = ['scripts/rp1/report_common_panel_v1.py',
               'scripts/rp1/audit_common_panel_v1.py',
               'scripts/rp1/finalize_common_panel_v1.py']
    exclude = {'manifest.json', 'delivery_validation.json', 'final_audit.json'}
    artifacts = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(OUT.rglob('*'))
                 if p.is_file() and p.name not in exclude}
    manifest = dict(
        schema='rp1-common-panel-delivery-v1',
        artifacts=artifacts,
        protocol={str(CFG.relative_to(ROOT)): sha256(CFG)},
        execution_source_lock='results/rp1_common_panel_v1/execution_lock.json',
        postprocessing_code={p: sha256(ROOT / p) for p in helpers},
        documentation={p: sha256(ROOT / p) for p in NAV + ['docs/RP1_Common_12_Method_Protocol_v1.md']},
        prior_manifests_preserved=True)
    dump(OUT / 'manifest.json', manifest)
    validation = dict(
        accepted=True, task='12 connected methods on existing three datasets under one frozen protocol',
        combinations=36, compatible_combinations=34, planned_records=252, phase_status_counts=counts,
        validation_saved_artifacts=102, validation_task_outputs=102, main_table_rows=36,
        individual_validation_rows=108, tests_passed=61, full_replay_cases=252,
        null_detector_calls_replayed=60792, task_arrays_recomputed=102,
        all_saved_artifacts_with_field_budget_precision_and_protection_checks=True,
        common_keys_messages_support_and_max_budgets=True,
        three_calibration_instances_per_threshold=True, failures_retained=True,
        historical_preservation_verified=True, local_evidence_links_checked=link_count,
        manifest_sha256=sha256(OUT / 'manifest.json'),
        deferred_scientific_priority_unchanged=True, full_33_method_benchmark_complete=False,
        no_overall_scientific_usable_unusable_verdict=True)
    dump(OUT / 'delivery_validation.json', validation)
    for group in ['artifacts', 'protocol', 'postprocessing_code', 'documentation']:
        assert all(sha256(ROOT / p) == s for p, s in manifest[group].items()), group
    dump(OUT / 'final_audit.json', dict(
        passed=True, manifest_sha256=sha256(OUT / 'manifest.json'),
        delivery_validation_sha256=sha256(OUT / 'delivery_validation.json'),
        frozen_execution_lock_still_valid=True,
        all_manifest_files_sha256_verified=True,
        scope='completed common 12-method panel, not full registered benchmark'))
    print(json.dumps(validation, ensure_ascii=False))


if __name__ == '__main__':
    finalize()
