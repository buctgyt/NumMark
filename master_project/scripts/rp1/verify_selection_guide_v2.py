"""Verify v2 against saved records, without calling watermark or task models."""
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

from select_watermark_v2 import select

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'reports/rp1_selection_guide_v2'


def rows(name):
    return list(csv.DictReader((R / name).open(encoding='utf-8-sig')))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-12), (a, b)


def main():
    manifest = json.loads((R / 'source_manifest.json').read_text())
    for path, digest in manifest.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    v1path = ROOT/'configs/rp1/selection_guide_v1/protocol.json'
    v1 = json.loads(v1path.read_text())
    initial = json.loads(v1path.with_name('protocol_initial.json').read_text())
    for key in ['choices','run_union','scenarios']:
        assert v1[key] == initial[key]
    for path, digest in v1['frozen_sources'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    audit = rows('method_function_audit.csv')
    combos = rows('all_method_dataset_evidence.csv')
    native = rows('native_verification_records.csv')
    assert len(audit) == len({x['method'] for x in audit}) == 40
    assert len(combos) == len({(x['dataset'], x['method']) for x in combos}) == 880
    assert len({x['dataset'] for x in combos}) == 22
    assert sum(x['modifies_data'] == 'False' for x in audit) == 6
    assert sum(int(x['zero_evaluated_datasets']) for x in audit) == 124
    assert len(native) == 1917
    assert len({(x['dataset'], x['method']) for x in native}) == 639
    assert set(Counter((x['dataset'], x['method']) for x in native).values()) == {3}
    originals = {}
    for r in native:
        j = json.loads((ROOT / r['source_record']).read_text())
        p = j['positive']
        v = j.get('detection_validation', j.get('validation', {}))
        accepted = p['score'] >= v['threshold']
        if 'detection_validation' in j:
            accepted = accepted and p.get('claim_valid', True)
        assert accepted == v['positive_accepted'] == (r['saved_positive_accepted'] == 'True')
        close(r['native_score'], p['score'])
        close(r['frozen_threshold'], v['threshold'])
        if r['method'] == 'AK':
            assert r['message_ber'] == ''
            close(r['keyed_mark_mismatch_fraction'], 1 - p['matches']/p['samples'])
        originals[r['source_record']] = j
    # Recompute every reported cost from the raw stage timings, including the failed size.
    costs = rows('cost_profiles.csv')
    assert len(costs) == 231 and sum(r['status'] == 'complete' for r in costs) == 230
    for r in costs:
        j = json.loads((ROOT / r['source_record']).read_text())
        stages = ('registration', 'verification') if j['kind'] == 'zero' else ('embedding', 'detection')
        for stage, field in zip(stages, ('embed_or_register_ms', 'detect_or_verify_ms')):
            times = [t['wall_seconds']*1000 for t in j.get('timings', []) if t['stage'] == stage]
            if times:
                close(r[field], statistics.median(times))
            else:
                assert r[field] == ''
    # Independent grouping and recalculation of all existing attack observations.
    points = defaultdict(list)
    credentials = set()
    for p in (ROOT/'results/rp1_covertype_robustness_repeated_v2/execution').glob('*/*.json'):
        j = json.loads(p.read_text())
        credentials.add((j['method'], j['credential']))
        for o in j['observations']:
            points[(j['method'], o['attack'], str(o['level']))].append((o, j['threshold']))
    assert len(credentials) == 34
    assert sum(map(len, points.values())) == 21900
    attacks = rows('robustness_native.csv')
    assert len(points) == len(attacks) == 300
    for r in attacks:
        pp = points[(r['method'], r['attack'], r['level'])]
        assert int(r['observations']) == len(pp)
        close(r['native_score_mean'], statistics.mean(o['score'] for o, t in pp))
        close(r['positive_detection_percent'], 100*statistics.mean(o['score'] >= t for o, t in pp))
        bb = [o['ber'] for o, t in pp if o['ber'] is not None]
        if bb:
            close(r['ber_mean'], statistics.mean(bb))
        else:
            assert r['ber_mean'] == ''
    assert sum(int(r['observations']) for r in attacks if r['method'] == 'AK') == 750
    assert not {x['method'] for x in audit if x['modifies_data'] == 'False'} & {x['method'] for x in attacks}
    # Check source matching, rather than treating a common dataset name as sufficient.
    science = rows('scientific_evidence_index.csv')
    assert len(science) == 22574
    for r in science:
        assert (r['exact_primary_record_match'] == 'True') == (r['source_record'] in originals)
    assert sum(x['exact_primary_record_match'] == 'True' for x in science) == 11906
    # Every reported eligible combination must retain constraints and the declared task unit.
    base = {(x['dataset'], x['method']):x for x in combos}
    scenarios = rows('scenario_candidates.csv')
    assert len(scenarios) == 4488
    for r in scenarios:
        if r['status'] != 'eligible_observed':
            continue
        b = base[(r['dataset'], r['method'])]
        assert b['constraints_all'] == 'True'
        assert max(0, float(b['loss_max'])) <= float(r['task_tolerance']) + 1e-15
        if r['goal'] == 'native_verification':
            assert b['native_accept_all'] == 'True'
        else:
            assert b['payload_mode'] == 'provided_payload'
            close(b['information_bits'], 64)
            close(b['ber_max'], 0)
    def query(name):
        return select(json.loads((ROOT/f'configs/rp1/selection_guide_v2/examples/{name}.json').read_text()))
    def candidates(q):
        return {m for mm in q['candidate_groups'].values() for m in mm}
    q = query('forest_native')
    assert 'AK' in candidates(q) and len(candidates(q)) == 13
    assert candidates(query('forest_message64')) == {'Gort2017-adapted', 'ATBaM-adapted'}
    assert not candidates(query('forest_cost_required'))
    assert any(x['status'] == 'evidence_insufficient' for x in query('forest_cost_required')['all_method_decisions'])
    assert len(query('zero_integrity')['candidates']) == 4
    assert len(query('zero_source')['candidates']) == 2
    z = select({'dataset':'D25', 'goal':'zero_integrity', 'max_detect_ms':1})
    bc = next(x for x in z['candidates'] if x['method'] == 'BC2009-int64-adapted')
    assert any('退化' in s for s in bc['reasons'])
    assert any('max_detect_ms' in s for s in bc['reasons'])
    req = json.loads((ROOT/'configs/rp1/selection_guide_v2/examples/forest_native.json').read_text())
    for change in ({'max_task_loss':-1}, {'max_ber':2}, {'max_task_loss':float('nan')}, {'unknown':True}, {'information_bits':0}):
        try:
            select(dict(req, **change))
        except ValueError:
            pass
        else:
            raise AssertionError(change)
    for name in ['RP1_Watermark_Selection_Guide_v2.md', 'RP1_All_Method_Function_Audit_v2.md']:
        p = ROOT/'docs'/name
        for target in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            if target.startswith(('https://', 'http://', '#')):
                continue
            assert (p.parent/unquote(target.split('#')[0])).exists(), target
    fallacies = [
        ('分组与汇总相反', '不合并不同条件组排序，不以总候选数比较优劣'),
        ('由总体推断个体', '对已测输入的结果不推广为任意数据成功率'),
        ('筛选偏差', '攻击实验明确条件于攻击前合格凭据'),
        ('条件选择引入偏差', '不由合格子集估计数据特征对方法效果的因果关系'),
        ('忽略基础概率', '正样本攻击检测比例不是总体准确率或所有权可信概率'),
        ('回归均值', '不把改善的任务分数解释为水印具有训练收益'),
        ('只保留成功者', '880项状态保留，未评价、失败与攻击未入选明确'),
        ('多重探索', '不进行显著性检验；三档容差全部输出，不报告优胜p值'),
        ('分析路径选择', 'v2明确回顾性；保留v1独立验证与反例，不能追溯修改预测'),
        ('相关当因果', '辅助信息和计算成本差异是有条件的经验结果，不声称单因素因果'),
        ('因果方向倒置', '无因果回归或方向性推断；机制解释与直接实验分别描述'),
    ]
    result = dict(passed=True, source_hashes_verified=len(manifest), v1_frozen_sources_verified=len(v1['frozen_sources']), v1_frozen_choices_unchanged=True, primary_records_checked=len(native),
                  cost_records_checked=len(costs), attack_observations_checked=21900,
                  scientific_source_links_checked=len(science), all_method_dataset_pairs=880,
                  scenario_rows_checked=len(scenarios), query_boundary_checks_passed=True,
                  fallacy_categories_reviewed=11, interpretation_checks=fallacies,
                  qualification='Retrospective evidence reconciliation; not new independent guide validation',
                  new_embeddings=0, new_decoder_calls=0, new_training=0, new_attacks=0)
    (R/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    text = '# 第二版结果复核\n\n全部数值和边界检查通过。\n\n'
    text += f'核对{len(manifest)}个输入文件哈希、1,917份核验记录、231项成本配置、21,900条攻击记录及22,574条科学指标来源对应。未重新调用嵌入、检测或任务模型。\n\n'
    text += 'AK仍可按原生核验规则入选；64位消息场景不强制包含AK；不同配置成本不合并；零水印退化结果不自动推荐。\n\n'
    text += '方法解释检查：11/11类已审查。以下是检查范围及处理，不代表已排除所有统计偏差。\n\n'
    text += '| 检查项 | 本版处理 |\n|---|---|\n'+''.join(f'| {a} | {b} |\n' for a,b in fallacies)
    (R/'verification.md').write_text(text)
    artifacts = [ROOT/'scripts/rp1/verify_selection_guide_v2.py', ROOT/'docs/RP1_Watermark_Selection_Guide_v2.md', ROOT/'docs/RP1_All_Method_Function_Audit_v2.md']
    artifacts += sorted(p for p in R.rglob('*') if p.is_file() and p.name != 'artifact_manifest.json')
    (R/'artifact_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='interpretation_checks'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
