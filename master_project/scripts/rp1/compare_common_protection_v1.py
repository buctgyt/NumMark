"""Compare saved configurations under explicit recovery requirements.

Only CSV/JSON summaries are evaluated. No watermark/model/attack code is imported.
"""
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import statistics
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'reports/rp1_protection_utility_master_v1'
PREV = ROOT / 'reports/rp1_systematic_analysis_v1'
OUT = ROOT / 'reports/rp1_common_protection_comparison_v1'
MANIFEST, CHECKS = {}, []
THRESHOLDS = [0, .01, .05, .10]
ATTACK_NAMES = {'delete': '删除记录', 'update': '更新数值字段', 'replace': '替换整条记录', 'zero': '数值字段置零', 'multifaceted': '组合攻击'}


def load(path):
    path = ROOT / path
    b = path.read_bytes()
    MANIFEST[str(path.relative_to(ROOT))] = hashlib.sha256(b).hexdigest()
    return b.decode('utf-8-sig')


def js(path):
    return json.loads(load(path))


def rd(path):
    return list(csv.DictReader(load(path).splitlines()))


def write(name, rows):
    assert rows, name
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def pack(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def tag(x):
    return hashlib.sha256(pack(x).encode()).hexdigest()[:12]


def num(x):
    return float(x) if x not in ('', None) else None


def fmt(x):
    return f'{float(x):.6g}' if num(x) is not None else '未测'


def check(name, ok):
    CHECKS.append({'check': name, 'passed': bool(ok)})
    if not ok:
        raise AssertionError(name)


def table(rows, fields=None):
    fields = fields or list(rows[0])
    def esc(v):
        return str(v).replace('|', '/').replace('\n', '<br>')
    return '| ' + ' | '.join(fields) + ' |\n|' + '|'.join('---' for _ in fields) + '|\n' + ''.join('| ' + ' | '.join(esc(r.get(k, '')) for k in fields) + ' |\n' for r in rows)


def sci(r):
    return json.loads(r['science_summary'] or '[]')


def sci_text(r):
    return '；'.join(s['metric'] + '=' + fmt(s['mean']) + ' ' + s.get('unit', '') for s in sci(r)) or r['science_status']


def selected_columns(r):
    p = json.loads(r['parameters_json'])
    for z in p:
        if 'selected_original_columns' in z.get('p', {}):
            return pack(z['p']['selected_original_columns'])
        if 'field_index' in z.get('p', {}):
            return pack([z['p']['field_index']])
    return '未限制到外层列子集；内部选点见实现'


def cost_vector(r):
    """No weighted score. Compare observed cost components separately."""
    v = {'NRMSE': float(r['total_NRMSE_input'])}
    if r['ML_status'] == '已有总影响评分':
        # Do not reward favorable score noise as a watermark benefit.
        v[r['ML_metric'] + ':非负损失'] = max(0., float(r['ML_change_mean']))
    for s in sci(r):
        value = float(s['mean'])
        if s['metric'] in ['Top20平均重合率', '表达排序相关']:
            value = 1 - value
        v['science:' + s['metric'] + ':' + s.get('unit', '')] = value
    return v


def relation(a, b):
    if set(a) != set(b):
        return '指标不齐，不判定'
    # Computational equality only, never a significance/equivalence margin.
    less = [k for k in a if a[k] < b[k] - 1e-12]
    more = [k for k in a if a[k] > b[k] + 1e-12]
    return '各有取舍' if less and more else 'A各项不高且至少一项更低' if less else 'B各项不高且至少一项更低' if more else '已测成本数值相同'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    master = rd(BASE / 'results_master.csv')
    current = [r for r in master if r['origin'] == '当前选定']
    byid = {r['config_id']: r for r in master}
    old_groups = rd(PREV / '输入条件分组.csv')
    param_series = rd(PREV / '参数变化结果表.csv')
    endpoints = rd(PREV / '参数两端点对照.csv')
    registry = {(x['dataset'], x['method']): x for x in js('configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations']}
    for p in ['scripts/rp1/recovery_use_update_v1.py', 'scripts/rp1/recovery_robustness_v1.py',
              'scripts/rp1/minimum_budget_v1.py', 'scripts/rp1/no_attack_recovery_v1.py',
              'src/watermark/benchmark/li2005_numeric_v1.py', 'src/watermark/benchmark/classic_execution_v2.py',
              'configs/rp1/recovery_evaluation_v1/protocol.json', 'configs/rp1/recovery_evaluation_v1/robustness.json']:
        load(p)
    metadata, groups, audit = {}, defaultdict(list), []
    # Shared requirements: same source array/indices, codeword size, numeric export,
    # original access, feature schema/scales and original task score/scope.
    for r in current:
        cfg = r['config_id']; reg = registry[r['dataset'], r['method']]
        u = js(r['sources'].split(';')[0]); cc = u['checks']
        field_sigs = [tag({k: c['distortion'][k] for k in ['field_names', 'training_std', 'output_dtype']}) for c in cc]
        check('three_clean_' + cfg, r['clean_BER_max'] == '0.0' and len(cc) == 3)
        check('field_metadata_fixed_' + cfg, len(set(field_sigs)) == 1)
        check('product_registry_' + cfg, [c['saved_product'] for c in cc] == [c['saved_product'] for c in reg['configurations']])
        valid = all(c['distortion']['field_constraints_pass'] for c in cc)
        source_tasks = [c['task']['total'] for c in cc]
        if r['dataset'] == 'D12':
            supplement = js(f"results/rp1_recovery_evaluation_v1/supplement/D12/{r['method']}/record.json")
            refs = [c['comparisons']['total']['reference'] for c in supplement['checks']]
            scope = ['固定ExtraTrees完整验证集14500条'] * 3
        else:
            refs = [c['reference_metrics'] for c in source_tasks]
            scope = [c.get('scored_entries') for c in source_tasks]
        check('task_reference_fixed_' + cfg, len({tag(x) for x in refs}) == 1 and len({tag(x) for x in scope}) == 1)
        key = [r[k] for k in ['dataset', 'input_sha256', 'input_shape', 'message_bits', 'export_policy', 'original_required']]
        key += [tag(u.get('input_indices')), field_sigs[0], tag(refs[0]), tag(scope[0])]
        gid = 'C-' + tag(key)
        sizes = [(ROOT / c['side_file']).stat().st_size for c in reg['configurations']]
        metadata[cfg] = dict(group=gid, key=key, constraints=valid, side_min=min(sizes), side_max=max(sizes),
            columns=selected_columns(r), scope=scope[0], credentials=tag(sorted(tag([c['key_hex'], c['payload_hex']]) for c in reg['configurations'])),
            selection=reg['status'], known_access=r['original_required'] in ['False', 'True'])
        if metadata[cfg]['known_access'] and valid:
            groups[gid].append(r)
    panels = {g: rr for g, rr in groups.items() if len(rr) >= 2}
    panel_table, candidates, method_pairs, pair_groups = [], [], [], defaultdict(list)
    for r in current:
        m = metadata[r['config_id']]
        reason = '进入共同条件比较' if m['group'] in panels else '提取端原始数据访问条件未登记' if not m['known_access'] else '字段约束未通过' if not m['constraints'] else '同条件下只有一个当前配置'
        audit.append(dict(数据集=r['dataset_name'], 方法=r['method'], 配置编号=r['config_id'], 比较组=m['group'], 处理=reason,
            输入形状=r['input_shape'], 码字位数=r['message_bits'], 需要原始数据=r['original_required'] or '未登记',
            导出策略=r['export_policy'], 字段约束通过=m['constraints'], 参数选择=m['selection'],
            修改列=m['columns'], 辅助文件字节最小=m['side_min'], 辅助文件字节最大=m['side_max'],
            模型评分状态=r['ML_status'], 科学评分状态=r['science_status'], 来源=r['sources']))
    for gid, rr in sorted(panels.items()):
        for r in rr:
            m = metadata[r['config_id']]
            candidates.append(dict(比较组=gid, 数据集=r['dataset_name'], 方法=r['method'], 配置编号=r['config_id'],
                保护要求=f"无攻击完整恢复{r['message_bits']}位码字，3份BER=0", 参数=r['parameter_summary'],
                输入总NRMSE=r['total_NRMSE_input'], 模型指标=r['ML_metric'] or r['ML_status'], 模型损失=r['ML_change_mean'],
                模型损失最小=r['ML_change_min'], 模型损失最大=r['ML_change_max'], 科学总影响=sci_text(r),
                修改列=m['columns'], 辅助文件字节最小=m['side_min'], 辅助文件字节最大=m['side_max'],
                原始数据依赖=r['original_required'], 参数选择=m['selection'],
                限定='比较既有配置；原生辅助文件可用，容量分别报告；预算和内部选点可不同；不作等预算或最优调参算法结论'))
        min_nr = min(float(r['total_NRMSE_input']) for r in rr)
        min_rows = [r for r in rr if abs(float(r['total_NRMSE_input']) - min_nr) <= 1e-12]
        local_relations = []
        all_vectors = [cost_vector(r) for r in rr]
        for a, b in itertools.combinations(rr, 2):
            va, vb = cost_vector(a), cost_vector(b)
            rel = relation(va, vb); local_relations.append(rel)
            detail = dict(比较组=gid, 数据集=a['dataset_name'], 方法A=a['method'], 方法B=b['method'],
                配置A=a['config_id'], 配置B=b['config_id'],
                NRMSE_A=a['total_NRMSE_input'], NRMSE_B=b['total_NRMSE_input'],
                模型指标A=a['ML_metric'], 模型指标B=b['ML_metric'], 模型损失A=a['ML_change_mean'], 模型损失B=b['ML_change_mean'],
                科学结果A=sci_text(a), 科学结果B=sci_text(b), 成本关系=rel,
                成本向量A=pack(va), 成本向量B=pack(vb),
                限定='只比较同组已测均值；模型损失小于0按0计入成本关系，原值保留；不是统计显著性或总体排名')
            method_pairs.append(detail); pair_groups[a['method'], b['method']].append(detail)
        covers = [r for r in rr if all(relation(cost_vector(r), cost_vector(t)) in ['A各项不高且至少一项更低', '已测成本数值相同'] for t in rr if t is not r)]
        panel_table.append(dict(比较组=gid, 数据集=rr[0]['dataset_name'], 输入形状=rr[0]['input_shape'], 码字位数=rr[0]['message_bits'],
            导出策略=rr[0]['export_policy'], 需要原始数据=rr[0]['original_required'], 方法数=len(rr), 方法=';'.join(r['method'] for r in rr),
            NRMSE最小=min_nr, NRMSE最大=max(float(r['total_NRMSE_input']) for r in rr),
            最小NRMSE方法=';'.join(r['method'] for r in min_rows), 最小NRMSE配置=';'.join(r['config_id'] for r in min_rows),
            最小NRMSE配置的模型损失=';'.join(r['method'] + ':' + fmt(r['ML_change_mean']) for r in min_rows),
            最小NRMSE配置的科学结果='；'.join(r['method'] + ':' + sci_text(r) for r in min_rows),
            已测各项成本均不高于其他配置=';'.join(r['method'] for r in covers) or '无',
            成本冲突配对数=local_relations.count('各有取舍'), 成对比较数=len(local_relations),
            模型评分配置数=sum(r['ML_status'] == '已有总影响评分' for r in rr), 科学评分配置数=sum(bool(sci(r)) for r in rr),
            修改列是否相同=len({metadata[r['config_id']]['columns'] for r in rr}) == 1,
            凭据是否相同=len({metadata[r['config_id']]['credentials'] for r in rr}) == 1,
            限定='只含当前选定配置；辅助文件均按方法原生协议提供，大小不要求相等；无加权综合分数'))
    pair_summary = []
    for (a, b), pp in sorted(pair_groups.items()):
        ct = Counter(p['成本关系'] for p in pp)
        pair_summary.append(dict(方法A=a, 方法B=b, 可比数据集数=len(pp), 数据集=';'.join(p['数据集'] for p in pp),
            A各项成本不高且至少一项低=ct['A各项不高且至少一项更低'], B各项成本不高且至少一项低=ct['B各项不高且至少一项更低'],
            各有取舍=ct['各有取舍'], 成本相同=ct['已测成本数值相同'], 指标不齐=ct['指标不齐，不判定'],
            限定='只在两方法有可比配置的数据集内计数；各数据集的用途指标可能不同，不将计数当作总体排名'))

    # Reaggregate exact recovery rates from existing attack observations, failures
    # stay in the denominator; never interpret mean BER as full-message recovery.
    attack_summary = rd(BASE / 'attacks_by_configuration.csv')
    obs = defaultdict(list)
    forest = {(r['method'], r['origin']): r for r in master if r['dataset'] == 'D24' and r['origin'] in ['当前选定', '既有参数上界']}
    for method in sorted({a['method'] for a in attack_summary}):
        raw = js(f'results/rp1_recovery_evaluation_v1/robustness/{method}/record.json')
        for x in raw['observations']:
            if x['attack'] == 'none':
                continue
            r = forest[method, '当前选定' if x['configuration'] == 'selected' else '既有参数上界']
            obs[r['config_id'], x['attack'], float(x['level'])].append(x)
    for r in master:
        if r['origin'] == '既有Shehab五点扩展':
            for repeat in range(3):
                for x in js(f"results/rp1_shehab_parameter_extension_v2/p{r['parameter_value']}/r{repeat}/attacks.json"):
                    obs[r['config_id'], x['attack'], float(x['level'])].append(x)
    attack_rows, attack_lookup = [], {}
    for a in attack_summary:
        cfg = a['config_id']; key = cfg, a['attack'], float(a['level_percent']); oo = obs[key]
        values = [num(o.get('ber')) for o in oo if num(o.get('ber')) is not None]
        errors = sum(o.get('status') == 'decoder_failure' for o in oo)
        check('attack_count_' + tag(key), len(oo) == int(a['observations']) and errors == int(a['decoder_failures']))
        check('attack_mean_' + tag(key), len(values) == int(a['BER_defined_observations']) and (not values or math.isclose(statistics.mean(values), float(a['BER_mean']), abs_tol=1e-12)))
        exact = sum(o.get('ber') == 0 and o.get('status') != 'decoder_failure' for o in oo)
        r = byid[cfg]
        out = dict(配置编号=cfg, 数据集=r['dataset_name'], 方法=r['method'], 来源=r['origin'], 参数=r['parameter_value'],
            攻击=ATTACK_NAMES[a['attack']], 攻击代码=a['attack'], 强度百分比=float(a['level_percent']),
            已测次数=len(oo), BER有定义次数=len(values), 平均BER=statistics.mean(values) if values else '',
            最大BER=max(values) if values else '', 完整恢复次数=exact, 完整恢复率=exact / len(oo), 解码异常数=errors,
            输入总NRMSE=r['total_NRMSE_input'], 模型损失=r['ML_change_mean'],
            限定='用途损失为攻击前原始数据到最终成品；不是攻击后用途损失。重复是密钥/消息与攻击位置，不是独立数据集')
        attack_rows.append(out); attack_lookup[key] = out
    check('all_attack_keys', len(obs) == len(attack_summary) == 620)

    # Within-group conditional cost, one row per declared BER requirement. Mean BER
    # thresholds are sensitivity settings, not universal watermark acceptance rules.
    requirements = []
    for gid, rr in panels.items():
        if rr[0]['dataset'] != 'D24':
            continue
        for attack, level in sorted({(a['attack'], float(a['level_percent'])) for a in attack_summary}):
            available = [(r, attack_lookup[r['config_id'], attack, level]) for r in rr if (r['config_id'], attack, level) in attack_lookup]
            for tau in THRESHOLDS:
                feasible = [(r, a) for r, a in available if a['解码异常数'] == 0 and num(a['平均BER']) is not None and a['平均BER'] <= tau + 1e-12]
                low = min((float(r['total_NRMSE_input']) for r, _ in feasible), default=None)
                selected = [(r, a) for r, a in feasible if math.isclose(float(r['total_NRMSE_input']), low, rel_tol=0, abs_tol=1e-12)]
                requirements.append(dict(比较组=gid, 数据集=rr[0]['dataset_name'], 输入形状=rr[0]['input_shape'], 导出策略=rr[0]['export_policy'],
                    攻击=ATTACK_NAMES[attack], 强度百分比=level, 平均BER上限=tau, 解码异常要求=0,
                    当前候选数=len(rr), 有对应攻击记录数=len(available), 无对应攻击记录数=len(rr)-len(available), 满足条件数=len(feasible),
                    满足条件的配置=';'.join(r['config_id'] for r, _ in feasible) or '无',
                    满足条件的最低NRMSE=low, 对应方法=';'.join(r['method'] for r, _ in selected) or '无',
                    对应配置=';'.join(r['config_id'] for r, _ in selected),
                    对应模型损失=';'.join(fmt(r['ML_change_mean']) for r, _ in selected),
                    对应完整恢复率=';'.join(fmt(a['完整恢复率']) for _, a in selected),
                    限定='BER阈值为敏感性设置；0表示本批全部完整恢复；正阈值只约束平均位错误。无记录者不判为失败；不按用途设门槛'))

    # All parameter series retain failures and missing values; only qualified
    # endpoints enter cost-effect comparisons.
    param_results, param_requirements = [], []
    for p in param_series:
        rr = sorted([byid[i] for i in p['配置编号'].split(';')], key=lambda r: float(r['parameter_value']))
        for r in rr:
            param_results.append(dict(参数系列=p['参数系列'], 数据集=r['dataset_name'], 方法=r['method'], 参数名=r['parameter'], 参数值=r['parameter_value'],
                配置编号=r['config_id'], 无攻击结果=r['clean_status'], 已测份数=r['repeat_count'], BER最大=r['clean_BER_max'],
                输入总NRMSE=r['total_NRMSE_input'], 模型指标=r['ML_metric'], 模型损失=r['ML_change_mean'], 科学结果=sci_text(r),
                保护达标=r['clean_status'] == '3份消息完整恢复', 模型评分状态=r['ML_status'], 科学评分状态=r['science_status'],
                原始数据依赖=r['original_required'] or '同方法系列原登记未填',
                控制变量=p['其他参数核对'], 凭据=p['凭据核对'], 限定='成功点只说明当前输入与凭据；失败和未测保留，不插值、不外推'))
        conditions = sorted({(a['attack'], float(a['level_percent'])) for a in attack_summary if a['config_id'] in {r['config_id'] for r in rr}})
        for attack, level in conditions:
            available = [(r, attack_lookup[r['config_id'], attack, level]) for r in rr if (r['config_id'], attack, level) in attack_lookup]
            if len(available) < 2:
                continue
            for tau in THRESHOLDS:
                feasible = [(r, a) for r, a in available if r['clean_status'] == '3份消息完整恢复' and a['解码异常数'] == 0 and a['平均BER'] <= tau + 1e-12]
                with_nr = [(r, a) for r, a in feasible if num(r['total_NRMSE_input']) is not None]
                minimum = min((float(r['total_NRMSE_input']) for r, _ in with_nr), default=None)
                chosen = [(r, a) for r, a in with_nr if math.isclose(float(r['total_NRMSE_input']), minimum, abs_tol=1e-12)]
                param_requirements.append(dict(参数系列=p['参数系列'], 数据集=rr[0]['dataset_name'], 方法=rr[0]['method'], 参数名=rr[0]['parameter'],
                    攻击=ATTACK_NAMES[attack], 强度百分比=level, 平均BER上限=tau, 有攻击参数点数=len(available),
                    已测参数点数=len(rr), 满足保护条件的参数=';'.join(r['parameter_value'] for r, _ in feasible) or '无',
                    满足条件点数=len(feasible), 达标但缺NRMSE点数=len(feasible)-len(with_nr),
                    达标点最低NRMSE=minimum, 对应参数=';'.join(r['parameter_value'] for r, _ in chosen) or '无',
                    对应模型损失=';'.join(fmt(r['ML_change_mean']) for r, _ in chosen),
                    对应完整恢复率=';'.join(fmt(a['完整恢复率']) for _, a in chosen),
                    对应配置=';'.join(r['config_id'] for r, _ in chosen), 限定='仅在已测且有评分的参数点中比较；缺项不能视为零成本'))

    files = [('可比条件审查.csv', audit), ('无攻击比较组.csv', panel_table), ('无攻击配置成本.csv', candidates),
             ('方法成对比较.csv', method_pairs), ('方法配对覆盖.csv', pair_summary), ('攻击恢复与用途.csv', attack_rows),
             ('保护要求与方法成本.csv', requirements), ('参数逐点比较.csv', param_results), ('保护要求与参数成本.csv', param_requirements),
             ('无攻击参数两点对照.csv', endpoints)]
    for name, rr in files:
        write(name, rr)
    check('529_audited', len(audit) == 529)
    check('parameter_points_584', len(param_results) == 584)
    check('failures_preserved_192', sum(r['无攻击结果'] == '已测含恢复失败' for r in param_results) == 192)
    check('55800_observations', sum(a['已测次数'] for a in attack_rows) == 55800)
    check('180_decoder_errors', sum(a['解码异常数'] for a in attack_rows) == 180)
    # Reuse the previous stdlib OOXML writer; importing it does not run its main().
    helper_path = ROOT / 'scripts/rp1/analyze_results_systematically_v1.py'
    load(helper_path)
    spec = importlib.util.spec_from_file_location('saved_table_writer', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    helper.OUT = OUT
    helper.make_workbook([(name.replace('.csv', ''), rr) for name, rr in files])
    (OUT / '三张系统分析表.xlsx').replace(OUT / '共同保护要求比较.xlsx')
    CHECKS.extend(helper.CHECKS); MANIFEST.update(helper.SOURCES)
    check('source_files_unchanged', all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h for p, h in MANIFEST.items()))
    (OUT / 'source_manifest.json').write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=2)+'\n')
    summary = dict(date='2026-11-09', current_configs=len(current), comparison_groups=len(panels), compared_configs=len(candidates),
        audit_reasons=dict(Counter(r['处理'] for r in audit)), pairwise_rows=len(method_pairs), method_pairs=len(pair_summary),
        attack_conditions=len(attack_rows), observations=55800, parameter_points=584, failed_parameter_points=192,
        new_experiments=0, new_inference=0, new_training=0, composite_ranking=False)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    (OUT / 'verification.json').write_text(json.dumps(dict(status='ANALYZED', checks=CHECKS), ensure_ascii=False, indent=2)+'\n')
    print(pack(summary))


if __name__ == '__main__':
    main()
