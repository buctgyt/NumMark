"""Analyze saved evidence only. No embedding, attack, inference, training or ranking.

The three main tables retain the complete master scope. Parameter summaries are
descriptive; selection histories and missing scores remain visible.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import html
import json
import math
import re
import statistics
import zipfile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'reports/rp1_protection_utility_master_v2'
OUT = ROOT / 'reports/rp1_systematic_analysis_v2'
SOURCES = {}
CHECKS = []


def content(path):
    p = ROOT / path
    data = p.read_bytes()
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return data.decode('utf-8-sig')


def read(name):
    return list(csv.DictReader(content(SRC / name).splitlines()))


def js(path):
    return json.loads(content(path))


def pack(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def identity(v):
    return hashlib.sha256(pack(v).encode()).hexdigest()[:12]


def number(v):
    if v in ('', None):
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def f(v):
    return f'{float(v):.7g}' if number(v) is not None else '未测'


def checked(name, condition):
    CHECKS.append({'check': name, 'passed': bool(condition)})
    if not condition:
        raise AssertionError(name)


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def md(rows, fields=None):
    fields = fields or list(rows[0])
    def esc(v):
        return str(v).replace('|', '/').replace('\n', '<br>')
    return '| ' + ' | '.join(fields) + ' |\n|' + '|'.join('---' for _ in fields) + '|\n' + ''.join(
        '| ' + ' | '.join(esc(r.get(k, '')) for k in fields) + ' |\n' for r in rows)


def direction(values):
    if len(values) < 2:
        return '不足2点'
    ds = [b - a for a, b in zip(values, values[1:])]
    eps = 1e-12 + 1e-9 * max(abs(v) for v in values)
    pos, neg = any(v > eps for v in ds), any(v < -eps for v in ds)
    return '非单调' if pos and neg else '上升或持平' if pos else '下降或持平' if neg else '数值持平'


def trend(rows, key):
    points = [(r['parameter_value'], number(r[key])) for r in rows if number(r[key]) is not None]
    return f"{direction([v for _, v in points])}；{len(points)}/{len(rows)}点；" + ' → '.join(
        f'{p}:{f(v)}' for p, v in points)


def flatten(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, path + '.' + k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flatten(v, path + '[' + str(i) + ']')
    else:
        yield path, x


def unique(rows, key):
    return '；'.join(sorted({r[key] for r in rows if r[key]})) or '未登记'


def science(r):
    return json.loads(r['science_summary']) if r['science_summary'] else []


def sci_text(r):
    return '；'.join(f"{s['metric']}={f(s['mean'])} {s.get('unit', '未登记单位')}"
                    f" [范围{f(s.get('minimum'))}～{f(s.get('maximum'))}, n={s.get('n', '未登记')}]"
                    for s in science(r)) or r['science_status']


def applicability(r):
    if r['origin'] == '登记缺项':
        return '当前输入/实现不兼容'
    if r['function'] == '消息/指纹':
        return '已有完整恢复配置' if r['clean_status'] == '3份消息完整恢复' else '已测恢复失败'
    if 'encoding_degenerate' in r['limitations']:
        return '编码退化，不能算通过'
    n = number(r['detection_evaluated_repeats']) or 0
    yes = number(r['positive_accept_count']) or 0
    if not n:
        return '缺少原数据/正例核验记录'
    if yes < n:
        return '原数据/正例核验含失败'
    return '原数据/正例核验全部通过；负例另看'


def audit_special(rows):
    """Resolve existing schema aliases, recording every correction explicitly."""
    corrections, diagnostics, records = [], [], []
    for r in rows:
        r['audit_notes'] = ''
        r['diagnostic_count'] = 0
        r['special_conditions'] = '不适用'
        if r['function'] == '消息/指纹' or not r['sources']:
            continue
        positive, wrong, trials, unmarked, other, cell_values = [], [], [], [], [], []
        input_ids, sizes = set(), set()
        for source in r['sources'].split(';'):
            z = js(source)
            input_id = z.get('input_sha256', z.get('physical_input_sha256', ''))
            if input_id:
                input_ids.add(input_id)
            size = z.get('size', '')
            if size != '':
                sizes.add(str(size))
            v = z.get('detection_validation', z.get('validation', {}))
            outcomes = z.get('outcomes', [])
            cases = {x['case']: x for x in outcomes if isinstance(x, dict) and 'case' in x} if isinstance(outcomes, list) else outcomes
            def accepted(names, topnames):
                for name in names:
                    if isinstance(v.get(name), bool):
                        return v[name]
                for name in topnames:
                    o = cases.get(name, z.get(name, {}))
                    if isinstance(o, dict) and isinstance(o.get('accepted'), bool):
                        return o['accepted']
                return None
            if r['function'] == '存在性检测':
                yes = accepted(['positive_accepted'], ['positive'])
                un = accepted(['unmarked_correct_key_accepted', 'unmarked_accepted'], ['unmarked', 'unmarked_control'])
                if un is not None:
                    unmarked.append(un)
            else:
                yes = z.get('calibrated_positive_accepted')
                if not isinstance(yes, bool):
                    yes = accepted(['same_accepted', 'self_accepted'], ['same_data', 'self', 'same'])
                ov = accepted(['other_accepted'], ['different_values_same_ids', 'other_data_same_ids', 'other'])
                cv = accepted(['changed_cell_accepted', 'one_cell_accepted'], ['one_cell_change', 'single_cell_1q', 'one_cell'])
                if ov is not None:
                    other.append(ov)
                if cv is not None:
                    cell_values.append(cv)
                # Existing probes stay separate from the 620 message attack conditions.
                probes = [(o.get('case', str(i)), o) for i, o in enumerate(outcomes)] if isinstance(outcomes, list) else list(cases.items())
                probe_names = {name for name, _ in probes}
                for name in ['same_data', 'different_values_same_ids', 'one_cell_change', 'same', 'other', 'one_cell', 'permuted_values_fixed_ids', 'tampered_certificate']:
                    if isinstance(z.get(name), dict) and name not in probe_names:
                        probes.append((name, z[name]))
                for name, o in probes:
                    if not isinstance(o, dict) or not isinstance(o.get('accepted'), bool):
                        continue
                    diagnostics.append(dict(配置编号=r['config_id'], 数据集=r['dataset_name'], 方法=r['method'],
                        重复=z.get('repeat', ''), 输入规模=size, 输入哈希=input_id or '未登记', 诊断条件=name, 接受=o['accepted'], 原协议预期接受=o.get('expected_accept', ''),
                        原协议判定通过=o.get('passed', ''), 改动是否生效=o.get('effective', ''),
                        内容是否改变=o.get('content_changed', ''), 来源=source,
                        解读='按来源核验/完整性目标及原协议解读；接受不统一代表好，不与统一攻击曲线混合'))
                    r['diagnostic_count'] += 1
            if isinstance(yes, bool):
                positive.append(yes)
            false = next((v[k] for k in ['wrong_family_false_count', 'wrong_families_accepted', 'false_families'] if k in v), None)
            n = next((v[k] for k in ['wrong_family_count', 'total_families', 'families'] if k in v), None)
            if false is None or n is None:
                w = z.get('wrong_key', {})
                if isinstance(w, dict) and 'wrong_keys' in w and 'false_accepts' in w:
                    false, n = w['false_accepts'], w['wrong_keys']
                else:
                    ww = [o for name, o in cases.items() if name.startswith('wrong_key')]
                    # Repeated wrong_key cases share a case name: use the original list.
                    if isinstance(outcomes, list):
                        ww = [o for o in outcomes if str(o.get('case', '')).startswith('wrong_key')]
                    ww = [o for o in ww if isinstance(o.get('accepted'), bool)]
                    if ww:
                        false, n = sum(o['accepted'] for o in ww), len(ww)
            if false is not None and n is not None:
                wrong.append(false); trials.append(n)
            records.append(dict(配置编号=r['config_id'], 数据集=r['dataset_name'], 方法=r['method'], 功能=r['function'],
                重复=z.get('repeat', ''), 输入规模=size, 输入哈希=input_id or '未登记',
                协议哈希=z.get('protocol_sha256', z.get('configuration_sha256', '未登记')),
                正例或原数据接受=yes if yes is not None else '未登记',
                错误凭据误接受数=false if false is not None else '未登记', 错误凭据试验数=n if n is not None else '未登记',
                原记录状态=z.get('status', ''), 来源=source))
        updates = {'positive_accept_count': str(sum(positive)), 'detection_evaluated_repeats': str(len(positive)),
                   'wrong_key_false_count': str(sum(wrong)) if trials else '', 'wrong_key_trials': str(sum(trials)) if trials else ''}
        if r['function'] == '存在性检测':
            updates['unmarked_accept_count'] = str(sum(unmarked)) if unmarked else ''
        else:
            old = r['limitations']
            new = re.sub(r'不同内容误接受=\d+/\d+', f'不同内容误接受={sum(other)}/{len(other)}', old)
            new = re.sub(r'单元改动后接受=\d+/\d+', f'单元改动后接受={sum(cell_values)}/{len(cell_values)}', new)
            updates['limitations'] = new
        notes = []
        for key, value in updates.items():
            if r[key] != value:
                corrections.append(dict(配置编号=r['config_id'], 数据集=r['dataset_name'], 方法=r['method'],
                    字段=key, 总表原值=r[key], 原始记录复核值=value,
                    原因='补识别既有记录的self/self_accepted、错误凭据计数及诊断字段别名；没有新增观测', 来源=r['sources']))
                notes.append(key)
                r[key] = value
        if notes:
            r['audit_notes'] = '原始记录补全字段：' + ','.join(notes) + '；详见汇总字段更正.csv，总表原文件未改动'
        r['special_conditions'] = f'原记录{len(r["sources"].split(";"))}份；显式input_sha256种数={len(input_ids)}；规模={"/".join(sorted(sizes)) or "按原记录"}'
        if len(input_ids) > 1 or len(sizes) > 1:
            r['special_conditions'] += '；含不同输入，计数只作登记盘点，必须按专项核验逐记录.csv分开解释'
    return corrections, diagnostics, records


REASONS = {
    'Real two-dimensional physical coordinates required': '需要真实二维物理坐标',
    'Unordered table is not a raw numeric time sequence': '无序表格不能作为原始数值时间序列',
    'Medical-CP needs an actual single-label classification task; continuous targets and multilabel ECG are not relabeled': '需要真实单标签分类任务；不改造连续目标或多标签ECG标签',
    'ECG-specific Fourier/statistics profile requires complete ECG records; no cross-domain relabeling': '当前ECG傅里叶/统计配置需要完整ECG记录',
    'no registered temporal sequence or fewer than required10 extrema history; do not treat table row order or spatial index as time': '缺少真实时间序列或所需10个极值历史',
    'Energy-frequency-NN requires genuine ordered observations; unordered tables are incompatible': '需要真实有序观测；无序表格不兼容',
    'RCV needs two distinct physical fields; single-field data cannot supply reference/target': '需要两个不同物理字段；单字段没有参考/目标对',
    'requires a real elevation grid; tabular elevation alone is insufficient': '需要真实高程网格；单列高程不足',
    'requires genuine contiguous time samples': '需要真实连续时间采样',
    'requires ECG signals and ECG-specific metadata': '需要ECG波形及对应元数据',
    'requires genuine temporal windows; unordered rows are not time': '需要真实时间窗口；不能以无序行代替时间',
    'requires genuine contiguous time samples and distinct reference/target fields': '需要连续时间采样及不同参考/目标字段',
    'requires real spatial coordinates and temporal neighborhoods': '需要真实空间坐标及时间邻域',
    'requires genuine sensor streams': '需要真实传感器序列',
    'Requires a genuine temporal sequence in the current adaptation; raster rows are spatial, not time.': '当前适配需要时间序列；栅格行是空间位置',
    'Requires ECG waveform/metadata schema, absent from DEM.': 'DEM缺少ECG波形及元数据结构',
    'Requires temporal windows and a time-series neural mapping; one static DEM cannot supply these.': '需要时间窗口和时序神经映射；静态DEM不足',
    'Requires genuine training class labels for classification-potential fitting; no terrain labels are invented.': '需要真实训练类别标签；不为地形编造标签',
    'Requires distinct reference/target physical fields and temporal samples; DEM has one elevation field.': '需要不同参考/目标字段和时间样本；DEM只有高程',
    'Requires genuine temporal sensor segments; no time coordinate is present.': '需要真实时序传感片段；当前无时间坐标',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read('results_master.csv')
    corrections, diagnostics, special_records = audit_special(rows)
    if not corrections:
        corrections = read('汇总字段更正.csv')
    attacks = read('attacks_by_configuration.csv')
    history = read('separate_historical_batches.csv')
    registry = js('configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations']
    registry = {(r['dataset'], r['method']): r for r in registry}
    # Read the historical setter to document parameter aliases, never import/execute it.
    content('scripts/rp1/minimum_budget_v1.py')
    byid = {r['config_id']: r for r in rows}
    current = [r for r in rows if r['origin'] == '当前选定']
    aindex = defaultdict(list)
    for a in attacks:
        checked('attack_foreign_key_' + a['config_id'] + a['attack'] + a['level_percent'], a['config_id'] in byid)
        aindex[a['config_id']].append(a)

    # Table 1: every registered dataset/method pair; no successful-only denominator.
    pairs = defaultdict(list)
    for r in rows:
        pairs[r['dataset'], r['method']].append(r)
    pair_table = []
    for (d, m), rr in sorted(pairs.items()):
        anchor = next((r for r in rr if r['origin'] == '当前选定'), rr[0])
        failed = [r for r in rr if r['clean_status'] == '已测含恢复失败']
        good = [r for r in rr if r['clean_status'] == '3份消息完整恢复']
        reasons = sorted({REASONS.get(r['limitations'], r['limitations']) for r in rr if r['origin'] == '登记缺项'})
        pair_table.append(dict(数据集编号=d, 数据集=anchor['dataset_name'], 方法=m, 功能=anchor['function'],
            当前登记结果=applicability(anchor), 总表行数=len(rr), 有成品配置数=sum(r['row_type'] == '配置' for r in rr),
            完整恢复参数点=len(good), 恢复失败参数点=len(failed),
            失败参数='；'.join(f"{r['parameter']}={r['parameter_value']} (BER最大{f(r['clean_BER_max'])}, 已测{r['repeat_count']}份)" for r in failed) or '无已登记失败点，不等于所有参数均成功',
            输入形状=unique(rr, 'input_shape'), 消息位数=unique(rr, 'message_bits'), 原始数据依赖=unique(rr, 'original_required'),
            当前正例通过数=anchor['positive_accept_count'], 当前正例核验数=anchor['detection_evaluated_repeats'],
            专项输入分组=anchor['special_conditions'],
            错误凭据误接受数=anchor['wrong_key_false_count'], 错误凭据试验数=anchor['wrong_key_trials'],
            不兼容原因='；'.join(reasons) or '无此项登记', 其他限制=unique(rr, 'limitations'), 原始记录复核=unique(rr, 'audit_notes'),
            参数与条件='；'.join(r['config_id'] + ':' + (r['parameter_summary'] or '无有效配置') for r in rr),
            配置编号=';'.join(r['config_id'] for r in rr), 来源=unique(rr, 'sources')))
    method_table = []
    for m in sorted({r['method'] for r in rows}):
        pp = [p for p in pair_table if p['方法'] == m]
        rr = [r for r in rows if r['method'] == m]
        def ds(status):
            return '；'.join(p['数据集编号'] + ' ' + p['数据集'] for p in pp if p['当前登记结果'] == status) or '无'
        counts = Counter(p['当前登记结果'] for p in pp)
        method_table.append(dict(方法=m, 功能=rr[0]['function'], 登记数据集数=len(pp),
            有完整恢复配置的数据集=counts['已有完整恢复配置'],
            正例全通过的数据集=counts['原数据/正例核验全部通过；负例另看'],
            正例含失败的数据集=counts['原数据/正例核验含失败'],
            不兼容数据集数=counts['当前输入/实现不兼容'],
            编码退化数据集数=counts['编码退化，不能算通过'],
            缺核验记录数据集数=counts['缺少原数据/正例核验记录'],
            已有恢复失败参数点=sum(p['恢复失败参数点'] for p in pp),
            存在恢复失败参数的数据集='；'.join(p['数据集编号'] for p in pp if p['恢复失败参数点']) or '无已登记失败点',
            完整恢复数据集=ds('已有完整恢复配置'), 正例失败数据集=ds('原数据/正例核验含失败'),
            不兼容数据集=ds('当前输入/实现不兼容'), 编码退化数据集=ds('编码退化，不能算通过'),
            缺核验数据集=ds('缺少原数据/正例核验记录'),
            输入条件或不兼容原因='；'.join(sorted({p['不兼容原因'] for p in pp if p['不兼容原因'] != '无此项登记'})) or '按已测输入与配置报告；不推断任意输入均适用',
            解读='登记范围覆盖，不是随机抽样成功率；正例通过不等于负例合格；失败参数不等于方法整体不适用',
            逐数据集证据='方法适用范围_逐数据集.csv：筛选方法=' + m))

    # Candidate comparison groups match input identity; budgets/fields/side information
    # are deliberately not asserted equal. Missing hashes are isolated, never matched.
    grouped = defaultdict(list)
    group_of = {}
    for r in rows:
        key = [r[k] for k in ('dataset', 'function', 'input_sha256', 'input_shape', 'message_bits', 'export_policy')]
        if not r['input_sha256'] or r['row_type'] != '配置':
            key.append(r['config_id'])
        gid = 'G-' + identity(key)
        grouped[gid].append(r)
        group_of[r['config_id']] = gid
    group_table = []
    for gid, rr in sorted(grouped.items()):
        cr = [r for r in rr if r['origin'] == '当前选定']
        base = {r['ML_baseline_mean'] for r in cr if r['ML_baseline_mean']}
        group_table.append(dict(输入条件组=gid, 数据集=rr[0]['dataset_name'], 功能=rr[0]['function'],
            输入形状=rr[0]['input_shape'] or '未登记', 输入哈希=rr[0]['input_sha256'] or '缺失：本行不与其他行匹配',
            消息位数=rr[0]['message_bits'], 导出策略=rr[0]['export_policy'] or '未登记',
            配置数=len(rr), 当前配置数=len(cr), 方法数=len({r['method'] for r in rr}), 方法=unique(rr, 'method'),
            原始数据依赖=unique(rr, 'original_required'), 当前模型基线值种数=len(base),
            可比边界='输入/消息量/导出条件相同，可并列具体配置；不代表等失真预算、等修改字段、等辅助信息或相同评分范围' if rr[0]['input_sha256'] else '输入身份未齐全；只保留单独记录，不跨方法合并',
            配置编号=';'.join(r['config_id'] for r in rr)))
    comparison = []
    for r in rows:
        aa = aindex[r['config_id']]
        sc = science(r)
        comparison.append(dict(数据集=r['dataset_name'], 方法=r['method'], 配置编号=r['config_id'],
            来源批次=r['origin'], 功能=r['function'], 当前登记结果=applicability(r), 输入条件组=group_of[r['config_id']],
            参数=r['parameter_summary'] or '无有效配置/详见来源', 输入形状=r['input_shape'] or '未登记', 消息位数=r['message_bits'],
            原始数据依赖=r['original_required'] or '未登记', 导出策略=r['export_policy'] or '未登记',
            无攻击结果=r['clean_status'], 无攻击BER均值=r['clean_BER_mean'], 无攻击BER最大值=r['clean_BER_max'], 已测成品数=r['repeat_count'],
            正例通过数=r['positive_accept_count'], 正例核验数=r['detection_evaluated_repeats'],
            专项输入分组=r['special_conditions'],
            错误凭据误接受数=r['wrong_key_false_count'], 错误凭据试验数=r['wrong_key_trials'],
            未水印接受数=r['unmarked_accept_count'], 检测限制=r['detection_status'],
            输入总NRMSE=r['total_NRMSE_input'], 输入总NRMSE最小=r['total_NRMSE_input_min'], 输入总NRMSE最大=r['total_NRMSE_input_max'],
            输入均值标准化变化=r['total_mean_shift_scaled_input'], 输入方差标准化变化=r['total_variance_shift_scaled_input'],
            输入修改百分比=r['total_modified_percent_input'], 数值统计状态=r['statistics_status'],
            模型评分状态=r['ML_status'], 模型=r['ML_model'], 模型指标=r['ML_metric'],
            模型变化均值=r['ML_change_mean'], 模型变化最小=r['ML_change_min'], 模型变化最大=r['ML_change_max'],
            原始模型分数=r['ML_baseline_mean'], 成品模型分数=r['ML_final_mean'], 模型评分范围=r['ML_scoring_scope'],
            科学评分状态=r['science_status'], 科学总影响=sci_text(r),
            攻击状态=r['attack_status'], 攻击条件数=len(aa), 攻击观察数=r['attack_observations'],
            另存零水印诊断记录数=r['diagnostic_count'], 原始记录复核=r['audit_notes'] or '未发现本轮字段更正',
            解码异常数=r['decoder_errors'], 未执行攻击点数=r['unsupported_planned_points'],
            全部攻击条件='；'.join(f"{a['attack']} {a['level_percent']}%: BER={f(a['BER_mean'])}, BER有值{a['BER_defined_observations']}/{a['observations']}, 异常{a['decoder_failures']}" for a in aa) or '未测/不适用；详见攻击状态',
            证据能支持什么=r['supported_statement'] or r['paper_status'], 限制=r['limitations'], 缺项代码=r['gap_codes'],
            输入哈希=r['input_sha256'], 完整参数JSON=r['parameters_json'], 来源=r['sources']))

    # Descriptive dataset profiles: never average F1, RMSE or physical science units.
    dataset_table = []
    science_table = []
    for d in sorted({r['dataset'] for r in rows}):
        rr = [r for r in current if r['dataset'] == d]
        ml = [r for r in rr if r['ML_status'] == '已有总影响评分']
        vals = [float(r['ML_change_mean']) for r in ml]
        eps = 1e-12
        dataset_table.append(dict(数据集编号=d, 数据集=rr[0]['dataset_name'], 当前完整恢复配置数=len(rr),
            输入条件组数=len({group_of[r['config_id']] for r in rr}),
            模型评分配置数=len(ml), 模型指标=unique(ml, 'ML_metric'),
            模型均值数值持平=sum(abs(v) <= eps for v in vals), 模型均值变差=sum(v > eps for v in vals),
            模型均值变好=sum(v < -eps for v in vals),
            模型变化最小=min(vals) if vals else '', 模型变化最大=max(vals) if vals else '',
            模型变化范围配置编号=';'.join(r['config_id'] for r in ml if float(r['ML_change_mean']) in (min(vals), max(vals))) if vals else '',
            模型评分状态=unique(rr, 'ML_status'), 科学评分配置数=sum(bool(science(r)) for r in rr),
            同配置攻击数=sum(bool(aindex[r['config_id']]) for r in rr),
            解读='同数据集的配置分布，输入组/预算仍可能不同；零变化是数值描述，不是统计等效或应用合格判定'))
        metrics = defaultdict(list)
        for r in rr:
            for s in science(r):
                metrics[s['metric'], s.get('unit', '未登记单位')].append((r, s))
        for (label, unit), ss in sorted(metrics.items()):
            vv = [s['mean'] for _, s in ss]
            science_table.append(dict(数据集=rr[0]['dataset_name'], 科学指标=label, 单位=unit,
                已评分配置数=len(ss), 当前完整恢复配置数=len(rr),
                数值最小=min(vv), 数值最大=max(vv),
                最小值配置=';'.join(r['config_id'] for r, s in ss if s['mean'] == min(vv)),
                最大值配置=';'.join(r['config_id'] for r, s in ss if s['mean'] == max(vv)),
                解读='仅描述当前配置的观察范围，不据此排名；重合率/相关系数通常越大越接近原数据，其余变化指标须按原定义解释'))

    # Parameter sets use identical input, payload length and export; inspect every point.
    pgroups = defaultdict(list)
    for r in rows:
        if r['parameter']:
            pgroups[tuple(r[k] for k in ('dataset', 'method', 'parameter', 'input_sha256', 'input_shape', 'message_bits', 'export_policy'))].append(r)
    parameter_table, parameter_points, endpoint_table, param_attack = [], [], [], []
    for key, rr in sorted(pgroups.items()):
        rr = sorted(rr, key=lambda r: float(r['parameter_value']))
        d, m, pname = key[:3]
        sid = 'P-' + identity(key)
        flat = [dict(flatten(json.loads(r['parameters_json']))) for r in rr]
        paths = set().union(*(set(z) for z in flat))
        changed = sorted(p for p in paths if len({pack(z.get(p, '__MISSING__')) for z in flat}) > 1)
        aliases = {pname} | ({'b', 'budget_ticks'} if pname == 'rotation_bound_ticks' else set())
        other = [p for p in changed if p.rsplit('.', 1)[-1] not in aliases]
        control = '其他参数记录一致' if not other else '其他参数记录也不同：' + ';'.join(other)
        credsets = []
        for r in rr:
            if r['origin'] == '当前选定':
                cc = registry[d, m]['configurations']
            elif r['origin'] == '既有Shehab五点扩展':
                cc = [js(f"results/rp1_shehab_parameter_extension_v2/p{r['parameter_value']}/r{i}/record.json") for i in range(3)]
            else:
                source = r['sources'].split(';')[0]
                record = js(source)
                cc = record['checks'] if r['origin'] == '既有参数上界' else next(t['checks'] for t in record['trials'] if float(t['value']) == float(r['parameter_value']))
            creds = {identity([c['key_hex'], c['payload_hex']]) for c in cc if c.get('key_hex') and c.get('payload_hex')}
            credsets.append(creds)
            parameter_points.append(dict(参数系列=sid, 数据集=r['dataset_name'], 方法=m, 参数名=pname, 参数值=r['parameter_value'],
                配置编号=r['config_id'], 来源批次=r['origin'], 已测成品数=r['repeat_count'], 凭据记录数=len(creds),
                无攻击结果=r['clean_status'], 无攻击BER均值=r['clean_BER_mean'], 无攻击BER最大=r['clean_BER_max'],
                输入总NRMSE=r['total_NRMSE_input'], 模型评分状态=r['ML_status'], 模型指标=r['ML_metric'],
                模型变化均值=r['ML_change_mean'], 模型变化最小=r['ML_change_min'], 模型变化最大=r['ML_change_max'],
                科学评分状态=r['science_status'], 科学总影响=sci_text(r), 同配置攻击条件数=len(aindex[r['config_id']]),
                其他参数核对=control, 限制=r['limitations'], 完整参数JSON=r['parameters_json'], 来源=r['sources']))
        cred_union = set().union(*credsets)
        credentials = '同3组密钥/消息；失败点允许只执行其中一部分' if len(cred_union) == 3 and all(credsets) else '凭据不全或不一致，不能视为完全配对'
        successes = [r for r in rr if r['clean_status'] == '3份消息完整恢复']
        failed = [r for r in rr if r['clean_status'] == '已测含恢复失败']
        # Summarize science only for identical metric+unit, preserving missing points.
        smetrics = defaultdict(list)
        for r in rr:
            for s in science(r):
                smetrics[s['metric'], s.get('unit', '未登记单位')].append((r['parameter_value'], s['mean']))
        sciences = '；'.join(label + '(' + unit + '):' + direction([v for _, v in vals]) + f'，{len(vals)}/{len(rr)}点，' + ' → '.join(f'{p}:{f(v)}' for p, v in vals) for (label, unit), vals in sorted(smetrics.items()))
        conds = defaultdict(list)
        for r in rr:
            for a in aindex[r['config_id']]:
                conds[a['attack'], a['level_percent']].append((r, a))
        for (attack, level), ra in sorted(conds.items()):
            vals = [float(a['BER_mean']) for _, a in ra if number(a['BER_mean']) is not None]
            param_attack.append(dict(参数系列=sid, 数据集=rr[0]['dataset_name'], 方法=m, 参数名=pname, 攻击=attack,
                强度百分比=level, 已有参数点数=len(ra), 系列总点数=len(rr), BER随参数增大=direction(vals),
                逐点BER=' → '.join(f"{r['parameter_value']}:{f(a['BER_mean'])}" for r, a in ra),
                解码异常总数=sum(int(a['decoder_failures']) for _, a in ra),
                配置编号=';'.join(r['config_id'] for r, _ in ra), 解读='BER为有定义结果的均值；解码异常另列，不能当作恢复成功'))
        parameter_table.append(dict(数据集=rr[0]['dataset_name'], 方法=m, 参数名=pname, 参数系列=sid,
            参数点数=len(rr), 已测参数值=';'.join(r['parameter_value'] for r in rr),
            完整恢复点数=len(successes), 恢复失败点数=len(failed),
            完整恢复参数=';'.join(r['parameter_value'] for r in successes) or '无',
            恢复失败参数=';'.join(r['parameter_value'] for r in failed) or '无已登记失败点',
            失败点已测成品数=';'.join(r['parameter_value'] + ':' + r['repeat_count'] for r in failed) or '不适用',
            输入形状=rr[0]['input_shape'], 输入哈希=rr[0]['input_sha256'], 消息位数=rr[0]['message_bits'], 导出策略=rr[0]['export_policy'],
            其他参数核对=control, 参数实现中的变化路径=';'.join(changed) or '只有1点/参数快照未显示变化', 凭据核对=credentials,
            数值失真随参数增大=trend(rr, 'total_NRMSE_input'),
            模型指标=unique(rr, 'ML_metric'), 模型损失随参数增大=trend(rr, 'ML_change_mean'),
            科学指标随参数增大=sciences or '无同系列科学评分',
            有攻击参数点数=sum(bool(aindex[r['config_id']]) for r in rr),
            攻击结果='见参数攻击变化.csv，按攻击与强度分别列出' if conds else '没有同配置攻击结果',
            缺项='；'.join(f"p={r['parameter_value']}: ML={r['ML_status']}, 科学={r['science_status']}, 攻击={r['attack_status']}" for r in rr),
            解释边界='已有搜索点的描述，不是独立验证或连续区间保证；用途只在已评分点上判断；失败点可能提前停止',
            配置编号=';'.join(r['config_id'] for r in rr)))
        low = next((r for r in rr if r['origin'] == '当前选定'), None)
        high = next((r for r in rr if r['origin'] == '既有参数上界'), None)
        if low and high:
            lv, hv = number(low['ML_change_mean']), number(high['ML_change_mean'])
            nl, nh = number(low['total_NRMSE_input']), number(high['total_NRMSE_input'])
            endpoint_table.append(dict(参数系列=sid, 数据集=low['dataset_name'], 方法=m, 参数名=pname,
                当前参数=low['parameter_value'], 上界参数=high['parameter_value'],
                当前总NRMSE=nl, 上界总NRMSE=nh,
                降参数后的失真变化=('下降' if nl < nh - 1e-12 else '上升' if nl > nh + 1e-12 else '数值持平') if nl is not None and nh is not None else '缺对应评分',
                模型指标=low['ML_metric'], 当前模型损失=lv, 上界模型损失=hv,
                降参数后的模型损失变化=('下降' if lv < hv - 1e-12 else '上升' if lv > hv + 1e-12 else '数值持平') if lv is not None and hv is not None else '缺对应评分',
                降参数后模型分数偏离原值的幅度=('减小' if abs(lv) < abs(hv) - 1e-12 else '增大' if abs(lv) > abs(hv) + 1e-12 else '数值持平') if lv is not None and hv is not None else '缺对应评分',
                当前配置编号=low['config_id'], 上界配置编号=high['config_id'], 其他参数核对=control, 凭据核对=credentials,
                解读='描述既有选定点与原成功上界；不是未经筛选的独立验证。损失为负仅表示本次分数提高'))

    files = [('方法适用范围表.csv', method_table), ('方法适用范围_逐数据集.csv', pair_table),
             ('保护效果与用途影响对照表.csv', comparison), ('输入条件分组.csv', group_table),
             ('各数据集用途分布.csv', dataset_table), ('科学指标分布.csv', science_table),
             ('参数变化结果表.csv', parameter_table), ('参数逐点结果.csv', parameter_points),
             ('参数两端点对照.csv', endpoint_table), ('参数攻击变化.csv', param_attack),
             ('汇总字段更正.csv', corrections), ('零水印既有诊断.csv', diagnostics), ('专项核验逐记录.csv', special_records)]
    for name, rr in files:
        write(name, rr)
    checked('master_config_ids_unique', len(byid) == len(rows))
    checked('all_1334_rows_preserved', {r['配置编号'] for r in comparison} == set(byid) and len(comparison) == 1334)
    checked('880_pairs_preserved', len(pair_table) == 880)
    checked('40_methods_22_each', len(method_table) == 40 and all(r['登记数据集数'] == 22 for r in method_table))
    checked('192_failures_retained', sum(r['恢复失败参数点'] for r in pair_table) == 192)
    checked('all_parameter_points_retained', {r['配置编号'] for r in parameter_points} == {r['config_id'] for r in rows if r['parameter']})
    checked('each_parameter_point_once', len(parameter_points) == len({r['配置编号'] for r in parameter_points}))
    checked('all_parameter_controls_checked', all(r['其他参数核对'] == '其他参数记录一致' for r in parameter_table))
    checked('all_parameter_credentials_checked', all(r['凭据核对'].startswith('同3组') for r in parameter_table))
    checked('all_attacks_retained', sum(r['攻击条件数'] for r in comparison) == len(attacks) == 641)
    checked('attack_observations_preserved', sum(int(r['攻击观察数']) for r in comparison) == 56430)
    checked('decoder_failures_preserved', sum(int(r['解码异常数']) for r in comparison) == 180)
    checked('unsupported_points_preserved', sum(int(r['未执行攻击点数']) for r in comparison) == 7200)
    for r in rows:
        for a in aindex[r['config_id']]:
            checked('BER_range_' + r['config_id'] + a['attack'] + a['level_percent'],
                    number(a['BER_mean']) is None or float(a['BER_min']) - 1e-12 <= float(a['BER_mean']) <= float(a['BER_max']) + 1e-12)
    publish(rows, current, attacks, method_table, pair_table, comparison, dataset_table,
            science_table, parameter_table, parameter_points, endpoint_table, param_attack, group_table, history, corrections, diagnostics, special_records)
    (OUT / 'source_manifest.json').write_text(json.dumps(SOURCES, ensure_ascii=False, indent=2) + '\n')
    checked('source_files_unchanged', all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in SOURCES.items()))
    (OUT / 'verification.json').write_text(json.dumps(dict(status='ANALYZED', checks=CHECKS,
        new_experiments=0, inference=0, training=0, ranking_computed=False), ensure_ascii=False, indent=2) + '\n')
    print(pack({'tables': {name: len(rr) for name, rr in files}, 'checks': len(CHECKS)}))


def publish(rows, current, attacks, methods, pairs, comparison, datasets, sciences, params, points, endpoints, patk, groups, history, corrections, diagnostics, special_records):
    # Kept separate from analysis so publication never invokes historical experiments.
    # Narrative maintained separately to preserve reviewed wording; v2 tables include OISST.
    sheets = [('阅读说明', [dict(项目=k, 说明=v) for k, v in [
        ('范围', '完整保留总表1334行；40方法×22数据集的880个登记组合；当前与历史参数分开标记。'),
        ('先看三张主表', '方法适用范围表、保护用途对照表、参数变化结果表；其余工作表用于追溯和核查。'),
        ('单位', 'BER是0～1比例；宏F1下降是百分点；RMSE增长是百分数；科学指标保留原单位。'),
        ('总影响', '原始数据到最终水印成品，包含必要量化；不拆分或新增转换影响实验。'),
        ('缺项', '数字空白配合状态阅读；未测/不适用/剔除/恢复失败/编码退化不能互换，更不是零。'),
        ('比较边界', '同输入条件组只是候选并列表；预算、字段、辅助信息和用途评分范围仍须核对。'),
        ('重复与选择', '三组密钥/消息不是三个数据集；当前配置经过成功筛选，不计算总体成功率或综合排名。'),
        ('参数', '包含全部584个有命名控制参数的点；单点或两点不能称为充分参数曲线。'),
        ('其他历史批次', '不同输入、协议的独立验证保留为历史证据索引，失败不覆盖，不能拼接当前配置。'),
        ('工作性质', '仅重新汇总既有CSV/JSON；没有嵌入、攻击、训练或推理。')]]),
        ('方法适用范围表', methods), ('保护用途对照表', comparison), ('参数变化结果表', params),
        ('适用范围逐数据集', pairs), ('各数据集用途分布', datasets), ('科学指标分布', sciences),
        ('参数逐点结果', points), ('参数两端点对照', endpoints), ('参数攻击变化', patk),
        ('输入条件分组', groups), ('全部攻击明细', attacks), ('零水印既有诊断', diagnostics),
        ('专项核验逐记录', special_records), ('汇总字段更正', corrections), ('其他历史批次', history)]
    make_workbook(sheets)


def make_workbook(sheets):
    # Use the already validated OOXML layout from the prior deliverable; no dependency install.
    template = SRC / '保护与用途结果总表.xlsx'
    with zipfile.ZipFile(template) as z:
        styles = z.read('xl/styles.xml')
    SOURCES[str(template.relative_to(ROOT))] = hashlib.sha256(template.read_bytes()).hexdigest()
    def col(n):
        s = ''
        while n:
            n, r = divmod(n - 1, 26)
            s = chr(65 + r) + s
        return s
    long_cells = {}
    def cell(v, address, style, sheet_name):
        if v in ('', None):
            return f'<c r="{address}" s="{style}"/>'
        t = str(v)
        checked_length = len(t) <= 32767
        if not checked_length:
            ref = sheet_name + '!' + address
            long_cells[ref] = t
            t = f'完整参数/长文本共{len(t)}字符，超过Excel单元格上限。全文见本目录“长文本原文.json”的“{ref}”；CSV中也完整保留。'
        if len(t) < 40 and re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?', t) and number(t) is not None:
            return f'<c r="{address}" s="{style}"><v>{t}</v></c>'
        return f'<c r="{address}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{html.escape(t)}</t></is></c>'
    def sheet(rr, sheet_name):
        fields = list(rr[0]); end = f'{col(len(fields))}{len(rr) + 1}'
        body = []
        for i, r in enumerate([dict(zip(fields, fields))] + rr, 1):
            body.append(f'<row r="{i}" ht="{34 if i == 1 else 55}" customHeight="1">' + ''.join(
                cell(r.get(k, ''), f'{col(j)}{i}', 1 if i == 1 else 0, sheet_name) for j, k in enumerate(fields, 1)) + '</row>')
        return '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><dimension ref="A1:' + end + '"/><sheetViews><sheetView workbookViewId="0"><pane xSplit="2" ySplit="1" topLeftCell="C2" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><cols>' + ''.join(f'<col min="{j}" max="{j}" width="{24 if len(k) < 12 else 36}" customWidth="1"/>' for j, k in enumerate(fields, 1)) + '</cols><sheetData>' + ''.join(body) + '</sheetData><autoFilter ref="A1:' + end + '"/></worksheet>'
    dest = OUT / '三张系统分析表.xlsx'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>' + ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1, len(sheets) + 1)) + '</Types>')
        z.writestr('_rels/.rels', '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr('xl/workbook.xml', '<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>' + ''.join(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>' for i, (name, _) in enumerate(sheets, 1)) + '</sheets></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + ''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1)) + f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        z.writestr('xl/styles.xml', styles)
        for i, (sheet_name, rr) in enumerate(sheets, 1):
            z.writestr(f'xl/worksheets/sheet{i}.xml', sheet(rr, sheet_name))
    (OUT / '长文本原文.json').write_text(json.dumps(long_cells, ensure_ascii=False, indent=2) + '\n')
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(dest) as z:
        for name in z.namelist():
            ET.fromstring(z.read(name))
        for i, (_, rr) in enumerate(sheets, 1):
            root = ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            checked('xlsx_row_count_' + str(i), len(root.findall('s:sheetData/s:row', ns)) == len(rr) + 1)
            checked('xlsx_no_formulas_' + str(i), not root.findall('.//s:f', ns))


def write_report(rows, current, attacks, methods, pairs, datasets, sciences, params, endpoints, patk, groups, history, corrections, diagnostics):
    link = '../reports/rp1_systematic_analysis_v1/'
    point_by_id = {r['config_id']: r for r in rows}
    scoped = [g for g in groups if g['当前配置数']]
    independent_inputs = sum(g['当前配置数'] > 1 for g in scoped)
    message_methods = [r for r in methods if r['功能'] == '消息/指纹']
    all22 = [r['方法'] for r in message_methods if r['有完整恢复配置的数据集'] == 22]
    specials = [r for r in methods if r['功能'] != '消息/指纹']
    multi = [r for r in params if r['参数点数'] > 1]
    total_stats = Counter(r['降参数后的失真变化'] for r in endpoints)
    lower = [r for r in endpoints if r['降参数后的失真变化'] == '下降' and r['当前模型损失'] is not None and r['上界模型损失'] is not None]
    magnitudes = Counter(r['降参数后模型分数偏离原值的幅度'] for r in lower)
    worse_positive = [r for r in lower if r['当前模型损失'] > r['上界模型损失'] > 0]
    psummary = []
    for m in sorted({r['方法'] for r in params}):
        pp = [r for r in params if r['方法'] == m]
        def score_count(p, field):
            rr = [point_by_id[i] for i in p['配置编号'].split(';')]
            if field == 'science':
                return sum(bool(science(r)) for r in rr)
            return sum(number(r[field]) is not None for r in rr)
        psummary.append(dict(方法=m, 系列数=len(pp), 多参数系列=sum(p['参数点数'] > 1 for p in pp),
            参数点数=sum(p['参数点数'] for p in pp), 恢复失败点=sum(p['恢复失败点数'] for p in pp),
            至少两点模型评分=sum(score_count(p, 'ML_change_mean') >= 2 for p in pp),
            至少两点科学评分=sum(score_count(p, 'science') >= 2 for p in pp),
            至少两点攻击结果=sum(p['有攻击参数点数'] >= 2 for p in pp)))
    write('参数覆盖汇总.csv', psummary)
    # Neutral, reproducible finding ledger. IDs cover all contributing configurations,
    # not only whichever examples are selected for the readable report.
    findings = [
        dict(发现编号='F01', 观察=f'{len(message_methods)}项消息实现有529个当前完整恢复组合；其中{len(all22)}项在22个登记数据集均有成功配置。另有109项输入不兼容登记和192个搜索失败参数点。',
             证据文件='方法适用范围表.csv;方法适用范围_逐数据集.csv', 配置编号=';'.join(r['config_id'] for r in rows if r['function'] == '消息/指纹'),
             不能推出='不能将选定成功配置除以总配置数解释为独立验证成功率，也不能把参数失败扩展为方法整体不可用。'),
        dict(发现编号='F02', 观察='五项存在性接口在各自冻结协议下，正例全部通过的登记数据集分别为AK 22、B2Mark 2、PKF 1、TabularMark 0、MomentCorr 0。失败配置仍保留用途记录。',
             证据文件='方法适用范围表.csv;专项核验逐记录.csv', 配置编号=';'.join(r['config_id'] for r in rows if r['function'] == '存在性检测'),
             不能推出='各协议输入、阈值与负例家族不同，不是统一ROC-AUC排名，也不证明原论文算法普遍失效。'),
        dict(发现编号='F03', 观察='当前529个消息配置中457个有合格模型评分、298个有科学评分；只有Forest的22个当前配置有同配置攻击结果。',
             证据文件='各数据集用途分布.csv;保护效果与用途影响对照表.csv', 配置编号=';'.join(r['config_id'] for r in current),
             不能推出='其他数据集用途影响较小，不能据此认定攻击后仍能恢复；模型和科学覆盖重叠不能相加。'),
        dict(发现编号='F04', 观察=f'120组当前点/原成功上界对照中，总NRMSE下降{total_stats["下降"]}组、持平{total_stats["数值持平"]}组、缺一端评分{total_stats["缺对应评分"]}组。',
             证据文件='参数两端点对照.csv', 配置编号=';'.join(r[k] for r in endpoints for k in ['当前配置编号', '上界配置编号']),
             不能推出='参数点经过恢复条件筛选，不是随机参数样本；不能据此推断所有方法/参数单调，也不能宣称自动选参已验证。'),
        dict(发现编号='F05', 观察=f'上述总NRMSE下降且两端有模型评分的{len(lower)}组中，模型分数偏离原分数的幅度减小{magnitudes["减小"]}、持平{magnitudes["数值持平"]}、增大{magnitudes["增大"]}组。',
             证据文件='参数两端点对照.csv', 配置编号=';'.join(r[k] for r in lower for k in ['当前配置编号', '上界配置编号']),
             不能推出='只描述固定模型的已测分数变化，不声称统计显著或实际用途不合格；分数改善和分数保持不是同一件事。'),
        dict(发现编号='F06', 观察='Forest/Shehab五点中参数增大伴随删除、更新BER下降，但置零BER上升；SCPW在Wine Quality与HIGGS已有总NRMSE点中出现轻微非单调。',
             证据文件='参数变化结果表.csv;参数攻击变化.csv', 配置编号=';'.join(r['config_id'] for r in rows if (r['dataset'], r['method']) in [('D24', 'Shehab'), ('D08', 'SCPW'), ('D23', 'SCPW')]),
             不能推出='观察局限于已测输入和参数，不将微小数值差异描述为实用优势；机制原因没有在本轮验证。'),
    ]
    write('分析发现与证据.csv', findings)
    compact_methods = [dict(方法=r['方法'], 功能=r['功能'], 完整恢复数据集=r['有完整恢复配置的数据集'],
        正例全通过=r['正例全通过的数据集'], 正例含失败=r['正例含失败的数据集'], 不兼容=r['不兼容数据集数'],
        退化或缺项=r['编码退化数据集数'] + r['缺核验记录数据集数'], 搜索失败参数点=r['已有恢复失败参数点']) for r in methods]
    dsview = []
    for r in datasets:
        unit = 'F1下降/百分点' if r['模型指标'] == 'macro_f1_drop_pp' else 'RMSE增长/%' if r['模型指标'] == 'rmse_relative_increase_percent' else '无合格ML评分'
        dsview.append(dict(数据集=r['数据集'], 当前配置=r['当前完整恢复配置数'], 输入组=r['输入条件组数'],
            模型评分=r['模型评分配置数'], 模型变化范围=f"{f(r['模型变化最小'])}～{f(r['模型变化最大'])} ({unit})" if r['模型评分配置数'] else r['模型评分状态'],
            科学评分=r['科学评分配置数'], 同配置攻击=r['同配置攻击数']))
    nonmonotonic = [dict(数据集=p['数据集'], 方法=p['方法'], 已有总NRMSE点=p['数值失真随参数增大'], 失败参数=p['恢复失败参数'], 系列=p['参数系列'])
                    for p in params if p['数值失真随参数增大'].startswith('非单调')]
    counter_table = [dict(数据集=r['数据集'], 方法=r['方法'], 参数变化=f"{r['上界参数']}→{r['当前参数']}",
        总NRMSE变化=f"{f(r['上界总NRMSE'])}→{f(r['当前总NRMSE'])}",
        模型损失变化=f"{f(r['上界模型损失'])}→{f(r['当前模型损失'])}", 模型指标=r['模型指标'], 系列=r['参数系列']) for r in worse_positive]
    zero_bad = [dict(数据集=p['数据集'], 方法=p['方法'], 核验计数=f"{p['当前正例通过数']}/{p['当前正例核验数']}", 输入分组=p['专项输入分组'])
                for p in pairs if p['功能'] == '零水印' and p['当前登记结果'] == '原数据/正例核验含失败']
    ml_point_counts = Counter(sum(number(point_by_id[i]['ML_change_mean']) is not None for i in p['配置编号'].split(';')) for p in params)
    zero_mix = sum('含不同输入' in r['special_conditions'] for r in rows)
    doc = f'''# 现有结果的三张系统分析表

日期：2026-11-08。先分析完整范围，再判断哪些现象值得展示；本轮没有挑选案例来替代总体分析，没有新增嵌入、攻击、模型训练或推理，没有综合排名。

## 交付与阅读顺序

直接打开[三张系统分析表.xlsx]({link}三张系统分析表.xlsx)，优先查看前三张主表（“阅读说明”之后）：

| 分析表 | 一行表示什么 | 完整范围 |
|---|---|---|
| [方法适用范围表]({link}方法适用范围表.csv) | 一项已登记实现 | 40行；附880个数据集—方法组合 |
| [保护效果与用途影响对照表]({link}保护效果与用途影响对照表.csv) | 总表中的一个配置或明确标记的登记汇总行 | 1334行全部保留；失败、缺项、不适用、模型剔除分别标记 |
| [参数变化结果表]({link}参数变化结果表.csv) | 同一数据集、方法、控制参数、输入、消息量及导出条件的一组已有点 | 130组、584个参数点；126组多点、4组仅单点 |

每行可以用配置编号追溯原总表与来源文件。Excel有筛选、冻结表头和前两列；少数完整参数超过单元格32767字符上限，保存在同目录[长文本原文.json]({link}长文本原文.json)以及未截断CSV中，Excel给出定位。

### 本轮发现并处理的汇总问题

回查专项原始记录后，更正了**{len({r['配置编号'] for r in corrections})}个登记项、{len(corrections)}个字段**。旧汇总漏识别了`self`、`self_accepted`及部分错误凭据计数；有的原数据核验被误标为缺项。[更正前后对照]({link}汇总字段更正.csv)完整保留原值、复核值和来源。没有新增观测，旧总表文件未覆盖；本轮专项核验请以复核后的表及逐记录证据为准。

另有**{zero_mix}个零水印登记项含不同显式输入哈希**。其中CuiXu在Wine Quality、Beijing Air、Superconductivity、CAMELS-US各含n=512与n=64两种规模：n=512原数据核验0/3，n=64为3/3且三份输入哈希不同。不能把3/6当作同一输入的成功率，更不能只保留3/3而删除失败规模。主表标明汇总身份，实际输入、规模、重复及接受结果见[专项核验逐记录]({link}专项核验逐记录.csv)。因此，旧总表“每行都是单一配置”的说法对这些专项登记汇总行不成立。

## 一、方法适用范围

这里的“适用”分开回答两件事：是否有符合实现要求的输入，以及已有配置能否完成其登记功能。消息恢复、存在性检测和零水印核验不混用BER。

{md(compact_methods)}
所有“数据集”计数分母均为22个登记数据集。“完整恢复”只用于消息型；“正例全通过”只统计对应专项记录，尚未同时保证错误凭据与其他内容拒绝。表中0也不能理解为该功能测得零误差。具体失败、输入条件和参数见[880组合明细]({link}方法适用范围_逐数据集.csv)。

**观察一：数据覆盖与参数失败需要同时报告。** {len(message_methods)}项消息实现有529个当前完整恢复组合，其中{len(all22)}项在22个登记数据集均找到成功配置；另外109个组合受当前输入/实现条件限制。这里包含搜索和适配后的结果，不能作为独立验证成功率。192个参数搜索失败点仍在表中，它们与“该方法已有成功配置”可以同时成立。

**观察二：功能专项存在实测失败，不能只按低失真推荐。** 存在性接口中，AK在22个登记数据集的正例均通过；B2Mark、PKF分别只有2、1个数据集的全部正例通过；TabularMark、MomentCorr没有全部正例通过的数据集。这些是各自冻结协议下的当前实现结果，输入与阈值并未统一，不能据此给原论文算法排名。负例计数与原始状态也完整保留。

零水印的失败记录如下；其中混合输入项必须展开解释：

{md(zero_bad)}
BC2009在DEM的编码退化即使原数据接受，也不能计为有效核验；另外7个登记项没有可用成品记录。零水印原记录中还保存了{len(diagnostics)}条自检、不同内容、错误凭据及操作诊断，已另存[零水印既有诊断]({link}零水印既有诊断.csv)。它们条件不统一，不能替代完整的分强度鲁棒性曲线；来源核验型与脆弱完整性型也不能按“接受越多越好”排序。

## 二、保护效果与用途影响

主对照表完整保留1334行。下面只把**529个当前完整恢复消息配置**按数据集概括；历史参数、失败配置和专项功能仍在主表中，不与该分母混合。

{md(dsview)}
模型变化范围是该数据集已有配置的描述，不是等预算排名。宏F1采用百分点、回归RMSE采用相对增长百分数，不跨这两种指标求平均。负变化表示本次模型分数改善，不能宣称水印提高了模型能力。全部科学指标按数据集与单位分别列在[科学指标分布]({link}科学指标分布.csv)，没有把速度、坡度、事件变化等压成一个分数。

**观察三：当前用途证据较广，同配置攻击证据集中于Forest。** 当前配置有457项合格模型评分、298项科学评分，两者重叠。22个数据集上共{len(scoped)}个当前输入条件组，其中{independent_inputs}组有多个当前候选；同一数据集可能使用不同输入形状、字段与消息量，不能直接视为统一比较。组内也只固定了输入身份、消息量和导出条件，未保证等失真预算或等辅助信息。完整字段及分组见[输入条件分组]({link}输入条件分组.csv)。

同配置攻击包含Forest的22个当前配置，以及上界/中间参数点，合计28个配置、620个攻击—强度条件、55800条已有观察。180次解码异常与7200个不支持而未执行的计划点单列。**其他数据集的用途结果不能接上Forest的BER后宣称同时满足用途和抗攻击要求。** 这只是证据边界，不等于要求把全部空格补齐。

Shuttle继续采用ExtraTrees；Gas的现有不合格模型继续排除，科学结果保留。数值指标与任务指标均使用原始数据到最终成品的总影响，包含必要量化；输入统计与完整验证集评分范围分别保留，不宣称它们是同一局部评分范围。

## 三、参数变化

已保存参数系列的覆盖如下；只统计现有命名控制参数，不把跨方法或不同输入当作参数曲线。

{md(psummary)}
所有系列已核对输入分组、消息长度、导出条件和参数快照；其他参数记录一致。Ontology的`rotation_bound_ticks`实际由`b/budget_ticks`实现，按原控制代码识别，而非误判为额外实验因素。原始记录中的密钥/消息身份也核对为同三组；失败点允许只执行其子集。核对不等于重新复现实验。

130组中，**{ml_point_counts[2]}组只有两点模型评分、{ml_point_counts[1]}组仅一点、{ml_point_counts[0]}组没有，只有{ml_point_counts[5]}组有五点**。因此参数点多不等于用途曲线完整；成功搜索点的科学评分缺项也逐点列出。所有点，包括192个恢复失败点，见[参数逐点结果]({link}参数逐点结果.csv)。

**观察四：降低参数通常降低已有总失真，但现有数据不能保证用途变化同步减小。** 在120组“当前选定点—原成功上界”对照中，总NRMSE下降{total_stats['下降']}组、持平{total_stats['数值持平']}组，另{total_stats['缺对应评分']}组有一端总NRMSE缺项；没有丢掉这{total_stats['缺对应评分']}组。在其中失真下降且两端模型评分齐全的{len(lower)}组里，模型分数偏离原分数的幅度减小{magnitudes['减小']}组、持平{magnitudes['数值持平']}组、增大{magnitudes['增大']}组。

这里用的是同一系列内的变化方向，没有跨数据集平均不同单位，也没有显著性结论。完整120组、计数分母与配置编号见[两端点对照]({link}参数两端点对照.csv)。这些点经过无攻击恢复筛选，不是随机抽样的参数，也不是新输入独立验证。

为避免把“正向收益变小”误写成“用途受损”，下面进一步列出**两端模型损失都大于0、降低失真后损失反而增大**的全部{len(worse_positive)}组，而不只选一个例子：

{md(counter_table)}
绝对数值有的很小，尚无实际用途容差，不据此认定不可用。它们用于限定参数建议：应同时查看具体任务结果，而不能仅按数值失真决定参数。该分析给出了发生范围和幅度，不把“不同指标可能不同”单独包装成研究贡献。

**观察五：部分现象需要保留例外。** SCPW在以下两组已有总NRMSE点上不是单调变化；其中上界缺失数值评分、低参数恢复失败也都保留：

{md(nonmonotonic)}
这些反向差异较小，只报告实测值，未验证机制原因。另一方面，Forest/Shehab从0.25增至0.5，50%删除BER从10.2604%降至3.1771%、更新BER从48.6979%降至32.3090%，置零BER却从72.2396%升至86.9792%；F1下降由0.0218434增至0.595577个百分点。它支持“该输入上调参收益取决于攻击类型”的限定描述。所有攻击类型、强度和参数点见[参数攻击变化]({link}参数攻击变化.csv)，未只留下有利攻击。

## 这些分析目前能支持什么

已经可以描述：当前实现的输入适用范围和失败边界；具体配置的保护与用途结果；若干方法在已测参数区间内的收益、代价及反例。**仍不能声称形成了适用于任意数值数据的选择规则，也不能声称这些经验发现已在独立输入上普遍验证。**

代表案例应从上述完整范围中挑选，并同时标出其属于常见表现还是例外。例如Shehab可以解释攻击类型依赖，但不能代表全部方法的参数规律。本轮没有设置应用合格门槛，也没有按结果倒推门槛来选冠军。

分析发现及全部支撑配置见[发现—证据清单]({link}分析发现与证据.csv)。其他独立输入/历史协议结果仍保留[原索引](../reports/rp1_protection_utility_master_v1/separate_historical_batches.csv)，其中的失败不能被当前成功集合覆盖；因其输入、参数或评分基线不同，本轮不拼入当前统计。

## 可追溯性与核查

Material Passport：项目既有实验结果；本轮为描述性分析，非独立复现。Verification Status：**ANALYZED**。AI辅助生成汇总与解释，数值来自已保存记录；没有新实验、模型推理或综合排名。

- [生成脚本](../scripts/rp1/analyze_results_systematically_v1.py)：可重新生成所有表格与本文。
- [来源SHA-256快照]({link}source_manifest.json)、[核查记录]({link}verification.json)：检查行覆盖、失败保留、参数控制、凭据一致、攻击计数、工作簿结构及来源未被修改。
- 只有条件组内的配置可以进一步核对比较条件；分组相同不等于各项预算或接收信息相同。
- 总NRMSE按各字段训练标准差标准化，非原单位RMSE；它是原始到最终的总影响。
- 三组凭据与多攻击位置不是独立数据集；未计算p值、置信区间或跨方法综合排名。

### 统计解释检查（11/11）

| 项目 | 本轮处理 |
|---|---|
| 分组与总体方向混淆 | 按数据集、输入、指标和参数系列分开；不拟合跨组总趋势 |
| 由总体推个体 | 不把配置计数解释为任意新数据的成功概率 |
| 选择偏差 | 当前成功配置和搜索历史分别标记；不估计无偏成功率 |
| 条件选择造成的偏差 | 恢复成功筛选后的结果不作总体因果关系 |
| 忽略误报条件 | 正例和负例分别保留；不把BER=0当成身份可靠 |
| 回归均值 | 模型小幅变好不解释为水印提高能力 |
| 只保留成功结果 | 192失败点、109不兼容、零水印退化与核验失败均保留 |
| 只报告有利指标 | 全参数、全部攻击条件和科学指标汇总一起交付 |
| 事后选择分析路径 | 本轮为探索性描述，阈值不倒推；来源、脚本与分母公开 |
| 相关当因果 | 参数控制核查只支持该输入的比较，不宣称跨域机制因果 |
| 反向因果 | 不以观察相关性推断数据性质导致方法优劣 |
'''
    (ROOT / 'docs/RP1_Systematic_Results_Analysis.md').write_text(doc)
    (OUT / 'README.md').write_text('# 三张系统分析表\n\n[阅读分析说明](../../docs/RP1_Systematic_Results_Analysis.md) · [Excel工作簿](三张系统分析表.xlsx)\n\n' +
        '\n'.join(f'- [{n}]({n})' for n in ['方法适用范围表.csv', '保护效果与用途影响对照表.csv', '参数变化结果表.csv',
            '方法适用范围_逐数据集.csv', '参数逐点结果.csv', '参数两端点对照.csv', '参数攻击变化.csv',
            '各数据集用途分布.csv', '科学指标分布.csv', '输入条件分组.csv', '汇总字段更正.csv', '专项核验逐记录.csv',
            '零水印既有诊断.csv', '分析发现与证据.csv', 'verification.json']) + '\n')


if __name__ == '__main__':
    main()
