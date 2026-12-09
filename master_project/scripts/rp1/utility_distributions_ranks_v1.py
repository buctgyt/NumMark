#!/usr/bin/env python3
"""Describe saved RP1 utility results; no embedding, inference, or training.

Run with the project's plotting environment. All rankings are conditional on
registered comparison groups, not claims of significance or universal utility.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rp1_utility_rank_mpl')
import csv
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_utility_distributions_ranks_v1'
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = {}
FIGURES = []
CHECKS = []

def read_csv(relative):
    path = ROOT / relative
    SOURCES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def read_json(relative):
    path = ROOT / relative
    SOURCES[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())

def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def short(m):
    return (m.replace('-numeric-adapted', '').replace('-relational-adapted', '-relational')
            .replace('-cluster-adapted', '-cluster').replace('-adapted', ''))

def fmt(v):
    if v is None or v == '': return '—'
    v = float(v)
    if v == 0: return '0'
    return f'{v:.3g}'

def ranks(values):
    """Exact numeric ties receive midranks; no utility-tolerance threshold."""
    values = np.asarray(values, dtype=float)
    return np.array([1 + np.sum(values < v) + (np.sum(values == v) - 1) / 2 for v in values])

def positions(values):
    """Use competition positions for readable final tables: tied first = 1."""
    values = np.asarray(values, dtype=float)
    return np.array([1 + np.sum(values < v) for v in values])

for weight in ['Regular', 'Bold']:
    font_manager.fontManager.addfont(str(ROOT / f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf'))
plt.rcParams.update({'font.family': 'Noto Sans SC', 'font.size': 10,
                     'axes.unicode_minus': False, 'pdf.fonttype': 42,
                     'svg.fonttype': 'path', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'bold'})

TASKS = read_csv('reports/rp1_selection_tables_v3/user_results.csv')
SCIENCE = read_csv('reports/rp1_experiment2_defined_results_v1/summaries.csv')
LOOKUP = {(r['dataset'], r['method']): r for r in TASKS}
assert len(LOOKUP) == len(TASKS) == 639
NAMES = {r['dataset']: r['dataset_name'] for r in TASKS}
GROUPS = {
    'G1': ['QIM', 'Sion', 'WATERMILL', 'NSHGW', 'SDHSW', 'Farfoura-PEE', 'GAHSW', 'SCPW', 'HGW'],
    'G2': ['Zhang2011-numeric-adapted', 'ATBaM-adapted', 'Gort2017-adapted',
           'Hu2009-numeric-adapted', 'Zhou2007-BCH-core-adapted',
           'Sardroudi2010-adapted', 'DCT2010-relational-adapted'],
    'G3': ['AK', 'B2Mark', 'PKF'],
    'G4': ['RCV', 'Dataset-DWT'],
}
GROUP_NAMES = {'G1': '64位消息组 A', 'G2': '64位消息组 B',
               'G3': '原生分数接口组', 'G4': 'RCV／Dataset-DWT组'}
MEMBERSHIP = {m: g for g, ms in GROUPS.items() for m in ms}
FAMILIES = {
    'classification': {'metrics': ['macro_f1'], 'label': '分类', 'unit': 'Macro-F1 下降（百分点）'},
    'regression': {'metrics': ['rmse', 'rmse_K', 'rmse_Wh'], 'label': '回归／预测／固定重建', 'unit': 'RMSE 相对增加（%）'},
}

# Validate saved metric direction and repeat aggregation before making figures.
ML = []
for row in TASKS:
    family = next((k for k, f in FAMILIES.items() if row['task_metric'] in f['metrics']), None)
    if family is None: continue
    r = dict(row)
    loss = np.asarray(json.loads(r['loss_values']), dtype=float)
    before = np.asarray(json.loads(r['represented_task']), dtype=float)
    after = np.asarray(json.loads(r['watermarked_task']), dtype=float)
    assert len(loss) == len(before) == len(after) > 0
    if family == 'regression': assert np.all(before > 0)
    expected = 100 * (before - after) if family == 'classification' else 100 * (after - before) / before
    assert np.allclose(expected, loss, rtol=1e-8, atol=1e-9), (r['dataset'], r['method'])
    assert np.isclose(loss.mean(), float(r['loss_mean']), rtol=1e-8, atol=1e-10)
    assert np.isclose(loss.min(), float(r['loss_min'])) and np.isclose(loss.max(), float(r['loss_max']))
    if r['ber_mean']:
        assert 0 <= float(r['ber_min']) <= float(r['ber_mean']) <= float(r['ber_max']) <= 1
    r.update(family=family, ranking_group=MEMBERSHIP.get(r['method'], 'unranked'),
             degradation_mean=float(np.maximum(loss, 0).mean()),
             improvement_mean=float(np.maximum(-loss, 0).mean()),
             absolute_change_mean=float(np.abs(loss).mean()),
             ranking_formula='mean_repeat(max(0, signed_task_loss))',
             recovery_display='nonzero_ber' if r['ber_max'] and float(r['ber_max']) > 0 else 'zero_ber' if r['ber_max'] else 'native_score_only')
    ML.append(r)
assert Counter(r['family'] for r in ML) == {'classification': 284, 'regression': 295}
write_csv('all_task_values', ML)
ML_LOOKUP = {(r['dataset'], r['method']): r for r in ML}

# Select cohorts solely by already registered conditions, never utility outcomes.
CONDITIONS, RANK_DETAILS, RANK_TABLES, COVERAGE = [], [], {}, []
for family, info in FAMILIES.items():
    family_rows = [r for r in ML if r['family'] == family]
    tables = []
    for group, methods in GROUPS.items():
        datasets = sorted(set.intersection(*[{r['dataset'] for r in family_rows if r['method'] == m} for m in methods]))
        assert datasets
        for d in datasets:
            rr = [ML_LOOKUP[d, m] for m in methods]
            assert len({r['conditions'] for r in rr}) == 1, (group, d)
            assert len({r['function'] for r in rr}) == 1
            assert len({r['reference_access'] for r in rr}) == 1
            assert len({r['information_bits'] for r in rr}) == 1
            assert all(np.allclose(json.loads(r['represented_task']), json.loads(rr[0]['represented_task']), rtol=0, atol=1e-12) for r in rr)
            CONDITIONS.append({'family': family, 'group': group, 'dataset': d,
                               'registered_group': rr[0]['display_group'],
                               'methods': json.dumps(methods), 'conditions': rr[0]['conditions'],
                               'message_distribution': json.dumps(sorted({r['message_distribution'] for r in rr})),
                               'remaining_differences': 'actual modifications, encoding/redundancy, payload content, auxiliary bytes, method-specific parameters'})
        matrix = np.array([[ML_LOOKUP[d, m]['degradation_mean'] for m in methods] for d in datasets])
        signed = np.array([[float(ML_LOOKUP[d, m]['loss_mean']) for m in methods] for d in datasets])
        per_dataset_rank = np.array([ranks(v) for v in matrix])
        signed_ranks = np.array([ranks(v) for v in signed])
        assert np.allclose(per_dataset_rank.sum(axis=1), len(methods) * (len(methods) + 1) / 2)
        average = per_dataset_rank.mean(axis=0)
        final_positions = positions(average)
        loo_averages = np.array([np.delete(per_dataset_rank, i, axis=0).mean(axis=0) for i in range(len(datasets))])
        loo_positions = np.array([positions(v) for v in loo_averages])
        for i, d in enumerate(datasets):
            for j, m in enumerate(methods):
                r = ML_LOOKUP[d, m]
                RANK_DETAILS.append({'family': family, 'group': group, 'dataset': d, 'method': m,
                                     'degradation_mean': r['degradation_mean'], 'signed_loss_mean': float(r['loss_mean']),
                                     'rank': per_dataset_rank[i, j], 'signed_rank_sensitivity': signed_ranks[i, j],
                                     'registered_group': r['display_group']})
        for j, m in enumerate(methods):
            rr = [ML_LOOKUP[d, m] for d in datasets]
            worst = max(rr, key=lambda x: x['degradation_mean'])
            bert = [100 * float(r['ber_mean']) for r in rr if r['ber_mean']]
            tables.append({'family': family, 'group': group, 'group_name': GROUP_NAMES[group], 'method': m,
                           'dataset_count': len(datasets), 'datasets': json.dumps(datasets), 'position': float(final_positions[j]),
                           'average_rank': float(average[j]), 'signed_average_rank_sensitivity': float(signed_ranks[:, j].mean()),
                           'mean_degradation': float(matrix[:, j].mean()),
                           'median_degradation': float(np.median(matrix[:, j])),
                           'mean_improvement': float(np.mean([r['improvement_mean'] for r in rr])),
                           'max_degradation': worst['degradation_mean'],
                           'max_degradation_dataset': worst['dataset'] if worst['degradation_mean'] > 0 else '',
                           'exact_zero_mean_percent': 100 * sum(float(r['loss_mean']) == 0 for r in rr) / len(rr),
                           'ber_mean_percent': float(np.mean(bert)) if bert else '',
                           'ber_max_percent': max(100 * float(r['ber_max']) for r in rr) if bert else '',
                           'native_score_means': json.dumps({r['dataset']: r['score_mean'] for r in rr}) if not bert else '',
                           'any_nonzero_ber': any(r['recovery_display'] == 'nonzero_ber' for r in rr),
                           'loo_average_rank_min': float(loo_averages[:, j].min()), 'loo_average_rank_max': float(loo_averages[:, j].max()),
                           'loo_position_min': float(loo_positions[:, j].min()), 'loo_position_max': float(loo_positions[:, j].max()),
                           'unit': info['unit'],
                           'all_methods_tied_datasets': int(sum(np.ptp(v) == 0 for v in matrix)),
                           'ranking_scope': 'descriptive use-only ranking; recovery failures retained; no significance/usability claim'})
    tables.sort(key=lambda r: (r['group'], r['average_rank'], r['method']))
    RANK_TABLES[family] = tables
    write_csv(f'{family}_ranking', tables)
    for m in sorted({r['method'] for r in family_rows}):
        rr = [r for r in family_rows if r['method'] == m]
        group = MEMBERSHIP.get(m)
        COVERAGE.append({'family': family, 'method': m, 'plotted_dataset_count': len(rr),
                         'datasets': json.dumps([r['dataset'] for r in rr]), 'ranking_group': group or '',
                         'reason': 'same registered conditions within this cohort; ranking conditional' if group else
                         'not included in a multi-method cohort with identical conditions over the same dataset set; retained in distribution and source table',
                         'functions': json.dumps(sorted({r['function'] for r in rr})),
                         'information_bits': json.dumps(sorted({r['information_bits'] for r in rr})),
                         'reference_access': json.dumps(sorted({r['reference_access'] for r in rr})),
                         'conditions_by_dataset': json.dumps({r['dataset']: r['conditions'] for r in rr})})
write_csv('comparison_groups', CONDITIONS)
write_csv('per_dataset_ranks', RANK_DETAILS)
write_csv('ranking_coverage', COVERAGE)
assert len(RANK_DETAILS) == 400
CHECKS.append({'check': 'all ML metric formulas, 400 ranked configuration conditions, rank sums, complete cohorts', 'result': 'passed'})

BOOK = PdfPages(OUT / 'figures.pdf')
def save(fig, stem, title, note):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'{stem}.{ext}', dpi=180, bbox_inches='tight', facecolor='white')
    BOOK.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    FIGURES.append({'stem': stem, 'title': title, 'note': note})
    print('FIGURE', stem, flush=True)

def order_methods(rows):
    present = {r['method'] for r in rows}
    ordered = [m for ms in GROUPS.values() for m in sorted(ms) if m in present]
    return ordered + sorted(present - set(ordered))

# All 579 configurations plotted. Zoom is display-only and retains the full panel.
DISTRIBUTION_STATS = []
for family, info in FAMILIES.items():
    rr = [r for r in ML if r['family'] == family]
    methods = order_methods(rr)
    ds = sorted({r['dataset'] for r in rr})
    values = np.array([float(r['loss_mean']) for r in rr])
    q90 = float(np.quantile(np.abs(values), .9))
    zoom = max(q90 * 1.12, 1e-10)
    colors = dict(zip(ds, plt.get_cmap('tab10').colors))
    fig, axes = plt.subplots(1, 2, figsize=(18, max(10, .37 * len(methods) + 3.2)), sharey=True)
    allmin, allmax = min(0, values.min()), max(0, values.max())
    width = max(allmax - allmin, 1e-8)
    axes[0].set_xlim(allmin - width * .035, allmax + width * .09)
    axes[1].set_xlim(-zoom, zoom)
    outside = int(sum(np.abs(values) > zoom))
    for ax, title in zip(axes, ['完整范围：保留极端配置', f'零附近放大：|变化| 的90%分位为 {q90:.3g}']):
        ax.set_title(title, fontsize=12, pad=12)
        ax.axvline(0, color='#69727b', lw=.9, zorder=0)
        for j in range(len(methods)):
            if j % 2 == 0: ax.axhspan(j - .5, j + .5, color='#f2f5f7', zorder=0)
        for r in rr:
            j = methods.index(r['method'])
            y = j + (ds.index(r['dataset']) - (len(ds) - 1) / 2) * .062
            x = float(r['loss_mean'])
            marker = {'zero_ber': 'o', 'nonzero_ber': 'x', 'native_score_only': '^'}[r['recovery_display']]
            if ax is axes[1] and abs(x) > zoom: continue
            ax.scatter(x, y, s=29, c=[colors[r['dataset']]], marker=marker, linewidths=.9, zorder=3)
        ax.set_ylim(len(methods) - .5, -.5)
        ax.set_yticks(range(len(methods)))
        ax.set_xlabel(info['unit'] + '\n负值：改善；零：未变化；正值：退化', labelpad=10)
        ax.grid(axis='x', alpha=.18)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, 4), useOffset=False)
    labels = [f"{MEMBERSHIP.get(m, '其他')}  {short(m)}" for m in methods]
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[1].tick_params(labelleft=False)
    # Annotate only the single most severe value; all other records remain visible/exported.
    extreme = max(rr, key=lambda r: float(r['loss_mean']))
    ey = methods.index(extreme['method']) + (ds.index(extreme['dataset']) - (len(ds) - 1) / 2) * .062
    axes[0].annotate(f"{extreme['dataset']}  {float(extreme['loss_mean']):.3g}",
                     (float(extreme['loss_mean']), ey), xytext=(-8, -17), textcoords='offset points',
                     ha='right', fontsize=9, bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .8})
    handles = [Line2D([], [], marker='o', linestyle='', color=colors[d], label=d + ' ' + NAMES[d]) for d in ds]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .060), ncol=5, fontsize=8, frameon=False)
    fig.suptitle(info['label'] + f'用途影响分布 · {len(rr)}个配置，{len(ds)}个数据集', fontsize=18, y=.985)
    fig.text(.04, .015,
             f'每点＝一个方法—数据集配置的已有重复均值；方法按组及名称排列，不是全方法排名。○：保存的消息BER均为0；×：存在非零BER；△：仅有原生分数。\n'
             f'右图仅放大显示，{outside}个超出范围的点完整保留在左图与CSV；90%分位不是用途容差。两图不删除失败配置。\n'
             'G1—G4内部可作条件性比较；“其他”保留分布但不并入平均排名。不同组的输入、消息或辅助信息不同。', fontsize=9)
    fig.subplots_adjust(left=.24, right=.97, top=.94, bottom=.17, wspace=.18)
    save(fig, '01_classification_distribution' if family == 'classification' else '02_regression_distribution',
         info['label'] + '用途影响分布', '左侧全范围，右侧零附近放大；全部有效结果和失败配置均保留。')
    DISTRIBUTION_STATS.append({'family': family, 'configurations': len(rr), 'datasets': len(ds), 'methods': len(methods),
                               'exact_zero_mean_count': int(sum(values == 0)), 'p90_absolute_signed_change': q90,
                               'minimum_signed_change': float(values.min()), 'maximum_signed_change': float(values.max()),
                               'zoom_limit': zoom, 'outside_zoom': outside})
write_csv('distribution_summary', DISTRIBUTION_STATS)

# Ranking panels do not treat a lower BER as a task metric or hide failed recovery.
for family, table in RANK_TABLES.items():
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.2))
    for ax, (group, ms) in zip(axes.flat, GROUPS.items()):
        rr = [r for r in table if r['group'] == group]
        for j, r in enumerate(rr):
            c = '#a65b2b' if r['any_nonzero_ber'] else '#276b99' if r['ber_mean_percent'] != '' else '#68757d'
            ax.plot([r['loo_average_rank_min'], r['loo_average_rank_max']], [j, j], color=c, lw=2, alpha=.6)
            ax.scatter(r['average_rank'], j, color=c, s=40, marker='x' if r['any_nonzero_ber'] else 'o')
            ax.annotate(f"{r['average_rank']:.2f}", (r['average_rank'], j), xytext=(7, 0), textcoords='offset points', va='center', fontsize=9)
        ax.set_yticks(range(len(rr)), [short(r['method']) for r in rr], fontsize=9)
        ax.set_ylim(len(rr) - .3, -.7)
        ax.set_xlim(.65, len(ms) + .8)
        ax.set_xlabel('平均排名（越小越好；仅在本组比较）')
        ax.set_title(group + ' ' + GROUP_NAMES[group] + f" · 共同{rr[0]['dataset_count']}个数据集", fontsize=11)
        ax.grid(axis='x', alpha=.18)
    fig.suptitle(FAMILIES[family]['label'] + '：用途保持的组内平均排名', fontsize=16, y=.995)
    fig.text(.03, .015, '排序量＝逐次退化量 max(0, 任务变化) 的平均值；改善单独保留，不抵消退化。完全相同的数值并列。\n'
             '点＝全体共同数据集的平均排名；横线＝逐一删除一个数据集后的平均排名范围，不是置信区间。\n'
             '橙色×：至少一个配置有非零消息BER；蓝色○：保存的消息BER均为0；灰色○：原生分数接口。排名靠前不等于水印保护有效。', fontsize=9)
    fig.tight_layout(rect=[0, .105, 1, .96], w_pad=3.5, h_pad=2.4)
    save(fig, '03_classification_rank' if family == 'classification' else '04_regression_rank',
         FAMILIES[family]['label'] + '组内平均排名', '横线为删除一个数据集后的敏感性范围，不是统计置信区间。')

# Scientific examples: pre-existing shared cohorts, full scoring scope, all cohort
# members (including failures), not only methods with large effects.
SCI_USED = []
def science_row(definition, method):
    rr = [r for r in SCIENCE if r['definition_id'] == definition and r['method'] == method
          and r['scope'] in ['共同完整评分集合', 'full_validation', 'full_validation_numeric', 'all_interior']
          and r['condition'] == '']
    assert len(rr) == 1, (definition, method, len(rr))
    r = rr[0]
    base = LOOKUP[r['dataset'], method]
    assert base['display_group'] in json.loads(r['primary_groups'])
    assert r['comparison'] == 'X0→Xw'
    SCI_USED.append({**r, 'registered_group': base['display_group'], 'ber_mean': base['ber_mean'],
                     'ber_max': base['ber_max'], 'conditions': base['conditions'],
                     'primary_task_loss_mean': base['loss_mean']})
    return r

def pointpanel(ax, methods, values, labels, xlabel, taskrows, limits=None):
    for j, (m, v, t) in enumerate(zip(methods, values, taskrows)):
        if j % 2 == 0: ax.axhspan(j - .5, j + .5, color='#f1f4f6', zorder=0)
        mean, lo, hi = v
        bad = bool(t['ber_max']) and float(t['ber_max']) > 0
        c = '#ae6334' if bad else '#286e9d'
        ax.errorbar(mean, j, xerr=[[max(0, mean-lo)], [max(0, hi-mean)]], fmt='x' if bad else 'o',
                    color=c, markersize=5, capsize=2, elinewidth=1.1)
    ax.axvline(0, color='#7b858b', lw=.7)
    ax.set_yticks(range(len(methods)), labels, fontsize=9)
    ax.set_ylim(len(methods)-.5, -.5)
    ax.set_xlabel(xlabel)
    ax.grid(axis='x', alpha=.16)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, 4), useOffset=False)
    if limits: ax.set_xlim(*limits)
    else: ax.margins(x=.12)

def values_of(rows, scale=1):
    return [[float(r[k]) * scale for k in ['change_mean', 'change_min', 'change_max']] for r in rows]

SCIFOOT = '点＝已有重复均值；横线＝已有最小—最大值，不是置信区间。蓝色○：保存的消息BER均为0；橙色×：存在非零BER。'
methods = sorted(r['method'] for r in TASKS if r['dataset'] == 'D25' and r['display_group'] == 'U255')
assert len(methods) == 18
base = [LOOKUP['D25', m] for m in methods]
assert len({r['conditions'] for r in base}) == 1
fig, axes = plt.subplots(1, 2, figsize=(13, 9.5))
for ax, definition, title in zip(axes, ['E2-36', 'E2-37'], ['坡度变化 RMSE（°）', '坡向循环差值 RMSE（°）']):
    rows = [science_row(definition, m) for m in methods]
    pointpanel(ax, methods, values_of(rows), [short(m) for m in methods], title, base)
    ax.set_title(title)
fig.suptitle('DEM：同一登记条件下，地形计算变化仍有明显差异', fontsize=16)
fig.text(.03, .018, SCIFOOT + '\n共同条件组U255，18种64位消息方法；坡度评价共同3,844个内部网格。\n坡向只计算前后均有定义的位置，各方法的有效位置数量不同，因此右图用于描述，不作严格同位置排名。', fontsize=9)
fig.tight_layout(rect=[0, .11, 1, .95], w_pad=3)
save(fig, '05_science_dem', 'DEM地形计算差异', '相同登记条件的18种方法；坡向有效位置不同，不能解释成严格同位置排名。')

methods = sorted(GROUPS['G1']) + sorted(GROUPS['G2'])
labels = [MEMBERSHIP[m] + ' ' + short(m) for m in methods]
fig, axes = plt.subplots(2, 2, figsize=(15, 16))
for rowindex, (dataset, definition, title, scale) in enumerate([
        ('D14', 'E2-40', 'HAR：频谱总变差距离（完整验证窗口）', 1),
        ('D20', 'E2-33', 'PTB-XL：波形差值 RMSE（μV，完整验证记录）', 1000)]):
    base = [LOOKUP[dataset, m] for m in methods]
    sci = [science_row(definition, m) for m in methods]
    losses = [[float(t[k]) for k in ['loss_mean', 'loss_min', 'loss_max']] for t in base]
    pointpanel(axes[rowindex, 0], methods, losses, labels, 'Macro-F1 下降（百分点）', base)
    pointpanel(axes[rowindex, 1], methods, values_of(sci, scale), labels, title.split('：', 1)[1], base)
    axes[rowindex, 0].set_title(NAMES[dataset] + '：分类任务变化')
    axes[rowindex, 1].set_title(title.split('（')[0])
fig.suptitle('分类分数保持，并不代表信号计算结果完全不变', fontsize=17)
fig.text(.03, .014, SCIFOOT + '\nG1、G2分别拥有共同登记条件，不跨组排名；每行方法在左右两图一一对应。分类与信号均使用完整评分范围。\n右下图仅将mV乘1,000换成μV以便阅读；没有放大或修改数据。此图评价计算结果变化，不判定用途是否可接受。', fontsize=9)
fig.tight_layout(rect=[0, .085, 1, .96], w_pad=3.5, h_pad=2.5)
save(fig, '06_science_signals', 'HAR与PTB-XL：分类变化和信号变化的对应关系', '16种方法、两个条件组分别解释；完整评分范围。')

fig, axes = plt.subplots(1, 2, figsize=(13.5, 9))
base = [LOOKUP['D04', m] for m in methods]
for ax, definition, title in zip(axes, ['E2-25', 'E2-26'], ['MHW成员变化比例（%）', 'DHW差值 RMSE（℃·周）']):
    sci = [science_row(definition, m) for m in methods]
    pointpanel(ax, methods, values_of(sci), labels, title, base)
    ax.set_title(title)
fig.suptitle('OISST：事件识别变化与累计量变化分别评价', fontsize=16)
fig.text(.03, .015, SCIFOOT + '\nG1、G2分别解释，不跨组排名；成员变化比例按共同340,180个网格—日评分；DHW使用已有完整评分范围。\n百分比已在来源表完成换算，本图不重复乘100。不把事件比例与累计量RMSE混合成总分。', fontsize=9)
fig.tight_layout(rect=[0, .12, 1, .95], w_pad=3.5)
save(fig, '07_science_oisst', 'OISST事件与累计量差异', '两种用途分开显示；各组包含全部成员和恢复失败配置。')
BOOK.close()
unique_science = {(r['definition_id'], r['method'], r['scope']): r for r in SCI_USED}
write_csv('scientific_examples', list(unique_science.values()))
assert len(unique_science) == 100

# A concise HTML report supplies readable tables and download links without
# modifying existing result documents or historical CSVs.
def esc(x): return html.escape(str(x))
def table_html(headers, rows):
    return '<div class="tablewrap"><table><thead><tr>' + ''.join('<th>'+esc(h)+'</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows) + '</tbody></table></div>'

def ranking_html(family):
    parts = []
    for group in GROUPS:
        rr = [r for r in RANK_TABLES[family] if r['group'] == group]
        parts.append(f'<h3>{group} {GROUP_NAMES[group]} · 共同{rr[0]["dataset_count"]}个数据集</h3>')
        parts.append('<p>' + '、'.join(d+' '+NAMES[d] for d in json.loads(rr[0]['datasets'])) + '</p>')
        parts.append(table_html(['组内位置', '方法（适配名简写）', '平均排名↓', '平均退化↓', '最大退化／数据集', '平均BER（%）', '最大BER（%）'],
            [[fmt(r['position']), short(r['method']), f"{r['average_rank']:.2f}", fmt(r['mean_degradation']),
              fmt(r['max_degradation']) + (' / '+r['max_degradation_dataset'] if r['max_degradation_dataset'] else ''),
              fmt(r['ber_mean_percent']) if r['ber_mean_percent'] != '' else '原生分数，见CSV', fmt(r['ber_max_percent'])] for r in rr]))
    return ''.join(parts)

findings = []
for family, info in FAMILIES.items():
    s = next(r for r in DISTRIBUTION_STATS if r['family'] == family)
    findings.append(f"{info['label']}：{s['configurations']}个配置，{s['exact_zero_mean_count']}个平均变化为零；变化范围为{fmt(s['minimum_signed_change'])}—{fmt(s['maximum_signed_change'])}（{info['unit']}）。")
for family in FAMILIES:
    for group in ['G1', 'G2']:
        rr = [r for r in RANK_TABLES[family] if r['group'] == group]
        top = [r for r in rr if r['average_rank'] == rr[0]['average_rank']]
        findings.append(FAMILIES[family]['label']+' '+group+'用途排名最前：'+ '、'.join(short(r['method']) for r in top)+
                        '；平均排名'+f"{top[0]['average_rank']:.2f}"+'。这是用途排序，恢复情况见对应BER列。')
hg = next(r for r in RANK_TABLES['regression'] if r['method'] == 'HGW')
qi = next(r for r in RANK_TABLES['regression'] if r['method'] == 'QIM')
findings.append(f"同为G1的10个回归任务，HGW平均退化为{hg['mean_degradation']:.6f}%，平均BER为{hg['ber_mean_percent']:.2f}%；QIM平均退化为{qi['mean_degradation']:.4f}%，BER为0。用途排名与水印恢复不能相互替代，这也不能证明两者存在普遍因果关系。")
findings.append('分类G2有8个数据集的组内退化量全部并列；当前分类主指标对这组方法的区分度有限，不应强行选出单一冠军。')
findings.append('DEM同一U255条件组中，NSHGW坡度RMSE为0.2329°且BER为0；SDHSW坡度RMSE更低（0.0995°），但平均BER为48.96%。单看用途误差最小会选到恢复不足的配置。')

report = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RP1 用途影响分布与组内平均排名</title><style>
body{font-family:"Microsoft YaHei","Noto Sans SC",sans-serif;max-width:1280px;margin:auto;padding:30px;color:#192c3a;line-height:1.75;background:#fbfcfd}h1,h2,h3{color:#142a3a}h1{font-size:29px}h2{margin-top:40px;border-bottom:2px solid #dce5ec;padding-bottom:8px}a{color:#126d9a}img{display:block;max-width:100%;background:white;border:1px solid #dce5ec}table{border-collapse:collapse;width:100%;font-size:14px;background:white}th,td{padding:10px 12px;border:1px solid #dce5ec;text-align:left}th{background:#edf3f7}td:first-child{white-space:nowrap}.tablewrap{overflow:auto;margin-bottom:22px}.note{background:#edf4f8;padding:18px;border-left:4px solid #347da5}code{font-size:13px}figure{margin:24px 0}figcaption{color:#546775}li{margin:7px 0}
</style><h1>RP1：用途影响分布与组内平均排名</h1>
<p>2026-11-02｜复用已有结果；未新增水印嵌入、检测、训练或参数实验。</p>
<div class="note"><b>读图顺序：</b>先看分类／回归分布，再看对应组内排名，最后看科学计算差异。排名只评价用途退化，不代替水印恢复与鲁棒性评价。</div>
<p><a href="figures.pdf">全部7张图 PDF</a> · <a href="all_task_values.csv">579个配置的完整数值与比较条件</a> · <a href="classification_ranking.csv">分类排名CSV</a> · <a href="regression_ranking.csv">回归排名CSV</a> · <a href="scientific_examples.csv">科学计算图数值</a></p>
<h2>1. 本轮覆盖与主要观察</h2>'''
report += '<ul>'+''.join('<li>'+esc(x)+'</li>' for x in findings)+'</ul>'
report += '''<p>分布图覆盖34种方法、20个机器学习任务数据集的579个配置。平均排名覆盖21种方法的400个配置：G1/G2/G3各有10个分类和10个回归数据集；G4有3个分类和7个回归数据集。其余179个配置保留分布和来源，未因无法排名而删除。零水印不修改数据，不加入这里的修改型方法用途排名。</p>
<h2>2. 排名是怎样计算的</h2>
<p>每次已有重复先计算任务变化：分类为100×(F1₀−F1w)，回归为100×(RMSEw−RMSE₀)/RMSE₀。分布图展示该有符号变化的重复均值。</p>
<p><b>排名量：</b>D(m,d)=mean<sub>重复</sub>(max(0,任务变化))。先逐次保留退化量，再取均值，避免不同重复的改善抵消退化；改善量另存CSV。0来自原始任务对照，不是人为设定的可用阈值。</p>
<p>每个数据集按D从小到大排名，完全相同的数值取并列平均名次；再对共同数据集等权平均。数据集不会因重复次数多而获得更高权重。结果按组分别排序；一个组的第1名不能与另一个组的第1名直接比较。</p>
<p>最终表的“组内位置”按竞赛排名显示，并列第一都记1；平均排名仍保留逐数据集的并列平均名次。例如G1四种方法并列第一，平均排名为4.35，而非1，这是因为多个数据集上的大量方法同时并列。</p>
<p>此规则是本次描述性分析的选择，不是预注册假设或领域标准。<a href="per_dataset_ranks.csv">逐数据集排名</a>保留直接使用有符号变化排序的敏感性结果；排名表还保存逐一删去一个数据集后的名次范围。小数差异仍可能引起名次变化，不能写成显著优势。</p>
<p>组内核对了相同输入及表示、评分位置、任务模型、允许预算、信息位数与参考访问类别。实际修改范围、辅助信息大小、编码冗余、具体消息内容及参数并不完全相同，因此这是<b>登记共同条件下的现有配置比较</b>，不是等实际失真、等成本或同一消息内容的严格控制实验。<a href="comparison_groups.csv">完整比较条件</a> · <a href="ranking_coverage.csv">每种方法的排名覆盖及限制</a>。</p>
<p><b>为什么有G1、G2？</b>这是实验条件分组，不是算法分类。G1为既有64位消息配置，G2为7种8×8二值消息适配配置。它们在同一数据集上的允许修改记录可能不同：HAR中G1为2,947个窗口、G2为64个窗口，任务均评价2,947个窗口；PTB-XL中G1为256条、G2为32条，任务均评价2,158条。因此不能把两个组的低任务变化直接比较成算法优劣。</p>
<p><b>小变化还受评分范围影响。</b>例如Forest主表允许修改512条记录，但任务评价87,151条记录，允许修改记录最多约占评分记录的0.59%。这是全验证集平均影响，不是“被修改记录的影响”；实际修改量仍可能更少。排名和结论只适用于当前允许修改范围及完整评分方式。</p>
<p>G3表示当前保存结果使用原生分数接口，不是在宣称AK等算法在原理上不能恢复消息；不同方法的原生分数不合并比较。BER均值按共同数据集等权汇总，最大BER取已有重复最大值。恢复错误配置保留，用于揭示“用途保持但水印恢复不足”，不能直接作为推荐。</p>'''
for family, stem in [('classification', '01_classification_distribution'), ('regression', '02_regression_distribution')]:
    report += '<h2>'+('3' if family == 'classification' else '4')+'. '+FAMILIES[family]['label']+'分布与排名</h2>'
    report += f'<figure><a href="{stem}.pdf"><img src="{stem}.png"></a><figcaption>点击图片下载矢量PDF；右侧只是放大，不改变数值。全部数据点保留在左侧和CSV。</figcaption></figure>'
    report += '<p>表中平均／最大退化单位：'+FAMILIES[family]['unit']+'；平均排名没有物理单位。最大退化为逐次非负退化均值的跨数据集最大值。</p>'
    report += ranking_html(family)
    rankstem = '03_classification_rank' if family == 'classification' else '04_regression_rank'
    report += f'<figure><a href="{rankstem}.pdf"><img src="{rankstem}.png"></a><figcaption>横线为删除一个数据集的敏感性范围，不是置信区间。</figcaption></figure>'
report += '<h2>5. 科学计算：三个代表性比较</h2><p>选择标准是现有共同条件和用途差异：DEM地形计算、HAR/PTB-XL信号计算、OISST事件与累计量。没有只选变化大的方法；各图展示条件组中的全部方法，包含恢复错误。不是12个科学数据集的整体排名。</p>'
for f in FIGURES[4:]:
    report += f'<h3>{esc(f["title"])}</h3><figure><a href="{f["stem"]}.pdf"><img src="{f["stem"]}.png"></a><figcaption>{esc(f["note"])}</figcaption></figure>'
report += '''<h2>6. 只保留会影响选择的证据缺口</h2>
<ul><li><b>先核对用途排名与恢复能力是否冲突。</b>若方法因任务变化为零而靠前，但BER明显非零，它只能成为恢复约束下的待验证候选，不能直接推荐。</li>
<li><b>同一条件组内，先比较实际差异再看名次。</b>若名次来自极小误差或删除一个数据集就变动，优先复用逐样本输出核对差异及样本依赖，不立即增加嵌入。</li>
<li><b>参数实验只针对用途与恢复存在权衡的配置。</b>优先检查已有参数结果是否覆盖该输入、模型、消息和预算。不同输入上的参数结果不能直接填进本表；只有欠缺会改变推荐的证据时，再补最小参数范围。</li></ul>
<p>本轮不宣布跨全部方法的冠军，也不把微小波动解释成稳定提升。补参数实验的候选与原因见 <a href="followup_candidates.csv">候选清单</a>。</p>
<h2>7. 来源与复核</h2><p>唯一数值来源为既有user_results.csv及summaries.csv；来源路径、原始记录、比较条件、评分范围均在导出表保留。核查结果与输入SHA-256见 <a href="verification.json">verification.json</a> 和 <a href="manifest.json">manifest.json</a>。没有做显著性检验，没有把已有凭据重复当成独立数据集。</p></html>'''
(OUT / 'index.html').write_text(report, encoding='utf-8')

PARAMETERS = read_csv('reports/rp1_empirical_figures_v2/parameter_results.csv')
STAGES = read_csv('reports/rp1_empirical_figures_v2/failure_stage_results.csv')
qim_h = ML_LOOKUP['D15', 'QIM']
qim_primary_path = json.loads(qim_h['source_records'])[0]
qim_primary = read_json(qim_primary_path)
qim_parameters = [r for r in PARAMETERS if r['dataset'] == 'D15' and r['method'] == 'QIM']
qim_parameter_n = sorted({read_json(r['source'])['task']['clean']['n'] for r in qim_parameters})
dct_primary_path = json.loads(LOOKUP['D03', 'DCT2010-relational-adapted']['source_records'])[0]
dct_primary = read_json(dct_primary_path)
hgw_forest = [r for r in STAGES if r['method'] == 'HGW' and r['dataset'] == 'D24' and r['input_stage'].startswith('validation')]
FOLLOWUP = [
 {'priority': 1, 'method': 'QIM', 'dataset': 'D15 Hydraulic',
  'selection_question': '是否能降低分类退化，同时保持消息恢复？',
  'observed_evidence': f"当前主表平均F1下降{float(qim_h['loss_mean']):.4f}个百分点，BER=0；主表评分{qim_primary['task_metrics']['n']}条，已有参数批次评分{qim_parameter_n}条。",
  'existing_evidence': '已有strength=2/5/10开发曲线，但评分输入不同，不能直接替代169条主表输入的参数对照。',
  'next_action': '先核对保存成品是否存在同一169条输入的低强度版本；只有没有可复用成品且会改变推荐时，才补低强度配置。',
  'source': json.dumps([qim_primary_path] + [r['source'] for r in qim_parameters]), 'new_experiment_run': False},
 {'priority': 2, 'method': 'DCT2010-relational-adapted', 'dataset': 'D03 Bike Sharing',
  'selection_question': '用途排名靠前，是否只是消息位置覆盖不足？',
  'observed_evidence': f"原记录r0：消息{dct_primary['information_bits']}位，分组数{dct_primary['positive']['group_count']}，缺失位置{dct_primary['positive']['missing_bits']}，BER={100*dct_primary['positive']['message_ber']:.2f}%。",
  'existing_evidence': '现有记录已能定位缺失位置，尚不能证明减小分组大小就能解决全部误码。',
  'next_action': '先读现有全部重复的覆盖记录与编码参数；仅当调整分组可增加有效消息覆盖且可能改善选择时，再做固定输入的最小参数对照。',
  'source': dct_primary_path, 'new_experiment_run': False},
 {'priority': 3, 'method': 'HGW', 'dataset': 'D24 Forest CoverType（已有独立输入）',
  'selection_question': '低用途影响但恢复失败，是否值得直接增加嵌入强度？',
  'observed_evidence': '已有独立输入的处理阶段记录可区分原生恢复与预算处理后的错误。',
  'existing_evidence': '已存在逐阶段诊断，优先复用；不能据最终BER直接判断原算法失效，也不能直接决定增大强度。',
  'next_action': '暂不新增参数实验；先引用已有预算处理诊断，其他数据集是否同因仍需对应记录证明。',
  'source': json.dumps(sorted({r['source'] for r in hgw_forest})), 'new_experiment_run': False}
]
assert qim_primary['task_metrics']['n'] == 169 and qim_parameter_n == [80]
assert hgw_forest and dct_primary['positive']['missing_bits'] == 32
write_csv('followup_candidates', FOLLOWUP)
report = report.replace('<h2>7. 来源与复核</h2>',
    '<h3>本轮筛选后的优先次序</h3>' +
    table_html(['优先级', '方法／数据集', '已有证据', '下一步'],
               [[r['priority'], r['method']+' / '+r['dataset'], r['observed_evidence'], r['next_action']] for r in FOLLOWUP]) +
    '<h2>7. 来源与复核</h2>')
report = report.replace('唯一数值来源为既有user_results.csv及summaries.csv；',
                        '图与排名的数值来源为既有user_results.csv及summaries.csv；补实验候选另核对已有参数表、处理阶段表及对应原始记录。')
(OUT / 'index.html').write_text(report, encoding='utf-8')

CHECKS.extend([
 {'check': 'all 579 ML configurations plotted, 400 ranked, other 179 retained', 'result': 'passed'},
 {'check': 'scientific examples use full scope, 100 unique metric rows, percent conversion not repeated', 'result': 'passed'},
 {'check': '11 interpretation risks reviewed', 'result': 'analyzed', 'details': {
  'simpson': 'separate task families and condition cohorts; no pooled winner',
  'ecological': 'claims restricted to tested method/dataset configurations',
  'selection': 'all observed ML results plotted; ranking cohorts fixed by conditions',
  'collider': 'no selection based on task success or BER for ranks',
  'base_rate': 'no prevalence-dependent diagnostic claims',
  'regression_to_mean': 'no effect enlargement or selected reruns',
  'survivorship': 'nonzero BER retained; unranked and missing coverage explicit',
  'look_elsewhere': 'descriptive scientific examples; no p values or confirmation claim',
  'forking_paths': 'ranking definition, alternate signed ranks, and LOO stored',
  'causation': 'paired observed changes only; mechanism not proven by rank',
  'reverse_causation': 'no directional causal inference from cross-dataset association'}}
])
verification = {'status': 'ANALYZED', 'new_embedding_runs': 0, 'new_training_runs': 0,
                'new_inference_runs': 0, 'new_parameter_runs': 0,
                'ml_configurations': len(ML), 'ranked_configurations': len(RANK_DETAILS),
                'ranking_rows_per_family': {k:len(v) for k,v in RANK_TABLES.items()},
                'scientific_metric_rows': len(unique_science), 'figure_count': len(FIGURES),
                'checks': CHECKS, 'visual_review': 'pending'}
(OUT / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2)+'\n')
manifest = {'source_sha256': SOURCES, 'script': str(Path(__file__).relative_to(ROOT)),
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'command': '/home/gaoyutao/miniconda3/envs/faiss_env/bin/python scripts/rp1/utility_distributions_ranks_v1.py',
            'figures': FIGURES, 'ranking_formula': 'mean over shared datasets of midrank(mean_repeat(max(0,signed_loss))))',
            'files_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ['manifest.json','verification.json']}}
(OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({'findings': findings, 'counts': verification}, ensure_ascii=False, indent=2), flush=True)
