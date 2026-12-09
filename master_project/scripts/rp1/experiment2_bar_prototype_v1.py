"""Grouped bar-chart prototypes from existing results; no new experiments."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rp1_empirical_mpl')
import csv
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_experiment2_bar_prototype_v1'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'reports/rp1_selection_tables_v3/user_results.csv'
source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
with SOURCE.open(encoding='utf-8-sig') as stream:
    tasks = list(csv.DictReader(stream))
for weight in ['Regular', 'Bold']:
    font_manager.fontManager.addfont(str(ROOT / f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf'))
plt.rcParams.update({'font.family': 'Noto Sans SC', 'font.size': 10,
                     'axes.unicode_minus': False, 'pdf.fonttype': 42,
                     'svg.fonttype': 'path', 'axes.spines.top': False,
                     'axes.spines.right': False})

# Two groups present under the same within-dataset conditions on all 20 ML datasets.
# Membership is chosen from comparison conditions, never from effect magnitude.
groups = {
    'G1': ['QIM', 'Sion', 'WATERMILL', 'NSHGW', 'SDHSW', 'Farfoura-PEE', 'GAHSW', 'SCPW', 'HGW'],
    'G2': ['Zhang2011-numeric-adapted', 'ATBaM-adapted', 'Gort2017-adapted',
           'Hu2009-numeric-adapted', 'Zhou2007-BCH-core-adapted',
           'Sardroudi2010-adapted', 'DCT2010-relational-adapted'],
}
short = lambda m: m.replace('-numeric-adapted', '').replace('-relational-adapted', '-relational').replace('-adapted', '')
lookup = {(r['dataset'], r['method']): r for r in tasks}
names = {r['dataset']: r['dataset_name'] for r in tasks}
averages, rows, figures, checks = [], [], [], []
for metric, unit, heading, examples in [
    ('macro_f1', 'Macro-F1 下降（百分点）', '分类任务', ['D14', 'D15', 'D20', 'D24']),
    ('rmse', 'RMSE 相对增加（%）', '回归／预测／重建任务', ['D03', 'D09', 'D18', 'D19']),
]:
    accepted = ['macro_f1'] if metric == 'macro_f1' else ['rmse', 'rmse_K', 'rmse_Wh']
    datasets = sorted({r['dataset'] for r in tasks if r['task_metric'] in accepted})
    assert len(datasets) == 10
    for group, methods in groups.items():
        for d in datasets:
            rr = [lookup[d, m] for m in methods]
            assert len({r['conditions'] for r in rr}) == 1
            assert {r['information_bits'] for r in rr} == {'64'}
            assert {r['function'] for r in rr} == {'message'}
            assert {r['reference_access'] for r in rr} == {'no_original_reference'}
            for r in rr:
                before, after = float(r['task_before_mean']), float(r['task_after_mean'])
                expected = 100 * (before - after) if metric == 'macro_f1' else 100 * (after - before) / before
                assert np.isclose(expected, float(r['loss_mean']), atol=1e-8)
                rows.append({**r, 'bar_group': group, 'metric_family': metric,
                             'displayed_individually': d in examples})
            checks.append({'metric': metric, 'group': group, 'dataset': d,
                           'condition_group': rr[0]['display_group'], 'methods': len(methods)})

        fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
        for ax, d in zip(axes.flat, examples):
            rr = [lookup[d, m] for m in methods]
            values = np.array([float(r['loss_mean']) for r in rr])
            lower = np.array([float(r['loss_min']) for r in rr])
            upper = np.array([float(r['loss_max']) for r in rr])
            bars = ax.bar(range(len(methods)), values, color='#447ca5', width=.7,
                          yerr=np.vstack([np.maximum(0, values-lower), np.maximum(0, upper-values)]),
                          capsize=2, error_kw={'lw': .8, 'ecolor': '#38434a'})
            for i, (r, bar) in enumerate(zip(rr, bars)):
                if float(r['ber_max']) > 0:
                    bar.set_hatch('///');bar.set_edgecolor('#70401e');bar.set_linewidth(.6)
                    ax.scatter(i, values[i], marker='x', color='#a65c27', s=22, zorder=4)
                elif values[i] == 0:
                    ax.scatter(i, 0, marker='_', color='#447ca5', s=35, zorder=4)
            if np.all(lower == 0) and np.all(upper == 0):
                ax.set_ylim(-.02, .08)
                ax.text(.5, .7, '所有已评价配置：变化为 0', transform=ax.transAxes,
                        ha='center', color='#53626c', fontsize=10)
            ax.set_title(d + ' ' + names[d], fontsize=12)
            ax.set_ylabel(unit)
        for ax, absolute in zip(axes.flat[4:], [False, True]):
            means = []
            for m in methods:
                rr = [lookup[d, m] for d in datasets]
                changes = np.array([float(r['loss_mean']) for r in rr])
                value = float(np.mean(np.abs(changes) if absolute else changes))
                means.append(value)
                averages.append({'metric': metric, 'group': group, 'method': m,
                                 'summary': 'mean_absolute_dataset_change' if absolute else 'mean_signed_dataset_change',
                                 'value': value, 'datasets': json.dumps(datasets), 'dataset_count': len(datasets),
                                 'watermark_nonzero_ber_present': any(float(r['ber_max']) > 0 for r in rr),
                                 'formula': 'mean_d(abs(mean_repeat(change)))' if absolute else 'mean_d(mean_repeat(change))',
                                 'weight': 'equal per dataset; includes failed recovery configurations'})
            bars = ax.bar(range(len(methods)), means, color='#58917e' if absolute else '#447ca5', width=.7)
            for i, (m, bar) in enumerate(zip(methods, bars)):
                if any(float(lookup[d, m]['ber_max']) > 0 for d in datasets):
                    bar.set_hatch('///');bar.set_edgecolor('#70401e');bar.set_linewidth(.6)
                    ax.scatter(i, means[i], marker='x', color='#a65c27', s=22, zorder=4)
                elif means[i] == 0:ax.scatter(i, 0, marker='_', color='#447ca5', s=35, zorder=4)
            ax.set_title(('Avg |变化|：避免改善与退化抵消' if absolute else 'Avg：有符号任务变化') + '\n共同10个数据集等权', fontsize=11)
            ax.set_ylabel(unit if not absolute else ('Macro-F1 变化绝对值（百分点）' if metric == 'macro_f1' else 'RMSE 相对变化绝对值（%）'))
        for ax in axes.flat:
            ax.axhline(0, color='#49545c', lw=.7)
            ax.set_xticks(range(len(methods)), [short(m) for m in methods], rotation=52, ha='right', fontsize=8)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3), useOffset=False)
            ax.grid(axis='y', alpha=.16)
            ax.margins(y=.22)
        fig.suptitle(heading + '：水印方法 × 数据集 × 平均变化 · ' + group, fontsize=17)
        fig.text(.04, .015,
                 '前四格为展示案例；分类图包含对Avg影响较大的Hydraulic；Avg使用全部10个共同数据集，不只使用前四格。各子图纵轴尺度独立；0如实保留。\n'
                 '误差线＝已有重复最小—最大值。斜线／×＝存在非零消息BER，低任务变化不能单独作为推荐依据。\n'
                 '组内共享登记输入、模型、评分范围及允许预算；编码、实际修改量与辅助信息仍有差异。G1与G2分开比较，不合成总排名。', fontsize=9)
        fig.tight_layout(rect=[0, .11, 1, .95], h_pad=2, w_pad=2)
        stem = metric + '_' + group
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(OUT / (stem+'.'+ext), dpi=170, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        figures.append({'name': stem, 'title': heading+' · '+group,
                        'examples': examples, 'average_datasets': datasets, 'methods': methods})
        print(stem, flush=True)

def write(name, records):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
write('all_group_task_values.csv', rows)
write('dataset_averages.csv', averages)
write('comparison_groups.csv', checks)
assert len(rows) == 320
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_hash
(OUT/'verification.json').write_text(json.dumps({'status': 'PASS', 'source_sha256': source_hash,
    'task_rows': len(rows), 'methods': 16, 'datasets': 20, 'figures': len(figures),
    'scope': '两组共同条件的展示样例，非全方法结果；既有完整图集继续保留',
    'new_embedding_runs': 0, 'new_training_runs': 0}, ensure_ascii=False, indent=2)+'\n')
cards = ''.join('<h2>'+html.escape(r['title'])+'</h2><a href="'+r['name']+'.pdf">PDF</a> · <a href="'+r['name']+'.svg">SVG</a><img src="'+r['name']+'.png">' for r in figures)
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>实验二柱状图示例</title><style>body{font:16px/1.7 sans-serif;max-width:1500px;margin:30px auto;padding:20px}img{width:100%}h1,h2{color:#111}</style><h1>实验二：方法、数据集与Avg柱状图示例</h1><p>本版展示两组16种方法，复用20个数据集的320个已有组合。各组在每个数据集上共享登记条件；两组之间不合成排名。四个数据集用于展示，分类图包含对Avg影响较大的Hydraulic；选择发生在查看结果之后，不视为随机抽样。Avg使用对应任务全部10个共同数据集。</p><p>分类：100×(F1原−F1水印)，单位百分点。回归：100×(RMSE水印−RMSE原)/RMSE原，单位%。不同任务指标不混成一个Avg。Avg |变化|为各数据集变化均值绝对值的平均，不是可用标准。</p><p><a href="all_group_task_values.csv">全部320组合与比较条件</a> · <a href="dataset_averages.csv">Avg计算明细</a> · <a href="../rp1_empirical_figures_v2/index.html">完整实验二图集</a></p>'+cards)
