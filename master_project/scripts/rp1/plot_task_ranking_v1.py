"""Describe frozen successful configurations; no embedding, inference or tuning."""
from pathlib import Path
import csv
import hashlib
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'reports/rp1_recovery_evaluation_v1'
OUT = ROOT / 'reports/rp1_task_ranking_v1'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})


def read(name):
    with (SRC / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ranks(values):
    # Numerical roundoff only, in each metric's native unit; not a use threshold.
    a = np.round(np.asarray(values, dtype=float), 12)
    assert np.isfinite(a).all()
    return np.array([1 + np.sum(a < x) + (np.sum(a == x) - 1) / 2 for x in a])


def short(m):
    return m.replace('-adapted', '').replace('-numeric', '').replace('-relational', '').replace('-BCH-core', '-BCH')


def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / (name + '.' + ext), dpi=190, bbox_inches='tight')
    plt.close(fig)


def number(x):
    if x == 0:
        return '0'
    return f'{x:.2e}' if abs(x) < .001 else f'{x:.3g}'


def main():
    summary = [r for r in read('task_comparison.csv') if r['comparison'] == 'total']
    details = [r for r in read('task_details.csv') if r['comparison'] == 'total']
    cells = {(r['dataset'], r['method']): dict(r) for r in summary}
    groups = defaultdict(list)
    for r in details:
        groups[r['dataset'], r['method']].append(r)
    assert len(cells) == len(groups) == 529
    datasets = sorted({d for d, m in cells})
    methods = sorted({m for d, m in cells})
    names = {r['dataset']: r['dataset_name'] for r in summary}
    names['D25'] = 'DEM Terrain'
    metric = {r['dataset']: r['primary_metric'] for r in summary}
    ref_checks = {}
    for d in datasets:
        data = [r for r in details if r['dataset'] == d]
        assert len({r['reference_metrics'] for r in data}) == 1
        assert len({r['scored_entries'] for r in data}) == 1
        ref_checks[d] = dict(scored_entries=int(data[0]['scored_entries']),
                             identical_raw_reference=True)
    for key, r in cells.items():
        g = groups[key]
        assert len(g) == 3 and len({x['repeat'] for x in g}) == 3
        v = np.array([float(x['primary']) for x in g])
        assert np.isfinite(v).all() and float(r['BER']) == 0
        assert np.isclose(float(r['primary_mean']), v.mean(), rtol=1e-12, atol=1e-12)
        r.update(mean_signed_change=float(v.mean()),
                 mean_degradation=float(np.maximum(v, 0).mean()),
                 mean_absolute_change=float(np.abs(v).mean()),
                 scored_entries=int(g[0]['scored_entries']),
                 reference_metrics=g[0]['reference_metrics'],
                 marked_metrics_by_repeat=json.dumps([json.loads(x['marked_metrics']) for x in g]))
    complete = [m for m in methods if all((d, m) in cells for d in datasets)]
    partial = [m for m in methods if m not in complete]
    assert len(complete) == 21 and len(partial) == 8
    by_metric = defaultdict(list)
    for d in datasets:
        by_metric[metric[d]].append(d)
        present = [m for m in methods if (d, m) in cells]
        rank = ranks([cells[d, m]['mean_degradation'] for m in present])
        for m, rank_value in zip(present, rank):
            cells[d, m]['available_method_rank'] = float(rank_value)
            cells[d, m]['available_method_count'] = len(present)
            cells[d, m]['relative_rank_score'] = float(100 * (rank_value - 1) / (len(present) - 1))
        for value, field in [('mean_degradation', 'common_rank'),
                             ('mean_absolute_change', 'common_absolute_rank')]:
            rank = ranks([cells[d, m][value] for m in complete])
            for m, rank_value in zip(complete, rank):
                cells[d, m][field] = float(rank_value)
        for m in partial:
            if (d, m) in cells:
                cells[d, m]['common_rank'] = ''
                cells[d, m]['common_absolute_rank'] = ''
    overall = []
    for m in complete:
        rs = [cells[d, m]['common_rank'] for d in datasets]
        row = dict(method=m, dataset_count=22, mean_rank=float(np.mean(rs)),
                   absolute_change_mean_rank=float(np.mean([cells[d, m]['common_absolute_rank'] for d in datasets])))
        for task, ds in by_metric.items():
            row[task + '_mean_rank'] = float(np.mean([cells[d, m]['common_rank'] for d in ds]))
        row['zero_degradation_datasets'] = sum(cells[d, m]['mean_degradation'] == 0 for d in datasets)
        overall.append(row)
    positions = ranks([r['mean_rank'] for r in overall])
    for r, pos in zip(overall, positions):
        r['position'] = float(pos)
    overall.sort(key=lambda r: (r['mean_rank'], r['method']))
    # Leave-one-dataset-out describes dependence on dataset composition, not a CI.
    loo = defaultdict(list)
    for omitted in datasets:
        av = [np.mean([cells[d, r['method']]['common_rank'] for d in datasets if d != omitted]) for r in overall]
        for r, p in zip(overall, ranks(av)):
            loo[r['method']].append(float(p))
    for r in overall:
        r['leave_one_dataset_out_position_min'] = min(loo[r['method']])
        r['leave_one_dataset_out_position_max'] = max(loo[r['method']])
    # Each specialized method is compared with the same 21 general methods on
    # its own covered datasets. Rows in this table have different populations.
    specialized = []
    for m in partial:
        ds = [d for d in datasets if (d, m) in cells]
        pool = complete + [m]
        sums = np.zeros(len(pool))
        for d in ds:
            sums += ranks([cells[d, n]['mean_degradation'] for n in pool])
        av = sums / len(ds)
        specialized.append(dict(method=m, dataset_count=len(ds), datasets=';'.join(ds),
                                mean_rank_on_own_datasets=float(av[-1]),
                                position_among_22_on_own_datasets=float(ranks(av)[-1]),
                                comparison_methods=22, cross_row_comparison_allowed=False))
    specialized.sort(key=lambda r: (-r['dataset_count'], r['method']))
    order = [r['method'] for r in overall] + [r['method'] for r in specialized]
    # Stable common column order, with empty cells explicitly unavailable.
    fields = list(next(iter(cells.values())))
    for r in cells.values():
        for k in r:
            if k not in fields:
                fields.append(k)
    write('matrix_values.csv', [{k: cells[d, m].get(k, '') for k in fields}
                                for d in datasets for m in order if (d, m) in cells])
    write('overall_ranking.csv', overall)
    write('partial_coverage_ranking.csv', specialized)
    family = []
    for task, ds in by_metric.items():
        rr = [dict(task=task, datasets=len(ds), method=m,
                   mean_rank=float(np.mean([cells[d, m]['common_rank'] for d in ds])),
                   mean_degradation=float(np.mean([cells[d, m]['mean_degradation'] for d in ds]))) for m in complete]
        for r, p in zip(rr, ranks([r['mean_rank'] for r in rr])):
            r['position'] = float(p)
        family.extend(sorted(rr, key=lambda r: r['mean_rank']))
    write('task_group_ranking.csv', family)

    units = {'macro_f1_drop_pp': 'F1 drop, pp', 'rmse_relative_increase_percent': 'RMSE rise, %',
             'mhw_membership_change_percent': 'MHW change, %', 'slope_change_rmse_degrees': 'Slope RMSE, deg'}
    rowlabels = [f'{names[d]}  [{units[metric[d]]}]' for d in datasets]
    mat = np.full((len(datasets), len(order)), np.nan)
    for i, d in enumerate(datasets):
        for j, m in enumerate(order):
            if (d, m) in cells:
                mat[i, j] = cells[d, m]['relative_rank_score']
    fig, ax = plt.subplots(figsize=(20, 11.3))
    yy, xx = np.where(np.isfinite(mat))
    dots = ax.scatter(xx, yy, c=mat[yy, xx], s=18 + 1.25 * mat[yy, xx],
                      cmap='YlOrRd', vmin=0, vmax=100, edgecolor='#444444', linewidth=.25)
    ny, nx = np.where(~np.isfinite(mat))
    ax.scatter(nx, ny, marker='x', s=12, color='#bdbdbd', linewidth=.7)
    ax.set(xticks=np.arange(len(order)), yticks=np.arange(len(datasets)),
           xticklabels=[short(m) for m in order], yticklabels=rowlabels,
           xlim=(-.6, len(order)-.4), ylim=(len(datasets)-.4, -.7))
    ax.tick_params(axis='x', labelrotation=65)
    plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    ax.axvline(20.5, color='#777777', linestyle='--')
    ax.grid(alpha=.12)
    ax.set_axisbelow(True)
    cb = fig.colorbar(dots, ax=ax, pad=.012, fraction=.025)
    cb.set_label('Within-dataset relative rank (lower = less degradation)')
    ax.set_title('Task impact: 29 watermark methods x 22 datasets\n'
                 '21 full-coverage methods (left) | 8 partial-coverage methods (right)', pad=15)
    fig.text(.12, -.015, 'Circle color/area encode relative rank, NOT loss magnitude. Ties share rank; an all-tied row scores 50.\n'
             'Grey x = incompatible/unavailable. Own BER=0 configurations; fixed original validation; no attack.', fontsize=10)
    fig.subplots_adjust(bottom=.23, left=.25, right=.94)
    save(fig, '01_task_impact_dot_matrix')

    # Signed original-unit values, with per-row positive-loss shading only.
    shade = np.full(mat.shape, np.nan)
    for i, d in enumerate(datasets):
        values = [max(0, cells[d, m]['mean_signed_change']) for m in order if (d, m) in cells]
        mx = max(values)
        for j, m in enumerate(order):
            if (d, m) in cells:
                shade[i, j] = max(0, cells[d, m]['mean_signed_change']) / mx if mx else 0
    cmap = plt.get_cmap('Oranges').copy()
    cmap.set_bad('#e3e3e3')
    fig, ax = plt.subplots(figsize=(24, 12.3))
    ax.imshow(shade, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i, d in enumerate(datasets):
        for j, m in enumerate(order):
            if (d, m) in cells:
                val = cells[d, m]['mean_signed_change']
                color = 'white' if shade[i, j] > .65 else ('#006b5a' if val < 0 else '#222222')
                ax.text(j, i, number(val), ha='center', va='center', fontsize=7.3, color=color)
            else:
                ax.text(j, i, 'NA', ha='center', va='center', fontsize=7, color='#999999')
    ax.set(xticks=np.arange(len(order)), yticks=np.arange(len(datasets)),
           xticklabels=[short(m) for m in order], yticklabels=rowlabels)
    ax.tick_params(axis='x', labelrotation=65)
    plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
    ax.axvline(20.5, color='#777777', linestyle='--')
    ax.set_title('Signed task changes in native units (mean of 3 existing products)\n'
                 'Positive = degradation / scientific-output change; negative = improved prediction metric', pad=16)
    fig.text(.16, -.01, 'Numbers use each row\'s original unit. Shading is scaled within each row; do not compare color intensity across rows.\n'
             '0 denotes an exactly zero mean; nonzero small changes retain scientific notation. NA is not zero.', fontsize=10)
    fig.subplots_adjust(bottom=.21, left=.22)
    save(fig, '02_task_changes_numeric_matrix')

    fig, ax = plt.subplots(figsize=(11, 8.1))
    x = np.arange(len(overall))
    av = [r['mean_rank'] for r in overall]
    ax.barh(x, av, color='#3c7da6', height=.66)
    for j, r in enumerate(overall):
        ax.text(r['mean_rank']+.13, j, f"{r['mean_rank']:.2f}", va='center', fontsize=9)
    ax.set(yticks=x, yticklabels=[short(r['method']) for r in overall],
           xlabel='Mean within-dataset rank (lower = less degradation)', xlim=(0, 22),
           title='Task-impact ranking: same 21 methods, same 22 datasets\nEach dataset has equal weight; ties receive average ranks')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.18)
    ax.set_axisbelow(True)
    fig.text(.12, .005, 'Ranks describe selected successful configurations, not overall watermark quality.\n'
             'Message length, embedding coverage, distortion and auxiliary information are not equalized.', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, '03_overall_task_ranking')

    out = dict(source_sha256={name: hashlib.sha256((SRC/name).read_bytes()).hexdigest()
                             for name in ['task_comparison.csv', 'task_details.csv']},
               source='existing frozen successful configurations', comparisons='total: original vs saved watermarked',
               pairs=len(cells), datasets=len(datasets), methods=len(methods),
               full_coverage_methods=len(complete), partial_coverage_methods=len(partial),
               raw_reference_checks=ref_checks, repeat_count=3,
               primary='mean over existing products of max(0, signed native primary change)',
               rank='ascending average ties; native units rounded to 12 decimals for numerical ties',
               overall='equal dataset-weight average rank over 21 complete methods',
               uncertainty='existing-product ranges retained; no independent generalization or significance claim',
               new_embeddings=0, new_inference=0, new_parameter_searches=0,
               checks=['529 complete unique cells', '1587 existing product scores',
                       'same raw reference and score count per dataset', 'all input BER values zero',
                       'means agree with source CSV', 'no missing result imputation'])
    (OUT/'verification.json').write_text(json.dumps(out, ensure_ascii=False, indent=2)+'\n')
    text = ['# RP1：下游任务影响矩阵与综合排名', '',
            '本图表直接读取当前成功恢复配置的结果，没有重新嵌入、运行模型或搜索参数。', '',
            '## 1. 直接看图', '',
            '- [方法×数据集点阵图](../reports/rp1_task_ranking_v1/01_task_impact_dot_matrix.png)：横轴29种水印方法，纵轴22个数据集。圆点越大、颜色越深，表示该数据集内的任务退化排名越靠后；不代表退化数值有多大。',
            '- [原始数值矩阵](../reports/rp1_task_ranking_v1/02_task_changes_numeric_matrix.png)：相同排列，直接标出F1下降、RMSE增加、事件改变或坡度误差。每行保留原单位。',
            '- [综合排名柱状图](../reports/rp1_task_ranking_v1/03_overall_task_ranking.png)：只对覆盖相同22个数据集的21种方法汇总。', '',
            '每幅图同时提供同名PDF。点阵图的相对分位只是排名显示方式，既不是影响百分比，也不是用途合格标准。某行全部并列时，所有点均为50分，不能解释为退化50%。', '',
            '## 2. 排什么、怎么排', '',
            '**主排名回答：当前成功恢复配置，哪种方法对已登记主任务造成的退化较小？** 它不综合成本或攻击BER，也不能取代全部科学计算、聚类、异常检测与信号指标。', '',
            '采用原始数据与保存后水印数据的总影响对照，包含数值表示与嵌入两部分；各数据集原始任务分数及评分样本数已核对一致。另一个“无水印导出→水印”的对照适合解释机制，但其参考表示可能不同，不用于此处总排名。', '',
            '| 主任务 | 单份成品的变化量 Δ | 正值含义 |',
            '|---|---|---|',
            '| 分类 | 100×(F1原始−F1水印) | 宏平均F1下降，单位百分点 |',
            '| 回归／预测／固定重建 | 100×(RMSE水印−RMSE原始)/RMSE原始 | 相对误差增加，单位% |',
            '| OISST事件计算 | 100×事件成员改变数/评分位置数 | 科学输出改变，单位% |',
            '| DEM坡度计算 | sqrt(mean((坡度水印−坡度原始)²)) | 科学输出差异，单位° |', '',
            '对每个方法—数据集组合，先分别计算三份已有成品的退化，再取均值：', '',
            r'$$L_{m,d}=\frac{1}{3}\sum_{s=1}^{3}\max(0,\Delta_{m,d,s})$$', '',
            '这样不会让一次任务改善抵消另一次退化。分类／回归的负变化仍在数值图和CSV中保留，但不被计为额外奖励。科学输出差异本身非负。', '',
            '先在同一数据集按L从小到大排名，并列取平均名次；再对22个数据集等权平均：', '',
            r'$$R_m=\frac{1}{22}\sum_{d=1}^{22}\operatorname{rank}_d(L_{m,d})$$', '',
            '**平均名次越小越好。** 不直接平均F1、RMSE与坡度误差，也不设“可用／不可用”阈值。仅为消除浮点尾差，将原单位下的L保留12位小数后处理并列；这不是科学用途容差。', '',
            '另外提供“变化幅度”排名：将max(0,Δ)替换为|Δ|，用于要求任务输出尽量保持的场景。该排名会把分数改善也计为变化，不能与主排名混为一谈。', '',
            '## 3. 综合排名：相同21种方法×22个数据集', '',
            '| 排名 | 方法 | 平均名次↓ | 按变化幅度计算的平均名次↓ | 移除任一数据集后的排名范围 |',
            '|---:|---|---:|---:|---|']
    for r in overall:
        text.append(f"| {r['position']:g} | {r['method']} | {r['mean_rank']:.3f} | {r['absolute_change_mean_rank']:.3f} | {r['leave_one_dataset_out_position_min']:g}—{r['leave_one_dataset_out_position_max']:g} |")
    text += ['', '最后一列检查排名对数据集组成的敏感性，不是置信区间；没有据此宣称显著优于。排名可能放大很小的数值差异，必须结合原始数值矩阵阅读。', '',
             '## 4. 部分覆盖方法：只在自身覆盖的数据上比较', '',
             '每行将该方法与上表21种方法共同比较，使用该方法已有的相同数据集。各行数据集不同，以下名次不能跨行排序，更不能直接插入综合榜。', '',
             '| 方法 | 覆盖数据集数 | 与21种完整覆盖方法比较的平均名次 | 对应数据集 |',
             '|---|---:|---:|---|']
    for r in specialized:
        text.append(f"| {r['method']} | {r['dataset_count']} | {r['mean_rank_on_own_datasets']:.3f} | {'、'.join(names[d] for d in r['datasets'].split(';'))} |")
    text += ['', '## 5. 如何理解这份排名', '',
             '- 这是各自成功配置的**任务代价比较**。同一数据集的原始模型、参考分数、评分范围一致，但消息长度、嵌入输入、修改比例、扰动及辅助信息没有统一。因此不能将名次解释为算法在共同预算下的固有优劣。',
             '- 固定验证集的全范围评分符合当前使用场景，但修改较少记录的方法可能更容易获得小幅任务变化。CSV保留输入规模和修改比例，不能省略这些条件。',
             '- 每个数据集只选已登记主指标；不因为某方法在其他指标更好而临时更换指标。分类、回归的分组排名另存CSV；OISST、DEM各仅一个数据集，不据此推广到整个科学领域。',
             '- RNA-Seq分类主指标在本批方法中没有变化，不能据此认为重新聚类结果或表达量分布也未变化。许多零变化会产生并列，这是结果，不需要人为放大扰动来消除并列。',
             '- 本表只纳入29种消息／指纹方法的成功兼容配置；不含零水印、存在性方法和109个不兼容组合的总评价。缺失结果是NA，不计为零损失。', '',
             '## 6. 可复算文件', '',
             '- [全部529个组合：原始变化、退化、排名和比较条件](../reports/rp1_task_ranking_v1/matrix_values.csv)',
             '- [综合排名CSV](../reports/rp1_task_ranking_v1/overall_ranking.csv)',
             '- [分类、回归及科学主任务分组排名](../reports/rp1_task_ranking_v1/task_group_ranking.csv)',
             '- [部分覆盖方法CSV](../reports/rp1_task_ranking_v1/partial_coverage_ranking.csv)',
             '- [输入哈希与数值核查](../reports/rp1_task_ranking_v1/verification.json)', '',
             '统计解释检查：检查了聚合与分组差异、从总体外推个体、成功样本筛选、条件选择、基础比例、均值回归、缺失结果、选择性报告、分析口径、因果解释和反向因果这11类问题。此处采用描述性排名，无显著性检验；适用范围受成功配置、固定模型及现有数据集限制。', '',
             '生成命令：`OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/rp1_rank_mpl /home/gaoyutao/miniconda3/envs/faiss_env/bin/python scripts/rp1/plot_task_ranking_v1.py`。']
    (ROOT/'docs/RP1_Task_Impact_Ranking.md').write_text('\n'.join(text)+'\n')
    print(json.dumps({'top': overall[:5], 'complete': len(complete), 'partial': len(partial),
                      'pairs': len(cells)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
