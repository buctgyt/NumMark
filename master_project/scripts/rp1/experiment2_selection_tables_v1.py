"""Render complete, sorted current-configuration tables without rerunning experiments."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / 'reports/rp1_experiment2_systematic_v1'
DOC = ROOT / 'docs/RP1_Three_Core_Empirical_Conclusions.md'


def fmt(x):
    if pd.isna(x):
        return '—'
    if isinstance(x, (float, np.floating)):
        return f'{x:.7g}'
    return str(x).replace('|', '/')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(fmt, row)) + ' |' for row in rows])


def ranking(s):
    # Numerical equality only; this is not a task acceptance threshold.
    return s.round(12).rank(method='min').astype(int)


def read(name):
    return pd.read_csv(P / name)


def replace_section(text, start, end, content):
    a, b = text.index(start), text.index(end)
    return text[:a] + content.strip() + '\n\n' + text[b:]


def refine(section):
    data = read('all_configurations.csv')
    names = pd.read_csv(ROOT / 'reports/rp1_core_conclusions_v1/baseline_display_names.csv').set_index('method_id').display_name.to_dict()
    pur = read('purpose_configurations.csv')
    supp = read('supplementary.csv')
    raw = read('raw_task_scores.csv')
    defs = pd.read_csv(ROOT / 'reports/rp1_utility_framework_v1/metric_mapping.csv').set_index('definition_id')
    score_rows = []
    for r in raw.itertuples():
        before, after = json.loads(r.reference_metrics), json.loads(r.marked_metrics)
        key = next((k for k in ['macro_f1', 'rmse', 'rmse_Wh', 'rmse_K'] if k in before), None)
        score_rows.append(dict(dataset=r.dataset, method=r.method,
                               reference_score=before.get(key, np.nan), marked_score=after.get(key, np.nan),
                               reference_accuracy=before.get('accuracy', np.nan),
                               marked_accuracy=after.get('accuracy', np.nan)))
    scores = pd.DataFrame(score_rows).groupby(['dataset', 'method']).mean().reset_index()
    data = data.merge(scores, on=['dataset', 'method'], validate='one_to_one')
    data['rank'] = data.groupby('dataset').task_change.transform(ranking)
    data = data.sort_values(['dataset', 'task_change', 'method'])
    data.to_csv(P / 'current_task_rankings.csv', index=False)
    all_methods = set(data.method)
    # Keep the common reading rule before the first ranking, not only in the appendix.
    if '<!-- selection-reading-rule -->' not in section:
        marker = '### E2-1 '
        pos = section.index(marker)
        rule = '''<!-- selection-reading-rule -->
**查表顺序：** 回归见E2-2；模型排序检查见E2-3；异常检测见E2-4；重新聚类见E2-5；12个科学计算数据集见E2-6；其他主任务全表见E2-10。

**统一排序规则：** 排的是当前已验证BER=0的配置，使用各自参数，不是假设共同预算的算法优劣。任务表按损失升序、科学计算表按指定输出差异升序，同值并列；小数差距只作数值排序。输入形状、消息量在表中列出，其余比较条件和逐次范围见[完整配置与排序](../reports/rp1_experiment2_systematic_v1/current_task_rankings.csv)。

'''
        section = section[:pos] + rule + section[pos:]

    def absent(ds):
        missing = sorted(all_methods - set(data[data.dataset == ds].method))
        return ('本数据集未兼容的方法：' + '、'.join(names[m] for m in missing) + '。' if missing else '29项均已覆盖。')

    def task_table(ds, heading=True):
        g = data[data.dataset == ds]
        metric = g.iloc[0].primary_metric
        unit = {'macro_f1_drop_pp': '宏F1下降/百分点',
                'rmse_relative_increase_percent': 'RMSE相对增加/%',
                'mhw_membership_change_percent': 'MHW成员改变/%',
                'slope_change_rmse_degrees': '坡度差异RMSE/度'}[metric]
        score = '宏F1' if metric == 'macro_f1_drop_pp' else 'RMSE'
        has_score = metric in ['macro_f1_drop_pp', 'rmse_relative_increase_percent']
        acc = metric == 'macro_f1_drop_pp' and g.marked_accuracy.notna().all()
        headers = ['名次', '方法', '消息/bit', '输入形状']
        if has_score:
            headers += [f'水印前{score}', f'水印后{score}']
        headers += [unit + '↓']
        if acc:
            headers += ['Accuracy变化/百分点']
        headers += ['输入NRMSE', '实际修改单元/%']
        rows = []
        for r in g.itertuples():
            row = [r.rank, names[r.method], r.message_bits, r.input_shape]
            if has_score:
                row += [r.reference_score, r.marked_score]
            row += [r.task_change]
            if acc:
                row += [100 * (r.marked_accuracy - r.reference_accuracy)]
            rows.append(row + [r.nrmse_full, 100 * r.modified_fraction_full])
        intro = f'#### {ds} {g.iloc[0].dataset_name}：{len(g)}种兼容方法\n\n' if heading else ''
        return intro + '按“' + unit + '”升序排列。\n\n' + table(headers, rows) + '\n\n' + absent(ds)

    sec2 = [
        '### E2-2 回归用途：先排除任务误差大幅增加的配置，再比较小代价候选',
        '**原表只列Sion和Hu，是举例，不是完整排名；第三列是Sion的任务RMSE相对增加率。下面改为两个数据集全部兼容方法的排序，并补上RMSE原值。** RNA-Seq等其余20个数据集的全方法表在本节末E2-10。',
        '两个误差衡量的对象不同：',
        r'- **任务RMSE**：$\sqrt{\frac1N\sum_i(f(X)_i-y_i)^2}$，比较模型输出与真实目标，保留目标单位。表中“RMSE相对增加”是$100(RMSE_w-RMSE_0)/RMSE_0$；258.6%意味着水印后误差约为原来的3.586倍。',
        r'- **输入NRMSE**：$\sqrt{\frac1p\sum_j[RMSE(X_{w,j},X_{0,j})/s_j]^2}$，其中$s_j$为第$j$个字段的训练标准差，$p$为标准差非零的字段数。它衡量输入数据的修改幅度，不是预测误差，不限制在0—1。以下再对三份成品的指标取均值。',
        '**数值解释：** Bike Sharing中Sion的预测RMSE从70.9174升至254.3353；Concrete从10.4326 MPa升至23.5191 MPa。其输入NRMSE分别为1.77233、1.04712，不能称为“小扰动”。Hu对应输入NRMSE只有0.00580548、0.00386862，两者相差数百倍。',
        '**为什么Sion的任务误差大：** 当前两个配置的实际`bound_C=1250`，为了正确恢复消息允许了较大的数值修改。原始记录中，Bike第一份成品的6个滞后输入字段的修改RMSE约223—254，而字段训练标准差约133；Concrete第一份成品的Age字段修改RMSE为198.91，训练标准差64.89。模型实际接收到的是明显改变的输入。这支持“当前可恢复配置的用途代价高”，不支持“小数值误差导致巨大任务损失”。',
        '**选择建议：** 两项回归用途均不优先选Sion当前配置。Concrete还应优先避开Ontology-guided当前配置（RMSE增加39.07%）。不能把Hu单独指定为最佳：Concrete上的QIM、SCPW、NSHGW等任务变化也很小。应从完整表选出用途代价较小的配置，再结合实验一成本与实验三攻击BER缩小范围。',
        task_table('D03'), task_table('D13'),
    ]
    section = replace_section(section, '### E2-2 ', '### E2-3 ', '\n\n'.join(sec2))

    sec3 = [
        '### E2-3 补充检查：哪些方法的排序会随任务模型改变',
        '**“模型不同，结果可能不同”不再单独算核心发现。这里的作用是检查：按原模型选出的方法，换成已测的另一模型后是否仍值得选。** 不增加实验类别。',
        '以下两张表均使用原有同一批水印数据，比较原模型和ExtraTrees。每张展示全部22种兼容方法，按ExtraTrees宏F1下降升序排列；两列名次各自在本模型下计算。负数表示宏F1提高，0表示保持。',
        '**具体影响选择的结果：** Shuttle上，原模型的SelfID宏F1不变，而ExtraTrees下降0.558964个百分点；HGW、QIM、SCPW、NSHGW等在两个模型上都不下降。因此，对于这两个已测模型之间的切换，后者是比SelfID更稳妥的用途保持候选。Sion与Farfoura也出现顺序交换：原模型分别下降0.278969与0.386987，ExtraTrees分别下降0.148104与0.073178。',
        'Gas上，Zhang适配的损失从0.014389扩大到0.225296个百分点，但ATBaM、HGW、Medical-CP和SDHSW在两个模型上均不下降。这里支持一个有限的跨模型候选集合，不声称其中谁在所有模型上最优。Gas的ExtraTrees原始宏F1仅0.453773，仍有类别未被识别，其结果仅代表这两个已测模型。',
    ]
    model_frames = []
    for ds in ['D12', 'D22']:
        g = supp[(supp.dataset == ds) & (supp.kind == 'supplement_model')].groupby('method').mean(numeric_only=True).reset_index()
        g['original_rank'] = ranking(g.original_model_primary)
        g['model_rank'] = ranking(g.primary)
        g = g.sort_values(['primary', 'method'])
        g['dataset'] = ds
        model_frames.append(g)
        sec3 += [f'#### {ds}：全部{len(g)}种方法；ExtraTrees原始宏F1={g.control_F1.iloc[0]:.6f}',
                 table(['ExtraTrees名次', '方法', '原模型名次', '原模型F1下降/百分点', 'ExtraTrees F1下降/百分点'],
                       [[r.model_rank, names[r.method], r.original_rank, r.original_model_primary, r.primary] for r in g.itertuples()])]
    pd.concat(model_frames).to_csv(P / 'current_model_rankings.csv', index=False)
    section = replace_section(section, '### E2-3 ', '### E2-4 ', '\n\n'.join(sec3))

    ag = read('anomaly.csv').groupby('method').mean(numeric_only=True).reset_index()
    ag['coverage'] = np.where(ag.modified_normal > 0, '正常记录有修改', '正常记录未修改')
    ag['rank'] = ag.groupby('coverage').FPR_after.transform(ranking)
    ag = ag.sort_values(['coverage', 'FPR_after', 'method'])
    ag.to_csv(P / 'current_anomaly_rankings.csv', index=False)
    sec4 = [
        '### E2-4 固定阈值异常检测：按误报率选择水印配置',
        '**这是Hydraulic上的机器学习异常检测任务，不是另一个科学计算任务。** 模型先给每条传感器记录一个异常分数，再用预先固定的阈值输出“正常／异常”。共同评分集含54条正常、115条异常。',
        '**这里确实能筛选方法：** 当前Shehab使54条正常记录全部被误报，FPR从0%变为100%；Ontology-guided误报21条，FPR变为38.8889%。另有13种方法修改了正常记录，FPR仍为0%。在要求复用原模型和原告警阈值的场景，应优先从这13种方法中选择，排除上述两项当前配置。',
        '**为什么AUROC/AP看不出差别：** 二者主要评价异常分数排序，27种方法都保持为1；FPR评价固定阈值实际误报了多少正常记录。分数整体移动时，排序可以不变，但正常记录可能跨过阈值。因此这项结果不是“指标应该更多”的泛泛建议，而是指出只按AUROC选方法会漏掉哪些明显失败配置。',
        '全方法结果如下。各组按水印后FPR升序；召回率也完整保留。另12种方法未修改评分范围内的正常记录，单独列组，不把它们当作正常数据已被修改后的零误报证据。',
    ]
    for label, g in ag.groupby('coverage', sort=False):
        sec4 += [f'#### {label}：{len(g)}种方法',
                 table(['组内名次', '方法', 'AUROC/AP前→后', 'FPR前/%', 'FPR后/%', '召回前/%', '召回后/%', '被修改正常记录数'],
                       [[r.rank, names[r.method], '1 / 1 → 1 / 1', r.FPR_before*100, r.FPR_after*100,
                         r.recall_before*100, r.recall_after*100, r.modified_normal] for r in g.itertuples()])]
    section = replace_section(section, '### E2-4 ', '### E2-5 ', '\n\n'.join(sec4))

    cg = supp[(supp.dataset == 'D21') & (supp.kind == 'recluster') & (supp.pair == 'selected')].groupby('method').mean(numeric_only=True).reset_index()
    fixed = read('fixed_clustering.csv').groupby('method').ARI_drop.mean()
    cg['rank'] = ranking(cg.partition_loss)
    cg = cg.sort_values(['partition_loss', 'method'])
    cg.to_csv(P / 'current_reclustering_rankings.csv', index=False)
    sec5 = [
        '### E2-5 RNA-Seq重新聚类：19种配置保持分组，3种改变分组',
        '这里是三个具体的数据处理操作：**分类**＝把数据交给已训练分类器；**固定分组**＝用已有聚类中心给记录分组；**重新聚类**＝用户用收到的数据重新运行K-means、重新计算中心。前两项输出不变，不代表第三项也不变。',
        '**选择依据：** 若用户要重新运行K-means并保持原来的分组，本次22种方法中19种分组完全保持；Shehab、Sion、Ontology-guided平均分别有5.33、11、16.67条记录改变分组（共120条）。应优先从19种保持分组的配置中选择，Li只是其中之一。若用户只运行当前分类器，22种宏F1均不变，应由其他用途或成本区分，不需要拿聚类结果替分类排序。',
        r'表按分组损失$1-ARI(C_0,C_w)$升序排列，0表示分组完全相同。另一列“外部ARI下降”比较聚类与真实类别的一致性：$ARI(y,C_0)-ARI(y,C_w)$，负数表示聚类质量提高。**分组改变和聚类质量下降是两个目标，不能混为一谈。**',
        '每份数据使用原有5组初始化，并各自按SSE选择结果。表中是三份已有成品的均值；19项分组损失的均值和每次结果均为0。Sion部分成品和部分相同初始化下也保持分组，所以这里不写成“该方法必定破坏聚类”。',
        table(['名次', '方法', '分类F1下降/百分点', '固定中心外部ARI下降', '重新聚类分组损失↓', '重新聚类外部ARI下降', '平均改变记录数'],
              [[r.rank, names[r.method], float(data[(data.dataset=='D21') & (data.method==r.method)].task_change.iloc[0]),
                fixed[r.method], r.partition_loss, r.primary, r.aligned_changes] for r in cg.itertuples()]),
        '若用户更在乎聚类与真实标签的一致性，应按“外部ARI下降”读表：Shehab虽然改变分组，其外部ARI反而提高约0.000910。不能因它改变分组就说聚类质量更差。表达Top20集合是另一个计算用途，全部22种方法结果见下一节RNA-Seq表。',
    ]
    section = replace_section(section, '### E2-5 ', '### E2-6 ', '\n\n'.join(sec5))

    # First metric is the explicit sorting key for each scientific use.
    science = {
        'D04': [('E2-03',None,'MHW成员改变/%'),('E2-26',None,'DHW差异RMSE/℃·周')],
        'D07': [('E2-27',None,'速度差异RMSE'),('E2-28',None,'散度差异RMSE')],
        'D09': [('E2-41',None,'能量残差变化RMS/Wh')],
        'D10': [('E2-44',None,'日均PM2.5变化RMS/μg·m⁻³'),('E2-45',None,'峰时间集合损失')],
        'D13': [('E2-42',None,'水胶比变化RMS')],
        'D14': [('E2-39',None,'加速度模长RMSE/g'),('E2-40',None,'频谱TV距离')],
        'D18': [('E2-29',None,'时间差分RMSE/K'),('E2-30',None,'空间差分RMSE/K')],
        'D19': [('E2-31',None,'32日径流量变化RMSE/mm')],
        'D20': [('E2-33',None,'波形RMSE/mV'),('E2-34',None,'时间差分RMSE/mV·s⁻¹'),('E2-35','II','II峰序列改变/%'),('E2-35','V5','V5峰序列改变/%')],
        'D21': [('E2-38',None,'Top20集合损失/%')],
        'D22': [('E2-43',None,'标准化响应RMSE')],
        'D25': [('E2-22',None,'坡度RMSE/度'),('E2-37',None,'坡向RMSE/度')],
    }
    sec6 = [
        '### E2-6 科学计算与信号处理：按用户要保持的计算输出排序',
        '**旧表的“中位数／最大值”是不同水印方法之间的汇总。** 先对一个方法的三份成品取平均，再在各方法之间取中位数和最大值；并非样本预测值的中位数，也不是原始数据本身的最大值。它只能描述整体分布，不足以选方法，因此改为下面12个数据集的全方法数值表。',
        '**这些指标多数测量“计算输出改变了多少”，不是预测模型的准确率。** 例如OISST比较水印前后的事件成员和DHW计算，PTB-XL比较波形、时间差分和峰检测输出，DEM比较坡度和坡向。它们与上面的宏F1、预测RMSE分开使用。',
        '每表按第一个科学指标升序，全部列出的变化／距离指标越小越保持。不同用途可改用本表另一列排序；各指标不相加。每行同时给出当前主任务变化、消息量和修改字段，以便识别“某指标为0是因为没有修改相关字段”的情况。主任务变化单位：分类为F1下降百分点；回归为RMSE相对增加%；OISST为成员改变%；DEM为坡度RMSE。',
        '**怎么选择：** 保持MHW识别，就看OISST的事件改变率；保持峰检测结果，就看PTB-XL的峰序列改变率；保持坡度，就看DEM坡度RMSE。同一配置可以在一列靠前、另一列靠后，例如PTB-XL的QIM波形扰动较小，但II峰序列改变率约2.672%，是该列最大值，不能用波形误差替峰检测用途选择。',
        'Top20集合损失计算每条RNA-Seq记录在选定512个字段中的前20项集合，有多少成员离开原集合，再取平均；不评价集合内部顺序。峰序列指标比较同一检测程序的前后输出，不是相对于人工标注的识别准确率。DEM坡向沿用原有全域有效点定义，平坦位置的角度敏感性需与坡度一起看。',
    ]
    sci_frames = []
    for ds, specs in science.items():
        g = data[data.dataset == ds].copy()
        metric_keys = []
        for definition, variant, label in specs:
            s = pur[(pur.dataset == ds) & (pur.definition_id == definition)]
            s = s[s.variant == variant] if variant else s[s.variant.isna()]
            assert len(s) == len(g) and not s.method.duplicated().any(), (ds, definition, variant)
            key = definition + ('_' + variant if variant else '')
            g[key] = g.method.map(s.set_index('method')['mean'])
            metric_keys.append(key)
        g['science_rank'] = ranking(g[metric_keys[0]])
        g = g.sort_values([metric_keys[0], 'method'])
        sci_frames.append(g[['dataset','method','science_rank']+metric_keys])
        rows = []
        for _, r in g.iterrows():
            fields = json.loads(r.modified_fields)
            field_label = '、'.join(fields) if len(fields) <= 4 else f'{len(fields)}个字段（详见配置CSV）'
            rows.append([r.science_rank, names[r.method], r.message_bits] + [r[k] for k in metric_keys] + [r.task_change, field_label])
        sec6 += [f'#### {ds} {g.iloc[0].dataset_name}：{len(g)}种方法，按“{specs[0][2]}”排序',
                 table(['名次','方法','消息/bit']+[s[2]+'↓' for s in specs]+['主任务变化','实际修改字段'], rows)]
    pd.concat(sci_frames, ignore_index=True).to_csv(P / 'current_scientific_rankings.csv', index=False)
    section = replace_section(section, '### E2-6 ', '### E2-7 ', '\n\n'.join(sec6))

    section = section.replace(
        '共同条件中Hu当前配置的任务代价明显小于Sion',
        '完整表先排除Sion等高代价配置，再从QIM、SCPW、NSHGW等小代价候选结合成本/攻击BER选择').replace(
        'Li当前配置比Sion更能保持本批分组及Top20集合',
        '重新聚类有19项保持分组的并列候选；表达Top20另按集合损失选择').replace(
        '采用该模型下结果；Shuttle/Gas补充模型显示原排名不能直接转移',
        '以实际模型对应列排序；若在两模型之间切换，可优先保留两列均不下降的方法')
    if '### E2-10 ' in section:
        section = section[:section.index('### E2-10 ')]
    extras = ['### E2-10 其余20个数据集的全方法主任务排序',
              'Bike Sharing、Concrete已在E2-2完整列出，这里不重复。合计22个数据集、529个成功配置，另109个不兼容组合逐数据集列出方法名。',
              '**统一读法：** 每个数据集按主任务损失升序排列，同值并列；这是当前成功配置的数值排序，不是统计显著性排名。负数保留为实测改善，细小差距不能据此声称稳定优势。所有结果为三份已有成品的均值，逐份范围见[当前排序与条件CSV](../reports/rp1_experiment2_systematic_v1/current_task_rankings.csv)。',
              '各方法使用自己的已验证恢复参数，输入形状与消息量列在表中，辅助信息、评分输出范围、修改字段和分组ID保留在上述CSV。要作同输入、同消息与同接收端条件的比较时，使用同一`restricted_group_id`；本表不宣称所有配置预算相同。PTB-XL是多标签任务，未定义与单标签Accuracy完全相同的指标，因此不补造Accuracy。']
    extras += [task_table(ds) for ds in sorted(data.dataset.unique()) if ds not in ['D03', 'D13']]
    section += '\n\n' + '\n\n'.join(extras) + '\n\n'
    # Keep the condition explanation in the main conclusions on regeneration.
    condition_path = ROOT / 'reports/rp1_e2_conditions_v1/selection_explanation.md'
    if condition_path.exists():
        section = re.sub(r'<!-- e2-condition-explanation -->.*?<!-- /e2-condition-explanation -->\s*', '', section, flags=re.S)
        explanation = ('<!-- e2-condition-explanation -->\n### E2-条件：为什么任务变化不同，怎样据此选择\n\n'
                       + condition_path.read_text()
                       + '\n完整解释、公式、全方法局部结果见[实验二条件分析](RP1_Experiment2_Condition_Explanation.md)。本轮复用529个配置的统计量、479个配置的缓存预测及298个科学计算配置；没有新增嵌入、训练或攻击。\n'
                       + '<!-- /e2-condition-explanation -->\n\n')
        where = section.index('### E2-1 ')
        section = section[:where] + explanation + section[where:]
    (P / 'experiment2_section.md').write_text(section)
    report = dict(current_task_configurations=len(data), datasets=data.dataset.nunique(),
                  methods=data.method.nunique(), incompatible=29*22-len(data),
                  model_comparisons=sum(len(g) for g in model_frames), anomaly_methods=len(ag),
                  reclustering_methods=len(cg), scientific_datasets=len(science),
                  scientific_configurations=sum(len(g) for g in sci_frames),
                  new_embeddings=0, new_training=0)
    (P / 'selection_tables_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return section


def main():
    text = DOC.read_text()
    a, b = text.index('## 实验二：'), text.index('## E3-A：')
    section = refine(text[a:b])
    text = text[:a] + section + text[b:]
    text = text.replace('二：模型 | Shuttle/Gas的固定补充模型改变了影响大小',
                        '二：模型（补充） | 两模型完整排序与共同保持候选')
    DOC.write_text(text)
    print((P / 'selection_tables_manifest.json').read_text())


if __name__ == '__main__':
    main()
