"""Render condition explanations from the current saved-data analysis."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'reports/rp1_e2_conditions_v1'
DOC=ROOT/'docs/RP1_Experiment2_Condition_Explanation.md'


def fmt(v):
    if isinstance(v,float): return f'{v:.6g}'
    return str(v).replace('|','/')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(fmt,row))+' |' for row in rows])


def main():
    d=pd.read_csv(P/'configuration_conditions.csv')
    s=pd.read_csv(P/'prediction_scope_summary.csv')
    sc=pd.read_csv(P/'science_field_dependencies.csv')
    lin=pd.read_csv(P/'bike_linear_contributions.csv')
    names=pd.read_csv(ROOT/'reports/rp1_core_conclusions_v1/baseline_display_names.csv').set_index('method_id').display_name.to_dict()
    def name(m):return names[m].replace('†','')
    def row(ds,m):return d[(d.dataset==ds)&(d.method==m)].iloc[0]
    def scope(ds,m):return s[(s.dataset==ds)&(s.method==m)].iloc[0]
    far=scope('D24','Farfoura-PEE')
    low=d[(d.method.isin(['HGW','NSHGW','SDHSW']))&(d.primary_metric.isin(['macro_f1_drop_pp','rmse_relative_increase_percent']))]
    compact=f'''| 条件 | 已确认的解释 | 怎样选择 |
|---|---|---|
| 优先保持分类、回归结果 | HGW、NSHGW、SDHSW各覆盖20个任务；单个修改幅度的中位数均约为字段训练标准差的0.001倍。Bike中HGW、NSHGW分别只修改1.73%、0.67%的数值单元 | 把这三者保留为低任务影响候选；调整嵌入密度或幅度后重新核对任务变化 |
| Bike、Concrete需要保持预测误差 | Sion单个修改幅度分别约为字段训练标准差的4.29、3.00倍，RMSE增加258.6%、125.4%；Hu对应幅度仅0.0200、0.0155倍 | 不优先选Sion这两个当前配置；从Hu及完整任务表中的低损失配置继续比较成本、攻击BER |
| 只修改发布数据的一部分 | Forest的Farfoura在全部记录上的标签改变率为{far.full_label_change_percent:.4f}%，实际被修改记录上为{far.modified_label_change_percent:.2f}%；HGW、NSHGW、QIM在被修改记录上仍为0 | 需要保持每批被修改数据时，同时看局部结果；不能只看整份数据的平均分 |
| 用途只读取指定字段或导联 | 12项代表科学计算中，44个配置输出完全不变；其中27个配置未修改该计算所读取的字段 | 可优先选择保留所需字段的已测配置；用途读取其他字段时，重新查对应结果 |
'''
    (P/'selection_explanation.md').write_text(compact)
    lines=['# 实验二：修改条件如何影响数据用途',
        '**目的：解释当前方法差异，为数值型数据所有者选择方法及参数提供依据。** 本轮复用现有数据，不增加数据集、嵌入、模型推理、训练或攻击。',
        f'**范围：** 29种方法、22个数据集、529个当前BER=0配置；分解1587份已有成品的修改比例与幅度；核对625个同条件方法对；从缓存预测补算20个机器学习任务、{len(s)}个配置的评分范围结果。OISST事件计算与DEM坡度不套用逐记录模型输出公式，保留原科学计算结果。',
        '## 1. 本轮得到什么解释',compact,
        '**比较口径：** 均使用同表示无水印数据与当前水印数据比较。每个配置的数值是三份已有成品的均值。Sion/Hu的Bike、Concrete比较已通过同输入、同消息量、同评分范围及接收端信息类别核查。Forest局部分析用于解释各配置自身的评分，不把仅输入行数相同的方法误称为全部条件相同。',
        '## 2. 为什么部分方法的任务变化很小',
        '将输入NRMSE分成两部分：**改了多少数值**，以及**每个被修改数值改了多少**。',
        r'设$\Delta_{ij}=X_{w,ij}-X_{0,ij}$，$s_j$为字段$j$的训练标准差。只对$s_j>0$的字段计算：',
        r'$$p=\frac{\#\{(i,j):\Delta_{ij}\ne0\}}{Nd},\quad A=\sqrt{\frac{\sum_{ij}(\Delta_{ij}/s_j)^2}{\#\{(i,j):\Delta_{ij}\ne0\}}},\quad NRMSE=\sqrt{p}\,A.$$ ',
        '**p是实际修改单元比例；A是被修改单元的标准化RMS幅度。** 例如A=0.001，表示这些修改的RMS幅度为相应字段训练标准差的千分之一。它不是最大修改量，也不是用途容差。没有修改时记p=A=0。恒定字段另保留在字段明细中，不除以零。等式先逐份成品核验，再分别求均值；不能用两个均值的乘积代替逐份计算。',
        '下面汇总共同覆盖的10个分类、10个回归类任务；中位数是20个配置的中位数，不是20次独立复现。',
        table(['方法','任务数据集数','修改单元比例中位数/%','单个修改幅度A中位数','A最小—最大'],
            [[m,len(g),100*g.modified_cell_fraction.median(),g.changed_cell_standardized_rms.median(),f'{g.changed_cell_standardized_rms.min():.6g}—{g.changed_cell_standardized_rms.max():.6g}'] for m,g in low.groupby('method')]),
        'Bike中HGW和NSHGW的A均为0.007497，但修改单元比例分别为1.735%、0.673%，对应输入NRMSE为0.000987、0.000615。**这两个配置的输入误差差异主要来自修改数量。** 两者任务RMSE变化都很小，现有结果不支持把这点细小任务差距当成可靠的优劣差异。',
        '**选择含义：** 保持当前小幅、稀疏修改条件时，HGW、NSHGW、SDHSW值得优先检查。需要增大消息量或修改密度时，当前低影响结果不能直接代替新参数下的评价。反例是NSHGW在Appliances的A达到0.1116，但任务RMSE仍未增加；幅度并不能单独决定任务变化。',
        '## 3. 为什么Sion在部分回归数据上误差很大',
        table(['数据集','方法','修改单元/%','单个修改幅度A','输入NRMSE','任务RMSE增加/%'],
            [[row(ds,m).dataset_name,name(m),100*row(ds,m).modified_cell_fraction,row(ds,m).changed_cell_standardized_rms,row(ds,m).nrmse_full,row(ds,m).task_change] for ds in ['D03','D13'] for m in ['Sion','Hu2009-numeric-adapted']]),
        '**差异主要不在“改了多少位置”，而在“每个位置改得多大”。** Sion在Bike的单个修改幅度约为Hu的215倍，在Concrete约为194倍；当前恢复参数bound_C=1250。这是现有可恢复配置的高用途代价，不是小扰动造成大损失的例子。',
        r'进一步用Bike固定线性模型核对每个字段对预测变化的贡献。模型为$f(X)=b+\sum_j\beta_j X_j$，因此预测变化应等于$\sum_j\beta_j\Delta_j$；26种方法的三份已有成品均与缓存预测一致。Sion的1小时前计数字段对预测变化的RMS贡献最大：',
        table(['输入字段','模型系数','该字段引起的预测变化RMS'],
            [[r.field,r.coefficient,r.component_prediction_rms] for r in lin[lin.method=='Sion'].groupby('field').mean(numeric_only=True).reset_index().sort_values('component_prediction_rms',ascending=False).itertuples()]),
        r'这些字段的贡献存在相关性，不能把各列RMS直接相加。合成后的预测变化RMS为243.21。按$\Delta MSE=\operatorname{mean}(\Delta f^2)+2\operatorname{mean}[(f_0-y)\Delta f]$分解，Sion的任务MSE增加59688.86，其中预测变化平方项为59193.13，原始误差与预测变化的交叉项为495.72。**较大的输入修改确实沿固定模型传递到了预测输出。**',
        '**选择含义：** Bike、Concrete优先排除Sion当前配置；查完整任务表中的其他低损失配置，再比较成本和鲁棒性。这里不能给Sion下全局结论：它在PDEBench的RMSE只增加0.00000381%，在RNA-Seq的分类宏F1不变。单独改变某个字段或参数后的因果效果尚未测量。',
        '## 4. 全体评分会不会掩盖局部影响',
        '**会，但并非所有低变化结果都由此造成。** Forest共有87151条评分记录，512条嵌入输入仅占0.5875%。按各份成品实际修改的记录，重新统计标签改变率和类别概率变化：',
        table(['方法','修改记录均值','全体标签改变/%','被修改记录标签改变/%','全体概率变化RMSE','被修改记录概率变化RMSE'],
            [[name(m),scope('D24',m).modified_records,scope('D24',m).full_label_change_percent,scope('D24',m).modified_label_change_percent,scope('D24',m).full_prediction_rmse,scope('D24',m).modified_prediction_rmse] for m in ['Farfoura-PEE','HGW','NSHGW','QIM']]),
        '**标签改变率**比较水印前后输出的类别是否一致，不是准确率下降。Farfoura全体宏F1仅下降0.007608个百分点，但被修改记录的标签改变率为3.189%。HGW、NSHGW、QIM在实际修改记录上仍没有类别改变，说明它们的低影响不只是被未修改记录稀释。',
        '**回归也保留局部评价：** Bike的Sion在全体记录上的RMSE增加258.6%，在实际修改记录上增加315.1%；HGW分别为0.000475%、0.01545%。这些局部结果描述各方法实际修改的记录，记录集合可能不同，不能把局部损失直接当作严格同样本算法排名。',
        '**时间预测按历史窗口确定影响范围。** Household Power、Beijing、Appliances的评分记录可能读取多条历史输入。以Beijing的Ontology为例，直接嵌入范围包含64.29%的评分记录，但65.06%的预测会读取至少一条参与嵌入的历史记录，其中124个预测的当前记录在嵌入范围外。全体RMSE增加24.20%，这些相关预测上增加36.37%。这是读取依赖造成的范围扩展，不能只按当前行是否被修改来统计。',
        '**选择含义：** 若每次发布只处理一批记录，除了全体宏F1或RMSE，还要检查这一批数据及其相关预测。若直接读取整份数据，保留全体结果；两种分母回答不同问题。',
        '## 5. 科学计算不变，是算法保持了结果，还是没有修改相关字段',
        '**两种情况都有，必须分开解释。** 与当前配置选择表相同，选取12项代表科学计算，核对它们实际读取的字段或导联。298个配置中44个的输出在三份已有成品上均完全不变；其中27个配置未修改该计算读取的字段，另外17个修改了相关字段但仍保持该输出。',
        '下面的0指该项计算输出完全保持，不是整个数据集全部用途保持。',
        table(['数据集','计算指标','配置数','输出不变配置数','其中相关字段未修改','修改相关字段但输出不变'],
            [[d[d.dataset==ds].iloc[0].dataset_name,{'D04':'MHW成员','D07':'速度','D09':'分表外电量','D10':'PM2.5日均值','D13':'水胶比','D14':'加速度模长','D18':'温度时间差分','D19':'32日径流','D20':'II导联峰序列','D21':'Top20集合','D22':'标准化响应','D25':'坡度'}[ds],len(g),int(g.zero_all_products.sum()),int(g.unchanged_by_untouched_inputs.sum()),int(g.zero_all_products.sum()-g.unchanged_by_untouched_inputs.sum())] for ds,g in sc.groupby('dataset')]),
        '**具体例子：** 北京数据的NSHGW、RCV、SDHSW、Shehab均未修改PM2.5，所以其日均PM2.5不变。CAMELS的10个径流保持配置未修改流量字段；PTB-XL有7个峰序列保持配置未修改II导联。反例：PTB-XL的HGW、NSHGW、Zhang修改了II导联，但峰序列仍保持；RNA-Seq的13个Top20保持配置也修改了表达值。',
        '**选择含义：** 对指定字段进行统计或科学计算时，可优先查看不修改该字段的现有配置；但仍需检查这些配置的其他用途和攻击BER。如果计算需要全部字段，就应比较“相关字段确实被修改”时的输出差异。无需为了公平而强制所有方法修改相同字段，更不能把未修改字段得到的0误差称为普遍的科学用途保持能力。',
        '## 6. 条件筛选与独立输入检验',
        '上述条件已用于实际筛选，详见[条件筛选结果](RP1_Conditioned_Selection_Results.md)：Forest同一512条、64位组内，50%更新时，总体宏F1保持选择GAHSW，逐条类别保持选择SCPW，再要求Elevation不修改则选择Hu。时间成本同时报告，不把最低BER等同于所有需求下的最佳方法。',
        '已进一步完成[跨数据集规律与独立输入检验](RP1_Cross_Dataset_Rules_Validation.md)：固定候选后检查PDEBench、ERA5、HIGGS的10组独立输入，并保留DEM容量失败反例。HGW／NSHGW保留低任务损失候选，但相对单选其中一种的实际收益很小；旧QIM强度10不能代替当前强度1。下一步只补ERA5当前QIM等会改变选择的配置，不重跑全矩阵，鲁棒性仍只在Forest。',
        '## 附表A：Forest全部22种兼容方法的局部结果',
        '按被修改记录标签改变率升序，同值不强行分优劣。平均修改记录数可为小数，因为三份成品的修改位置不同。消息量和辅助信息不同的方法保留各自条件。',
        table(['方法','消息/bit','嵌入输入记录数','辅助信息/B','全体宏F1下降/百分点','全体标签改变/%','被修改记录标签改变/%'],
            [[name(r.method),row('D24',r.method).message_bits,row('D24',r.method).input_rows,row('D24',r.method).side_bytes_mean,r.task_change,r.full_label_change_percent,r.modified_label_change_percent] for r in s[s.dataset=='D24'].sort_values(['modified_label_change_percent','method']).itertuples()]),
        '## 附表B：Bike全部26种兼容方法的修改条件',
        '按任务RMSE增加率升序；负数为实测下降。全部在4102条记录上评分，参与嵌入的输入规模和实际修改比例不同。消息与辅助信息差异保留，因此是当前配置比较。',
        table(['方法','消息/bit','嵌入输入记录数','辅助信息/B','修改单元/%','单个修改幅度A','任务RMSE增加/%'],
            [[name(r.method),r.message_bits,r.input_rows,r.side_bytes_mean,100*r.modified_cell_fraction,r.changed_cell_standardized_rms,r.task_change] for r in d[d.dataset=='D03'].sort_values(['task_change','method']).itertuples()]),
        '## 数据与复算',
        '- [529个配置的条件表](../reports/rp1_e2_conditions_v1/configuration_conditions.csv)：所有方法、数据集、修改幅度、比例、消息、输入范围、用途变化。\n- [479个配置的评分范围表](../reports/rp1_e2_conditions_v1/prediction_scope_summary.csv)：20个机器学习任务；对应1437份成品的缓存预测均已对齐。\n- [逐字段修改](../reports/rp1_e2_conditions_v1/field_changes.csv)、[科学计算字段依赖](../reports/rp1_e2_conditions_v1/science_field_dependencies.csv)、[Bike模型贡献](../reports/rp1_e2_conditions_v1/bike_linear_contributions.csv)。\n- [625个同条件方法对](../reports/rp1_e2_conditions_v1/matched_condition_pairs.csv)、[来源及数值核对记录](../reports/rp1_e2_conditions_v1/verification.json)。',
        '复算：`.venv/bin/python scripts/rp1/experiment2_conditions_v1.py`，然后`.venv/bin/python scripts/rp1/render_experiment2_conditions_v1.py`。第一步只读取已有实验数据；第二步更新本报告和摘要。',
        '核对内容包括：修改分解等式、原输入NRMSE一致、缓存输入与索引哈希、对照预测唯一性、评分范围、范围内外预测差异分解、Bike线性贡献及MSE分解。分类缓存区分概率与类别标签；不把类别编码的数值距离解释为预测误差。不对同一数据集的方法对作独立样本显著性检验，也不把观察到的相关关系解释为跨方法因果效应。']
    DOC.write_text('\n\n'.join(lines)+'\n')
    (P/'README.md').write_text('当前实验二条件分析，完整说明见 ../../docs/RP1_Experiment2_Condition_Explanation.md。\n所有 *_repeats.csv 保留逐份成品，summary/configuration 表为三个现有成品的均值。\ninput_coverage_percent 在时间预测中按实际历史输入依赖确定；direct_input_record_percent 为评分行本身是否在嵌入范围。modified_* 仅在能够精确复核实际修改记录的Bike、Forest计算。\n')
    print('WROTE',DOC)


if __name__=='__main__': main()
