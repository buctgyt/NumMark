"""Render cross-dataset evidence without creating additional experiments."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_cross_dataset_rules_v1'
DOC=ROOT/'docs/RP1_Cross_Dataset_Rules_Validation.md'


def read(name):return pd.read_csv(OUT/(name+'.csv'))


def f(x):
    if isinstance(x,(float,np.floating)):
        return '—' if np.isnan(x) else f'{x:.6g}'
    return str(x).replace('|','／')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(f(v) for v in r)+' |' for r in rows])


def span(s):return f'{f(s.min())}—{f(s.max())}'


def main():
    x=read('current_conditions');ws=read('within_method_summary')
    sci=read('scientific_field_summary');scope=read('scoring_scope_conditions')
    g=read('independent_configurations');rep=read('independent_repeats');checks=read('independent_rule_check')
    dem=read('dem_capacity_independent');audit=read('independent_configuration_audit')
    names=x.set_index('dataset').dataset_name.to_dict()
    methods=['HGW','NSHGW','SDHSW','QIM']
    selected_ws=ws.set_index('method').loc[methods]
    amp_table=table(['方法','机器学习数据集数','修改单元比例中位数/%','被修改单元标准化幅度A范围','分类最大F1下降/百分点','回归最大RMSE增加/%'],[
        [m,int(r.datasets),r.modified_percent_median,f'{f(r.amplitude_min)}—{f(r.amplitude_max)}',r.macro_f1_max_drop_pp,r.rmse_max_increase_percent]
        for m,r in selected_ws.iterrows()])
    science_table=table(['数据集','已评价配置数','未修改用途所需字段的配置数','这些配置的代表方法','修改所需字段但输出仍不变的配置数'],[
        [names[r.dataset],r.configurations,r.field_preserving,
         '、'.join(str(r.field_preserving_methods).split(';')) if r.field_preserving else '无',
         r.unchanged_outputs-r.field_preserving] for r in sci.itertuples()])
    scope_table=table(['同一方法','数据集','用途涉及评分记录/%','全体RMSE增加/%','相关记录RMSE增加/%'],[
        [r.method,names[r.dataset],r.input_coverage_percent,r.full_task_rmse_increase_percent,r.input_task_rmse_increase_percent]
        for r in scope[(scope.method=='Ontology-guided')&scope.dataset.isin(['D10','D18','D19'])].itertuples()])
    dem_table=table(['区域','方法','消息/bit','有效分组范围','无攻击BER范围','坡度变化RMSE/度'],[
        [region,m,int(a.information_bits.iloc[0]),span(a.eligible_groups) if m=='NSHGW' else '不套用NSHGW分组定义',span(a.BER),span(a.slope_rmse_degrees)]
        for (region,m),a in dem.groupby(['region','method'])])
    indep_table=table(['数据集','方法','独立输入组数','BER范围','任务变化均值的范围','预测输出变化RMSE范围','与当前登记配置一致'],[
        [names[ds],m,len(a),f'{f(a.BER_min.min())}—{f(a.BER_max.max())}',span(a.task_change),span(a.output_rmse),
         '是' if a.current_configuration_aligned.all() else '否：历史参数'] for (ds,m),a in g.groupby(['dataset','method'])])
    strategy=[]
    for strategy_name,label in [('frozen_HGW_NSHGW','保留HGW与NSHGW'),('HGW_only','只保留HGW'),('NSHGW_only','只保留NSHGW'),('QIM_only','只保留旧参数QIM')]:
        a=checks[checks.strategy==strategy_name]
        rg=a[a.dataset!='D23'];cl=a[a.dataset=='D23']
        strategy.append([label,int(a.prior_candidates.iloc[0]),100*a.retains_task_best.mean(),100*a.retains_output_best.mean(),rg.excess_task_harm.max(),cl.excess_task_harm.max()])
    strategy_table=table(['策略','预筛方法数','保留最低正向任务损失的输入组比例/%','保留最小输出变化的输入组比例/%','回归最大额外损失/百分点','分类最大额外损失/百分点'],strategy)
    appendix=[]
    metric_names={'macro_f1_drop_pp':'宏F1下降/百分点','rmse_relative_increase_percent':'RMSE相对增加/%',
                  'mhw_membership_change_percent':'MHW成员变化/%','slope_change_rmse_degrees':'坡度变化RMSE/度'}
    for ds,a in x[x.method.isin(methods)].groupby('dataset'):
        b=a.set_index('method')
        appendix.append([names[ds],metric_names[a.primary_metric.iloc[0]]]+[b.loc[m,'task_change'] if m in b.index else '未兼容' for m in methods])
    appendix_table=table(['数据集','主指标']+methods,appendix)
    # Dataset-level summaries retain native units; do not average F1 points with RMSE percentages.
    txt=rf'''# 跨数据集规律与独立输入检验

更新：2026-11-04。**本轮补“解释条件”，再检验这些条件能否缩小候选范围。** 为数值型数据所有者提供方法及参数选择依据，并保留对其他数据集的扩展能力。

分析范围为当前29种消息／指纹适配、22个数据集、529个成功配置；另复用120份独立输入成品和27份DEM区域结果。零水印及其他检测接口不套用本轮的消息BER筛选。

## 1. 本轮结论

| 条件 | 现有结果支持什么 | 选择时怎么用 | 反例或限制 |
|---|---|---|---|
| 数值精度与修改密度 | HGW、NSHGW、SDHSW在20个机器学习任务中均保持很小的任务变化；很多配置实际只改约1个编码单位，且修改比例低 | 优先检查这类配置，但同时查编码单位相对字段标准差的大小、修改字段及密度 | 1个编码单位不代表统一物理扰动；NSHGW在Appliances的相对修改幅度明显更大，任务RMSE却未增加 |
| 用途读取哪些字段 | 12项科学计算、298个配置中，27个配置没有修改所需字段，输出均不变 | 明确要求某字段不能变时，先筛选保留该字段的配置 | 另外17个配置修改了所需字段，输出仍不变；不能把“改字段”直接等同于“损害用途” |
| 输入规模与消息容量 | Forest的DCT在512条输入时容量不足；NSHGW在等规模DEM区域上也会出现容量不足 | 先核对本方法有效分组能否覆盖消息，再比较用途与成本 | 不能用“数据行数够大”代替容量检查；PDEBench、ERA5、HIGGS的NSHGW独立输入仍BER=0 |
| 任务读取范围 | Ontology在Beijing、ERA5、CAMELS的各自配置中，局部RMSE增幅均高于全体增幅；时间窗口还会扩大相关预测范围 | 对分批发布或窗口预测，同时报告全体结果与相关记录结果 | HGW、NSHGW、QIM在Forest被修改记录上仍没有类别变化；小变化不都是评分范围稀释造成的 |

**独立输入检验结果：** 在PDEBench、ERA5、HIGGS已有10组独立输入中，把4种历史候选预筛为HGW、NSHGW，候选数量减少50%，每组均保留最低正向任务损失和最小输出变化的配置。HGW、NSHGW保存后的BER均为0。

**这个结果说明可以缩小检查范围，不说明已经找到通用最佳方法。** 先按BER排除失败历史配置后，大多数输入的候选实际从3个减至2个。PDEBench中单选方法的额外任务损失仅约10⁻⁸个百分点，不能把形式上的排名胜负夸大成明显收益。历史QIM强度为10，当前为1；当前更低强度的QIM尚未参加这批独立输入比较。

## 2. 数值精度：为什么相同方法换数据后修改幅度会变

设字段编码单位为$q_j$，训练标准差为$s_j$，实际修改比例为$p_j$。如果每个修改值都只改一个编码单位，其标准化RMS幅度为：

$$A_q=\sqrt{{\frac{{\sum_j p_j(q_j/s_j)^2}}{{\sum_j p_j}}}}.$$

用实际成品计算$A$，再与$A_q$比较。全部529个配置均已补入该计算；下表汇总四种共同覆盖20个机器学习任务的方法。**这里的精度是本benchmark的数值编码单位，不是传感器精度。** 不少连续字段按训练标准差的千分之一编码，这本身会使“一单位修改”具有相近的标准化幅度。修改比例使用既有评价输入范围作分母；仅处理其中一部分记录也会降低这个比例，不能全归因于算法自身的稀疏修改。完整表保留嵌入规模及评分规模。

{amp_table}

同一NSHGW在Credit Default、Bike、Appliances上的A分别为0.00000775、0.007497、0.111584；与各自被修改字段的一单位幅度基本一致。差异来自编码单位和被选字段，不能把参数“1”解释为跨数据集相同扰动。

**同一幅度也可能产生不同的总扰动。** Bike的HGW、NSHGW均约修改一个单位，但修改比例分别为1.735%、0.673%；QIM为50.211%。对应任务RMSE变化分别为+0.000475%、−0.000333%、+0.011725%。三者当前均BER=0。该比较解释当前配置，辅助信息等条件仍不同，不是仅改变修改密度的因果实验。

**反例与选择边界：** NSHGW在Appliances虽然A最大，RMSE仍下降0.0592%；QIM在Concrete、ERA5也出现RMSE下降。因此A只能解释修改代价，不能单独预测任务退化。HGW在Online Shoppers的A约为一单位幅度的1.37倍，也不是所有配置恰好只改一单位。选择时先保留小幅、低密度候选，再查看实际任务指标；不设置“低于某幅度即科学可用”的阈值。

## 3. 可修改字段：保留指定计算，往往比全表误差更直接

核查的是**完整嵌入输入中的所需字段**，不是仅检查评分记录。下面列全12项代表计算，详细指标定义及字段名见[完整条件表](../reports/rp1_cross_dataset_rules_v1/scientific_field_conditions.csv)。

{science_table}

同一NSHGW在Beijing保留PM2.5、在CAMELS保留径流字段，因此对应计算不变；在PTB-XL修改II导联，但峰序列仍不变。RNA-Seq有13种配置修改表达值后仍保留Top20集合。**“字段不能修改”与“允许修改但计算结果要保持”是两种需求，筛选方式不能混用。**

这一规则的价值是明确用户允许修改哪里，不是把“输入不变则输出不变”当作新算法发现。它也不是通用排除规则：若只要求计算结果保持，强制字段不变会丢掉上述17个可选配置。

独立输入中，PDEBench的计算读取两个速度字段，ERA5读取温度字段，现有4种历史配置都修改了所需字段。按“所需字段完全不变”要求，候选为空。**本轮没有证据证明字段保护候选能迁移到这些输入**；低任务损失候选不能替代这项要求。

## 4. 容量：同样大小的数据，不一定能保存同样长的消息

Forest的DCT分组参数保持不变、消息64位：512条输入只有16个有效组，48位擦除，BER=0.75；2048条有64组、8192条有256组，两者BER=0。这是已测容量条件，不是所有方法都需要2048条。

DEM采用同样64×64输入、1米最大修改量，沿用原参数和消息。完整三个区域的结果如下；DEM-DCT为16位且需要原始参考，不能据此与64位方法直接公平排名。

{dem_table}

**NSHGW在N40W105只有22—26个可用组，不能覆盖64位消息，导致38—42位擦除。** 容量筛选会排除这个配置，保留QIM等能够完整恢复的配置。原区域和N39W106有64组，NSHGW均BER=0。失败记录中预算投影修改数量为0，不能把失败归因于保存前撤回修改。这里的组数来自已有嵌入诊断；新输入仍须按本方法的实际分组规则核查，尚未实现无需试算即可预测容量的通用规则。

这是跨输入的机制边界；PDEBench、ERA5、HIGGS的NSHGW独立输入均BER=0，是“NSHGW一换输入就失败”的反例。上述证据尚不足以给出跨数据集统一的“每位消息至少多少行”。

## 5. 读取范围：同一方法的全体平均值可能掩盖局部代价

下面保持方法为Ontology，比较其在不同数据集上的当前配置。相关记录指实际读取嵌入输入的评分记录；时间预测还包括读取其历史窗口的记录。

{scope_table}

Beijing中，124条预测的当前行不在嵌入范围内，但其历史窗口读取了嵌入数据。Household Power、Appliances也存在这种窗口依赖。它们支持先按任务读取关系确定评分范围，而不能只按“当前行是否嵌入”分组。

分类任务也有对应现象：局部标签变化率高于全体值的配置出现在Credit Default、Shuttle、HAR、Hydraulic、HIGGS、Forest六个数据集；[全20个任务的范围表](../reports/rp1_cross_dataset_rules_v1/scoring_scope_summary.csv)同时保留未出现这一现象的数据集。Forest的Farfoura全体标签变化率0.0122%，实际修改记录上为3.189%；HGW、NSHGW、QIM在实际修改记录上仍为0。

**选择含义：** 若使用者拿到的是被处理的某一批记录，就查看该批和相关预测的指标；若处理整份数据，全体指标仍有意义。不同方法的局部记录可能不同，不能直接把这些局部值当作同样本公平排名。

## 6. 冻结候选后，独立输入是否仍保留较好的结果

### 6.1 规则与验证范围

在本轮读取独立任务结果前，保存[固定规则](../reports/rp1_cross_dataset_rules_v1/frozen_rules.json)：优先保持任务结果时，先保留HGW、NSHGW；要求保存后BER=0；没有候选则报告无支持结果，不临时替换规则。SDHSW没有这批独立数据的对应成品，不假设它也已验证。

结果早已存在，之前的项目分析可能访问过；**这是固定规则后的回顾性独立输入检查，不是新采样的前瞻验证。** PDEBench使用4个其他模拟文件，ERA5使用2019—2021年，HIGGS使用3个其他记录区间。已重新核对输入ID与原数据不重叠，核对成品哈希，并从保存的预测重算120条任务变化。三组凭据用于观察已有成品差异，不当作三个新数据集。

HGW、NSHGW的构造参数、编码、导出方式、输入形状和消息长度与当前登记配置一致。QIM强度为10而当前为1；Sion也更改过恢复参数或字段处理。这两者保留为历史对照，不冒充当前最小已验证预算配置。

### 6.2 全部历史候选的结果

以下任务变化是每个输入组三份成品的均值，再报告输入组间范围。PDEBench、ERA5为RMSE相对增加百分比；HIGGS为宏F1下降百分点。负数表示指标改善；预测输出变化RMSE另列，不把改善等同输出完全保持。BER范围覆盖全部对应成品。

{indep_table}

辅助信息没有统一：HGW约8.3—8.7KB，NSHGW约3.5—3.8KB，QIM及Sion的登记JSON为空（文件3B）。完整消息均为64位，输入和评分范围保留在[逐份结果](../reports/rp1_cross_dataset_rules_v1/independent_repeats.csv)。没有把文件为空解释为不需要密钥或公共参数。

### 6.3 与简单选择策略比较

用于筛选的损失为$L=\max(0,\Delta)$，只表示“避免任务退化”，不引入领域容差。额外损失为“候选中最小L减去全部BER=0配置中的最小L”；这是**候选集合保留能力**，还不是无需评价就能自动选中最终方法的准确率。回归的额外损失是两个RMSE相对增幅的百分点差；分类是宏F1下降的百分点差。最小输出变化用另一指标独立检查，不混成总分。

{strategy_table}

保留两个候选时，全部10组输入的额外正向任务损失为0。只选HGW在ERA5的最大额外RMSE增幅为0.000058个百分点；只选NSHGW在PDEBench为0.000000050个百分点。**两者的差距很小，这批数据不足以证明同时保留两个候选比固定选其中一个带来明显实际收益。** 保留两个候选的合理用途是给成本、辅助信息及具体输出指标留下选择空间。

旧参数QIM在ERA5的RMSE增幅为0.111%—0.159%，但不能据此排除当前强度1的QIM。HIGGS旧QIM的宏F1还略有改善，说明“输出改变更小”不等于“任务分数更高”。Sion在部分输入中任务变化很小，却有非零BER，因此不进入这些输入的可恢复候选。

**可保留的规则：** 小幅、稀疏修改的HGW／NSHGW可作为当前三类独立输入的用途保持候选；先检查容量和恢复，再按具体用途比较。**尚未得到的规则：** 在所有数值数据集上优于固定默认方法的自动选择器；或在科学数据上同时兼顾成本与鲁棒性的通用推荐。

## 7. 是否需要补实验

不需要扩充数据集数量，也不需要重跑全矩阵。以下两项有明确价值，按顺序安排：

| 优先级 | 数据与方法 | 缺口与最小验证 | 为什么可能改变选择 |
|---|---|---|---|
| 1 | 已有ERA5三个独立年份：当前QIM强度1，与已有HGW／NSHGW比较 | 仅补QIM当前配置的保存后BER、固定预测、温度差分；复用原模型、输入及HGW／NSHGW成品。若要比较时间，只补这三者同输入的嵌入／提取计时 | 旧QIM强度10的任务代价不能代表当前强度1；QIM登记辅助文件为空，可能成为更合适的低辅助信息候选 |
| 2 | CAMELS已有数据内的另一个连续记录区间：当前HGW／NSHGW等实际保留径流字段的少量候选 | 先确认未与现有评分区间重叠，再固定参数检查字段是否仍保持、BER及已有径流计算；不重新训练 | 当前独立输入的4种方法均未满足指定字段不变，字段保护规则的迁移仍缺直接证据 |

第二项是最小补充实验建议，尚未选择新输入或执行。第一项不新增数据下载，也不重新搜索参数。本轮均未新增嵌入、训练、预测或攻击。**鲁棒性继续只在Forest评价。** 科学数据若补成本，可支持“兼容性—用途—成本”的选择；Forest攻击BER仍只能作为该场景下的依据，不能移作ERA5或CAMELS的实测值。

## 附表：四种代表方法在全部22个数据集上的当前用途结果

每行比较该数据集的同类指标；不同任务不横向平均。全部29种方法、529个配置的幅度、比例、参数分组与用途结果见[完整CSV](../reports/rp1_cross_dataset_rules_v1/current_conditions.csv)。本表保留全部数据集，避免只展示有利例子。

{appendix_table}

## 复算与来源

- 提取：`.venv/bin/python scripts/rp1/cross_dataset_rules_v1.py`
- 文档：`.venv/bin/python scripts/rp1/render_cross_dataset_rules_v1.py`
- [来源哈希与检查记录](../reports/rp1_cross_dataset_rules_v1/verification.json)、[配置对应核查](../reports/rp1_cross_dataset_rules_v1/independent_configuration_audit.csv)、[逐输入策略结果](../reports/rp1_cross_dataset_rules_v1/independent_rule_check.csv)、[DEM容量明细](../reports/rp1_cross_dataset_rules_v1/dem_capacity_independent.csv)。

统计解释：本轮为描述性比较；不把数据块或凭据视为独立数据集，不进行多次显著性检验，不把观察到的字段或幅度关联解释为单因素因果效果。当前矩阵只含成功配置，独立验证则保留失败记录；历史参数不与当前配置混合排名。
'''
    DOC.write_text(txt)
    summary='''**2026-11-04已补跨数据集规律与独立输入检验。** [完整报告](RP1_Cross_Dataset_Rules_Validation.md)按精度与修改密度、所需字段、容量、评分范围整理支持与反例。PDEBench、ERA5、HIGGS的10组独立输入中，HGW／NSHGW保存后BER均为0；预筛为两者后仍保留最低正向任务损失和最小输出变化配置。但只选其中一种的额外任务损失也很小，尚不能声称复杂选择优于简单默认策略。

当前最明确的补充是ERA5独立年份上的QIM强度1：旧独立结果用强度10，不能据此排除当前QIM。字段保护规则还需独立连续输入检查。无需扩数据集或重跑全矩阵，鲁棒性仍只在Forest。详见报告第7节。'''
    (OUT/'selection_summary.md').write_text(summary+'\n')
    p=ROOT/'docs/RP1_Current_Configuration_Selection.md'
    text=p.read_text()
    text=re.sub(r'## 4\. .*?\n(?=## 5\.)','## 4. 跨数据集规律与独立输入检验\n\n'+summary+'\n\n',text,flags=re.S)
    p.write_text(text)
    p=ROOT/'docs/RP1_Three_Core_Empirical_Conclusions.md'
    text=p.read_text()
    block='<!-- cross-dataset-rule-validation -->\n'+summary+'\n<!-- /cross-dataset-rule-validation -->\n\n'
    if '<!-- cross-dataset-rule-validation -->' in text:
        text=re.sub(r'<!-- cross-dataset-rule-validation -->.*?<!-- /cross-dataset-rule-validation -->\n*',block,text,flags=re.S)
    else:
        i=text.index('更新：')
        text=text[:i]+block+text[i:]
    p.write_text(text)
    # Keep the skill's validation metadata separate from the reader-facing analysis.
    review=dict(status='ANALYZED',material_passport=dict(sources='verification.json',analysis='existing results only',new_experiments=False),
        statistical_fallacy_review={
            'Simpson':'Task metrics are stratified by dataset; no cross-unit pooled loss.',
            'ecological':'Block/key results are not generalized to a population of datasets.',
            'Berkson':'Current matrix is conditioned on BER=0; independent failures remain visible.',
            'collider':'No causal regression conditioned on recovery success.',
            'base_rate':'No posterior verification probability claimed; numerator/denominator of retention specified.',
            'regression_to_mean':'Historical selection and retrospective status explicit; small improvements not promoted.',
            'survivorship':'Sion failures retained; no task-only recommendation of failed recovery.',
            'look_elsewhere':'All 22 current datasets and 40 independent configurations retained; no p-value mining.',
            'forking_paths':'Rule file frozen; mean positive loss primary, output change separate; no posthoc rule substitution.',
            'correlation_causation':'Precision and modification relationships descriptive; capacity evidence method specific.',
            'reverse_causality':'No learned predictor or causal direction inferred from cross-dataset correlations.'})
    (OUT/'analysis_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    print(DOC)


if __name__=='__main__':main()
