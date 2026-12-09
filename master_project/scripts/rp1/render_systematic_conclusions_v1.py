"""Update the requested main conclusions document from saved analysis tables."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'reports/rp1_experiment2_systematic_v1'
M=ROOT/'reports/rp1_shehab_mechanism_v1'
DOC=ROOT/'docs/RP1_Three_Core_Empirical_Conclusions.md'
def f(x):
    if x is None or (isinstance(x,float) and np.isnan(x)):return '—'
    if isinstance(x,(float,np.floating)):return f'{x:.6g}'
    return str(x).replace('|','/')
def table(h,rows):
    return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(f,r))+' |' for r in rows])
def csv(name):return pd.read_csv(P/name)
def main():
    definitions=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/metric_mapping.csv').set_index('definition_id')
    names=pd.read_csv(ROOT/'reports/rp1_core_conclusions_v1/baseline_display_names.csv').set_index('method_id').display_name.to_dict()
    data=csv('all_configurations.csv');overview=csv('all_dataset_overview.csv');pur=csv('purpose_configurations.csv');ps=csv('purpose_summary.csv')
    anomaly=csv('anomaly.csv');supp=csv('supplementary.csv');fixed=csv('fixed_clustering.csv')
    ag=anomaly.groupby('method').mean(numeric_only=True)
    allsc=data[data.science_change.notna()]
    nunchanged=int(((allsc.task_min.abs()<=1e-12)&(allsc.task_max.abs()<=1e-12)&(allsc.science_min>1e-12)).sum())
    def max_names(d):
        g=data[data.dataset==d];t=g[(g.task_change-g.task_change.max()).abs()<=1e-12]
        if len(t)==len(g):return '全部并列'
        return '、'.join(names[n] for n in t.method) if len(t)<=3 else f'{len(t)}项并列'
    lines=['## 实验二：全部用途结果的系统分析',
      '### E2-0 分析范围与比较规则',
      '**当前主分析覆盖29项消息／指纹实现、22个数据集、529个成功配置和1587份已有成品。** 逐项核对成品哈希登记对应关系，没有重新嵌入或训练。52项指标定义中，45项从当前结果逐条汇总；2项字段统计单列，2项是重复引用，3项涉及历史连续输入或训练用途而单列。Forest另有当前成品的有限训练补充。',
      '其余5项存在性检测实现的110项历史用途结果，以及6项零水印的132项输入核查登记，也在本节末单列；不把它们默默排除，更不把其旧参数当作本轮BER=0配置。',
      '默认比较同表示无水印数据X0与水印数据Xw。原始→表示、表示→水印、原始→水印三种变化保留；下面主表采用表示→水印。每个方法—数据集以三份既有成品的指标均值为一个配置结果，保留范围。三份成品、同一数据集的方法对、重叠时间窗口不是独立数据集。',
      '组内比较核对输入、消息量、表示、固定模型、评分范围和接收端信息类别。625个方法对符合此前登记的分组条件，但实际扰动、修改比例和辅助文件字节数仍可不同；这是成功配置的实际代价比较，不是共同扰动预算下的算法排名。单独输入的极端值用于发现风险，不和其他输入强排名。',
      '[全部配置](../reports/rp1_experiment2_systematic_v1/all_configurations.csv) · [625个组内方法对](../reports/rp1_experiment2_systematic_v1/within_condition_pairs.csv) · [52项定义覆盖核查](../reports/rp1_experiment2_systematic_v1/definition_coverage.csv)。',
      '### E2-1 先看整体：大部分分类配置得分不变，但少数配置有很大代价',
      '“不变”仅指当前宏F1等主指标的数值相同，浮点等值容差为1e−12，不是用途可用标准。回归指标为RMSE相对增加（%）；分类为宏F1下降（百分点）；事件为改变比例（%）；坡度为RMSE（度）。负数代表模型得分改善，不能据此认定嵌入水印具有普遍训练收益。',
      table(['数据集','配置数','指标','最小','中位数','最大','最大值对应配置'],
        [[r.name,r.methods,{'macro_f1_drop_pp':'F1↓/百分点','rmse_relative_increase_percent':'RMSE↑/%','mhw_membership_change_percent':'MHW改变/%','slope_change_rmse_degrees':'坡度RMSE/度'}[r.metric],r.minimum,r.median,r.maximum,max_names(r.dataset)] for r in overview.itertuples()]),
      '**如何理解整体差异：** RNA-Seq的22项配置宏F1都不变；Hydraulic的27项中25项宏F1不变，但Shehab和Ontology-guided各下降83.8565个百分点。PDEBench全部26项的重建RMSE相对增加最大只有0.001556%，不能把小数排名称为明显性能优势。相反，Bike Sharing和Concrete有超过100%的RMSE相对增加，必须查看具体配置。中位数接近0并不能代表所有方法都安全。',
      '完整原始分数、相对变化及绝对RMSE变化见[原始任务分数](../reports/rp1_experiment2_systematic_v1/raw_task_scores.csv)。若基准RMSE很小，应同时解释绝对差；不把不同单位的任务变化直接平均。',
      '### E2-2 条件性发现一：同一对方法，在两项回归用途上明显分开，在分类用途上可能并列',
      '下面每一行均是同一数据集内通过条件核对的Sion与Hu数值适配对照：64位消息、相同输入与评分范围、无需原始数据提取、相同辅助文件类别。输入分别为Bike Sharing的4102×6、Concrete的1030×8、RNA-Seq的801×512。不同数据集的指标不合并。']
    ex=[]
    for d in ['D03','D13','D21']:
        a=data[(data.dataset==d)&(data.method=='Sion')].iloc[0];b=data[(data.dataset==d)&(data.method=='Hu2009-numeric-adapted')].iloc[0]
        assert a.restricted_group_id==b.restricted_group_id
        ex.append([a.dataset_name,'F1下降/百分点' if d=='D21' else 'RMSE相对增加/%',a.task_change,b.task_change,a.nrmse_full,b.nrmse_full])
    lines += [table(['数据集','指标','Sion','Hu et al.','Sion NRMSE','Hu NRMSE'],ex),
      '- **选择依据：** 对这两个回归任务，Hu当前配置更值得优先考虑；Sion当前配置虽然消息恢复正确，但任务代价明显较大。选择Sion时应额外检查这些回归用途，而不能只检查BER。',
      '- **解释与反例：** Sion这两个配置的实际数值扰动也大得多，不能把差异完全归因于方法名称或数据结构。RNA-Seq上两者分类得分并列，是不能省略的反例；本结论不覆盖所有Sion参数和模型。',
      '### E2-3 条件性发现二：换用任务模型，水印影响的大小也会变化',
      'Shuttle和Gas保留了原模型与已冻结的补充模型。它们对同一批当前水印成品评分；下面数值均为宏F1下降百分点，不能把两种模型当成同一模型的重复。']
    mr=[]
    for d,n in [('D12','Ontology-guided'),('D12','SelfID'),('D12','Sion'),('D22','Zhang2011-numeric-adapted'),('D22','Sion'),('D22','QIM')]:
        a=data[(data.dataset==d)&(data.method==n)].iloc[0];g=supp[(supp.dataset==d)&(supp.method==n)&(supp.kind=='supplement_model')]
        mr.append([a.dataset_name,names[n],a.task_change,g.primary.mean(),g.control_F1.mean()])
    lines += [table(['数据集','方法','原模型F1下降','补充模型F1下降','补充模型原F1'],mr),
      '- **选择依据：** 用户已确定模型时，应优先查看该模型或相近任务的结果。例如Shuttle的Ontology-guided损失由1.06788变为6.40335个百分点；原模型下变化很小不能自动推广至另一模型。',
      '- **反例与限制：** Sion在Shuttle补充模型上的损失反而更小，说明更强的模型不一定更敏感。这里只验证了两个数据集的既定模型，不能推出所有模型的排名。',
      '### E2-4 条件性发现三：异常排序不变，固定阈值误报仍可能明显增加',
      'Hydraulic的169条共同评分记录含54条正常、115条异常。27种方法当前配置的AUROC和AP水印前后均为1，但固定阈值下的误报结果不同。这里的阈值是预先冻结的异常检测阈值，不是人为设置的水印数据可用标准。',
      table(['方法','原AUROC/AP','水印后AUROC/AP','原FPR','水印后FPR','被修改正常记录数'],
        [[names[n],'1 / 1','1 / 1','0%',f'{ag.loc[n,"FPR_after"]*100:.4g}%',ag.loc[n,'modified_normal']] for n in ['Shehab','Ontology-guided','QIM','SCPW','Farfoura-PEE']]),
      '- **为什么会这样：** AUROC/AP考察正常与异常分数的相对排序；冻结阈值还依赖分数的绝对位置。现有记录显示正常样本越过阈值，排序仍保留，因此两类指标并不矛盾。',
      '- **选择依据：** 部署已有固定告警阈值时，不能只凭AUROC/AP选方法；应同时核查FPR、召回率和正常样本是否实际被修改。本例不宜选择Shehab当前配置，Ontology-guided也有明确误报代价。',
      '- **反例与限制：** QIM、SCPW等13种配置确实修改了正常记录，FPR仍为0；另外12种方法没有修改评分范围内的正常记录，不能用它们的FPR不变证明修改正常数据也安全。本例不是跨数据集告警性能保证。',
      '[完整异常检测表](../reports/rp1_experiment2_systematic_v1/anomaly.csv)。',
      '### E2-5 条件性发现四：分类、固定分组与重新聚类需要分别评价',
      'RNA-Seq上，22项当前配置的固定分类宏F1均不变，固定聚类中心下的外部ARI也均不变；但重新拟合聚类中心后，部分配置的分组结果改变。每份数据都复用同样5组初始化；按原定SSE选择结果，与逐初始化配对结果分开记录。']
    cr=[]
    for n in ['Li2005-adapted','Sion','Ontology-guided','Shehab']:
        g=supp[(supp.dataset=='D21')&(supp.method==n)&(supp.kind=='recluster')&(supp.pair=='selected')]
        cr.append([names[n],0,fixed[fixed.method==n].ARI_drop.mean(),g.primary.mean(),g.partition_loss.mean(),g.aligned_changes.mean()])
    lines += [table(['方法','分类F1下降','固定中心ARI下降','重新聚类外部ARI下降','分组损失1−ARI','平均改变记录数/120'],cr),
      '- **选择依据：** 若使用者要重新聚类，Li当前配置在这些已测指标上比Sion更值得优先考虑，不能仅根据固定分类并列就认定用途相同。相反，只执行既定分类器时，不能用聚类变化给分类任务强行排名。',
      '- **反例与限制：** Sion重新聚类的分组损失范围为0—0.195664，部分成品未改变；相同初始化中start1、start3也未改变。按SSE挑选的最优初始化可能发生切换，放大最终分组差异。外部ARI变化很小甚至改善，不代表所有分组改变都是质量下降。',
      '表达集合保持仍应单列：Li、Zhang、Sion的Top20损失分别0%、0.166667%、2.375%，Accuracy都保持99.1667%。Top20衡量选定512个表达字段中集合成员变化，不衡量集合内顺序，更不能称为生物功能变化。',
      '[固定聚类](../reports/rp1_experiment2_systematic_v1/fixed_clustering.csv) · [逐初始化重新聚类及模型补充](../reports/rp1_experiment2_systematic_v1/supplementary.csv)。',
      '### E2-6 科学计算：覆盖全部已定义用途，不只选一个RNA例子',
      '下表每格统计先对每个配置的三份成品取均值，再展示配置间中位数与最大值；不是把空间点或重叠窗口作为独立重复。OISST的MHW与DEM的坡度已在主任务表中，不重复计数。',
    ]
    units={26:'℃·周',27:'源速度单位',28:'源网格差分单位',29:'K',30:'K',31:'mm',33:'mV',34:'mV/s',35:'%',37:'度',38:'%',39:'g',40:'0—1',41:'Wh',42:'无量纲',43:'训练尺度',44:'μg/m³',45:'0—1'}
    sr=[]
    for r in ps.itertuples():
        no=int(r.definition_id[3:])
        if no not in units:continue
        q=pur[(pur.definition_id==r.definition_id)&(pur.dataset==r.dataset)]
        if pd.notna(r.variant):q=q[q.variant==r.variant]
        most=q.loc[q['mean'].idxmax()]
        sr.append([r.definition_id,definitions.loc[r.definition_id,'use']+(' '+str(r.variant) if pd.notna(r.variant) else ''),units[no],r.configurations,r.median,r.maximum,names[most.method]])
    lines += [table(['编号','用途','单位','配置数','中位数','最大值','最大值对应配置'],sr),
      '**数值如何用于选择：**',
      '- OISST应同时检查MHW成员和DHW累计量；当前Ontology-guided成员变化16.8622%、DHW差异RMSE 0.959394℃·周，不能只用全局误差概括事件影响。',
      '- PDEBench当前POD重建误差变化很小，但速度与空间导数仍有不同幅度变化；只能说本次固定重建较稳定，不能推断全部数值计算保持。',
      '- ERA5需明确修改字段。RCV等配置的温度差分为0可能因为修改了其他物理字段，不证明该方法扰动温度后仍保持差分；应查看修改字段记录。',
      '- PTB-XL中，QIM的II导联峰序列改变比例均值为2.67223%，而RCV在波形和时间差分指标上变化更大；因此波形RMSE最小和峰检测输出最稳定不是同一个选择目标。峰输出只评价固定程序一致性，没有真实峰标注时不称峰检测准确率。',
      '- DEM须联合报告坡度和坡向。坡向在近乎平坦网格上对扰动敏感，且部分输出无定义；全域坡向RMSE不能脱离有效点数或当成通用适用标准。',
      '- HAR、Household Power、Concrete、Gas和Beijing Air分别保留频谱、累计量、比值、响应结构、日统计与峰时间指标。指标非零本身仅表示输出改变，不自动证明用途失败。',
      f'在有模型任务与代表科学指标的10个数据集、248个配置中，有{nunchanged}个配置三份成品的主任务得分都不变，而对应科学指标都变化。该统计用于说明两种用途并不等价，不表示这{nunchanged}项全部不可用。',
      '[各定义逐配置均值与范围](../reports/rp1_experiment2_systematic_v1/purpose_configurations.csv) · [3390条定义对应测量](../reports/rp1_experiment2_systematic_v1/purpose_measurements.csv) · [完整科学诊断含其他解释指标](../reports/rp1_recovery_evaluation_v1/scientific_metrics.csv)。',
      '### E2-7 均值、方差与数值误差：解释修改，不能替代用途',
      '全部22个数据集的逐字段均值、方差结果已纳入。原单位结果见原始字段表；跨字段汇总仅采用训练标准差标准化后的平均绝对均值变化和方差变化，不能把它们误称为原论文的单一原始均值/方差。',
      '在625个共同条件方法对中，数值误差与截断后的任务损失251对同序、97对反序、277对并列。反序的较严格回归案例差异也可能只有约0.009526个百分点，所以结论是“不能保证严格同序”，不是“小误差普遍造成严重损害”。大的回归损失案例中，Sion的实际扰动也大，是数值误差有参考价值的支持例。',
      '[同范围标准化统计](../reports/rp1_experiment2_systematic_v1/statistics_scaled_summary.csv) · [354294条原单位字段记录](../reports/rp1_recovery_evaluation_v1/field_statistics.csv)。',
      '### E2-8 训练、连续事件、其余水印功能：全部登记，但不混用配置',
      '**当前训练用途：** Forest四方法、512条训练、58102条不重叠测试；LR和ExtraTrees结果单独报告。ExtraTrees宏F1平均下降从0.002742到0.097132个百分点，范围重叠；不形成稳定方法排名。不得与固定模型的评分范围拼成单因素结论。',
      '**历史训练：** HIGGS、Forest、CAMELS的12个方法—数据集训练配置仍保留，但成品和当前成功配置不同。HIGGS/Forest的变化有正有负，CAMELS绝对RMSE变化很小；不能将这些结果移用到当前529个配置。[历史训练汇总](../reports/rp1_experiment2_systematic_v1/historical_training_summary.csv) · [当前训练汇总](../reports/rp1_experiment2_systematic_v1/current_training_summary.csv)。',
      '**历史连续事件：** CAMELS的4方法、3流域、每流域1826天另列。AK、NSHGW、ECGMetadata当前已登记的这批事件成员不变；QIM在两个流域出现最多1天的成员变化（0.0547656%），第三流域不变。它说明接近事件判定边界的位置可能受影响，但不足以证明严重用途退化，也不能代替当前窗口配置的连续事件验证。[独立输入结果](../reports/rp1_experiment2_systematic_v1/historical_continuous_events.csv)。',
      '**5项存在性检测实现：** AK、TabularMark、B2Mark、PKF、MomentCorr共110项历史用途记录单列。登记中AK的22个组合均满足当时原生接受条件；B2Mark只有2个、PKF只有1个，其余两项没有全部凭据均接受的组合。用途影响小但水印功能不满足，不能直接推荐。此分类指当前实现接口，不断言原论文不能恢复消息；PKF还存在原机制与本地配对适配差异。',
      '[110项用途、原生核验与条件](../reports/rp1_experiment2_systematic_v1/presence_historical_results.csv)保留全部结果；不得与本轮不同参数的529项消息配置混合排名。',
      '**6项零水印：** 132项登记中125项有输入未改变记录；另外7项BC2009退化/缺执行记录，不将未核实误写为“数据被修改”。对确实逐值不变的输入，确定性任务与科学程序输出应相同，不需要重复训练来证明；这不等于零水印核验有效，仍需单独检查证书与核验条件。[输入核查记录](../reports/rp1_experiment2_systematic_v1/zero_input_integrity.csv)。',
      '### E2-9 能够支持的方法选择与不能支持的范围',
      table(['使用者需求','当前可用的选择依据','反例或限制'],[
        ['Bike/Concrete回归','共同条件中Hu当前配置的任务代价明显小于Sion','实际扰动不同，不能推为同预算算法定理'],
        ['固定阈值异常告警','先看FPR/召回；Shehab和Ontology当前配置有明显误报代价','12项方法未修改正常样本，不能据零误报证明安全'],
        ['RNA重新聚类/表达集合','Li当前配置比Sion更能保持本批分组及Top20集合','固定分类则并列；不同初始化有反例'],
        ['已确定具体分类模型','采用该模型下结果；Shuttle/Gas补充模型显示原排名不能直接转移','只验证有限模型，不声称跨模型普适'],
        ['科学计算','按目标计算分别选：事件、差分、峰、坡度等，不只看分类或数值误差','保持不等于准确性；缺真实目标或容差时不宣布可用'],
        ['模型训练','暂不按当前小差异强排方法','训练规模和种子有限，保留补充证据']]),
      '上述建议均是已测配置内的条件性选择。此轮系统分析完成了现有结果的覆盖与解释，不等于已经完成新数据、未测模型或全部连续参数上的选择验证。']
    section='\n\n'.join(lines)+'\n\n'
    from experiment2_selection_tables_v1 import refine
    section=refine(section)
    (P/'experiment2_section.md').write_text(section)

    # Mechanism narrative is grounded in replayed decoder internals, not inferred from BER alone.
    a=pd.read_csv(M/'attack_summary.csv');b=pd.read_csv(M/'partition_summary.csv');t=pd.read_csv(M/'thresholds.csv')
    def value(config,attack,col):return a[(a.configuration==config)&(a.attack==attack)].iloc[0][col]
    mech=['## E3-B：Shehab参数反转的机制解释（已重放核查）',
      '**结论：提高参数扩大了未攻击时两种比特的统计间隔，但置零会改变分组分布，使原来的统计顺序反转。高参数配置的反转更明显，因此不能用“扰动更大”直接推出“所有攻击下更鲁棒”。** 这解释当前本地适配，不推广为所有Shehab实现或所有数据。',
      '### 1. 核查条件与结果',
      'Forest CoverType，8192条、64位消息，3份原成品；参数0.25与0.5，其余分区、输入、消息与凭据相同。目标字段为Horizontal_Distance_To_Roadways。重放原有50%删除、更新、置零各30个攻击种子及无攻击条件，共546次解码，与历史BER逐条匹配。没有嵌入、拟合新阈值或增加攻击种子。',
      table(['攻击','低参数BER','高参数BER','低参数错误位比例','低参数未恢复位比例','高参数错误位比例','高参数未恢复位比例'],
        [[{'none':'无攻击','delete':'50%删除','update':'50%更新','zero':'50%置零'}[k]]+[value(c,k,z) for c,z in [('selected','BER'),('upper','BER'),('selected','wrong_fraction'),('selected','erased_fraction'),('upper','wrong_fraction'),('upper','erased_fraction')]] for k in ['none','delete','update','zero']]),
      '这里BER按既定协议把未恢复位计为错误。置零的增加同时来自确定错误与未恢复位，不是只由缺失分组造成；置零和更新仍使用256个分组，删除后平均约245.04组满足最小记录数要求。',
      '### 2. 代码实际如何判决',
      '公开ID和密钥将记录分为256组，每组投票给64位消息中的一个位置。对每组计算：',
      r'\[ q_g=\frac{1}{n_g}\sum_i\mathbf{1}[x_i\geq\mu_g+0.75\sigma_g]. \]',
      '若q_g≥随成品保存的T*，该组投票为1，否则为0；每位消息合并多个分组的多数票，平票记未恢复。提高扰动参数会改变优化后的分布，也会产生不同的原生T*。解码不接收正确消息、不在攻击后重新拟合阈值。',
      '### 3. 删除/更新为什么改善，置零为什么反转',
      '![Shehab：参数、BER与分组统计间隔](../reports/rp1_shehab_mechanism_v1/shehab_parameter_reversal.png)\n\n图左为BER，图右为编码1与编码0分组的平均统计量之差。置零后间隔为负，说明原判决方向下两类分组均值顺序反转；这是同一批攻击记录的机制诊断，不是额外参数搜索。',
      '以下按实际编码比特分组汇总q_g。它们是分组统计量均值，不是BER。q(1)高于q(0)有利于原方向的判决；若次序反过来，就会系统性增加错误。']
    rr=[]
    for k in ['none','delete','update','zero']:
        row=[{'none':'无攻击','delete':'50%删除','update':'50%更新','zero':'50%置零'}[k]]
        for c in ['selected','upper']:
            ss=b[(b.configuration==c)&(b.attack==k)].set_index('intended_bit');q0=ss.loc[0,'tail_mean'];q1=ss.loc[1,'tail_mean'];row += [q0,q1,q1-q0]
        rr.append(row)
    mech += [table(['条件','低q(0)','低q(1)','低间隔','高q(0)','高q(1)','高间隔'],rr),
      '- **无攻击：** 高参数把0/1统计间隔从约0.1816扩大到0.3052；两档配置都能恢复完整消息。',
      '- **删除：** 删除改变样本数及少量有效分组，但保留下来的数值没有被统一替换。高参数仍保持更大的统计间隔，错误投票与平票更少。',
      '- **更新：** 开发集记录数值混入后，两类统计被拉近；高参数仍保留约0.0723的间隔，低参数只有约0.0351，因而高参数总体恢复更好。',
      '- **置零：** 原字段是非负距离。将一半记录设为0，会形成大量零值，同时重新改变每组均值和标准差。接收端比较的是新的均值/标准差门限，不是固定的原数值门限。原本编码0的组，q反而提高；原本编码1的组，q反而下降。两档都出现q(0)>q(1)，高参数负间隔更大。',
      '具体到高参数：编码0的组q从0.1376升至0.2819，编码1的组q从0.4428降至0.2349。其保存T*为0.2711—0.2796，更多0组被误投为1，同时大量1组被投为0。消息位级错误（含未恢复）中，0位错误比例由低参数0.4141升至高参数0.7644，1位两档都很差。',
      '### 4. 是否只是两档阈值不同造成',
      '额外进行了固定成品、只交换两档已保存T*的诊断；没有重新拟合，也没有按攻击结果选最优阈值。',
      table(['50%置零输入','使用自身T*的BER','使用另一档T*的BER'],
        [['低参数成品',value('selected','zero','BER'),value('selected','zero','swap_BER')],['高参数成品',value('upper','zero','BER'),value('upper','zero','swap_BER')]]),
      '高参数成品改用较高的低参数T*后，BER由0.8698降至0.8264，但仍高于低参数原配置0.7224。相同T*下比较也保留高参数较差的方向。因此阈值差异有贡献，但不能单独解释反转；成品的分布变化也是实测原因。交换阈值仅用于分解原因，不能作为未经验证的正式改进方案。',
      '### 5. 对选择的指导与反例',
      '- 若主要是这类删除/更新，可在可承受用途代价时考虑较高参数；Shehab宏F1下降也从0.021843增至0.595577个百分点，需要同时报告。',
      '- 若会发生整条记录数值置零，当前两档Shehab都不理想；不能认为不断增加扰动就能解决。应优先比较其他已支持配置，或另行验证缺失值处理策略，不把它悄悄混入本轮攻击。',
      '- SCPW提高参数时更新与置零BER均略降，是方向反转并非所有方法共有的反例。结论仅限两档参数、该字段、50%攻击的机制诊断；10—90%的原曲线仍可参考，但没有逐强度重做机制分解。',
      '[546次重放](../reports/rp1_shehab_mechanism_v1/replay.csv) · [分组统计](../reports/rp1_shehab_mechanism_v1/partition_summary.csv) · [原生阈值](../reports/rp1_shehab_mechanism_v1/thresholds.csv) · [重放核查及来源](../reports/rp1_shehab_mechanism_v1/verification.json)。',
      '代码依据：[原生统计/多数投票](../SciWaterBench/shehab_v083/method.py)、[连续数值适配](../src/watermark/benchmark/recovery_foundations_v1.py)、[攻击定义](../scripts/rp1/recovery_robustness_v1.py)。']
    mechanism='\n\n'.join(mech)+'\n\n'
    (M/'mechanism_section.md').write_text(mechanism)
    original=DOC.read_text()
    backup=P/'main_document_before_systematic_analysis.md'
    if not backup.exists():backup.write_text(original)
    start=original.index('## 实验二：') if '## 实验二：' in original else original.index('## E2-A：')
    end=original.index('## E3-A：')
    doc=original[:start]+section+original[end:]
    start=doc.index('## E3-B：');end=doc.index('## 2. 用于论文或组会的表达')
    doc=doc[:start]+mechanism+doc[end:]
    begin=doc.index('## 1. ');end=doc.index('## E1-A：')
    overview_text='''## 1. 当前经验性结果概览

本轮优先阅读本页的“实验二：全部用途结果的系统分析”和“E3-B：Shehab参数反转的机制解释”。完整数值直接集中在本页，CSV仅用于复核。

| 实验 | 当前结果 | 方法选择意义 |
|---|---|---|
| 一 | 已验证兼容配置与成本分组比较 | 按实际输入查成功配置，在同规模下比较嵌入/提取时间 |
| 二：回归 | Sion/Hu在两个共同条件回归任务中明显分开，RNA分类则并列 | 按具体任务选，不把一个用途的排序移用到其他用途 |
| 二：模型（补充） | 两模型完整排序与共同保持候选 | 对已确定模型优先使用相应模型结果 |
| 二：异常检测 | AUROC/AP不变，FPR仍可能显著增加 | 固定告警阈值场景必须检查误报、召回及正常样本修改情况 |
| 二：聚类/科学计算 | 固定分类并列时，重新聚类、集合、差分与峰等输出仍有差异 | 以使用者真正执行的计算为依据 |
| 三：参数 | Shehab高参数改善删除/更新，却在置零下出现更强的统计次序反转 | 按攻击操作选参数，不把扰动增加等同普遍鲁棒性提高 |

'''
    doc=doc[:begin]+overview_text+doc[end:]
    first=doc.index('更新：');last=doc.index('\n\n所有方法均指')
    doc=doc[:first]+'''更新：2026-11-03。**已完成实验二全范围结果分析，以及Shehab参数反转的解码机制核查。** 当前529项成功配置、其余功能的历史结果、训练及独立连续输入分开报告。Shehab重放546次既有解码；没有新增嵌入、参数搜索、模型训练或攻击种子。

配置与成本完整补表：[全方法BER=0配置表](RP1_Compatibility_Configuration_Table.md)、[成本Top3与前轮核查](RP1_Three_Core_Review_v2.md)。本页为经验结论主文档。'''+doc[last:]
    first=doc.index('## 2. 用于论文或组会的表达');last=doc.index('## 3. 复算与来源')
    doc=doc[:first]+'''## 2. 用于论文或组会的表达

> 本benchmark的选择依据需要限定输入、模型、用途和攻击操作。在共同条件下，某些方法在回归任务上有明显代价，而在分类上并列；异常排序得分不变也可能增加固定阈值误报；固定分类和分组不能代替重新聚类及科学计算评价。参数方面，Shehab增大扰动虽改善删除和更新恢复，却因置零后的分组统计次序反转而恶化恢复。因此应按实际用途和数据修改操作比较已验证配置。

这些是已测适配与配置的经验结果，不是通用可用标准或所有数据上的方法优劣。没有证据支持的稳定排名不强行给出；训练用途的小差异与未变化案例保留。

'''+doc[last:]
    doc += '\n本轮分析脚本：[实验二全部结果](../scripts/rp1/experiment2_systematic_v1.py)、[Shehab重放诊断](../scripts/rp1/shehab_reversal_diagnosis_v1.py)、[主文档生成](../scripts/rp1/render_systematic_conclusions_v1.py)。\n'
    # Do not append duplicate source notes when rerunning.
    note='本轮分析脚本：'
    if doc.count(note)>1:
        first=doc.index(note);end=doc.index('\n',first)
        doc=doc[:first]+doc[end+1:]
    DOC.write_text(doc)
    print('Updated',DOC,'lines',len(doc.splitlines()))

if __name__=='__main__':main()
