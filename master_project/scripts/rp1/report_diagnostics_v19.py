"""Human-facing evidence update for C4/G2 and C5/G1."""
from pathlib import Path
import diagnostics_v19 as d
from diagnostics_v19 import OUT,ROOT,read,rows,csvwrite,dump
def fmt(x,n=6):
    if x in [None,'']:return '未定义'
    return f'{float(x):.{n}g}'
def main():
    gs=rows(OUT/'generation/diagnostic_summary.csv');ps=rows(OUT/'pod/configuration_summary.csv');ss=rows(OUT/'pod/support_sensitivity.csv')
    def metric(method,setting,name,site=2):
        return next(r for r in gs if r['method']==method and r['setting']==setting and r['metric']==name and int(r['site'])==site and r['variant'] in ['standard','original16'])
    configs=[('MUSE','m4'),('TableMark','gap1'),('TabWak','clone2'),('TimeWak','h8')]
    temporal=[];event=[];effects=[]
    for method,setting in configs:
        daily=metric(method,setting,'daily_change_RMS_C');acf=metric(method,setting,'residual_lag1_corr');annual=metric(method,setting,'MHW_days');dur=metric(method,setting,'complete_event_duration_days')
        temporal.append(dict(method=method,setting=setting,site=2,n_tables=daily['n_tables'],U_daily_RMS_C=daily['U_mean'],M_daily_RMS_C=daily['M_mean'],C_daily_RMS_C=daily['C_mean'],
            U_residual_lag1=acf['U_mean'],M_residual_lag1=acf['M_mean'],C_residual_lag1=acf['C_mean'],
            real2025_daily_RMS_C=daily['real2025'],historical_daily_RMS_min=daily['historical_min'],historical_daily_RMS_max=daily['historical_max'],
            real2025_residual_lag1=acf['real2025'],historical_residual_lag1_min=acf['historical_min'],historical_residual_lag1_max=acf['historical_max']))
        event.append(dict(method=method,setting=setting,site=2,U_MHW_days=annual['U_mean'],M_MHW_days=annual['M_mean'],C_MHW_days=annual['C_mean'],
            U_complete_event_duration_days=dur['U_mean'],M_complete_event_duration_days=dur['M_mean'],C_complete_event_duration_days=dur['C_mean']))
        for name in ['daily_change_RMS_C','residual_lag1_corr','MHW_days','complete_event_duration_days']:
            r=metric(method,setting,name)
            effects.append(dict(method=method,setting=setting,site=2,metric=name,UM_W1=r['UM_W1_mean'],UC_W1=r['UC_W1_mean'],MC_W1=r['MC_W1_mean'],
                extra=r['extra_W1_MC_minus_UC_mean'],low=r['extra_W1_MC_minus_UC_low'],high=r['extra_W1_MC_minus_UC_high'],
                signed_M_minus_U=r['signed_M_minus_U_mean'],signed_low=r['signed_M_minus_U_low'],signed_high=r['signed_M_minus_U_high']))
    csvwrite(OUT/'paper/T6_temporal_site2.csv',temporal);csvwrite(OUT/'paper/T7_events_site2.csv',event);csvwrite(OUT/'paper/T8_extra_effect_site2.csv',effects)
    csvwrite(OUT/'paper/T9_POD_support_comparison.csv',ss)
    rc=metric('MUSE','m4','daily_change_RMS_C');ra=metric('MUSE','m4','residual_lag1_corr')
    md=['# RP1 时间结构、事件质量与共同评分位置补充分析 v19.0','',
        '日期：2026-10-20。完成 v18 已安排的 G1 与 G2；对应论文主张 C5 与 C4。固定模型、原生生成成品和已测输入不变，新增的是诊断与评分对照，不增加独立嵌入、模型训练或检测样本。','',
        '## Material Passport','',
        '- Origin Skill：academic-research-suite，执行与统计复核；沿用项目简体中文。',
        '- 设计：[冻结协议](../../configs/rp1/temporal_pod_diagnostics_v19/protocol.json)。分析方案在新诊断结果计算前登记，既有 v16—v18 结果已知，不宣称前瞻性独立验证。',
        '- 来源：[输入绑定清单](source_manifest.json)。保留 U/M/C 原生数组哈希，POD 原模型、系数及检测/输入状态。',
        '- 核验：[G1](verification_G1.json)、[G2](verification_G2.json)、[来源检查](verification_sources.json)。交付完整性另见 delivery_check.json。',
        '- 限定：海温实证；未指定投稿会议/期刊；不新增业务科学容差或“科学可用”认证。','',
        '## 1 本轮完成范围','',
        '| 工作 | 实际完成 | 样本单位与限制 |','|---|---|---|',
        '| G1 生成时间与事件诊断 | 4,712 组 U/M/C 全量原生重放/读取，14,136 个数组哈希匹配；6,512 个地点三元组；40 条真实地点—年度记录（4 地点 × 10 年） | 一张生成表是重复单位；TimeWak 四地点共享表 ID；TableMark 15 身份是原 16 身份子集 |',
        '| G2 固定 POD 共同位置评分 | 121 份成品、363 条旧模型结果重放；1,815 条支持集评分、1,089 条配对比较 | 2022 的 81 份与 2019 的 40 份分开；同一成品的模型行不能当独立重复 |',
        '| 新增训练、独立嵌入、检测校准 | 0 | 本轮重放不扩大原研究的独立样本量 |','',
        '## 2 G1：生成器已有的时间差异与水印附加变化分开解释','',
        'U 是原未标记输出，M 是同次标记输出，C 是 v17 已有的独立未标记输出。固定 1982—2011 年季节均值、事件阈值与 480 日上下文，2025 年为评分年。按 1、7、30 日分别计算原序列和去固定季节项后的相关；日变化能量分为残差、固定季节项和二者交叉项，不对每张生成表重新拟合季节项。',
        '',
        '全部 36 个统计分组、21 项指标保留在 [完整诊断表](generation/diagnostic_summary.csv)。图展示原检测登记身份的全部配置；TableMark 受限 15 身份子集仍在完整表中，不另计独立样本。','',
        '### 时间结构示例：地点 2','',
        '该地点与配置沿用 v18 已展示对象，不按本轮效应大小筛选。数字是各表指标均值的平均；各表先独立计算，未把表内行数当独立重复。','',
        '| 配置 | 表数 | 日变化 RMS U / M / C（℃） | 残差 lag1 U / M / C |','|---|---:|---|---|']
    for r in temporal:
        md.append(f"| {r['method']} {r['setting']} | {r['n_tables']} | "+' / '.join(fmt(r[k]) for k in ['U_daily_RMS_C','M_daily_RMS_C','C_daily_RMS_C'])+' | '+' / '.join(fmt(r[k]) for k in ['U_residual_lag1','M_residual_lag1','C_residual_lag1'])+' |')
    md+=['',f"同地点真实 2012—2020 年日变化 RMS 范围为 {fmt(rc['historical_min'])}—{fmt(rc['historical_max'])} ℃，2025 年为 {fmt(rc['real2025'])} ℃；残差 lag1 历史范围为 {fmt(ra['historical_min'])}—{fmt(ra['historical_max'])}，2025 年为 {fmt(ra['real2025'])}。",
        '在这个地点，MUSE、TableMark 和 TabWak 的 U/C 日变化更小，去固定季节项后的相邻日相关仍较高，呈现较平滑的时间序列特征；TimeWak 的日变化幅度更大。不同生成流程的时间差异方向并不相同，这些特征在未标记输出中已存在。这里描述的是相对于所列真实气候背景的差异，尚未将其分解为训练表示、拟合误差或气候时期漂移的贡献。',
        '真实年度只提供气候背景，时期与训练分布不同，不能把上述区间直接作为质量接受区间，也不能把偏离全部归因于水印。U 与 C 已有的差异属于固定生成流程与真实背景的比较问题；M 相对 U 的变化及相对 C 的额外距离另列。',
        '', '![全配置时间结构](figures/F1_generation_temporal.png)','',
        '### 事件质量：年度成员天数与完整事件持续时间','',
        '| 配置 | 年度 MHW 天数 U / M / C | 完整事件平均持续时间 U / M / C（天） |','|---|---|---|']
    for r in event:
        md.append(f"| {r['method']} {r['setting']} | "+' / '.join(fmt(r[k]) for k in ['U_MHW_days','M_MHW_days','C_MHW_days'])+' | '+' / '.join(fmt(r[k]) for k in ['U_complete_event_duration_days','M_complete_event_duration_days','C_complete_event_duration_days'])+' |')
    md+=['',
        '完整事件的持续时间用全部上下文计算，纳入与评分年重叠的完整事件，不裁到年界；触及输入边界的事件登记为删失，不混入完整持续时间。完整事件分布先在每张表内归一，再按表平均；无完整事件的表不虚构为 0 天，明确保留有效表数、无事件序列及删失数量。它是“以存在完整事件为条件”的持续时间分布，不能代表所有序列。',
        '[完整性/删失登记](generation/event_completeness.csv)与[持续时间分布](generation/event_duration_laws.csv)同时交付；年度 MHW 天数仍覆盖无事件序列。事件起始数沿用原规则，不对闰年作额外归一；年度成员天数沿用 365 天归一。',
        '', '![全配置事件特征](figures/F2_generation_events.png)','',
        '### 附加变化：不能只看非零距离','',
        '对各指标同时计算 D(U,M)、D(U,C)、D(M,C) 的经验 W1；主对照为 D(M,C)−D(U,C)。另列有方向的 M−U 均值差。两者不能互相替代：W1 为非负分布距离，均值差可能抵消。','',
        '| 配置 | 指标 | U–C W1 | M–C W1 | 额外 W1（逐项 95% 区间） |','|---|---|---:|---:|---|']
    for r in effects:
        if r['metric'] not in ['daily_change_RMS_C','MHW_days']:continue
        md.append(f"| {r['method']} {r['setting']} | {r['metric']} | {fmt(r['UC_W1'])} | {fmt(r['MC_W1'])} | {fmt(r['extra'])} [{fmt(r['low'])}, {fmt(r['high'])}] |")
    md+=['',
        '这里的 MHW_days 只度量年度成员天数的 W1。v18 的综合 MHW 距离还包含逐日发生概率曲线 L1，并取二者最大值；两个指标的额外距离不能直接互换，旧用途结论不因此重判。',
        '具体到 TimeWak h8 地点2，MHW年度成员天数的表均值由21.666增至25.3783天，M−U均值差为3.7123天，逐项95%区间[3.3623,4.0727]；相对同一C的额外年度天数W1为2.7709天，[2.5314,3.0191]。完整事件条件平均持续时间也由8.6722增至9.3304天。该证据支持已测配置存在附加事件分布变化，不能直接解释成真实海洋事件多发生了几天。',
        '区间按配对表重抽样；TableMark 在身份内重抽样后按身份权重合并。区间描述固定生成模型下的表间波动，未覆盖训练随机性、真实年份变化或多配置同时保证。区间跨 0 不证明等价，负值不证明科学有益。检测失败与原负例结果没有删去；未进行新的检测。',
        '',
        '## 3 G2：观测条件和评分位置分别控制','',
        '固定 POD 基矩阵、rank=64、相对正则参数 0.01 和三种观测掩码。重新计算 Original 系数并逐项核对保存的候选系数；全部旧评分复现后，再使用预先冻结的相同位置和相同面积权重评分。每个评分集合内采用 float64 归一；旧 float32 权重归一的原结果另行核对，不混淆微小数值差别与科学效应。',
        '',
        '| 评分集合 | 格点数 | 可以回答什么 |','|---|---:|---|',
        '| 三掩码共同隐藏 | 27 | 三种观测条件的局部共同隐藏位置响应 |',
        '| 随机 seed11 / seed23 共同隐藏 | 1,720 | 两随机观测条件在相同隐藏位置的差异 |',
        '| 随机 seed11 / Niño3.4 块共同隐藏 | 108 | 指定两条件的局部差异 |',
        '| 随机 seed23 / Niño3.4 块共同隐藏 | 112 | 指定两条件的局部差异 |',
        '| 全部海洋格点 | 44,219 | 固定全场输出敏感性，包含可观测点，不能称隐藏位置重建性能 |',
        '',
        '统一评分后，不同观测条件的响应仍存在差异，但部分大小关系会改变。[全部配对结果](pod/paired_comparisons.csv)保留每份成品；下表统计从各自隐藏位置改为成对共同隐藏位置时，输出 RMS 的 B−A 方向发生反转的成品数。它是异质配置的覆盖计数，不能解读为优越性概率。',
        '',
        '| 年份 | A / B | 共同隐藏格点 | 方向反转 / 成品数 |','|---|---|---:|---|']
    for r in ss:
        if r['support'].startswith('pair_'):
            md.append(f"| {r['dataset'][-4:]} | {r['model_A']} / {r['model_B']} | {r['cells']} | {r['output_RMS_C_sign_reversals_vs_own']} / {r['n_products']} |")
    md+=['','![POD共同评分对照](figures/F3_POD_shared_support.png)','',
        '### 输出变化不等于重建误差上升','',
        '令 e 为 Original 重建输出减未加水印的 OI.v2 参照场，δ 为标记输入重建输出减 Original 输出。这里的任务参照是原始网格产品，不是无误差的真实海洋状态。在同一评分集合与权重下，精确关系为：',
        '',
        '$$\\Delta\\mathrm{MSE}=\\langle\\delta^2\\rangle_w+2\\langle e\\delta\\rangle_w.$$',
        '',
        '第一项量化输出变化，第二项反映变化与原有误差的方向关系。因此输出确实变化时，任务 RMSE 仍可能上升、下降或接近不变；下降不自动说明水印改善了科学用途。',
        '',
        '以既有 2019 QIM 的 10 份成品为例，下面各行均在三种掩码共同隐藏的 27 个格点评分。平均输出 RMS 与平均 RMSE 变化分开列示：','',
        '| 观测掩码 | 平均输出 RMS（℃） | 平均任务 RMSE 变化（℃） |','|---|---:|---:|']
    for r in ps:
        if r['dataset']=='weekly_2019' and r['point']=='qim_0' and r['support']=='triple_hidden':
            md.append(f"| {r['model']} | {fmt(r['output_RMS_C_mean'])} | {fmt(r['task_RMSE_change_C_mean'])} |")
    md+=['',
        '27 个格点集中于特定局部区域，不能据此排全海域方法名次。相同评分位置消除了这部分比较差异；观测掩码同时改变可见输入和观测求解算子，本轮不把二者进一步拆成单独因果贡献。未新增 LSTM 推理，也不能把 POD 结论外推到预测任务。',
        '',
        '## 4 如何补入论文主张与适用边界','',
        '| 主张 | 本轮新增支持 | 仍不能声称 |','|---|---|---|',
        '| C4 固定模型重建 | 相同位置/权重后仍有观测条件响应差异；部分比较方向受评分区域影响；输出变化与误差变化可由精确分解解释 | 全海域统一排名；纯掩码大小因果效应；小误差自动可用 |',
        '| C5 生成数据 | 日/周/月时间相关与完整事件诊断覆盖所有固定配置；U/C 背景质量与 M 的附加变化分开 | 不同真实气候期构成同一 iid 真值总体；训练种子稳定性；生成科学等价或业务可用 |',
        '',
        '本轮关闭 G1/G2 的首批计算缺口；不是关闭所有外推问题。G3 的 2022 误差资料缺失仍单列。若后续论文要求跨训练随机性或新增真实年份稳定性，再启用 G4 的独立开发/验证协议；不因为本轮发现偏差而自动增加训练、重复到通过，或修改已测阈值。',
        '',
        '下一步优先把 C4/C5 的新增解释并入论文结果与讨论：生成部分讨论未标记流程已有的时间/事件偏差，重建部分采用相同评分位置表作为公平比较证据。只有需要更强结论时才安排相应新增实验；当前不扩大方法或任务范围。',
        '',
        '## 5 文件、重算与完整性','',
        '- [G1 全配置指标/区间](generation/diagnostic_summary.csv)、[真实年度背景](generation/real_annual_context.csv)、[事件完整性](generation/event_completeness.csv)。',
        '- [G2 逐成品评分](pod/scores.csv)、[配对比较](pod/paired_comparisons.csv)、[各配置摘要](pod/configuration_summary.csv)、[逐周分布](pod/weekly_scores.csv)。',
        '- [论文增补表](paper/README.md)；图均提供 PNG/PDF。',
        '- 核心脚本：scripts/rp1/diagnostics_v19.py；汇总、绘图、核验脚本同目录。脚本拒绝覆盖既有结果，复算核验不会重新登记独立试验。',
        '- 运行日志保留方法、完成数量、耗时及错误；神经模型只使用 CUDA。源文件、原生数组与旧指标核对无须业务容差。',
        '- 执行异常：MUSE命令返回143，但2,400组结果与完成记录已写出。未自动重跑；源哈希、全量汇总和预定原生重放另行核验，详见[异常记录](execution/anomalies.json)。不把非零进程状态隐去，也不因此重复计数。',
        '',
        '## 6 统计解释检查（11/11）','',
        '| 检查项 | 本轮处理 |','|---|---|',
        '| Simpson 合并反转 | 年份、地点、方法、配置、身份版本分别呈现，不提供跨组总排名 |',
        '| 生态谬误 | 表级统计不推到单个实际海洋事件；格点行不计独立样本 |',
        '| Berkson 选择偏差 | 全量既有配置纳入；未按检测成功或科学结果筛选 |',
        '| 碰撞变量偏差 | 不以检测/用途通过作为入组条件 |',
        '| 基率忽视 | 原检测状态保留；未推出部署环境阳性预测值 |',
        '| 均值回归 | 复用所有配置与独立未标记 C，不只选极端失败配置 |',
        '| 幸存者偏差 | 检测失败、无完整事件与删失全部登记 |',
        '| 多重寻找 | 完整指标表；逐项区间不作同时推断；无显著性筛选 |',
        '| 分析路径自由度 | 计算前冻结支持集、指标、样本与停止规则；承认既有结果已知 |',
        '| 相关与因果 | 气候时期差异不归因于水印；POD 仅在已控制条件下解释 |',
        '| 反向因果 | 冻结输入→固定模型→评分顺序，不能外推为生态影响因果结论 |',
        '']
    (OUT/'report.md').write_text('\n'.join(md))
    p=OUT/'paper/README.md'
    p.write_text('# 论文增补表与图\n\n对应 v18 的 C4/C5；不是新增方法数量。\n\n'
        '- [T6 地点2时间结构](T6_temporal_site2.csv)：沿用 v18 示例；全配置见完整诊断表。\n'
        '- [T7 地点2事件](T7_events_site2.csv)：完整事件条件分布与年度成员天数并列。\n'
        '- [T8 地点2附加距离与均值变化](T8_extra_effect_site2.csv)：配对表、逐项区间。\n'
        '- [T9 全部POD评分敏感性](T9_POD_support_comparison.csv)：异质成品计数，不是优越性概率。\n'
        '- F1/F2：U/M/C 的各表指标均值与表间10—90%范围；灰带为真实2012—2020年度范围，虚线为2025，不是接受标准。\n'
        '- F3：每点为一份既有成品；横轴各自隐藏区，纵轴成对共同隐藏区；正负是B−A输出RMS关系。坐标采用对称对数，线性区间为±1e-6℃，不是科学容差。\n')
    doc=ROOT/'docs/RP1_Temporal_and_POD_Diagnostics_v19.0.md'
    doc.write_text('# RP1 时间结构、事件质量与共同评分位置补充分析 v19.0\n\n'
        '2026-10-20。G1/G2 已完成；对应 C5 生成数据与 C4 固定重建。\n\n'
        '主报告：[完整结果、解释与边界](../results/rp1_temporal_pod_diagnostics_v19/report.md)。\n\n'
        '- 全量重放4,712组既有U/M/C原生输出，补充日/周/月时间相关、固定季节项分解与完整事件持续时间；40条真实地点—年度记录（4地点×10年）只作气候背景。\n'
        '- 121份周成品、363条固定POD结果完成共同评分位置分析，产生1,815条评分和1,089条配对比较；27格点三者交集只作局部诊断。\n'
        '- 模型、检测阈值、数据和科学任务定义不变；无新增独立嵌入、训练或检测试验。\n\n'
        '论文材料：[增补表/图说明](../results/rp1_temporal_pod_diagnostics_v19/paper/README.md)。\n'
        '核验：[G1](../results/rp1_temporal_pod_diagnostics_v19/verification_G1.json)、[G2](../results/rp1_temporal_pod_diagnostics_v19/verification_G2.json)、[交付检查](../results/rp1_temporal_pod_diagnostics_v19/delivery_check.json)。\n\n'
        'v18的G1/G2状态由计划转为本版已完成；v18冻结材料保留历史状态，见[原安排](RP1_Paper_Results_and_Validation_Plan_v18.0.md)。G3资料来源缺口、G4跨训练/年份稳定性及其他扩展边界仍保留，不自动视为完成。\n')
    dump(OUT/'paper/claim_updates.json',dict(C4=dict(status='G2_completed',new_evidence='Same-support paired analysis and exact error decomposition',limits='Local27;pairwise support;fullfield includes observed;no universal ranking'),
        C5=dict(status='G1_completed',new_evidence='All4712native triplet temporal/event diagnostics and real climate context',limits='Fixed models/single training seed;context is not quality standard'),
        sources='Frozen v13-v17;new analyses do not add independent samples'))
    print('REPORT WRITTEN',flush=True)
if __name__=='__main__':main()
