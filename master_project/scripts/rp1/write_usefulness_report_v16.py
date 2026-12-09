"""Build a readable use table from audited v16 outputs, keeping capabilities."""
import generation_usefulness_v16 as s
g=s.g


def main():
    detection=g.core.rows(s.OUT/'detection_by_scientific_stratum.csv')
    sensitivity=g.core.rows(s.OUT/'tolerance_sensitivity.csv')
    capabilities=g.core.rows(s.v.OUT/'capabilities.csv')
    table=[]
    for r in detection:
        cap=next(c for c in capabilities if c['method']==r['method'] and (r['method']!='TableMark' or c['variant']==r['variant']))
        z=dict(r)
        for name in ['function','free_payload_bits','registered_identities','identity_choice_bits','codeword_bits','native_rows','days','variables',
                     'needs_original_evaluation_data','detector_assets','shared_site_model_file_bytes','shared_neural_model_file_bytes',
                     'shared_normalization_file_bytes','pair_template_numeric_bytes','registry_numeric_bytes','key_bytes','true_noise_supplied_to_detector','neural_training_seeds']:
            z[name]=cap[name]
        for task,tol,prefix in [('MHW_distribution_days',1.,'MHW_1day'),('DHW_states_days',1.,'DHW_state_1day'),('DHW_peak_C_weeks',.1,'DHW_peak_0p1Cweek')]:
            matched=[t for t in sensitivity if all(t[k]==r[k] for k in ['method','site','setting','variant']) and t['task']==task and float(t['tolerance'])==tol]
            z[prefix+'_scientific_met']=int(matched[0]['scientific_met']) if matched else None
            z[prefix+'_joint_met']=int(matched[0]['observed_joint_met']) if matched else None
        z['requirement_origin']='Illustrative declared research tolerances,not operational acceptance;DHW only sites2/3'
        z['quality_status']='descriptive reference comparison only;generator quality acceptance not assessed'
        z['uncertainty']='Full grid has pointwise table-level intervals;TableMark identity-stratified effects,4repeats per identity;no simultaneous bound'
        z['source_capabilities']='results/rp1_detection_audit_v15/capabilities.csv'
        z['source_sensitivity']='results/rp1_generation_usefulness_v16/tolerance_sensitivity.csv'
        table.append(z)
    g.write_csv(s.OUT/'use_comparison.csv',table)
    lines=['# 四项生成适配：同一成品的检测与科学用途 v16','',
        '**已完成四方法全部4712组既有验证数据的联结。** 每组科学计算都先匹配v15原生成品的哈希；检测失败、原身份库和受限身份库均保留。现在可以逐配置回答“满足哪个明确的结果保持情景、在哪一项失败”，同时保留检测证据不足和生成质量限制。','',
        '本轮新增的是科学计算，**没有新增独立嵌入、模型训练或真实测试年份**。从184组已保存数组读取，其余4528组按冻结实现重建且逐数组哈希一致；不要把重建旧数据计为新重复。','',
        '## 范围与使用方式','',
        '| 方法 | 既有测试对 | 每表序列数 | 覆盖 | 检测功能与信息量 |','|---|---:|---:|---|---|',
        '| MUSE | 2400 | 512 | 4地点×m2/m4 | 存在性／密钥模式；不支持任意消息恢复 |',
        '| TableMark | 512 | 512 | 4地点×gap1/gap2；每身份4次 | 16位码字表示16种身份选择；受限版15身份，非16位自由消息 |',
        '| TabWak | 1200 | 512 | 4地点×clone2 | 存在性／密钥模式；固定16维潜表示 |',
        '| TimeWak | 600 | 128 | 四地点联合×h8/h16 | 存在性／密钥模式；一张联合表只计一次 |','',
        '每条序列480天，2025评分365天，前置84天、后置31天。共6512对地点结果、13024份地点级科学计算；TimeWak四地点相关，不能把其样本数乘四。TableMark两身份版本共享同一数据，不是新增方法。23种观测数据主比较继续由v14维护。','',
        '**入口：**[用途对比表（36行）](use_comparison.csv)同列检测功能、消息量、模型／模板／码库辅助信息和不确定性；[逐成品用途要求（14048行）](purpose_requirements.csv)可追溯至原检测记录；[完整容差网格](tolerance_sensitivity.csv)覆盖576个分层情景。模型辅助信息大小沿用v15实际文件／数值数组字节数，未包括所有元数据序列化；不能混同为自由消息载荷。','',
        '## 用途要求与条件比较','',
        'MHW要求年度事件成员天数分布的W1距离、逐日发生比例累计绝对差同时不超过给定天数。DHW状态要求≥4／≥8℃·周的年度天数分布与逐日比例四项差异都满足；DHW峰值单独要求年度最大值分布的W1不超过给定℃·周。完整定义与客观来源见[协议说明](../../docs/RP1_Generation_Usefulness_Linkage_v16.0.md)。','',
        '**下表展示的是研究情景：MHW/DHW状态1天、DHW峰值0.1℃·周，均非领域公认的许可容差。** 数字为“正例检出、规定负例未被接受、该科学情景满足”的联合组数／可发行组数。负例是每组规定的整个负例族；“1%证据”是v15逐配置单侧95%误认率上界是否低于1%，不是业务通过线，也非多配置同时保证。','',
        '| 方法／设置 | 地点 | 版本 | 负例接受 | MHW联合 | DHW状态联合 | DHW峰值联合 | 1%检测证据 |',
        '|---|---:|---|---:|---:|---:|---:|---|']
    for r in table:
        if int(r['site']) not in [2,3]:continue
        n=r['n'];label={'standard':'标准','original16':'16身份','restricted15':'15身份'}[r['variant']]
        counts=[f"{r[k+'_joint_met']}/{n}" for k in ['MHW_1day','DHW_state_1day','DHW_peak_0p1Cweek']]
        lines.append(f"| {r['method']} {r['setting']} | {r['site']} | {label} | {r['negative_accepted']}/{n} | {' | '.join(counts)} | {'已有逐配置证据' if r['configuration_FPR1pct_supported']=='True' else '仍不足'} |")
    lines += ['',
        '表中只展示DHW适用的两个热带地点；全部四地点在CSV中。TableMark受限版每地点／设置排除4组身份0，分母60；身份0记录保留且标注不可发行。配置证据不足与已测成品失败分开，不能将前者填成“0组科学可用”。','',
        '![容差敏感性](figures/joint_sensitivity.png)','',
        '## 已定位的保持与失效条件','',
        '- **检测证据较好仍可能不满足科学情景。** TimeWak h8上一轮负例接受0/300，单侧95%上界约0.994%；要求同一联合表四地点MHW差异均≤1天时，本轮0/300满足，≤5天仍为0/300，放宽到≤20天才为300/300。两个热带地点DHW状态同时≤5天为211/300，DHW峰值同时≤1℃·周为297/300。这些是已声明容差的敏感性结果，不是建议把业务容差放宽到通过为止。详见[联合表统计](TimeWak_joint_sensitivity.csv)。',
        '- **科学变化较小仍可能检测失败。** TableMark地点2/gap1原16身份的64/64组均满足上述三个科学情景，但只有1/64组同时满足规定检测条件；同一批数据中的受限15身份为59/60。去掉身份0改善检测，不能抹去原版479/512的历史负例接受，也不能因此声称受限版已支持1%目标。',
        '- **适用条件依赖用途与地点。** MUSE m4的两个热带地点均有逐配置1%检测证据；在1天MHW情景下均0/300，而1天DHW状态情景分别118/300和230/300，0.1℃·周峰值情景分别76/300和219/300。不能把一种用途的表现代替另一种用途。',
        '- **不能只看平均值。** MUSE地点2/m4的MHW平均变化约+0.0275天，95%表级描述区间[-0.1558,0.2178]；单表天数分布W1中位数1.7793天、95分位3.2882天。平均变化接近零并不意味着每份成品分布相同。',
        '- **TimeWak出现方向性变化。** 地点2/h8的MHW平均增加3.7123天，95%区间[3.3627,4.0919]；h16为+7.7179天，[7.3388,8.1056]。地点3/h8为+2.0322天，[1.8569,2.1939]。这是固定模型和所测链长条件下的观察结果，不能推广为原论文所有实现必然失败。',
        '- **TabWak保留完整失败对照。** 两热带地点均无成品满足1天MHW情景，DHW状态联合分别20/300与168/300；逐配置1%检测证据仍不足。该分支仍有完整科学结果，未因检测不足被删除。','',
        '完整平均变化、逐项95%描述区间和W1分布见[effects.csv](effects.csv)。[案例表](cases.csv)为每个非空“检测／科学情景”组合按首索引选取的事后说明案例，不是另一批独立确认，也不据它估计发生率。','',
        '## 生成质量是单独的限制','',
        '四地点各9份2012—2020实际年度序列，加2025单年，共40份参照。均有完整上下文，历史闰年成员／状态天数换算为365天。**历史年度范围只作背景，不是验收区间。** 模型训练期1982—2006、诊断期2007—2010与参照时期不同，年份间非平稳且相关；尤其不能把2025单年的全部差异归为生成器错误。','',
        '仍有值得优先诊断的现象：地点2的MUSE、TableMark、TabWak未标记数据逐日变化RMS约0.063—0.064℃，低于实际2012—2020各年约0.180—0.257℃；TimeWak h8约0.321℃。同地点2025实际值约0.150℃。地点3的TimeWak h8约0.309℃，历史约0.122—0.167℃，2025约0.077℃。这表明有必要检查表示／生成模型的时间尺度偏差，不能只依据含水印与无水印接近就认可生成质量。','',
        '![生成质量参照](figures/quality_context.png)','',
        '[质量对照](quality_context.csv)同时保存有／无水印、实际单年及历史范围；MHW截断事件和未定义完整持续时间独立登记。生成质量尚无经用途认可的接受标准，本轮没有把这些描述统计变成“科学可用”标签。','',
        '## 不确定性与下一步','',
        '1. 目前测到的是**有限大小生成表之间的差异**。共享随机源控制了部分随机性，但水印方法也会改变候选选择、噪声或簇计数；非零W1包含有限样本差异，不能自动当成生成总体的系统偏差。本轮尚未增加独立“无水印—无水印”对照；它应成为下一步首要补充，用于衡量自然生成波动和表大小效应。',
        '2. 同时针对已见质量差异检查无水印生成器：先做重建表示、残差时间相关和年度分布诊断，再决定是否需要增加表示能力或训练种子。模型修改另开开发与验证，不能把本批测试改到通过。MUSE／TableMark的统计生成器也要保留对应无水印质量对照。',
        '3. 上述对照用于解释现有四项的边界，不自动扩展为跨领域、攻击鲁棒性或未来预报证据。其余5项仍按来源和核心机制缺口推进；23种观测方法及固定模型重建保留原比较身份。实际部署用途另需需求信息，但不阻塞这里的客观测量与条件评价。','',
        '各区间条件于既有固定模型；神经方法每个模型只有一个训练种子。非TableMark的联合比例给逐项Clopper–Pearson区间；TableMark按固定身份分层，不把不同身份混成单一二项保证。多用途、多地点及多指标均无同时覆盖保证。','',
        '## 核验与复算','',
        '[冻结协议](../../configs/rp1/generation_usefulness_v16/protocol.json)、[输入清单](selection.json)、[核验记录](verification.json)、[文件清单](delivery_manifest.json)。所有4712组的数组、摘要及检测关联已检查；每个方法／地点／设置首末成品共44组重放科学计算与原检测，包含56对地点科学结果；与旧科学算子的关键标量交叉核对。40份真实参照另行复算，7项针对性测试通过。','',
        '本轮输出与旧v14/v15结果独立保存；原科学代码、数据和结果哈希保持，只有研究入口与目录导航更新。具体运行入口和文件用途见[README](README.md)。']
    (s.OUT/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
