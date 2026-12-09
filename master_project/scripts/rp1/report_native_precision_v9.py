"""Readable report generated from saved native-condition measurements."""
import native_precision_v9 as n
b=n.b;OUT=n.OUT

def run():
    det=b.rows(OUT/'detection_summary.csv');science=b.rows(OUT/'scientific_results.csv');selected=b.read(OUT/'selection.json')['selected'];verify=b.read(OUT/'verification.json');null=b.read(OUT/'detection300/summary.json')
    assert verify['status']=='PASS' and null['status']=='COMPLETE'
    lines=['# RP1 新保存与扰动条件下的最佳已测表现 v9.0','',
    '日期：2026-10-13。原浮点保存实验全部保留。RP2未启动。本报告中的“最佳”仅限已经测试的参数、数据和检测条件，不代表方法的理论最优性能。',
    '', '## 1. 本轮条件与范围','',
    '- 成品以int16及0.01°C比例因子保存，再从文件读取后检测和评价。Original原始整数编码保持不变。',
    '- 每个修改点的实际扰动严格小于对应Original的产品估计误差标准差。日尺度以整数编码比较，严格相等也判为超限。',
    '- 日尺度保留原53配置，增加31配置，共84配置、13方法、756份年度文件。新增范围在查看本轮科学结果前确定，包括QIM步长、TabularMark分区数与记录数、WGTD区间数、稀疏RCV和较弱SCPW等。未加入按事件选择位置的规则。',
    '- 2013—2021年共3287天、四个区域932格点。选参期2014—2020共2557天；后续检查为2021-01-01至12-24共358天。两个时段此前均已使用，因此不称新的独立确认。',
    '- MHW比较四区域的事件成员、强度等级、完整事件新增/消失、分裂/合并与起止时间；DHW比较大堡礁与加勒比海422格点的每日及7日最高警报等级、4/8°C-weeks阈值和数值差异。沿用原有气候参考与判定规则。',
    '- 日尺度3063484个位置/日期均取得有效、正值err，范围约0.11—0.53°C；不把该范围当作科学无影响证明。',
    '', '## 2. 检测与参数筛选','',
    f'84配置中，{sum(r["eligible"]=="True" for r in det)}配置同时通过保存、逐点扰动及本轮检测筛选。所有配置的失败原因保留，不能由一个参数失败推断整种方法不可行。',
    '', '| 方法（适配版本沿用研究总览） | 已测参数配置 | 同时通过输入限制及检测 |','|---|---:|---:|']
    for meth in sorted({r['method'] for r in det}):
        rr=[r for r in det if r['method']==meth];lines.append(f'| {meth} | {len(rr)} | {sum(r["eligible"]=="True" for r in rr)} |')
    lines+=['',
    '筛选采用9份年度成品的正确检测、Original对照、20组校准密钥和另外60组验证密钥；每组覆盖Original与含水印文件。阈值保留原方法下限，不能只因弱分数比Original稍高就判通过。60组零误接受的单侧95%上界为4.87%。',
    f'按预定规则选出的11个方法/消息条件代表，又使用300组新错误密钥检查2021年固定成品，联合误接受{null["joint_false_families"]}/300，上界{null["joint_upper95"]:.3%}。这是固定宿主与一个嵌入密钥下的条件证据，不是所有时间或所有嵌入密钥的误报保证。',
    '', '## 3. 日尺度代表参数的全部事件结果','',
    '各方法、有效消息量及辅助信息条件分别选参：先使MHW和DHW标签变化比例的较大值最小；平局按保存后输入RMS与配置编号。该排序规则不是安全容差。表中“前/后”分别为2014—2020与2021检查期，变化数单位是“格点×天”，不是独立事件个数。',
    '', '| 方法与消息条件 | 参数编号 | MHW标签变化 前/后 | DHW每日等级变化 前/后 | 选参期输入RMS °C | 两时段全部事件/状态不变 |','|---|---|---:|---:|---:|---|']
    for s in selected:
        rr=[r for r in science if r['point']==s['point']];a=next(r for r in rr if r['period']=='selection');z=next(r for r in rr if r['period']=='temporal_check')
        okay=all(r['all_event_state_unchanged']=='True' for r in rr)
        lines.append(f'| {s["method"]} / {s["cohort"]} | `{s["point"]}` | {a["MHW_changes"]} / {z["MHW_changes"]} | {a["DHW_changes"]} / {z["DHW_changes"]} | {float(a["input_RMS_C"]):.8f} | {"满足" if okay else "不满足"} |')
    lines+=['',
    '**不能把上述所有行直接合并排名。** AK和WGTD是无需Original的存在性检测；TabularMark检测需要完整Original；HGW/GAHSW等消息方法具有不同辅助信息。HGW的128个嵌入bit是重复64个信息bit，不算128个独立信息bit。ST-Mark使用公开几何参考且本轮日尺度为16bit适配。',
    '', '同64个信息bit的已测代表中，HGW（重复嵌入128bit）在选参期MHW与DHW标签变化数均低于QIM和GAHSW，因此是这一组的最强已测事件基线；这不消除三者辅助信息和算法差异。QIM无需逐文件预测器/位置辅助表，可作为另一种更严格检测信息条件的对照。',
    '', '稀疏AK的全场RMS仍可远小于0.01°C，因为只修改极少数值，每个实际修改仍为0.01°C。不能因RMS很小再次排除它。AK在选参期保持所有已比较事件状态，但固定参数在2021年出现4个MHW标签变化。TabularMark用原生支持的较粗分区重新选参后仍可检测，选定代表前后两个时段分别出现5、5个MHW格点日变化。',
    '', '更细的完整事件、区域结果和各任务单项最优结果保存在结果目录。不存在把不同参数的单项最优拼成一个同时最优的方法。',
    '', '## 4. 复核','',
    f'已重新核对全部{verify["packed_files"]}份成品的哈希、整数修改和严格误差条件；每个代表在四区域各固定抽取一条时间序列，与Hobday作者代码的事件边界对照；每个代表另检查24个DHW直接84日累积窗口及警报状态，均通过。Original未覆盖。',
    '', '## 5. 如何据此判断RP2','',
    '目前发现的是一个具体问题：在原产品精度保存、逐点扰动受限、且水印仍可靠检测的条件下，低平均扰动不保证所有MHW/DHW事件标签保持。该问题在64信息bit消息水印中比在稀疏存在性水印中更明显。',
    '', '**值得优先验证的RP2目标：在明确的消息容量与检测条件下，减少或严格保持科学事件判断。** 应以HGW、QIM为64bit主要对照，同时保留稀疏AK与需要Original的TabularMark，展示不同功能要求的区别。不能为了得到失败结论而删除强基线、提高载荷或改阈值。',
    '', '这仍不是新方法创新已成立的证据。下一步先固定目标功能（仅证明水印存在，还是恢复64bit标识；检测允许哪些辅助信息），再使用未用于选参的年份、多个消息和多个嵌入密钥复验强基线。新方案只有在同等检测与信息条件下显著改善事件保持，才有实证优势。少量标签变化也不等同于重大科学后果，应报告临界阈值、完整事件差异和空间位置。',
    '', '## 6. 数据文件','',
    '- [84配置检测与扰动表](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/detection_summary.csv)',
    '- [全部合格配置科学结果](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/scientific_results.csv)',
    '- [代表配置两时段结果](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/selected_results.csv)',
    '- [逐区域结果](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/scientific_regions.csv)',
    '- [300组检测检查](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/detection300/summary.json)',
    '- [独立计算复核记录](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/verification.json)',
    '- [研究方案](/home/gaoyutao/OISSTv2/docs/RP1_Native_Precision_Comparison_Protocol_v9.0.md)', '']
    (n.ROOT/'docs/RP1_Native_Precision_Best_Results_v9.0.md').write_text('\n'.join(lines))
    # Preserve individual minima rather than hiding tradeoffs behind one score.
    best=[]
    for cohort in sorted({r['cohort'] for r in science}):
        peers=[r for r in science if r['cohort']==cohort and r['period']=='selection']
        for metric in ['MHW_rate','DHW_rate','input_RMS_C']:
            chosen=min(peers,key=lambda r:(float(r[metric]),float(r['input_RMS_C']),r['point']))
            best.append(dict(cohort=cohort,metric=metric,point=chosen['point'],value=chosen[metric],method=chosen['method']))
    b.savecsv(OUT/'task_specific_best.csv',best)
if __name__=='__main__':run()
