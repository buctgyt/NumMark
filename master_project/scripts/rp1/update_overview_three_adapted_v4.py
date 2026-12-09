"""Update current research overview after verified v4 results exist."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
def run():
    assert json.loads((ROOT/'results/rp1_event_state_common_v4/verification.json').read_text())['status']=='PASS'
    p=ROOT/'docs/RP1_Research_Overview.md';s=p.read_text().replace('版本：1.6','版本：1.7')
    first=s.index('## 研究目标与当前状态');last=s.index('**来源与状态分开填写**')
    new='''## 研究目标与当前状态

**当前已完成16个登记方法条目的共同事件/状态评价：五类周尺度判定93组参数，日尺度MHW/DHW各55组参数。** 本轮按用户明确授权加入SCPW、GAHSW、Farfoura-PEE的OISST适配版；三者不再因“尚未逐式复现原论文”留空，但必须用适配名称。纯数值科学指标暂缓扩展，RP2暂停。[本轮结果](/home/gaoyutao/OISSTv2/docs/RP1_Three_Adapted_Baseline_Results_v4.0.md)；[16方法覆盖表](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/method_task_coverage.csv)。

RP1比较正常检测、科学结果保持及下游任务表现，不预设所有方法都失败。16条目包含基础机制、项目方法及明确适配版，不是16篇原论文的完整复现。“完成评价”与“检测通过”分开。

- **本轮三种适配已完成**：每方法三组参数，合计63份周文件和81份日文件；144/144文件消息完整恢复，正确密钥Original未接受。各分支独立60组错误密钥没有误接受；仍只验证了一个嵌入密钥。GAHSW、Farfoura保存后可精确恢复原数值，科学评价使用含水印数据。
- **日尺度结果总计16方法55配置、495份文件**：43配置通过本轮完整检测检查；55配置均有部分MHW或DHW标签变化，不能直接解释为严重科学损害。四区域932格点、2014—2020，DHW仅两个热带框422格点；不是全球或官方珊瑚预警产品。
- **周尺度五类状态总计16方法93配置**：沿用同一364周、七区域与Original气候参考。全部有部分格点周标签变化，区域和持续状态是否保持按参数分别列出；不把单一参数结论推广到全部方法。
- **适配边界已明示**：SCPW保留分组、good-number、相关噪声修改和GA结构，但不宣称成品有限样本统计量严格保持；GAHSW使用真实相邻时刻两属性及固定规模GA；Farfoura新增位置表，属于半盲适配。不能将这些适配结果写成原论文方法必然失败。
- **旧检测问题继续保留**：ST-Mark原216bit在daily研究框内容量不足，另列16bit版本；Shehab最弱配置有一年未完整检出；SS部分弱参数未检出；PKF校准后仍有误报或漏检。科学结果已计算，检测失败不再造成表格空白。
- weekly预测/缺测重建仍只有Original新基线，水印输入未比较；既有LSTM-SDEIM结果另行保留。事件/状态全方法覆盖不代表全部学习任务或暂缓纯数值指标完成。跨密钥、跨条件的重复性验证仍有待后续开展。
- daily OISST v2.1原数据已复制检查，1982-01-01—2026-06-18；SST可用，171天海冰全缺测。旧低扰动实验及旧报告均保留，未推进RP2。

'''
    s=s[:first]+new+s[last:]
    updates={
    'SCPW-OISST-adapted':('[原论文](https://doi.org/10.1109/TKDE.2023.3324932)公开结构、关联专利与第三方实现作为来源；具体补充规则见[适配定义](/home/gaoyutao/OISSTv2/docs/RP1_Three_Baseline_Adaptations_v4.0.md)。非逐式复现。','三组残差噪声参数均完成七类共同评价，21/21周文件和27/27日文件检出，60组错误密钥无误接受。有限样本统计量严格保持不作保证。'),
    'GAHSW-OISST-adapted':('[原论文](https://doi.org/10.1109/TKDE.2018.2851517)的GA与直方图移位；OISST两属性及边界/搜索参数明确适配。','32/48/64bit三配置完成七类共同评价；21/21周文件、27/27日文件检出，原数值精确恢复。'),
    'Farfoura-PEE-OISST-adapted':('[原论文](https://doi.org/10.1016/j.eswa.2011.09.005)的小数PEE；本地增加有界预测、负值及位置表，明确为半盲适配。','三个选择比例完成七类共同评价；21/21周文件、27/27日文件检出，保存后原数值精确恢复；初次恢复实现错误已修正并保留记录。')}
    lines=[]
    for line in s.splitlines():
        if line.startswith('| √ |'):
            a=line.split('|');name=a[2].strip()
            if name in updates:a[-3]=' '+updates[name][0]+' ';a[-2]=' '+updates[name][1]+' ';line='|'.join(a)
        lines.append(line)
    s='\n'.join(lines)+'\n'
    # Update current metric/task sections only; dated history stays intact.
    boundary=s.index('| 2026-10-12，v1.6 |');current,history=s[:boundary],s[boundary:]
    current=current.replace('13方法84配置','16方法93配置').replace('13方法46配置','16方法55配置').replace('84配置均有标签变化','93配置均有标签变化')
    current=current.replace('其余3个方法仍缺完整实现，检测失败的已有候选也已评价','三种新增适配已补齐，检测失败候选也已评价')
    current=current.replace('待适配方法的论文入口不等于已完成全文复现核验；详细来源与代码问题见','三种原待适配方法现已完成明确适配版，仍不等于原论文全文逐式复现；旧来源与代码问题见')
    current=current.replace('均注明OISST适配，剩余方法缺口见覆盖表','均注明OISST适配，全部登记方法的共同结果见最新覆盖表')
    current=current.replace('| 尚未完成的内容 | 具体原因 | 接下来需要完成的工作 |','| 项目 | 当前状态与原因 | 后续工作 |')
    current=current.replace('日尺度第一轮已完成，也不代表所有方法和全部日数据已评价。','目前已完成全部16个登记方法适配版本在既定研究框和时段内的日尺度共同评价，但不代表全球、全部年份或每种可能参数均已评价。')
    old_priority='2. **补齐各方法的事件/状态覆盖**：weekly五类已覆盖10方法，daily两类仍覆盖5方法。下一步优先将HGW、时间小波＋QIM等已有实现适配到daily，在正常保存和检测确认后补MHW/DHW；随后处理其余方法。B²Mark另缺完整364周weekly候选。一个任务首轮完成不等于全部baseline完成。'
    current=current.replace(old_priority,'2. **共同覆盖已补齐，分析实际变化及检测限制**：16个登记方法条目的适配实现都有五类weekly和两类daily结果，分别为93组、55组参数。保留检测失败配置；后续重复实验采用相同区域、阈值和事件定义，不因结果改规则。')
    old_latest='最新：[72组配置的事件/状态共同评价](/home/gaoyutao/OISSTv2/docs/RP1_Event_State_Coverage_Results_v2.0.md)；[逐方法覆盖与缺口](/home/gaoyutao/OISSTv2/results/rp1_event_state_coverage_v2/method_task_coverage.csv)；[逐配置判断](/home/gaoyutao/OISSTv2/results/rp1_event_state_coverage_v2/point_summary.csv)。'
    current=current.replace(old_latest,'最新：[三种适配baseline及共同评价结果](/home/gaoyutao/OISSTv2/docs/RP1_Three_Adapted_Baseline_Results_v4.0.md)；[16方法共同覆盖](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/method_task_coverage.csv)；[93组周配置](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/weekly_point_results.csv)；[55组日配置](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/daily_point_results.csv)。')
    replacements={
      '相对Niño3.4持续状态的其他方法覆盖':'| 相对Niño3.4持续状态的其他方法覆盖 | 16方法93配置已完成，包括三种明确适配版 | 本项覆盖已补齐；后续跨密钥验证保持同一规则 |',
      '日尺度 MHW、HotSpot/DHW 的其余方法覆盖':'| 日尺度 MHW、HotSpot/DHW 的其余方法覆盖 | 16方法55配置已完成，含检测失败候选 | 本项覆盖已补齐；后续分析事件整体变化与严格标签变化的区别 |',
      '格点周暖异常的其他方法覆盖':'| 格点周暖异常的其他方法覆盖 | 16方法93配置已完成；最严重连续子区扩展仍暂缓 | 保留实际变化与阈值附近案例，不再增加指标名称 |'}
    ls=[]
    for line in current.splitlines():
        if line.startswith('| ') and line.split('|')[1].strip() in replacements:line=replacements[line.split('|')[1].strip()]
        ls.append(line)
    s='\n'.join(ls)+'\n'+'| 2026-10-12，v1.7 | 按用户授权加入SCPW/GAHSW/Farfoura三种适配baseline，144份新候选通过检测与验证；七类事件覆盖全部16条目，93组周配置、55组日配置。适配不冒充论文逐式复现，旧失败和RP2暂停状态保留。 |\n'+history
    p.write_text(s)
    p=ROOT/'research_points/RP1_OceanWaterBench/README.md';s=p.read_text();pos=s.index('- **[');s=s[:pos]+'''- **[三种适配baseline结果 v4.0](/home/gaoyutao/OISSTv2/docs/RP1_Three_Adapted_Baseline_Results_v4.0.md)**：SCPW、GAHSW、Farfoura-PEE均以明确OISST适配版纳入；144份新候选全部检出，七类事件/状态覆盖现为16方法、93组周配置和55组日配置。旧检测失败保留，暂缓指标及学习任务不冒称完成；[最新覆盖表](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/method_task_coverage.csv)。
'''+s[pos:];p.write_text(s)
    p=ROOT/'configs/rp1/rp1_adapted_baseline_registry_v4.json';reg=json.loads(p.read_text());reg['status']='IMPLEMENTED_AND_COMMON_EVENT_EVALUATION_COMPLETE';reg['results']='docs/RP1_Three_Adapted_Baseline_Results_v4.0.md';reg['verification']='results/rp1_event_state_common_v4/verification.json';reg['daily_parameters']='configs/rp1/rp1_three_adapted_daily_v4.json';p.write_text(json.dumps(reg,ensure_ascii=False,indent=2)+'\n')
    print('Overview1.7 and three baseline entries updated',flush=True)
if __name__=='__main__':run()
