"""Integrate new results into the two maintained overview documents."""
from pathlib import Path
import native_precision_v9 as n
b=n.b;ROOT=n.ROOT;OUT=n.OUT

def run():
    report=ROOT/'docs/RP1_Native_Precision_Best_Results_v9.0.md'
    s=report.read_text();extra='''
## 7. 周尺度：满足新条件的已测表现

79配置均完成0.01°C成品保存和实际扰动检查。39配置通过输入条件，其中包含保存后水印已被抹除的配置；27配置存在明确超限，13配置因修改了误差尚不能可靠对应的位置而为“证据不足”。最终16配置同时具有通过输入条件、成品数值与历史候选完全一致、历史正确检测和误报证据，来自AK、HGW和GAHSW。其余配置没有被解释为整种方法不可行。

周尺度误差是归一化误差方差，不能直接当°C。依据OI.v2说明，使用官方第一猜测误差标准差乘以归一化误差方差的平方根。PSL原文件中287205个研究位置/日期被掩膜；逐周查找官方二进制档案后，仅在日期、网格及该点SST在原存储精度内相符时补回原始误差值，恢复287168个。仍有37/16095716个位置未补值，不用任意常数替代。有效σ约0.03187—0.74185°C。原始二进制与PSL还存在版本/打包差异，因此有效PSL误差不被整体替换。

依据：[OI.v2归一化方差与第一猜测误差关系，第6.1节](https://daac.ornl.gov/ISLSCP_II/guides/sea_surface_temp_1deg.html)、[NOAA官方文件结构](https://ftp.emc.ncep.noaa.gov/cmb/sst/oisst_v2/OIv2.info.asc)、[旧二进制档案](https://ftp.emc.ncep.noaa.gov/cmb/sst/oisst_v2/)、[2020年后CPC档案](https://ftp.cpc.ncep.noaa.gov/precip/PORT/sst/oisst_v2/)。原始下载文件、哈希与逐点对应检查保留在weekly/sources及raw_error_verification.json。

以下使用相同固定参数展示364周结果，LSTM列是10个已训练模型种子的平均值。区域标签包括原有区域周暖异常、相对Niño3.4、IOD；格点暖异常是既有周尺度适配任务，不是日尺度MHW。任务误差变化与输出变化须分开解释。

| 条件与方法 | 参数 | 区域暖异常标签变化 | 格点周暖异常标签变化 | LSTM输出差异RMS °C | LSTM任务RMSE变化 °C |
|---|---|---:|---:|---:|---:|
| 存在性：AK | γ=10001，ξ=1 | 0 | 103 | 0.00003259 | +0.0000003545 |
| 64bit：HGW | profile B，64信息bit | 0 | 3506 | 0.00044673 | +0.0000005685 |
| 64bit：GAHSW | 64信息bit | 0 | 5165 | 0.00013811 | −0.0000002296 |

**周尺度64bit组没有一个各项最优的方法：**HGW改变的格点标签少，GAHSW的LSTM输出变化更小。传统1/4/8周预测、9种缺测条件重建、DSOVT时变观测适配、原有科学指标也已按同一16配置汇总，共464条全局任务记录；另外列出各任务最佳参数和固定代表的全部任务结果。连续指标没有新增科学容差，不能只因变化很小就统一标“满足”。

这里可以复用原任务结果的原因是**全部成品SST数值逐一相同**，不是凭扰动小推断结果相同。通过输入条件但数值发生变化的配置，没有一个同时满足新的7/7正样本检测要求，因此本轮没有新增神经网络推理或训练。GPU驱动检查通过；未使用CPU替代神经网络。准备的GPU运行程序未触发，不计为完成实验。

周尺度AK/HGW的历史误报证据仍主要是首52周，GAHSW为完整7×52周；数值相同不扩大原误报验证范围。因此该表是有明确证据边界的最佳已测表现，不能用于全周期等误报率的最终优越性结论。日尺度300组新误报验证也不能代替周尺度验证。QIM等修改到37个未解决位置的候选仍为证据不足，不据此宣称其科学效果差。

结果：[周79配置判断](../results/rp1_native_precision_v9/weekly/results.csv)、[16配置全部任务](../results/rp1_native_precision_v9/weekly/all_task_results.csv)、[各任务单项最优](../results/rp1_native_precision_v9/weekly/task_specific_best.csv)、[固定代表全部任务](../results/rp1_native_precision_v9/weekly/LSTM_selected_all_tasks.csv)。

## 8. 一个具体的事件变化例子

稀疏AK在加勒比海19.625°N、292.875°E，将2021-10-28的SST从约29.01°C改为29.00°C，当地当天MHW阈值约29.00416°C，对应err约0.11°C。该修改满足两项输入条件，却跨过事件阈值，并因连续天数与短间断合并规则，使10月25—28日共4个标签变化，其中3天的SST本身没有修改。**因此“每个改变量小于误差”不能推出“事件判断保持”。**

这个案例的Original事件延续到年度文件末端，属于右端未完整观测的事件；本轮完整事件新增/消失统计排除了相关重叠事件组，保留可观察的逐日标签变化。不能把这4个标签算作4个独立事件，或作为完整事件分裂次数。HGW等另外存在完整事件的新增、消失及边界变化，见完整科学表。

[标签变化实例](../results/rp1_native_precision_v9/label_change_examples.csv)同时记录日期、经纬度、原/水印数值、err、阈值或DHW等级。大部分变化比例很小，研究意义应来自明确的事件保持需求与可复现机制，而非把任何变化自动称为严重科学损害。
'''
    extra=extra.replace('(../results/', '(/home/gaoyutao/OISSTv2/results/')
    if '## 7. 周尺度' not in s:s+=extra
    report.write_text(s)
    p=ROOT/'docs/RP1_Experimental_Results_Overview.md';s=p.read_text().replace('版本：1.6','版本：1.7')
    a=s.index('**新条件的状态');z=s.index('\n\n**研究范围标记',a)
    s=s[:a]+'''**新条件的状态（2026-10-13）：√ 已有实验结果。**已完成[原保存精度与误差限制下的最佳已测比较v9.0](/home/gaoyutao/OISSTv2/docs/RP1_Native_Precision_Best_Results_v9.0.md)。日尺度13方法84配置中29配置通过新保存、逐点扰动与检测筛选，全部完成MHW/DHW评价；11个代表另外通过300组新的条件误报检查。周尺度79配置完成新输入检查，其中16配置满足输入条件并有可复用检测/任务证据，13配置的限制2仍为证据不足。旧v8及更早结果原样保留，不自动算通过新条件。RP2暂停。

新条件下，64信息bit日尺度组中HGW（128bit重复嵌入）是当前事件保持最强已测代表，仍有MHW/DHW标签及完整事件变化；稀疏AK在选参期保持事件、后续时段出现4个MHW格点日变化。周尺度强基线的LSTM任务误差变化仍很小，不能据此声称普遍需要改进深度学习重构。当前证据支持进一步研究明确容量/检测条件下的事件保持问题，不支持“所有普通方法科学用途均不可用”。''' +s[z:]
    s=s.replace('## 一、水印可检测\n','''## 一、水印可检测

### 新条件v9结果

日尺度84配置中29配置同时通过新保存、扰动限制及检测：AK 4/6、HGW 3/3、GAHSW 3/3、QIM 7/11、SCPW 2/5、ST-Mark 3/8、TabularMark 5/17、WGTD 2/5；另外五种方法的已测配置本轮无同时通过者。分母为已测参数配置，不是论文数或密钥数。所有配置保留失败原因。

11个代表在9个年度成品中均可检出，20组校准与60组验证分开；300组新的错误密钥在固定2021文件上联合误接受0/300，95%上界约0.994%。只有一个嵌入密钥；尚未完成多消息、多嵌入密钥的独立确认。周尺度历史误报覆盖没有被扩大。

[日尺度新检测表](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/detection_summary.csv)；[周尺度新条件表](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/weekly/results.csv)。以下表格为**历史浮点等原保存条件**，保留作为对照。
''',1)
    s=s.replace('## 二、科学指标\n','''## 二、科学指标

### 新条件v9结果

29个合格日配置全部完成MHW/DHW及完整事件评价。选参期/后续期的MHW、DHW标签变化分别为：HGW重复64信息bit 710/100、482/36；QIM步长0.006°C 1935/400、873/105；GAHSW 64bit 2160/436、2419/367。存在性AK最稀疏代表为0/4、0/0；需要Original的TabularMark选定代表为5/5、2/0。数值单位均为格点日，不是独立事件数。

周尺度16个满足新输入条件的配置已汇总原有共同科学指标；保存值与旧候选逐一相同，故复用结果。39配置满足输入条件不等于39配置可检测或满足科学要求。13配置因少数位置误差无法可靠对应保留证据不足。

[新日尺度结果](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/scientific_results.csv)；[新代表与事件实例解释](/home/gaoyutao/OISSTv2/docs/RP1_Native_Precision_Best_Results_v9.0.md)。以下为**历史保存条件结果**。
''',1)
    mark=next(line for line in s.splitlines() if line.startswith('## 三、'))
    s=s.replace(mark+'\n',mark+'''

### 新条件v9结果

16个新条件合格周配置的成品值与旧实验逐一相同，已汇总LSTM-SDEIM、1/4/8周传统预测、9种缺测条件重建及DSOVT适配，共464条全局任务记录。AK γ=10001、ξ=1的LSTM平均输出差异RMS约0.00003259°C；同64信息bit组HGW约0.00044673°C、GAHSW约0.00013811°C。任务RMSE变化同时报告，不能把输出差异当成输入扰动。

本轮无新神经网络推理：数值改变的成品未产生同时通过输入限制和新正样本检测的配置；未使用CPU替代GPU。连续任务的用途容差尚无充分统一依据，不能直接宣布全部满足。[新条件任务结果](/home/gaoyutao/OISSTv2/results/rp1_native_precision_v9/weekly/all_task_results.csv)。以下保留历史任务实验说明。
''',1)
    p.write_text(s)
    p=ROOT/'docs/RP1_Research_Overview.md';s=p.read_text().replace('版本：2.7','版本：2.8')
    needle='周尺度必须寻找同产品、同网格和时间支持的误差信息，不能直接代用日尺度err。'
    replacement='周尺度采用同产品、同网格和时间的归一化误差方差及官方第一猜测误差标准差，按σ=σ_first_guess×√normalized_variance转换为°C；[OI.v2说明第6.1节](https://daac.ornl.gov/ISLSCP_II/guides/sea_surface_temp_1deg.html)给出归一化关系。不得直接代用日尺度err。遇到编码导致的无效值，应核对原始档案；无法可靠对应时保留证据不足。'
    s=s.replace(needle,replacement);p.write_text(s)
    p=ROOT/'docs/RP1_Native_Precision_Comparison_Protocol_v9.0.md';s=p.read_text();s=s.replace('本文是研究定义与后续执行方案，不是已完成实验报告；本轮没有生成水印或重跑模型。','本文保留运行前制定的研究定义与执行方案；起草时未生成水印或重跑模型。执行结果另见[本轮结果报告](/home/gaoyutao/OISSTv2/docs/RP1_Native_Precision_Best_Results_v9.0.md)，不以方案文字替代实验结果。')
    s+='''
## 6. 执行补充说明

2026-10-13：日尺度按上述规则扩展至84配置，在科学评价前完成参数登记。20组校准、60组筛选验证及代表300组新错误密钥测试已落实；300组仅固定2021宿主，不扩称独立年份/嵌入密钥。周尺度找到官方归一化方差、第一猜测标准差及原二进制误差来源；按可靠匹配位置转换或恢复误差，未解决位置保留证据不足。保存成品与历史值完全相同时，逐值证明后复用旧模型和科学结果；其他成品不得这样复用。参见结果报告的限制与原始数据对应记录。
'''
    p.write_text(s)
    paths=list((ROOT/'scripts/rp1').glob('*native_precision*v9.py'))+[ROOT/'configs/rp1/rp1_native_precision_v9.json',report]
    b.dump(OUT/'completion.json',dict(status='COMPLETE_BEST_MEASURED_WITH_EXPLICIT_LIMITATIONS',daily_configurations=84,daily_eligible=29,daily_selected_profiles=11,weekly_configurations=79,weekly_eligible_with_historical_detection=16,
        daily_science_complete=True,daily_verification='PASS',daily_new_null_families=300,weekly_new_neural_inference=False,old_experiments_preserved=True,RP2_started=False,
        unresolved=['weekly37 uncertainty values;13configurations insufficient','one embedding key/message; previously used dates','weekly prior null scope differs; continuous task tolerances not universally fixed'],source_hashes={str(p.relative_to(ROOT)):b.sha(p) for p in paths}))
if __name__=='__main__':run()
