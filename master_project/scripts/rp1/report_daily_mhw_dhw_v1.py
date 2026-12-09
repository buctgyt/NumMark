"""Compile reports from completed on-disk MHW/DHW and verification outputs."""
from pathlib import Path
import json,csv,platform,sys
import numpy as np
import scipy,netCDF4
from prepare_daily_mhw_dhw_v1 import ROOT,OUT,REG,sha,dump

def read(name):return json.loads((OUT/name).read_text())
def label(p):
    if p['method']=='AK':return f"AK（γ=11，ξ={p['xi']}）"
    if p['method']=='QIM':return f"QIM（q={p['strength']}°C）"
    if p['method']=='WGTD-float-adapted':return f"WGTD（m={p['m']}）"
    if p['method']=='TabularMark':return f"TabularMark（p={p['p']}°C）"
    return f"B²Mark 数值版（k={p['k']}）"

def main():
    cfg=json.loads(REG.read_text());verify=read('verification.json');assert verify['status']=='PASS'
    mm=read('mhw_comparison.json');dd=read('dhw_comparison.json');det=read('detection.json');oo=read('original_mhw.json');od=read('original_dhw.json')
    ds={r['point']:r for r in dd['summary']};dr={r['id']:r for r in det['points']};ps={p['id']:p for p in cfg['points']}
    mn=sum(r['cell_days'] for r in oo['regions']);dn=sum(r['cell_days'] for r in od['regions'])
    judgments=[]
    for r in mm['summary']:
        pid=r['point'];d=ds[pid];dt=dr[pid]
        judgments.append(dict(point=pid,method=label(ps[pid]),normal_detection='满足本轮检查' if dt['positive_blocks']==9 and dt['wrong_key_false_families']==0 else '不满足',
            MHW_event_labels='满足' if r['label_changed_cell_days']==0 else '不满足',
            MHW_event_catalog='满足' if sum(r[k] for k in ['new_events','disappeared_events','split_events','merged_events','matched_boundary_changed','matched_category_changed'])==0 else '不满足',
            DHW_state_labels='满足' if d['level_changed_cell_days']==0 and d['seven_day_level_changed_cell_days']==0 else '不满足',
            continuous_metrics='证据不足：未确定有科学用途依据的容差',MHW_changed_cell_days=r['label_changed_cell_days'],MHW_change_percent=r['label_changed_cell_days']/mn*100,
            DHW_changed_cell_days=d['level_changed_cell_days'],DHW_change_percent=d['level_changed_cell_days']/dn*100))
    with (OUT/'judgments.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(judgments[0]));w.writeheader();w.writerows(judgments)
    paragraphs=['# RP1 日尺度海洋热浪与珊瑚热应激第一轮结果 v1.0','',
        '已完成 **MHW → 同批文件 DHW**：五种方法、十五组参数、九年共 135 份日尺度水印文件；没有推进 RP2。全部文件正常保存后检出，十五组配置均出现至少一处 MHW 事件标签变化及热应激等级变化。**这支持本轮配置不能严格保持这些标签，不支持把所有已纳入方法或未测试参数一概判为不可用，也不自动证明变化造成严重科学损害。**','',
        '## Material Passport','',
        '- Mode: run；研究对象：RP1 / OISST v2.1 日尺度区域扩展评价。',
        '- Execution status: COMPLETED；Verification status: VERIFIED（仅指下述数值复算范围）。',
        '- 实验和中文报告由 AI 辅助实现、执行与整理；结果来自本地文件，无合成替代实验数据。',
        '- 不包含人工领域专家认可、官方产品认证或普遍科学安全结论。','',
        '## 数据、定义与 Original 样本','',
        f'固定四个区域，原生 0.25°、932 个海洋格点；评价 2014-01-01—2020-12-31，共 2,557 天。MHW 比较分母为 **{mn:,} 个格点×日**；DHW 只解释两个热带区域，分母为 **{dn:,} 个格点×日**。水印实际生成于 2013—2021，保证年度拼接后的事件起止和累计窗口连续。','',
        '读取 1982—2021 的 14,610 个日文件，全部 SHA256 与已检查的导入记录一致，原始文件未修改。MHW 气候参考以 Original 1982—2011 日期为窗口中心，作者算法的±5日窗口包含2012年初5天，不涉及评价期；DHW 的 MMM 按 CRW 1985—2012 月均值及趋势回调参考期的方法计算，所有候选共用 Original 参考。','',
        'MHW 遵循 [Hobday 研究组定义](https://www.marineheatwaves.org/mhw-overview.html)及[事件分级论文](https://tos.org/oceanography/article/categorizing-and-naming-marine-heatwaves)；DHW 使用 [NOAA Coral Reef Watch 方法](https://www.coralreefwatch.noaa.gov/product/5km/methodology.php)。详细参数、计算规则和来源差异见[本轮方案](/home/gaoyutao/OISSTv2/docs/RP1_Daily_MHW_DHW_Protocol_v1.0.md)。','',
        '| 区域 | 有效格点 | 完整格点事件 | 事件格点×日 | 非事件格点×日 |','|---|---:|---:|---:|---:|']
    for r,reg in zip(oo['regions'],cfg['regions']):paragraphs.append(f"| {reg['name']} | {r['cells']} | {r['complete_events']:,} | {r['event_cell_days']:,} | {r['non_event_cell_days']:,} |")
    paragraphs+=['',f"共 {oo['total_evaluation_events']:,} 个与评价期重叠的格点事件，均取得完整起止；相邻格点可能属于同一次大范围热浪，不能当作独立灾害样本。两个热带区域的 Original 也同时包含无热应激、Watch、Warning 和 Alert 状态。",'',
        '## 正常检测和误接受检查','',
        f"- 全部 **{det['positive_blocks']}/{det['total_blocks']}** 年度文件检出；QIM 三配置的编码 bit BER 和消息 BER 均为 0。AK、WGTD、TabularMark、B²Mark 本版本是存在性检测，不编造消息 BER。",
        '- 每配置先用 20 组错误密钥校准，再用另 60 组验证；涵盖 Original 与水印文件、全部年度及参数配置。60 组均未发生任何接受，正确密钥对 Original 也均未接受。QIM 的 CRC 单独误接受亦为 0。',
        f"- 单嵌入密钥、有限错误密钥样本；零次误接受在独立密钥抽样假设下的一侧 95% 上界仍为 {det['one_sided_95_upper_if_zero']*100:.2f}%，不能写成“误报率为零”或已经验证极低误报率。",
        '- TabularMark 检测需要 Original；其余本轮检测不读取 Original 数值。不同方法的消息、密度和检测信息条件不同，不做同容量下的优劣结论。','',
        '## 十五组配置的共同结果','',
        'RMS 是**选定四区域内 SST 的修改程度**，不是下游输出差异。MHW 列统计事件成员标签；DHW 列统计单日热应激等级。所有格点和全部非事件日期都在比较分母中。','',
        '| 方法与参数 | SST RMS °C | MHW 标签变化（格点×日；比例） | DHW 等级变化（格点×日；比例） | DHW MAE °C·周 |',
        '|---|---:|---:|---:|---:|']
    for r,j in zip(mm['summary'],judgments):
        d=ds[r['point']];paragraphs.append(f"| {j['method']} | {r['rms_C']:.7f} | {r['label_changed_cell_days']:,}；{j['MHW_change_percent']:.5f}% | {d['level_changed_cell_days']:,}；{j['DHW_change_percent']:.5f}% | {d['DHW_MAE_C_weeks']:.7f} |")
    paragraphs+=['',
        '**每组的判断：正常检测满足本轮检查；MHW 严格标签保持不满足；DHW 严格等级保持不满足；连续指标能否满足科学用途，证据不足。** 完整逐项判断见[判断表](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/judgments.csv)。0.001°C 等是水印参数，不是预先规定的科学安全阈值。','',
        '## 事件起止与结构变化','',
        '| 方法与参数 | 新增/消失 | 拆分/合并 | 一对一事件起止改变 | 一对一事件最高等级改变 |','|---|---:|---:|---:|---:|']
    for r in mm['summary']:paragraphs.append(f"| {label(ps[r['point']])} | {r['new_events']}/{r['disappeared_events']} | {r['split_events']}/{r['merged_events']} | {r['matched_boundary_changed']} | {r['matched_category_changed']} |")
    paragraphs+=['',
        '“新增/消失”按同格点事件区间无重叠定义；拆分/合并单列，不强行一对一匹配。所有区域的日期偏移、持续时间、峰值/平均/累计强度和面积差异见[MHW 分区域表](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/mhw_by_region.csv)，逐事件配对保存在 `results/rp1_daily_mhw_dhw_v1/mhw/<配置>/`。','',
        '## 两个可追溯的低扰动例子','',
        '**MHW 的持续与合并规则会传播局部阈值变化。** QIM q=0.001°C 在东北太平洋 43.125°N、146.375°W 的 2014-05-05，将原先低于阈值约 0.0000968°C 的值改为高于阈值约 0.0001723°C；这使片段满足持续及间隔合并条件。5 月 3 日自身仍低于阈值，却被纳入合并事件，因此不能假定每个标签改变日都发生了当日阈值穿越。','',
        '**DHW 在 HotSpot=1°C 处存在计入与不计入的切换。** 同一低强度 QIM 配置在加勒比海 19.625°N、64.125°W 的 2015-09-07 和 09-14，海温分别增加约 0.0001803°C、0.0005407°C，使两天 HotSpot 从 0.9998556°C 变为 1.0000358°C、1.0003962°C；按公式，两天的整个 HotSpot 值进入累计。到 2015-11-29，DHW 为 Original 8.3319904、水印 8.6190679°C·周，相差 0.2870775。这个例子是该配置的**最大差异**，不是平均影响，也不表示当日一定改变热应激等级。','',
        '两例完整数值见[阈值变化实例](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/threshold_mechanism_examples.json)。其他配置按每区域最早日期列出变化实例，没有只保留最严重日期。','',
        '## DHW 的范围与分级','',
        '本轮还输出 HotSpot≥1°C、DHW≥4/8°C·周的状态变化，单日及过去七日最高等级、等级升降及警戒面积差异，见[DHW 分区域表](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/dhw_by_region.csv)。例如最低强度 TabularMark 的单日等级改变 24 个格点×日、七日最高等级改变 40 个格点×日；本配置未改变 DHW≥8 的状态，但不能据此说所有等级保持。','',
        '这里使用 OISST 0.25° 代替 CoralTemp 5 km，而且矩形内含非珊瑚礁格点，**仅称 OISST 适配热应激指标**，不声称官方礁区预警、实际白化或死亡。热应激分级代码 0/1/2 表示无热应激/Watch/Warning，3—7 对应 Alert 1—5；不是海洋热浪的 1—4 级。','',
        '## 修改范围、验证和局限','',
        '- B²Mark 的原适配使用经纬度数值前缀进行位置选择；当前密钥在四区域分别选中 0/256、32/254、177/177、64/245 个格点。东北太平洋完全未嵌入；其零变化不能证明带水印输入保持科学结果。大堡礁邻近区域全选中，也不能把 g=10 解释为每个区域恰好修改 10%。',
        '- TabularMark 每年只选 300 个数值，实际修改约 0.0881%；较小的全区域 RMS 不代表被修改位置只有同等幅度的变化。逐区域最大值与修改比例已输出。',
        '- 八项构造测试通过；12 条 Original 及 20 条水印格点时间序列与作者 MHW 实现的完整事件起止、等级和强度一致；候选文件均重读并核对哈希；AK/QIM 检测器独立复算通过；Original 与全部 15 配置的 DHW 以 12 个固定日期、全部 932 格点的直接 84 天求和核对，单日及七日等级一致。全部汇总标签数从保存数组重新计算。',
        '- 作者代码原版保留，只另建 NumPy 2.5 兼容副本，改动说明和哈希已保存。执行过程中结果字段、汇总字段和验证脚本导入错误均有原日志及修复记录；未更改参数、密钥或科学规则，未用失败运行替换旧实验。',
        '- 四个研究框、单嵌入密钥、每方法三组参数，属于第一轮；其余已登记方法和其他强度仍未完成日尺度比较。事件严格不变是用户提出的保持标准，变化的科学重要性还需要结合用途与尺度解释。',
        '- 本轮没有训练新的预测模型或运行新的 LSTM-SDEIM；MHW/DHW 属于已有分类中的统计规则、事件/状态识别任务。','',
        '## 对 RP1 的当前意义','',
        '已有结果显示：小场 RMS 与低平均误差，不能直接推出阈值事件和累计等级完全不变；稀疏修改还需看局部影响。这为 RP1 增加了有文献/机构方法依据的事件证据。**目前仍不能将结论扩大为“所有方法在所有合理参数下均不足以科学使用”，也不能把本轮严格标签不保持改写成普遍严重损害。**','',
        '下一步应沿用这些计算，分批补其余 baseline 的日尺度比较，并完善多嵌入密钥、检测误接受和连续指标用途容差；不按哪种方法容易失败来重选区域或阈值。','',
        '## 可复现入口','',
        '- [配置](/home/gaoyutao/OISSTv2/configs/rp1/rp1_daily_mhw_dhw_v1.json)',
        '- [提取脚本](/home/gaoyutao/OISSTv2/scripts/rp1/prepare_daily_mhw_dhw_v1.py)；[水印与检测](/home/gaoyutao/OISSTv2/scripts/rp1/run_daily_watermarks_v1.py)',
        '- [指标函数](/home/gaoyutao/OISSTv2/scripts/rp1/daily_mhw_dhw_v1.py)；[评价脚本](/home/gaoyutao/OISSTv2/scripts/rp1/run_daily_science_v1.py)',
        '- [数值复算记录](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/verification.json)；[检测结果](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/detection.json)',
        '- [MHW 汇总](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/mhw_summary.csv)；[DHW 汇总](/home/gaoyutao/OISSTv2/results/rp1_daily_mhw_dhw_v1/dhw_summary.csv)',
        '', '复现调用顺序：`prepare_daily_mhw_dhw_v1.py` → `run_daily_science_v1.py original` → `run_daily_watermarks_v1.py generate/detect` → `run_daily_science_v1.py mhw` → `run_daily_science_v1.py dhw` → `verify_daily_mhw_dhw_v1.py original/final`。已有完成结果受脚本检查保护；重做应使用新版本输出目录，不覆盖当前结果。','']
    report=ROOT/'docs/RP1_Daily_MHW_DHW_Results_v1.0.md';report.write_text('\n'.join(paragraphs))
    scripts=list((ROOT/'scripts/rp1').glob('*daily*mhw*dhw*v1.py'))+[ROOT/'scripts/rp1/run_daily_science_v1.py',ROOT/'scripts/rp1/run_daily_watermarks_v1.py']
    dump(OUT/'completion.json',dict(status='COMPLETE',methods=5,parameters=15,files=135,RP2=False,
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,netCDF4=netCDF4.__version__,platform=platform.platform()),
        report=str(report.relative_to(ROOT)),report_sha256=sha(report),config_sha256=sha(REG),verification_sha256=sha(OUT/'verification.json'),
        scripts={str(p.relative_to(ROOT)):sha(p) for p in scripts},source_snapshots={p.name:sha(p) for p in (OUT/'sources').iterdir() if p.is_file()}))
    print('REPORT COMPLETE',report)
if __name__=='__main__':main()
