"""Human-readable results; numerical assertions remain linked to source tables."""
import comparable_best_v8 as b
import numpy as np
import subprocess,sys,argparse
ROOT=b.ROOT;OUT=b.OUT;FINAL=OUT/'extended_range'
NAMES={'AK':'AK','QIM':'QIM','HGW-OISST-adapted':'HGW','RCV-adapted':'RCV','GAHSW-OISST-adapted':'GAHSW','SCPW-OISST-adapted':'SCPW','Farfoura-PEE-OISST-adapted':'Farfoura-PEE','WGTD-float-adapted':'WGTD','B2Mark-numeric-presence-adapted':'B²Mark','Shehab-sparse-adapted':'Shehab','ST-Mark':'ST-Mark','TabularMark':'TabularMark'}
def link(path,label=None):return f'[{label or path.name}]({path})'
def num(v):return f'{float(v):.6g}'

def run(plot_python):
    assert b.read(OUT/'verification.json')['status']=='PASS'
    selected=b.rows(FINAL/'daily_selected_2014_2020.csv');future={r['point']:r for r in b.rows(FINAL/'confirmation_2021.csv')};allrows=b.rows(FINAL/'daily_all_configurations.csv');ns=b.read(FINAL/'detection/summary.json');ws=b.read(OUT/'weekly_complete.json')
    names={r['point']:r for r in selected};main=[names[p] for p in ['qim_0.0001','hgw_128','gahsw_b64','rcv_13']]
    # Explicit temporal mechanism example. No cherry-picked severity claim.
    dates,x,c=b.load_daily();sel=next(r for r in b.read(FINAL/'selection.json')['selections'] if r['point']=='ak_gamma10001');y=b.candidate(sel);j=int(np.flatnonzero((c['lat']==19.625)&(c['lon']==292.875))[0]);m=(dates>=np.datetime64('2021-10-20'))&(dates<=np.datetime64('2021-11-05'));cl=np.load(b.REF/'mhw_climatology.npz');_,_,doy=b.science.calendar(dates);o=np.load(b.REF/'original_mhw_arrays.npz')['membership'];a=np.load(ROOT/'results'/sel['branch']/'mhw'/sel['point']/'arrays.npz')['membership']
    case=[dict(date=str(dates[t]),original_C=float(x[t,j]),watermarked_C=float(y[t,j]),threshold_C=float(cl['threshold'][doy[t],j]),original_MHW=bool(o[t,j]),watermarked_MHW=bool(a[t,j])) for t in np.flatnonzero(m)]
    b.dump(OUT/'AK_temporal_event_example.json',dict(lat=19.625,lon=292.875,point='ak_gamma10001',data=case,explanation='2021-10-28 SST reduced0.01C across the daily threshold, interrupts a qualifying warm run and changes retrospective membership onOct25-28 including unchanged-input days; component reaches saved-host boundary, so not counted as a complete-event change.'))
    subprocess.run([plot_python,str(ROOT/'scripts/rp1/plot_comparable_v8.py')],check=True)
    lines=['# RP1 强 baseline 可比条件比较 v8.0','',
      '日期：2026-10-12。保留旧实验；本轮没有推进RP2，没有重新训练模型或使用CPU替代GPU训练。',
      '', '## 实验信息', '',
      '- 任务：比较已纳入13种方法/适配的合理参数表现，而不是挑选容易失败的参数。',
      '- 类型：既有扫描重分析＋新增低扰动参数实验＋后续时间科学检查＋新错误密钥测试。',
      '- 状态：运行完成，独立计算检查通过。来源为本项目保存数据、原方法实现、历史检测表和本轮新增结果；没有虚构独立样本或安全阈值。',
      '- ARS记录：code experiment，Verification Status: VERIFIED（仅针对下面列出的数值复核范围，不是科学结论认证）。',
      '', '## 最重要的结果', '',
      '**不能再把“所有可检测配置都改变日尺度事件标签”作为当前总体结论。** 补入周尺度已经用过的低强度/低密度范围后，AK和TabularMark均出现2014—2020年MHW与DHW标签不变的可检测配置；后续2021年，AK出现4个MHW格点日变化，而较弱TabularMark仍为零。TabularMark需要Original，不等同于盲检测消息水印。',
      '',
      '同一条64信息bit消息的比较中，当前QIM低强度配置在两时段的MHW/DHW标签变化都少于HGW、GAHSW、RCV的所选配置，但仍不是严格零变化。这里只比较已测网格和当前辅助信息条件，不证明QIM普遍最优，也不证明其他方法所有参数均失败。',
      '', '## 比较条件与参数选择', '',
      '日尺度各方法使用相同四区域932格点、同一批年度文件、Original气候参考、正常float64保存。DHW只评价两个热带框422格点。选参使用2014—2020年，评价分母分别为2,383,124和1,079,054格点日。后续科学检查使用2021-01-01至2021-12-24共358天，最后7天用于热浪判断的后续时间信息；分母分别为333,656和151,076。',
      '',
      '准入：9个年度文件正确密钥全部检出、正确密钥Original拒绝、60组独立于校准的错误密钥测试零误接受（单配置条件误报率的单侧95%上界4.87%）。在每个“方法＋消息信息量/检测类型”组内，选取MHW和DHW两种标签变化比例中较大者最小的配置；平局依次按输入RMS、配置编号。此规则用于选择代表，不是科学安全容差。同时保留两个指标各自最优、最小RMS及三者不被其他配置同时改进的参数集合。',
      '',
      '有效信息量与重复编码长度分别登记：QIM为64消息bit＋CRC/重复编码共240bit；HGW128重复同一条64bit消息，不能按128个不同信息bit排除出比较。四方法的64bit内容均为4f49535354563231。HGW/GAHSW有逐文件辅助信息，QIM/RCV不需要完整Original或逐文件位置表；辅助信息字节数另列，因此不宣称通信、存储成本完全一致。',
      '',
      '执行顺序如实保留：先在旧45配置中选择16个参数组并汇总2021，再发现重复编码和参数下界不齐，追加信息位修正与8个低扰动配置。最终53配置、43个检测通过配置，选出15个参数组，覆盖12种方法；PKF没有日尺度合格检测配置。**本轮是探索性最佳参数比较和时间检查，不是完全未接触数据的独立确认。**',
      '',
      '新增参数来自既有周尺度范围：AK gamma=101/1001/10001且xi=1；QIM强度0.0001/0.0003℃；TabularMark幅度0.0001/0.001/0.01℃且每年度300个选中值。生成72份新文件，全部正常保存读取一致；没有更改原方法、科学阈值或为制造失败设置扰动下限。',
      '', '## 一、水印可检测', '',
      f'新增8配置全部9/9年度检出、正确密钥Original拒绝，20组校准与60组验证分开。最终重点比较再使用300组新错误密钥；每组同时检查Original与含水印数据。六种重点方法的8个配置合计ANY误接受为{ns["all_eight_profiles_false_families"]}/300，单侧95%上界为{100*ns["all_eight_profiles_upper95"]:.4f}%。最终四种64bit配置也为0/300。该上界仅描述固定2021数据和随机错误密钥分布，不是总体误报率为零，也不是多个嵌入密钥验证。',
      '',
      '周尺度79配置的历史检测证据已统一关联，72配置满足各自已观察检测条件；原来61项“见原检测表”已有明确结果和来源。较早方法的60组负例仅覆盖首个52周块，其余时段只有原有检查；新方法部分覆盖全部7块。此差异在表中保留，没有将首块误报结果写成完整364周确认。',
      '', '## 二、科学指标：同64信息bit的主要比较', '',
      '| 方法及配置 | 输入RMS℃，2014—2020 | MHW变化，2014—2020 | DHW变化，2014—2020 | MHW变化，2021 | DHW变化，2021 |',
      '|---|---:|---:|---:|---:|---:|']
    for r in main:
        f=future[r['point']];lines.append(f"| {NAMES[r['method']]} `{r['point']}` | {num(r['rms_C'])} | {r['MHW_label_changes']} | {r['DHW_daily_level_changes']} | {f['MHW_changes']} | {f['DHW_changes']} |")
    lines+=['','上表为格点日变化数，不是事件漏报率；不同时间段长度不同，不直接比较两列原始数量的大小。',f'![同64信息bit比较]({OUT}/message64_comparison.png)','',
      '### 存在性检测的强配置','',
      '| 方法/检测条件 | 所选配置 | 2014—2020 MHW / DHW变化 | 2021 MHW / DHW变化 |','|---|---|---:|---:|']
    for r in selected:
        if r['cohort'].startswith('presence'):
            f=future[r['point']];lines.append(f"| {NAMES[r['method']]}，{'需要Original' if r['method']=='TabularMark' else '不需要Original'} | `{r['point']}` | {r['MHW_label_changes']} / {r['DHW_daily_level_changes']} | {f['MHW_changes']} / {f['DHW_changes']} |")
    lines+=['','AK gamma=10001：约每10001个值选择一个位置（实际数量由密钥决定），选中的部分值改变0.01℃。TabularMark幅度0.0001℃：每年度选择300个值，幅度是选中值的限制，不是全场RMS。两者为存在性检测，不冒充64bit消息恢复。',
      '', '### 所有方法的代表配置及完整事件结果', '',
      '下表是2021年完整事件比较，已排除任一侧延伸到保存数据边界的连通事件组；其数量另外保留，不能把未完成事件当作“完全保持”。逐日标签仍按全部358天评分。',
      '', '| 方法 | 配置 | 新增 / 消失完整事件 | 起止变化的匹配事件 | 等级变化的匹配事件 | DHW跨4 / 8℃周的格点日 |','|---|---|---:|---:|---:|---:|']
    for r in selected:
        f=future[r['point']];lines.append(f"| {NAMES[r['method']]} | `{r['point']}` | {f['new']} / {f['disappeared']} | {f['one_to_one_boundary_changed']} | {f['one_to_one_category_changed']} | {f['DHW_ge4_changes']} / {f['DHW_ge8_changes']} |")
    lines+=['','PKF的6个日尺度配置均未通过完整检测，保留全部科学结果，不把其较大破坏当作可靠检测baseline的表现。各消息长度组及辅助信息条件不同，上表不作总体名次表。',
      '', '### 一个可解释的变化案例', '',
      'AK低密度配置在2021年的4个MHW标签变化均发生在加勒比海19.625°N、292.875°E的10月25—28日。10月28日由约29.01℃改为29.00℃，跨过约29.00416℃的逐日热浪阈值，改变连续暖段及短间断合并，因此另外几天即使输入值未变，事件成员标签也会改变。该事件组延伸到数据末端，未计入完整事件新增/消失统计。',
      f'![AK事件时间依赖例子]({OUT}/AK_event_example.png)',
      '', '### 连续科学指标', '',
      '本轮未扩展新科学指标。周尺度所选参数的区域、完整季节、各指数、时间结构、趋势、锋区及局部场误差已从既有共同评价提取为weekly_selected_science_*.csv。没有用途容差的连续指标继续报告差异，不因数值小自动判“满足”。日尺度严格零标签结果也不代表所有连续结果精确不变。',
      '', '## 三、下游科学任务', '',
      '周尺度与日尺度的数据产品、网格和参数单位不同，分别选择参数并报告，不能拼成“同一份水印数据通过全部任务”。本轮复用既有GPU完成的LSTM-SDEIM和时变观测结果，以及传统预测/缺测重建结果，无需重新训练。每项任务按输出变化RMS最小选择配置，同时报告任务误差变化；改善平均任务误差不能抵消事件变化。',
      '',f'已整理79配置，逐任务最优表{ws["task_specific_rows"]}行；为防止把不同参数拼成一个万能方法，另固定{ws["representatives"]}个LSTM最小输出变化代表，列出其全部其他任务表现。以下列每个消息量组的LSTM结果。','',
      '| 方法 | 配置 | 消息量/检测组 | 输入RMS℃ | LSTM输出变化RMS℃ | LSTM相对误差变化 |','|---|---|---|---:|---:|---:|']
    for r in b.rows(OUT/'weekly_LSTM_representatives.csv'):
        lines.append(f"| {NAMES[r['method']]} | `{r['point']}` | {r['cohort']} | {num(r['input_RMS_C'])} | {num(r['lstm_output_RMS_C'])} | {num(r['lstm_relative_error_change'])} |")
    lines+=['','LSTM为10个固定Original模型种子的均值。TabularMark的tm009在该任务输出完全相同，不能推广为其它模型或观测位置也不变。模型种子波动不是科学安全阈值。',
      '', '时变观测神经网络Original RMSE约0.7004℃，仍弱于相同季节信息的简单异常持续性对照约0.6471℃；该任务只作为补充。ENSO指数预测、海洋热浪预报保持待定。',
      '', '## RP1与RP2的结论边界', '',
      '1. 参数范围会显著改变“现有方法是否保持科学用途”的判断。旧45配置结论仍是历史事实，但不能推广到扩展范围。',
      '2. 本轮已经找到可检测、在两个评价时段保持所评MHW成员和DHW等级标签的TabularMark配置，且其检测需要Original。因而不能声称所有现有方法都不能保持科学事件。',
      '3. 本轮四种同64信息bit消息恢复方法的所选配置仍有部分标签变化；这支持研究给定检测条件和科学任务的约束，但只针对已测参数和这些方法。',
      '4. 若RP2只要求LSTM误差基本不变，强baseline已经表现很好，新方法需要证明更明确的优势。盲检测条件、消息容量、辅助信息成本、严格保持哪些输出/事件，需要作为明确研究目标，而不能通过删去正向baseline制造动机。',
      '5. 本轮不构成全部科学要求的最终合格判定：连续容差、跨嵌入密钥、完全未使用时段等限制保留。RP2未启动。',
      '', '## 验证与复现', '',
      '72份新增NetCDF读取值与嵌入结果一致；32条固定格点序列与Hobday作者实现的事件起止/类别相符；每个新配置两时段各12个固定日期、全部932格点用直接84天求和复核DHW和七日等级；全量标签计数、选参规则、区域汇总、误报区间分别复核。初始代表和最终代表均从保存数据重算，并与历史科学数组逐值核对。统计解释11类常见错误已检查，范围见verification.json。',
      '',
      f'- {link(FINAL/"daily_all_configurations.csv","53配置完整比较表")}',
      f'- {link(FINAL/"daily_selected_2014_2020.csv","最终代表参数及旧时段表现")}',
      f'- {link(FINAL/"confirmation_2021.csv","后续2021年科学结果")}',
      f'- {link(FINAL/"confirmation_regions_2021.csv","逐区域与完整事件结果")}',
      f'- {link(FINAL/"detection/summary.json","新300组误报检查")}',
      f'- {link(OUT/"weekly_all_configurations.csv","79配置周尺度检测和LSTM汇总")}',
      f'- {link(OUT/"weekly_task_specific_best.csv","逐下游任务最佳已测参数")}',
      f'- {link(OUT/"weekly_LSTM_selected_all_tasks.csv","固定同一参数的全部下游任务结果")}',
      f'- {link(OUT/"verification.json","数值复核及统计解释记录")}',
      '', '复现入口：scripts/rp1/comparable_best_v8.py → comparable_detection_v8.py → comparable_information_bits_v8.py；追加comparable_low_range_v8.py的generate/detection/science，comparable_final_v8.py的select/confirm/nulls；周尺度comparable_weekly_v8.py；verify_comparable_v8.py及report_comparable_v8.py。旧结果只读，新阶段分目录保留。','']
    (ROOT/'docs/RP1_Comparable_Best_Baselines_v8.0.md').write_text('\n'.join(lines))
    b.dump(OUT/'summary.json',dict(status='COMPLETE',methods=13,weekly_configurations=79,daily_configurations=53,new_daily_configurations=8,new_daily_files=72,daily_eligible=43,final_daily_profiles=15,
        selected_2021_MHW_and_DHW_zero=[r['point'] for r in future.values() if int(r['MHW_changes'])==int(r['DHW_changes'])==int(r['DHW7_changes'])==0],
        main64_final_points=b.read(FINAL/'selection.json')['main_64bit_points'],null_summary=ns,verification='PASS',RP2=False,independent_confirmation_claim=False,report='docs/RP1_Comparable_Best_Baselines_v8.0.md'))
    sources=[b.REG,ROOT/'configs/rp1/rp1_comparable_best_v8_information_bits_amendment.json',ROOT/'configs/rp1/rp1_comparable_low_range_v8.json']+list((ROOT/'scripts/rp1').glob('*comparable*v8.py'))
    b.dump(OUT/'source_manifest.json',{str(p.relative_to(ROOT)):b.sha(p) for p in sources})
    print('REPORT COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--plot-python',default=sys.executable);args=ap.parse_args();run(args.plot_python)
