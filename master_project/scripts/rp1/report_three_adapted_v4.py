"""Create combined16-method results while preserving every older experiment."""
import csv,json
from pathlib import Path
from collections import Counter
from prepare_daily_mhw_dhw_v1 import ROOT,sha,dump
BASE=ROOT/'results/rp1_three_adapted_v4';OUT=ROOT/'results/rp1_event_state_common_v4';OLD=ROOT/'results/rp1_event_state_common_v3'
NAMES={'SCPW-OISST-adapted':'SCPW（OISST适配）','GAHSW-OISST-adapted':'GAHSW（OISST适配）','Farfoura-PEE-OISST-adapted':'Farfoura-PEE（OISST适配）'}
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def savecsv(p,rr):
    with Path(p).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def yes(x):return x is True or x=='True'

def run():
    OUT.mkdir(exist_ok=True);assert read(BASE/'saved_verification.json')['status']=='PASS';assert read(BASE/'daily/science_verification.json')['status']=='PASS';assert read(BASE/'weekly/events/verification.json')['status']=='PASS';assert read(OLD/'verification.json')['status']=='PASS'
    daily=rows(OLD/'daily_point_results.csv');weekly=rows(OLD/'weekly_point_results.csv');state=rows(OLD/'weekly_state_results.csv');coverage=[r for r in rows(OLD/'method_task_coverage.csv') if r['method'] not in ['SCPW','GAHSW','Farfoura-PEE']]
    det={c:{p['id']:p for p in read(BASE/c/'detection/summary.json')['points']} for c in ['daily','weekly']};nullchecks={}
    # Independent recomputation of calibration and validation decisions from raw files.
    for cadence in ['weekly','daily']:
        f=BASE/cadence/'detection';pos=read(f/'positive.json');cal=[r for i in range(20) for r in read(f/f'calibration_{i:02d}.json')];val=[r for i in range(60) for r in read(f/f'validation_{i:02d}.json')]
        import numpy as np
        for pid,s in det[cadence].items():
            threshold=float(np.nextafter(max(r['score'] for r in cal+pos if r['point']==pid and(r['stage']=='calibration' or r['label']=='Original')),np.inf));assert threshold==s['threshold']
            positive=sum(r['exact'] and r['score']>=threshold for r in pos if r['point']==pid and r['label']=='marked');false=sum(any(r['exact'] and r['score']>=threshold for r in val if r['point']==pid and r['key_index']==i) for i in range(60));assert positive==s['positive_blocks'] and false==s['validation_false_families']
        nullchecks[cadence]=dict(calibration_families=20,validation_families=60,decisions_recomputed=True,Original_false_accepts=sum(v['Original_false_accepts'] for v in det[cadence].values()),false_family_union=sum(any(r['exact'] and r['score']>=det[cadence][r['point']]['threshold'] for r in val if r['key_index']==i) for i in range(60)))
    ms=read(BASE/'daily/mhw_comparison.json')['summary'];ds={r['point']:r for r in read(BASE/'daily/dhw_comparison.json')['summary']};newdaily=[]
    for r in ms:
        pid=r['point'];a=det['daily'][pid];dd=ds[pid];newdaily.append(dict(branch='rp1_three_adapted_v4/daily',point=pid,method=r['method'],method_name=NAMES[r['method']],positive_hosts=a['positive_blocks'],host_count=9,validation_false_families=a['validation_false_families'],complete_detection=a['positive_blocks']==9 and a['validation_false_families']==0,
         rms_C=r['rms_C'],max_abs_C=r['max_abs_C'],MHW_label_changes=r['label_changed_cell_days'],MHW_label_denominator=2383124,MHW_change_rate=r['label_changed_cell_days']/2383124,DHW_daily_level_changes=dd['level_changed_cell_days'],DHW_level_denominator=1079054,DHW_change_rate=dd['level_changed_cell_days']/1079054,DHW_seven_day_level_changes=dd['seven_day_level_changed_cell_days'],MHW_membership_status='满足' if r['label_changed_cell_days']==0 else '不满足',DHW_level_status='满足' if dd['level_changed_cell_days']==dd['seven_day_level_changed_cell_days']==0 else '不满足'))
    newweekly=[]
    for r in rows(BASE/'weekly/events/point_summary.csv'):
        a=det['weekly'][r['point']];newweekly.append(dict(branch='rp1_three_adapted_v4/weekly/events',point=r['point'],method=r['method'],strict_weekly_label_status=r['strict_weekly_label_status'],regional_changes=r['regional_changes'],relative_changes=r['relative_changes'],IOD_changes=r['IOD_changes'],global_grid_changes=r['global_grid_changes'],positive_hosts=a['positive_blocks'],host_count=7,validation_false_families=a['validation_false_families'],reliable_detection_status='满足本轮检查' if a['positive_blocks']==7 and a['validation_false_families']==0 else '证据不足/检测未全部通过',positive_recovery_only=a['positive_blocks']==7))
    for r in rows(BASE/'weekly/events/state_results.csv'):
        r=dict(branch='rp1_three_adapted_v4/weekly/events',**r);r['positive_recovery_only']=r.pop('detectable');r['detection_reliability_status']=next(q['reliable_detection_status'] for q in newweekly if q['point']==r['point']);state.append(r)
    daily+=newdaily;weekly+=newweekly
    for method,name in NAMES.items():coverage.append(dict(scope='√',method=method,name=name,weekly_five_state_tasks=3,daily_MHW=3,daily_DHW=3,daily_complete_detection_configurations=sum(r['complete_detection'] for r in newdaily if r['method']==method),status='适配实现与共同科学评价已完成',reason='明确为适配版，原论文完整复现仍非本轮结论'))
    assert len(coverage)==16 and len(daily)==55 and len(weekly)==93
    for name,rr in [('method_task_coverage.csv',coverage),('daily_point_results.csv',daily),('weekly_point_results.csv',weekly),('weekly_state_results.csv',state)]:savecsv(OUT/name,rr)
    inputs={}
    for folder,names in [(OLD,['completion.json','verification.json','daily_point_results.csv','weekly_point_results.csv','weekly_state_results.csv','method_task_coverage.csv']), (BASE,['saved_verification.json','functional_verification.json']), (BASE/'daily',['generation.json','detection/summary.json','mhw_comparison.json','dhw_comparison.json','science_verification.json','runtime_fix.json']), (BASE/'weekly',['generation.json','detection/summary.json','events/verification.json','events/point_summary.csv','events/state_results.csv','runtime_fix.json'])]:
        for name in names:inputs[str((folder/name).relative_to(ROOT))]=sha(folder/name)
    inputs[str((BASE/'weekly/science_runtime_fix.json').relative_to(ROOT))]=sha(BASE/'weekly/science_runtime_fix.json')
    complete=sum(yes(r['complete_detection']) for r in daily)
    dump(OUT/'completion.json',dict(status='REGISTERED_ADAPTED_IMPLEMENTATIONS_EVENT_EVALUATION_COMPLETE',methods=16,weekly_configurations=93,daily_configurations=55,daily_saved_files=495,new_saved_files=144,daily_complete_detection_configurations=complete,inputs=inputs,negative_validation=nullchecks,script_sha256=sha(__file__),scope='Seven existing event/state tasks;16method entries include clearly labelled structural adaptations, native detection failures retained. Not all continuous metrics or all learning tasks. No RP2.'))
    lines=['# RP1 三种适配 baseline 的共同科学评价 v4.0','','日期：2026-10-12。根据用户明确授权，将SCPW、GAHSW、Farfoura-PEE的OISST适配版纳入比较并完成同一事件/状态评价；旧实验保留，RP2暂停。','',
      '**本轮三方法、每方法三组参数，63份周尺度和81份日尺度水印文件全部完成正常保存/读取、消息提取和共同科学评价。登记的16个方法条目现均有七类事件/状态结果：周尺度93组配置，日尺度55组配置。** 16条目包含项目机制和适配实现，不是16篇论文的逐式完整复现。','',
      '## 方法身份','',
      '| baseline | 保留的机制 | OISST适配及边界 |','|---|---|---|',
      '| SCPW-OISST-adapted | 分组、good-number检测、相关噪声修改、遗传分组搜索 | 真实相邻时刻为参考；修正噪声参数，采用明确的数值bit定义。保留好值和拒绝采样后，不宣称成品有限样本统计量严格保持；该结果不能归因于原SCPW论文 |',
      '| GAHSW-OISST-adapted | 遗传优化、预测误差直方图移位、提取和逆变换 | 真实相邻SST两属性；补极值及零峰规则，固定小规模GA搜索配置；需要列选择、跳过位置及峰等辅助信息 |',
      '| Farfoura-PEE-OISST-adapted | 小数预测误差扩展及逆变换 | 有界hash预测分数、负值分解、与消息无关的可嵌入条件；需要位置表，明确为半盲版本，未实现时间戳/PKI认证 |','',
      '[完整适配定义、公式、参数和来源](/home/gaoyutao/OISSTv2/docs/RP1_Three_Baseline_Adaptations_v4.0.md)。科学结论针对这些明确的适配版，不能写成原论文方法必然失败。','',
      '## 检测与数值恢复','',
      '| 参数配置 | 周文件完整检出 | 日文件完整检出 | 周/日新负例误接受 | 日场RMS（℃） |','|---|---:|---:|---:|---:|']
    for r in newdaily:
        a=det['weekly'][r['point']];lines.append(f"| `{r['point']}` | {a['positive_blocks']}/7 | {r['positive_hosts']}/9 | {a['validation_false_families']}/60；{r['validation_false_families']}/60 | {r['rms_C']:.6g} |")
    lines+=['','`scpw_a`后数字是相对于原残差标准差的噪声参数；`gahsw_b`是消息bit数；`farfoura_g`控制选中记录比例约为1/g，另受与消息无关的可嵌入条件限制。不同参数不是新方法，也不是统一载荷/统一修改量排名。','',
      '采用正确密钥Original及20组错误密钥校准，再用60组新错误密钥验证；每组覆盖全部文件，要求完整消息与校准分数同时通过。正确密钥Original没有被接受。一个嵌入密钥下的60组零误接受不能证明总体误报率为零；零次时单侧95%上限约4.87%。','',
      'GAHSW和Farfoura的全部保存文件能精确恢复原数值；SCPW不宣称可逆。科学评价使用含水印数据，不用恢复后的Original替代。辅助信息的实际字节数在每份候选记录中报告，检测不读取完整Original。','',
      '## 日尺度MHW、DHW结果','',
      '沿用四区域932格点、2014—2020的2557天及冻结Original参考。MHW分母2,383,124格点×天；DHW仅两热带区域422格点，分母1,079,054。标签变化不是独立灾害事件次数。','',
      '| 参数 | MHW标签变化 | 占比 | DHW单日等级变化 | 占比 | DHW七日等级变化 |','|---|---:|---:|---:|---:|---:|']
    for r in newdaily:lines.append(f"| `{r['point']}` | {r['MHW_label_changes']:,} | {100*r['MHW_change_rate']:.4f}% | {r['DHW_daily_level_changes']:,} | {100*r['DHW_change_rate']:.4f}% | {r['DHW_seven_day_level_changes']:,} |")
    lines+=['','九配置都出现部分MHW与DHW标签变化，因此在严格标签一致标准下为“不满足”；这不自动代表严重科学损害。事件起止、持续、分类、新增/消失/拆分/合并及最早变化案例已经保存，不能仅凭“非零”宣判所有用途不可用。','',
      '## 周尺度五类状态','',
      '沿用原七区域、同一364周。下表相对Niño和IOD为持续标签；单周Niño3.4代理状态的逐项结果另在完整状态表中。','',
      '| 参数 | 区域周标签变化 | 相对Niño持续标签变化 | IOD持续标签变化 | 格点周标签变化 |','|---|---:|---:|---:|---:|']
    for r in newweekly:lines.append(f"| `{r['point']}` | {r['regional_changes']} | {r['relative_changes']} | {r['IOD_changes']} | {r['global_grid_changes']} |")
    lines+=['','周/日数据产品、网格和地区不同，各分支内部使用共同数据，不能直接将两种分辨率的变化次数相加做排名。','',
      '## 验证及当前研究范围','',
      '- 合成数据覆盖负温、零、整数部分边界、小数越界和直方图零峰，九配置的消息提取通过；C哈希实现与Python逐项一致。',
      '- 真实数据初次检查发现Farfoura恢复函数的数组内存排列错误，失败日志保留；补充入口修正后，全部可逆候选在两种内存排列下都精确恢复。水印公式、参数与科学阈值没有因此改动。',
      '- 周尺度结果写入中的NumPy数组转换问题已修正，保留失败日志及补充执行入口；候选数据和科学计算规则不变。',
      '- 全部144份候选和辅助文件摘要复查；每方法每数据分支首个预定配置重跑一个完整块，共六次，生成数值及辅助信息一致。',
      '- 九组新周配置通过独立窗口、格点标签与区域均值复算；九组新日配置通过作者MHW代码固定格点抽查、独立84天DHW累计、单日/七日等级与全部标签计数核对。',
      f'- 新旧合计16方法、93组周配置、55组日配置；{complete}/55日配置通过本轮完整检测条件。旧ST容量不足、Shehab弱参数、SS弱参数及PKF的检测问题继续保留，未改写旧失败。',
      '- 这轮补齐的是既定七类事件/状态覆盖。暂缓的纯数值指标、新增预测/缺测重建水印比较、跨密钥重复与论文逐式复现不因本轮完成而自动变成已完成；RP2没有推进。','',
      '## 结果与复现入口','',
      '- [16方法共同覆盖表](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/method_task_coverage.csv)',
      '- [55组日尺度结果](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/daily_point_results.csv)',
      '- [93组周尺度结果](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/weekly_point_results.csv)',
      '- [逐区域周状态表](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v4/weekly_state_results.csv)',
      '- [新候选完整复核](/home/gaoyutao/OISSTv2/results/rp1_three_adapted_v4/saved_verification.json)',
      '- [配置注册表](/home/gaoyutao/OISSTv2/configs/rp1/rp1_adapted_baseline_registry_v4.json)','']
    (ROOT/'docs/RP1_Three_Adapted_Baseline_Results_v4.0.md').write_text('\n'.join(lines))
    print('COMPLETE',len(coverage),len(weekly),len(daily),complete,flush=True)
if __name__=='__main__':run()
