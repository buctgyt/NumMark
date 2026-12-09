"""Produce method-level coverage and event-only summaries from completed outputs."""
import csv
import json
import event_state_coverage_v2 as c
m, b, prior, ROOT, OUT = c.m, c.b, c.prior, c.ROOT, c.OUT
NAMES={'AK':'AK','HGW-OISST-adapted':'HGW（OISST适配）','SRP-WM':'SRP-WM','ST-Mark':'ST-Mark',
'QIM':'QIM','TemporalDWT-QIM':'时间小波＋QIM','TabularMark':'TabularMark','RCV-adapted':'RCV（统计保持适配）',
'WGTD-float-adapted':'WGTD（浮点适配）','Shehab-sparse-adapted':'Shehab（稀疏适配）'}

def run():
    cfg=prior.read(c.REG);verification=prior.read(OUT/'verification.json');assert verification['status']=='PASS'
    points=cfg['points'];rows=list(csv.DictReader((OUT/'state_results.csv').open()))
    summary=list(csv.DictReader((OUT/'point_summary.csv').open()))
    methods=list(dict.fromkeys(p['method'] for p in points))
    table=[]
    for method in methods:
        pp=[p for p in points if p['method']==method]
        ids={p['point_id'] for p in pp}
        a=[r for r in rows if r['point'] in ids and r['subset'] in ['all','fully_marked_72_months']]
        def count(task):return len({r['point'] for r in a if r['task']==task and int(r['changes'])>0})
        grid=[int(r['changes']) for r in a if r['task']=='grid_weekly_warm' and r['region']=='global']
        table.append(dict(method=method,configurations=len(pp),detected_all_hosts=sum(all(p['detection_by_host']) for p in pp),
            regional_changed_configurations=count('regional_weekly_warm'),nino_weekly_changed_configurations=count('nino34_weekly_proxy'),
            relative_changed_configurations=count('relative_nino_retrospective'),IOD_changed_configurations=count('IOD_retrospective'),
            grid_changed_configurations=count('grid_weekly_warm'),grid_min_changes=min(grid),grid_max_changes=max(grid),
            strict_weekly_pass_configurations=sum(r['strict_weekly_label_status']=='满足' for r in summary if r['point'] in ids)))
    m.savecsv(OUT/'method_summary.csv',table)
    events=prior.read(OUT/'candidate_events.json');originals={'relative_nino':prior.read(m.OUT/'Original_relative_events.json'),'IOD':prior.read(OUT/'Original_IOD_events.json')}
    interval_rows=[]
    for r in events:
        orig=originals[r['task']];complete=[e for e in orig if e['fully_marked_interval']]
        def signature(e):return e['sign'],e['start'],e['end'],e['confirmed_at']
        existing={signature(e) for e in r['events']}
        interval_rows.append(dict(point=r['point'],method=r['method'],task=r['task'],original_complete_events=len(complete),
            exactly_preserved_complete_events=sum(signature(e) in existing for e in complete),
            original_complete_changed=sum(signature(e) not in existing for e in complete)))
    m.savecsv(OUT/'complete_event_intervals.csv',interval_rows)
    daily={'AK':3,'QIM':3,'WGTD-float-adapted':3,'TabularMark':3,'B²Mark':3}
    coverage=[]
    for method in methods+['B²Mark','PKF','SS','SCPW','Farfoura-PEE','GAHSW']:
        n=sum(p['method']==method for p in points);d=daily.get(method,0)
        reason='' if n else '只有短时段候选，尚无完整364周候选' if method=='B²Mark' else '新版检测尚未通过，不能记作可检测水印的科学比较' if method in ['PKF','SS'] else '算法适配尚未完成'
        coverage.append(dict(method=method,scope='√',weekly_five_tasks_configurations=n,daily_MHW_configurations=d,daily_DHW_configurations=d,
            weekly_gap_reason=reason,daily_gap_reason='' if d else '尚无日尺度适配及正常保存/检测确认' if n else reason))
    m.savecsv(OUT/'method_task_coverage.csv',coverage)
    lines=['# RP1 事件/状态共同评价：72组周尺度配置 v2.0','',
    '本轮完成已有完整364周水印数据的共同评价：10种方法、72组参数配置。新增63组配置的相对Niño3.4持续状态、IOD持续状态和格点周暖异常结果，并重算上一轮9组用于核对；区域周暖异常与Niño3.4单周状态复用已验证结果。旧实验、规则、阈值、气候参考和密钥均保持。未生成新水印，没有新增纯数值指标或推进RP2。','',
    '## 方法结果','',
    '**下表各任务列表示“出现至少一次标签变化的配置数 / 已评价配置数”**，不是事件数、错误率或方法失败概率。区域暖异常合并七区域判断；格点周暖异常为全部海洋格点。检测列表示所有既有文件均检出的配置数。','',
    '| 方法 | 配置数 | 全部文件检出 | 区域暖异常变化 | Niño3.4单周变化 | 相对Niño持续变化 | IOD持续变化 | 格点周暖异常变化 |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        n=r['configurations'];keys=['regional_changed_configurations','nino_weekly_changed_configurations','relative_changed_configurations','IOD_changed_configurations','grid_changed_configurations']
        lines.append('| '+NAMES.get(r['method'],r['method'])+f' | {n} | {r["detected_all_hosts"]}/{n} | '+' | '.join(f'{r[k]}/{n}' for k in keys)+' |')
    regional_changed=sum(r['regional_changed_configurations'] for r in table)
    nino_changed=sum(r['nino_weekly_changed_configurations'] for r in table)
    lines += ['', f'区域周暖异常有{regional_changed}/72组配置出现标签变化，Niño3.4单周状态有{nino_changed}/72组变化。两类持续气候状态的事后标签、确认状态和完整事件起止全部保持。这些项目会给出不同结果，不能用单个任务代替全部科学用途。']
    passing=[r['point'] for r in summary if r['strict_weekly_label_status']=='满足' and r['detectable']=='True']
    lines+=['',f'在本轮已评价的五类weekly标签上，{len(passing)}组配置同时保持全部标签且所有已保存文件检出；对应编号：'+('、'.join(passing) if passing else '无')+'。此处“满足”只表示这些任务、当前数据、现有参数和密钥下严格标签保持，不能扩大为所有科学用途满足；“不满足”也只针对标签完全不变这一要求。','',
    '## 格点变化的数量与比例','',
    '共同分母为44,219格点 × 364周 = 16,095,716格点周。表中范围是各方法已测试配置的最小/最大值，不是随机试验置信区间。','',
    '| 方法 | 标签变化数范围 | 占全部格点周的比例 |','|---|---:|---:|']
    for r in table:
        lo,hi=r['grid_min_changes'],r['grid_max_changes'];lines.append(f'| {NAMES.get(r["method"],r["method"])} | {lo:,}—{hi:,} | {100*lo/16095716:.6f}%—{100*hi/16095716:.6f}% |')
    boundary=list(csv.DictReader((OUT/'grid_threshold_boundary_counts.csv').open()))
    examples=prior.read(OUT/'grid_change_examples.json')
    lines += ['', '阈值附近变化的核对：以下取预先登记的TabularMark最小幅度配置，以及QIM最小幅度配置作解释示例；全部72配置的计数另见 `grid_threshold_boundary_counts.csv`。严格标签规则未调整。`1e-12°C`仅区分浮点运算下几乎相等的数值，不是科学容差，也未据此删掉变化。', '', '| 示例配置 | 全部变化 | Original恰等于阈值 | Original距阈值≤1e-12°C |', '|---|---:|---:|---:|']
    for pid,name in [('tm001','TabularMark，单值上限0.0001°C、每块300值'),('p049','QIM，strength=0.0001°C')]:
        r=next(r for r in boundary if r['point']==pid)
        lines.append(f'| {name} | {r["changes"]} | {r["original_exact_threshold_changed"]} | {r["original_within_1e_12_C_changed"]} |')
    lines += ['', '变化案例的日期、经纬度、阈值两侧距离及四周输入最大改变量见 `grid_change_examples.json`。所有变化都对应窗口内实际发生修改的格点；未修改输入的窗口没有凭空产生标签变化。阈值诊断用于解释结果，不将微小标签变化等同于显著生态影响。']
    parameter_rows=[]
    oldcat=prior.read(ROOT/'results/rp1_method_science_v4/saved_candidates.json')
    for p in points:
        params=p['parameters'].copy()
        if p['method']=='Shehab-sparse-adapted':
            old=next(r for r in oldcat if r['point_id']==p['point_id'])
            params.update(bound_C=old['bound_C'],n_selected=old['n_selected'])
        parameter_rows.append(dict(point=p['point_id'],method=p['method'],parameters=json.dumps(params,ensure_ascii=False),saved_source=p['sources'][0]['file']))
    m.savecsv(OUT/'point_parameters.csv',parameter_rows)
    persistent=prior.read(OUT/'persistent_label_changes.json')
    lines+=['','格点比例不能代替事件漏判率。逐区域、逐配置的非事件误判率（Original非事件为分母）、事件漏判率（Original事件为分母）及状态判断见 `state_results.csv`；连续片区结果在各配置NPZ中。每个配置均保留最初三个含Original前史的窗口及361个完全水印窗口的分开统计。','',
    '## 持续事件与解释范围','',
    f'持续状态变化记录共{len(persistent)}条（事后标签和确认标签分别计，不能直接相加称事件数）。相对Niño3.4主比较为72个完整依赖的季节中心，Original含36个暖/冷状态与36个中性状态；四个完整持续事件。IOD沿用±0.4°C、连续8周条件，同时列364周和去除两端各7周后的350周；Original两个完整事件。完整事件起止及第几个时间步开始确认的比较见 `complete_event_intervals.csv`，完整候选目录见 `candidate_events.json`。','',
    '相对Niño3.4是weekly OISST归月适配，不是官方ERSST RONI；IOD是OISST持续条件适配，不是海气联合业务宣告。区域/格点周暖异常与单周冷暖状态为研究诊断，不能改称Hobday日尺度海洋热浪。所有参考均从Original固定，回顾性气候参考含评价年份，不冒充未来预测验证。','',
    '72组来自已有完整时间覆盖的候选，不是RP1全部16种方法已完成。RCV的52周分组配置仍有一个历史文件检测失败，保留科学结果但不能记作检测成功。本轮只读取既有检测记录，没有新做误报率、多密钥或独立时间段确认。参数配置不视作独立随机重复，格点/日期/区域之间相关，不给出基于独立样本假设的显著性结论。','',
    '## 验证及尚未完成的覆盖','',
    f'重新读取并核对{verification["candidate_files_rechecked"]}份候选的文件哈希；72组全部16,095,716个格点周标签经独立滑动窗口计算一致。相对Niño3.4及IOD以另一种连续窗口算法核对；七区域保存均值与本次读取的水印SST一致；上一轮9组格点及相对状态结果完全一致。阈值等号、正负状态、刚不足/刚满足持续长度均通过检查。验证记录：`verification.json`。','',
    '下一步优先把已经有weekly实现、但尚无daily结果的方法接入现有MHW与DHW比较。HGW、时间小波＋QIM可先检查日尺度适配，随后SRP-WM、ST-Mark、RCV及Shehab按各自输入和检测条件处理；不能将weekly水印插值成daily冒充新实验。B²Mark还需补完整364周候选。SS、PKF的检测问题，以及SCPW、Farfoura-PEE、GAHSW的实现仍需继续处理，均保留√。','',
    '五类weekly任务现覆盖10方法；daily MHW/DHW仍是上一轮5方法15配置。本轮未扩充日尺度样本或方法。逐方法覆盖和缺口见 `method_task_coverage.csv`。不根据结果调整阈值，也不将严格零标签变化等同于通用科学安全。','',
    '## 文件与复现','',
    '- 配置：`configs/rp1/rp1_event_state_coverage_v2.json`。',
    '- 执行、验证、报告脚本：`scripts/rp1/event_state_coverage_v2.py`、`verify_event_state_coverage_v2.py`、`report_event_state_coverage_v2.py`。',
    '- 结果目录：`results/rp1_event_state_coverage_v2/`；逐配置表 `point_summary.csv`、方法汇总 `method_summary.csv`。',
    '- 定义与来源沿用 [v1.0事件报告](/home/gaoyutao/OISSTv2/docs/RP1_Event_State_Focus_and_Results_v1.0.md)，日尺度结果沿用 [MHW/DHW报告](/home/gaoyutao/OISSTv2/docs/RP1_Daily_MHW_DHW_Results_v1.0.md)。','',
    '执行命令为 `.venv/bin/python scripts/rp1/event_state_coverage_v2.py`，其后运行同目录验证与报告脚本。已有输出受保护，执行脚本拒绝覆盖既有配置；复算须另用新输出版本。以上均为描述性结果，不构成RP1全部方法或论文结论的最终确认。','']
    (ROOT/'docs/RP1_Event_State_Coverage_Results_v2.0.md').write_text('\n'.join(lines))
    m.dump(OUT/'report_generation.json',dict(status='COMPLETE',report='docs/RP1_Event_State_Coverage_Results_v2.0.md',
         report_sha256=b.sha(ROOT/'docs/RP1_Event_State_Coverage_Results_v2.0.md'),script_sha256=b.sha(__file__),
         scope='Descriptive counts only; no new definitions, thresholds, FPR, independence or all-method conclusion.'))
    print('report complete; strict weekly passing:',passing)

if __name__=='__main__':run()
