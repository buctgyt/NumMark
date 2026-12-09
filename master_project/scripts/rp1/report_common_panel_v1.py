"""One 36-row main table from the common protocol, never from mixed batches."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
from watermark.benchmark import common_panel as panel
OUT=ROOT/'results/rp1_common_panel_v1'
CFG=ROOT/'configs/rp1/common_panel_v1/protocol.json'

def csvwrite(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def values(rs,path):
    result=[]
    for r in rs:
        x=r
        for k in path:x=x.get(k,{}) if isinstance(x,dict) else {}
        if isinstance(x,(int,float)) and not isinstance(x,bool):result.append(x)
    return result
def span(xs):return '' if not xs else f'{min(xs):.7g} ～ {max(xs):.7g}'
def why(r):
    if r['status']!='evaluated':return r['status']+': '+r.get('reason','')
    reasons=[];d=r.get('detection',{})
    if d.get('assessment'):reasons.append(d['assessment'])
    else:
        if not r['positive']['claim_valid']:reasons.append('message_not_exact_or_invalid')
        if not d.get('positive_accepted'):reasons.append('positive_not_accepted')
        if d.get('unmarked_correct_key_accepted'):reasons.append('original_correct_key_accepted')
        if not d.get('conditional_rate_supported'):reasons.append('conditional_false_rate_upper_exceeds_5percent')
    if not r['input_validity']['valid']:reasons.append('field_constraint_failed')
    if not r['budget_pass']:reasons.append('budget_failed')
    return '|'.join(reasons) or 'registered_detection_and_input_checks_pass; actual_use_not_judged'

def report():
    cfg=panel.locked(CFG,OUT)
    records={ph:panel.read(OUT/ph/'summary.json') for ph in panel.PHASES}
    rows=records['validation'];flat=[];groups=[]
    for r in rows:
        t=r.get('task',{});d=r.get('detection',{});proj=r.get('projection',{})
        flat.append(dict(dataset=r['dataset'],method=r['method'],literature_id=r['literature_id'],
           adapter=r['adapter'],implementation=r.get('implementation',''),function=r['function'],
           information_bits=r['information_bits'],coded_bits=r.get('embedding',{}).get('coded_bits',''),
           repeat=r['repeat'],status=r['status'],failed_stage=r.get('failed_stage',''),reason=why(r),
           budget_ticks=r['budget_ticks'],physical_max_abs_budget=r['physical_max_abs_budget'],
           input_valid=r.get('input_validity',{}).get('valid',''),budget_pass=r.get('budget_pass',''),
           precision_pass=r.get('precision_pass',''),task_completed=r['task_completed'],
           positive_accepted=d.get('positive_accepted',''),detection_pass=d.get('detection_checks_pass',''),
           false_families=d.get('false_families',''),families=d.get('families',''),conditional_upper95=d.get('conditional_rate_upper',''),
           message_ber=r.get('positive',{}).get('message_ber',''),erased_bits=r.get('positive',{}).get('erased_bits',''),
           parameter_json_bytes=r.get('parameter_json_bytes',''),side_bytes=r.get('side_bytes',''),
           original_array_bytes=r.get('detector_original_array_bytes',''),original_access=r.get('original_access',''),
           input_rmse=r.get('quality',{}).get('rmse',''),max_abs=r.get('quality',{}).get('max_abs',''),
           changed_fraction=r.get('quality',{}).get('changed_fraction',''),
           proposal_budget_pass=proj.get('proposal_budget_pass',''),proposal_field_violations=proj.get('proposal_input_validity',{}).get('violating_values',''),
           projected_values=proj.get('changed_by_projection',''),erased_proposal_edits=proj.get('erased_proposal_edits',''),
           delta_auc=t.get('delta',{}).get('roc_auc',''),delta_ap=t.get('delta',{}).get('average_precision',''),
           delta_macro_f1=t.get('delta',{}).get('macro_f1',''),delta_brier=t.get('delta',{}).get('brier_score',''),
           delta_rmse=t.get('delta',{}).get('rmse',''),delta_mae=t.get('delta',{}).get('mae',''),delta_r2=t.get('delta',{}).get('r2',''),
           mhw_membership_changed=t.get('membership_changed',''),mhw_category_changed=t.get('category_changed',''),
           dhw_max_change=t.get('dhw_change',{}).get('max_abs',''),dhw_level_changed=t.get('level_changed',''),
           embedding_seconds=r.get('timings_seconds',{}).get('embedding',''),
           full_case_seconds=r['total_seconds'],key_sha256=r['key_sha256'],message_hex=r['message_hex'],folder=r['folder']))
    csvwrite(OUT/'all_configurations.csv',flat)
    for entry in cfg['datasets']:
        for p in entry['methods']:
            rs=[r for r in rows if r['dataset']==entry['id'] and r['method']==p['name']]
            tasks=[r for r in rs if r['task_completed']]
            evaluated=[r for r in rs if r['status']=='evaluated']
            checked=[r for r in rs if 'detection' in r and not r['detection'].get('assessment')]
            g=dict(dataset=entry['id'],method=p['name'],literature_id=p['literature_id'],adapter=p['adapter'],
               function=p['function'],information_bits=64 if p['function']=='message' else 0,
               original_required=p['name']=='TabularMark',budget_ticks=entry['budget_ticks'],
               physical_max_abs_budget=entry['budget_ticks']*entry['coverage_quantum'],
               planned_instances=3,evaluated_instances=len(evaluated),task_instances=len(tasks),
               status_counts=json.dumps(dict(Counter(r['status'] for r in rs)),ensure_ascii=False),
               field_pass=sum(r.get('input_validity',{}).get('valid',False) for r in rs),
               budget_pass=sum(r.get('budget_pass',False) for r in rs),detection_checked_instances=len(checked),
               positive_accepted=sum(r['detection']['positive_accepted'] for r in checked),
               detection_pass=sum(r.get('detection',{}).get('detection_checks_pass',False) for r in rs),
               false_key_families=json.dumps([r['detection']['false_families'] for r in checked]),
               false_key_upper95=json.dumps([r['detection']['conditional_rate_upper'] for r in checked]),
               input_rmse=span(values(rs,['quality','rmse'])),changed_fraction=span(values(rs,['quality','changed_fraction'])),
               input_max_abs=span(values(rs,['quality','max_abs'])),
               side_bytes=span(values(rs,['side_bytes'])),parameter_json_bytes=span(values(rs,['parameter_json_bytes'])),
               original_array_bytes=span(values(rs,['detector_original_array_bytes'])),
               message_ber=span(values(rs,['positive','message_ber'])),
               delta_auc=span(values(tasks,['task','delta','roc_auc'])),delta_ap=span(values(tasks,['task','delta','average_precision'])),
               delta_macro_f1=span(values(tasks,['task','delta','macro_f1'])),delta_brier=span(values(tasks,['task','delta','brier_score'])),
               delta_rmse=span(values(tasks,['task','delta','rmse'])),delta_mae=span(values(tasks,['task','delta','mae'])),
               delta_r2=span(values(tasks,['task','delta','r2'])),mhw_membership_changed=span(values(tasks,['task','membership_changed'])),
               mhw_category_changed=span(values(tasks,['task','category_changed'])),
               dhw_max_change=span(values(tasks,['task','dhw_change','max_abs'])),
               dhw_level_changed=span(values(tasks,['task','level_changed'])),
               embedding_seconds_median=float(np.median(values(rs,['timings_seconds','embedding']))) if values(rs,['timings_seconds','embedding']) else '',
               total_seconds_median=float(np.median([r['total_seconds'] for r in rs])),
               reasons=json.dumps(dict(Counter(why(r) for r in rs)),ensure_ascii=False))
            groups.append(g)
    csvwrite(OUT/'main_table.csv',groups);dump(OUT/'main_table.json',groups)
    baselines={e['id']:panel.read(OUT/'preflight'/(e['id']+'_baseline.json')) for e in cfg['datasets']}
    def number(g,key):return g[key] or '—'
    def cell(g):
        if g['evaluated_instances']==0 and 'incompatible' in g['status_counts']:return '实现不兼容'
        if not g['detection_checked_instances']:return '未完成检测'
        return f"{g['detection_pass']}/3"
    lines=['# RP1：12项方法共同协议比较主表','', '## Material Passport','',
        '- 日期：2026-10-22（Asia/Shanghai）；固定配置、相同输入支持与最大修改预算的工程比较。',
        '- [唯一协议说明](../../docs/RP1_Common_12_Method_Protocol_v1.md)、[冻结配置](../../configs/rp1/common_panel_v1/protocol.json)、[执行锁](execution_lock.json)。',
        '- 本表全部来自本轮重新运行，不拼接历史批次结果；不声称方法最优性能或完整原论文复现；不登记用户已阅读。','',
        '## 完成范围','',
        f"36个方法—数据组合均登记；36项开发、108项校准、108项验证，共252项。开发状态：{dict(Counter(r['status'] for r in records['development']))}；校准状态：{dict(Counter(r['status'] for r in records['calibration']))}；验证状态：{dict(Counter(r['status'] for r in rows))}。",
        f"验证中{sum(r['task_completed'] for r in rows)}份成品完成共同用途评分。HGW的通用表格限制单列为实现不兼容；失败不从主表删除。正式36行结果在[main_table.csv](main_table.csv)，逐重复在[all_configurations.csv](all_configurations.csv)。",
        '本批是12项已接入方法的共同协议主表，登记中的其余21项仍待接入。全33项覆盖、攻击协议、更多独立数据以及实际用途容差尚未完成。','',
        '| 数据编号 | 数据与用途 | 验证修改范围 | 共同用途评分 |',
        '|---|---|---|---|',
        '| D01 | UCI信用卡客户违约；通用分类 | 17997条训练记录、13个金额字段 | 6005条未修改测试记录，逻辑回归 |',
        '| D03 | UCI Bike Sharing；通用回归 | 9493条训练记录、6个派生滞后计数字段 | 4102条未修改测试记录，岭回归 |',
        '| D04 | OISST；科学事件与累积热应力 | 24个网格点、457日完整输入 | 共同32点的2014年MHW／DHW；固定参考 |','',
        '## 共同条件','',
        '消息方法均为64个信息位；QIM另有CRC16和三重编码。存在性方法信息位为0，不填写消息恢复率。信用卡／单车每值最多1整数单位，OISST最多3原生量化单位约0.03℃。实际RMSE、修改比例和辅助信息不同，不能将最大预算相同解释为等实际失真。',
        '所有方法均采用1次开发核查、3次校准、3次验证；同一数据／阶段／重复共享密钥、消息及错误密钥抽样。OISST统一4点开发、4点校准、24点验证，科学任务仍在完整共同32点评分。',
        '各方法／数据集阈值由3个校准实例的负例与原始对照确定，共297组错误密钥；全部阈值先冻结，再执行验证。验证每次199组错误密钥。参数预先固定，本轮没有重新选择。','',
        '## 检测主表','',
        '数字表示3个验证实例中通过全部登记检测条件的次数，不等于科学用途可用率。','',
        '| 方法 | 功能 | Original | 信用卡 | 单车 | OISST |','|---|---|---|---|---|---|']
    for name in panel.METHOD_NAMES:
        gs=[next(g for g in groups if g['dataset']==did and g['method']==name) for did in ['D01','D03','D04']]
        lines.append(f"| {name} | {'存在性' if gs[0]['function']=='presence' else '64位消息'} | {'需要' if gs[0]['original_required'] else '不需要数值原件'} | "+' | '.join(cell(g) for g in gs)+' |')
    lines+=['','“不需要数值原件”仍可能依赖配对、峰位、T_star等辅助信息，成本见后表。正确密钥成品、正确密钥原始对照、错误密钥条件上界三项同时满足才计通过；消息方法还要求精确消息，QIM另需CRC。','',
        '## 用途主表','',
        '| 数据 | 方法 | 字段／预算通过 | 输入RMSE | 用途结果变化 |','|---|---|---|---|---|']
    for g in groups:
        rs=[r for r in rows if r['dataset']==g['dataset'] and r['method']==g['method']]
        artifacts=sum('candidate_sha256' in r for r in rs)
        cond=f"{g['field_pass']}/{artifacts}；{g['budget_pass']}/{artifacts}" if artifacts else '未执行'
        effect='未形成用途结果'
        if g['task_instances']:
            if g['dataset']=='D01':effect='ΔAUC '+g['delta_auc']+'；ΔAP '+g['delta_ap']
            elif g['dataset']=='D03':effect='ΔRMSE '+g['delta_rmse']+'；ΔMAE '+g['delta_mae']
            else:effect='MHW改变 '+g['mhw_membership_changed']+' 个网格点日；最大DHW变化 '+g['dhw_max_change']
        lines.append(f"| {g['dataset']} | {g['method']} | {cond} | {number(g,'input_rmse')} | {effect} |")
    lines+=['','无水印参考：信用卡AUC='+f"{baselines['D01']['metrics']['roc_auc']:.9f}"+
        '；单车RMSE='+f"{baselines['D03']['metrics']['rmse']:.6f}"+
        '；OISST共同32点MHW事件数='+str(baselines['D04']['metrics']['events_overlapping_score'])+'。详细指标和原始预测／状态数组见preflight及各成品目录。',
        '用途数值范围为三次密钥／消息实例的最小—最大值，不是置信区间。分类与回归的测试记录均未嵌入水印，归一化与模型设置固定。当前没有登记实际用途容差，任务变化不自动转成“可用／不可用”标签。','',
        '输入RMSE以各方法共同的嵌入验证范围为分母；OISST为24个修改点，MHW／DHW则在完整32点评分，前8点保留原值。DHW数值变化单位为℃·周。D01的误差单位为新台币，D03为租赁计数，不能跨数据集比较RMSE大小。','',
        '## 本轮发现','',
        '1. QIM和WATERMILL在三个数据集上均为3/3检测检查通过；在OISST上，MHW成员仍分别改变16—27和1—14个网格点日。检出与任务保持需要分别评价。',
        '2. NSHGW在OISST上3/3通过检测，MHW成员本批保持、DHW仍有小幅变化；同一适配在信用卡上为0/3，不能从单一数据集推断通用性。',
        '3. Sion信用卡成品与输入完全相同，任务变化为零，消息仍未完整恢复；SDHSW的OISST仅覆盖14—16/64位。这些是失败结果，不能作为低损耗成功方法。',
        '4. AK在OISST的3份正例都被接受，但其中1份对应的正确密钥原始对照也被接受，故总检查为2/3；WGTD为3份正例接受，但1份错误密钥条件上界为5.21%而未通过，故为2/3。','',
        '## 检测不确定性与访问成本','',
        '| 数据 | 方法 | 正例接受／检测检查通过 | 错误密钥组误接受数（每次199组） | 一侧95%上界 | 辅助JSON字节 | Original数组字节 |','|---|---|---|---|---|---|---|']
    for g in groups:
        checked=g['detection_checked_instances']
        n=f"{g['positive_accepted']}/3；{g['detection_pass']}/3" if checked else '未执行'
        uppers=json.loads(g['false_key_upper95'])
        upper='，'.join(f'{v:.3%}' for v in uppers) if uppers else '—'
        lines.append(f"| {g['dataset']} | {g['method']} | {n} | {g['false_key_families']} | {upper} | {number(g,'side_bytes')} | {number(g,'original_array_bytes')} |")
    lines+=['',
        '一侧上界只适用于固定成品、固定阈值及伪随机错误密钥模型。199组零误接受的上界约1.49%，不能写成总体FPR=0；逐配置上界不是全部方法同时保证。跨方法共享密钥使调用相关，不能把累计调用数当作更多独立样本。3个正例实例也不足以证明高概率检测稳定性。',
        'main_table.csv另含参数JSON字节、误差、修改密度、误接受上界、嵌入／完整执行计时；JSON不是最小信息编码，参数含嵌入约束。计时来自共享服务器的并行进程，不作严格速度排名；进程高水位内存也不等于单方法独占峰值。','',
        '## 失败原因与适用边界','',
        '| 数据 | 方法 | 本批结果解释 |','|---|---|---|']
    for g in groups:
        lines.append(f"| {g['dataset']} | {g['method']} | "+'; '.join(f'{k} ×{v}' for k,v in json.loads(g['reasons']).items())+' |')
    lines+=['',
        '可定位的机制分组：消息未完整恢复时核对64位覆盖、擦除和分组回滚；字段投影擦除时核对投影前违规及修改数量；存在性分数不能超过校准规则时检查原始对照偏置和预算／量化；实现不兼容与算法检测失败分别保留。各实例的embedding、projection、positive、detection及field_quality均可追踪。',
        'TAB-DRW明确采用稳定变体，WATERMILL采用均衡消息映射，Shehab统一归一化与8轮搜索；不将其与旧实现混同。Sion仍为64位／共同预算，未用16位或0.15℃配置替换主结果。Shehab单车开发容量不足仍登记，固定参数没有被后续结果重新选择。',
        '补充16位／大预算、原始TAB-DRW与随机WATERMILL的历史对照只在[第二批报告](../rp1_coverage_batch2/report.md)中引用。它们的密钥／校准支持与本批不同，不能把历史结果插进本表补成功次数。','',
        '## 证据与复核','',
        '- [36行主表](main_table.csv)、[108项验证明细](all_configurations.csv)、[机器可读主表](main_table.json)。',
        '- [完整重放](verification.json)：嵌入、保存精度、受保护字段、全部正负例、阈值及任务数组；失败记录也复现。',
        '- [测试日志](tests.log)、[输入与源码锁](execution_lock.json)、[阈值锁](threshold_lock.json)。',
        '- [旧实验保留审计](preservation.json)、[不确定性与解释审查](interpretation_audit.json)。',
        '- [协议正文](../../docs/RP1_Common_12_Method_Protocol_v1.md)登记任务边界、固定参数与每种实现身份。',
        '- EuroSAT与PDEBench继续并列保留，本轮没有新增其水印实验。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'coverage_status.json',dict(registered=33,connected=12,remaining=21,common_protocol_completed=True,
        data_method_combinations=36,planned_cases=252,validation_cases=108,
        task_artifacts=sum(r['task_completed'] for r in rows),
        statistical_scope='fixed engineering panel, conditional key/message evidence, no universal utility decision'))
    print(json.dumps(dict(groups=len(groups),validation=len(rows),task_artifacts=sum(r['task_completed'] for r in rows))))
if __name__=='__main__':report()
