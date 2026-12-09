"""Build grouped coverage tables without selecting or suppressing failures."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import dump,sha256
from watermark.benchmark.coverage_methods import EXTRA
from watermark.benchmark.methods import METHODS
OUT=ROOT/'results/rp1_coverage_batch1'
def read(p):return json.loads(Path(p).read_text())
def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def interval(xs):return '—' if not xs else f'{min(xs):.6g} ～ {max(xs):.6g}'
def causes(r):
    if r['status']!='evaluated':return r['status']+': '+r.get('reason','')
    d=r['detection'];out=[]
    if d.get('assessment'):out.append(d['assessment'])
    else:
        if not r['positive']['claim_valid']:out.append('message_not_exact_or_invalid')
        if not d['positive_accepted']:out.append('positive_below_calibrated_rule')
        if d['unmarked_correct_key_accepted']:out.append('unmarked_correct_key_accepted')
        if not d['conditional_rate_supported']:out.append('conditional_false_rate_upper_exceeds_target')
    if not r['input_validity']['valid']:out.append('field_constraints_failed')
    if not r['budget_pass']:out.append('budget_failed')
    return '|'.join(out) or 'registered_checks_pass; practical_utility_not_judged'
def main():
    cfg=read(ROOT/'configs/rp1/coverage_batch1/protocol.json')
    cal=read(OUT/'calibration/summary.json');val=read(OUT/'validation/summary.json')
    groups=[];rows=[]
    for r in val:
        task=r.get('task',{});det=r.get('detection',{});projection=r.get('projection',{})
        rows.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],status=r['status'],
                         function=r.get('function',''),information_bits=r.get('information_bits',''),
                         original_access=r.get('original_access',''),side_bytes=r.get('side_bytes',''),
                         original_array_bytes=r.get('original_array_bytes',''),
                         field_pass=r.get('input_validity',{}).get('valid',''),budget_pass=r.get('budget_pass',''),
                         detection_pass=det.get('detection_checks_pass',''),positive_accepted=det.get('positive_accepted',''),
                         false_key_families=det.get('false_families',''),conditional_upper95=det.get('conditional_rate_upper',''),
                         raw_proposal_budget_pass=projection.get('proposal_budget_pass',''),
                         projected_values=projection.get('changed_by_projection',''),erased_edits=projection.get('erased_proposal_edits',''),
                         input_rmse=r.get('quality',{}).get('rmse',''),max_abs=r.get('quality',{}).get('max_abs',''),
                         delta_auc=task.get('delta',{}).get('roc_auc',''),delta_rmse=task.get('delta',{}).get('rmse',''),
                         changed_mhw_cell_days=task.get('membership_changed',''),changed_mhw_category=task.get('category_changed',''),
                         max_dhw_change=task.get('dhw_change',{}).get('max_abs',''),
                         changed_dhw_level=task.get('level_changed',''),
                         reason=causes(r),folder=r['folder'],total_case_seconds=r['seconds']))
    csvwrite(OUT/'all_configurations.csv',rows)
    for e in cfg['datasets']:
        for p in e['methods']:
            rs=[r for r in val if r['dataset']==e['id'] and r['method']==p['name']]
            ok=[r for r in rs if r['status']=='evaluated'];ds=[r.get('detection',{}) for r in ok]
            capability={**METHODS,**EXTRA}[p['name']]
            g=dict(dataset=e['id'],method=p['name'],literature_id=capability['literature_id'],
                   function=capability['function'],original_access=capability['original_access'],
                   repeats=len(rs),evaluated=len(ok),states=dict(Counter(r['status'] for r in rs)),
                   detection_pass=sum(d.get('detection_checks_pass',False) for d in ds),
                   field_pass=sum(r['input_validity']['valid'] for r in ok),budget_pass=sum(r['budget_pass'] for r in ok),
                   proposal_budget_pass=sum(r['projection']['proposal_budget_pass'] for r in ok),
                   false_families=[d.get('false_families') for d in ds],
                   false_upper=[d.get('conditional_rate_upper') for d in ds],
                   side_bytes=[r['side_bytes'] for r in ok],original_bytes=[r['original_array_bytes'] for r in ok],
                   input_rmse=[r['quality']['rmse'] for r in ok],
                   task_delta=[r['task']['delta'] for r in ok],
                   mhw_changed=[r['task'].get('membership_changed') for r in ok if 'membership_changed' in r['task']],
                   dhw_max_change=[r['task']['dhw_change']['max_abs'] for r in ok if 'dhw_change' in r['task']],
                   causes=dict(Counter(causes(r) for r in rs)))
            groups.append(g)
    dump(OUT/'grouped_results.json',groups)
    mechanisms=[]
    for r in val:
        if r['status']!='evaluated':continue
        diag=r['embedding'];parts=diag.get('partitions',[])
        mechanisms.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],
             message_ber=r['positive'].get('message_ber',''),erased_bits=r['positive'].get('erased_bits',''),
             sion_selected_groups=diag.get('subsets',''),sion_successful_groups=diag.get('successful_subsets',''),
             sion_skipped_groups=diag.get('skipped_subsets',''),
             watermill_pairs=diag.get('pairs',''),watermill_rejected_pairs=diag.get('rejected_bound_pairs',''),
             final_max_column_sum_change_ticks=r['projection']['column_sum_change_ticks'],
             shehab_partitions=len(parts) if parts else '',
             shehab_small_partitions=sum(p['termination']=='skipped_small' for p in parts) if parts else '',
             shehab_max_sweeps_partitions=sum(p['termination']=='max_sweeps' for p in parts) if parts else '',
             projected_values=r['projection']['changed_by_projection'],erased_proposal_edits=r['projection']['erased_proposal_edits'],
             reason=causes(r)))
    csvwrite(OUT/'mechanism_diagnostics.csv',mechanisms)
    csvwrite(OUT/'grouped_comparison.csv',[dict(dataset=g['dataset'],method=g['method'],function=g['function'],
         original_access=g['original_access'],evaluated=g['evaluated'],detection_pass=g['detection_pass'],
         field_pass=g['field_pass'],budget_pass=g['budget_pass'],
         proposal_budget_pass=g['proposal_budget_pass'],input_rmse=interval(g['input_rmse']),
         delta_auc=interval([d['roc_auc'] for d in g['task_delta'] if 'roc_auc' in d]),
         delta_rmse=interval([d['rmse'] for d in g['task_delta'] if 'rmse' in d]),
         mhw_changes=interval(g['mhw_changed']),dhw_max_change=interval(g['dhw_max_change']),
         causes=json.dumps(g['causes'],ensure_ascii=False)) for g in groups])
    lines=['# RP1 第一批覆盖扩展报告','', '## Material Passport','',
           '- 日期：2026-10-22（Asia/Shanghai）；研究材料：已执行工程比较。',
           '- 输入：真实UCI信用卡、真实UCI Bike Sharing、既有OISST子集。',
           '- 协议：[方法、数据与判定边界](../../docs/RP1_Coverage_Batch1_Protocol.md)。',
           '- 来源核查和实验由助手完成；不登记用户已阅读；不声称原论文完美复现。','',
           '## 完成范围','',
           f"新批次共{len(cal)+len(val)}项：校准{len(cal)}项、验证{len(val)}项。验证状态：`{dict(Counter(r['status'] for r in val))}`。",
           '新增3项包装：Sion、WATERMILL、Shehab。新批次可调用的方法从5项扩为8项；33项文献登记中的其余25项尚未接入本批接口，不等于它们没有旧OISST实现。',
           '无水印回归基线：RMSE 70.9174、MAE 47.2733、R² 0.897405；上一小时计数的持久性对照RMSE 131.341。岭回归固定L2=1，未根据测试集选择参数。','',
           '## 分组检测对照','',
           '表内为检测检查通过数／3次验证；消息方案要求准确恢复64位，QIM另含CRC。各数据集采用同一预算，阈值按数据集和方法单独校准。数值为共享可行量化投影后的明确适配版本。','',
           '| 方法 | 检测功能／Original | 信用卡 | Bike Sharing | OISST |',
           '|---|---|---|---|---|']
    for name in [p['name'] for p in cfg['datasets'][0]['methods']]:
        gs=[next(g for g in groups if g['dataset']==did and g['method']==name) for did in ['D01','D03','D04']]
        def cell(g):
            if g['states'].get('incompatible')==3:return '实现不兼容'
            if not g['evaluated']:return '数值／执行失败'
            if any('unavailable_calibration_failed' in k for k in g['causes']):return '校准失败，任务仍评价'
            return f"{g['detection_pass']}/3"
        cap={**METHODS,**EXTRA}[name]
        lines.append(f"| {name} | {'存在性' if cap['function']=='presence' else '64位消息'}／{'需要' if cap['original_access'] else '不需要'} | "+' | '.join(cell(g) for g in gs)+' |')
    lines += ['', '## 用途变化','', '以下区间是三个嵌入密钥的最小值至最大值，不是置信区间；所有失败配置只要成品可评价，都保留任务结果。不存在跨用途通用可用标签。','',
              '| 数据 | 方法 | 字段／预算通过 | 输入RMSE | 任务变化 |', '|---|---|---|---|---|']
    for g in groups:
        did=g['dataset']
        if not g['evaluated']:effect='未形成可评价成品'
        elif did=='D01':effect='ΔAUC '+interval([d['roc_auc'] for d in g['task_delta']])
        elif did=='D03':effect='ΔRMSE '+interval([d['rmse'] for d in g['task_delta']])
        else:effect='MHW改变 '+interval(g['mhw_changed'])+' 个网格点日；最大DHW变化 '+interval(g['dhw_max_change'])
        conditions=f"{g['field_pass']}/{g['evaluated']}；{g['budget_pass']}/{g['evaluated']}" if g['evaluated'] else '未评价'
        lines.append(f"| {did} | {g['method']} | {conditions} | {interval(g['input_rmse'])} | {effect} |")
    lines += ['', '## 辅助信息与失败原因','',
              '| 数据 | 方法 | 辅助JSON字节范围 | Original数组字节范围 | 原提案预算通过／成品数 | 结果说明 |',
              '|---|---|---|---|---|---|']
    for g in groups:
        lines.append(f"| {g['dataset']} | {g['method']} | {interval(g['side_bytes'])} | {interval(g['original_bytes'])} | {g['proposal_budget_pass']}/{g['evaluated']} | "+'; '.join(f'{k} ×{v}' for k,v in g['causes'].items())+' |')
    lines += ['', '输入误差、投影前预算、投影擦除、消息量、侧信息和检测条件见[逐配置CSV](all_configurations.csv)及每份record.json；[机制诊断表](mechanism_diagnostics.csv)给出Sion成功／回滚分组、Shehab小分组与搜索预算耗尽、消息错误率、WATERMILL最终列和变化。时间字段为整份配置执行时间，包含校准／负例检测、IO和任务，不能当作纯嵌入耗时。','',
              '## 机制案例与适用边界','',
              '- WATERMILL在信用卡和OISST上均3/3通过，在Bike Sharing上2/3。失败实例虽然有400个配对，但真实密钥的消息映射没有覆盖索引31，造成1位擦除、BER=1/64。全部9份最终成品的每列总和变化均为0。该案例表明总配对数充足不保证每个消息位都有覆盖；后续应比较覆盖检查或编码策略，不能删除此次失败。追踪见[failure_trace.json](failure_trace.json)。',
              '- Sion每次最多512组，信用卡成功230—239组、单车194—206组、OISST319—334组，均未完整恢复64位。成功组统计包含原本已符合目标的组，不能当作实际修改组数。所有新增三种方法的本批验证成品都没有被共同投影进一步改变，因此这些消息恢复失败不能归因于后置投影擦除了水印。',
              '- Shehab的9份验证成品中，全部128分区均达到预设2轮搜索上限；信用卡127—128分区的优化目标没有改善。它提示本配置的搜索预算与数值条件需要开发集对照；尚未通过消融分离尺度、预算和迭代次数的作用，不能判定原论文方法无效。',
              '- OISST上，QIM全部通过检测，同时MHW成员状态改变12—37个网格点日；WATERMILL通过检测且保持列和，却改变1—14个网格点日。保持聚合量不保证保持逐点事件判断；当前结果没有提供实际用途容差，不能直接判定不可用。',
              '- TAB-DRW在两个通用数据集原提案均超预算，投影后仍未通过检测；OISST出现非有限提案。数值实现故障、检测未通过、预算裁剪是不同问题，分别保留。','',
              '## 能支持与不能支持的结论','',
              '1. 可检验新增数据和方法是否能经共享接口完成保存、检测、数值与用途评分；结果限定于本批固定参数和输入。同数据集的最大修改上限相同，但实际RMSE、修改密度和辅助信息不同，不是等实际失真的全方法排名。',
              '2. 字段和预算通过不等于检测通过，任务变化小也不等于水印适用。投影可以擦除嵌入修改，因此同时展示投影前预算。',
              '3. D03新增的是运营计数的派生特征表与回归任务。六个滞后字段独立修改，不保证同一个原始小时在不同行中的副本仍一致；不得推广为原始时间序列发布协议。',
              '4. OISST仍是历史32点子集；8点校准、24点验证不是跨区域／跨年代确认。MHW/DHW是回溯事件识别，不是预报或官方珊瑚热应激预警。',
              '5. 199组错误密钥给出固定成品的条件上界；三个密钥重复只是初步变化范围，不代表总体统计稳定性。未进行攻击、参数曲线或第二科学领域验证。',
              '6. Sion/Shehab的失败仅说明当前明确的64位、预算、分组和优化配置失败，不能判定整类论文方法无效。WATERMILL只支持本批列和约束，不具备完整查询和抗合谋声明。','',
              '## 复核与历史保留','',
              '- [完整重放验证](verification.json)：嵌入、侧信息、成品哈希、受保护字段、正负例及任务数组逐项重算。',
              '- [测试日志](tests.log)：50项相关测试；保留现有NumPy ABI警告。',
              '- [旧实验保留审计](preservation.json)：旧v1/v2冻结代码、输入和成品哈希。',
              '- [校准初次尝试](../rp1_coverage_batch1_initial_calibration/calibration/summary.json)：保留数值错误及运行器修订前记录；未据验证结果改参数。',
              '- [数据预检](bike_precheck.json)、[无水印基线](task_baselines.json)、[配置锁](execution_lock.json)、[阈值锁](threshold_lock.json)。','',
              '## 下一批优先项','',
              '先在本批结果上区分机制失败、参数容量不足、数值实现故障和数据表达限制；选取明确的预算／消息量对照补证据。随后继续接入兼容方法。EuroSAT与PDEBench均保留，完成双方预检后再决定新增科学领域的顺序。通用CLI整合和攻击协议需要另列版本，不修改本批冻结结果。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'method_coverage.json',dict(registry_size=33,connected=8,remaining=25,
         capabilities={n:dict(literature_id=v['literature_id'],identity=v['identity'],function=v['function'],original_access=v['original_access']) for n,v in {**METHODS,**EXTRA}.items()},
         legacy_registry_unchanged=True,new_entrypoint='scripts/rp1/run_coverage_batch1.py'))
    print(json.dumps(dict(calibration=Counter(r['status'] for r in cal),validation=Counter(r['status'] for r in val),groups=len(groups))))
if __name__=='__main__':main()
