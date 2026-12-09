"""Twenty-method table, separating sequence, relation and supervised access."""
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark import method_extension2 as panel
from watermark.benchmark.coverage4_methods import CAPABILITIES
from watermark.benchmark.common import dump
from report_method_extension_v1 import summarize
from report_dataset_expansion_v1 import csvwrite,reason,span,vals

OUT=ROOT/'results/rp1_method_extension_v2'
CFG=ROOT/'configs/rp1/method_extension_v2/protocol.json'


def write_report():
    cfg=panel.locked(CFG,OUT);records={ph:panel.read(OUT/ph/'summary.json') for ph in panel.PHASES}
    rows=records['validation'];new=summarize(rows,cfg)
    for g in new:
        rs=[r for r in rows if r['dataset']==g['dataset'] and r['method']==g['method']]
        g.update(source_protocol='method-extension-v2',source_report='results/rp1_method_extension_v2/report.md',
            source_evidence='results/rp1_method_extension_v2/validation/summary.json',
            comparison_group=CAPABILITIES[g['method']]['comparison_group'],
            original_equivalent_side_information=g['method']=='Medical-CP',
            fitted_auxiliary_bytes=span(vals(rs,'fitted_auxiliary_bytes')),
            CP_max_difference_pp=span(vals(rs,'CP_audit','max_difference_pp')),
            relation_violations=span(vals(rs,'method_specific_checks','relation_violations')))
    previous=panel.read(ROOT/'results/rp1_method_extension_v1/main_table_16methods_6datasets.json')
    groups=[]
    for g in previous:
        groups.append(dict(g,comparison_group='Original-required' if g['original_required'] else 'label-blind-keyed',
            original_equivalent_side_information=False))
    groups+=new
    assert len(groups)==120 and len({(g['dataset'],g['method']) for g in groups})==120
    for filename,data in [('new24_main_table',new),('main_table_20methods_6datasets',groups)]:
        dump(OUT/(filename+'.json'),data);csvwrite(OUT/(filename+'.csv'),data)
    csvwrite(OUT/'compatibility_20methods_6datasets.csv',[
        {k:g.get(k,'') for k in ['dataset','method','source_protocol','comparison_group','original_required',
          'original_equivalent_side_information','evaluated_instances','task_instances','status_counts','detection_pass','reasons']} for g in groups])
    details=[]
    parents=[('results/rp1_common_panel_v1','common-panel-v1'),('results/rp1_dataset_expansion_v1','dataset-expansion-v1'),
             ('results/rp1_method_extension_v1','method-extension-v1'),('results/rp1_method_extension_v2','method-extension-v2')]
    for folder,protocol in parents:
        for r in panel.read(ROOT/folder/'validation/summary.json'):
            d=r.get('detection',{});t=r.get('task',{})
            details.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],source_protocol=protocol,
                evidence=folder+'/'+r['folder']+'/record.json',status=r['status'],reason=reason(r),
                function=r['function'],information_bits=r['information_bits'],task_completed=r['task_completed'],
                comparison_group=r.get('comparison_group','Original-required' if r.get('original_access',False) else 'label-blind-keyed'),
                original_equivalent_side_information=r.get('original_equivalent_side_information',False),
                budget_pass=r.get('budget_pass',''),field_pass=r.get('input_validity',{}).get('valid',''),
                detection_pass=d.get('detection_checks_pass',''),positive_accepted=d.get('positive_accepted',''),
                false_families=d.get('false_families',''),conditional_upper95=d.get('conditional_rate_upper',''),
                message_ber=r.get('positive',{}).get('message_ber',''),task_metrics=json.dumps(t,ensure_ascii=False),
                side_bytes=r.get('side_bytes',''),fitted_auxiliary_bytes=r.get('fitted_auxiliary_bytes',''),
                CP_max_difference_pp=r.get('CP_audit',{}).get('max_difference_pp',''),
                method_specific_checks=json.dumps(r.get('method_specific_checks',{})),
                restoration_exact=r.get('restoration',{}).get('exact','')))
    assert len(details)==360;csvwrite(OUT/'all_validation_instances.csv',details)
    capabilities=panel.read(ROOT/'results/rp1_method_extension_v1/method_capabilities.json')
    for name,c in CAPABILITIES.items():
        capabilities.append(dict(method=name,literature_id=c['literature_id'],function='message',information_bits=64,coded_bits=64,
            original_required=False,original_equivalent_side_information=name=='Medical-CP',comparison_group=c['comparison_group'],
            implementation=c['identity'],compatible_datasets=[g['dataset'] for g in new if g['method']==name and g['evaluated_instances']==3],
            exact_paper_reproduction_claim=False,side_information='all serialized; Medical CP additionally has frozen development IG/PSO parameters'))
    dump(OUT/'method_capabilities.json',capabilities)
    csvwrite(OUT/'method_capabilities.csv',[{k:json.dumps(v) if isinstance(v,list) else v for k,v in c.items()} for c in capabilities])
    counts={ph:dict(Counter(r['status'] for r in rs)) for ph,rs in records.items()}
    stat=dict(methods=20,registered=33,remaining=13,datasets=6,combinations=120,new_combinations=24,new_records=168,
        new_statuses=counts,compatible_combinations=sum(g['evaluated_instances']==3 for g in groups),
        new_compatible_combinations=sum(g['evaluated_instances']==3 for g in new),
        validation_task_outputs=sum(g['task_instances'] for g in groups),new_validation_task_outputs=sum(r['task_completed'] for r in rows),
        new_detection_pass_instances=sum(g['detection_pass'] for g in new),
        new_detection_all_three_combinations=sum(g['detection_pass']==3 for g in new),
        full_33_method_benchmark_complete=False)
    dump(OUT/'coverage_summary.json',stat)
    lines=['# RP1第二批方法扩展：20方法 × 6数据集', '',
        '本轮接入RCV、Dataset DWT、Ontology-guided、Medical CP，保留已有16方法的96组合原结果。'
        '累计120个组合全部登记，不将结构不兼容计为检测失败，不将适配版声称为原论文完全复现。', '',
        f"新增24组合中{stat['new_compatible_combinations']}个完成三次验证，新增{stat['new_validation_task_outputs']}份任务成品；"
        f"累计{stat['compatible_combinations']}个兼容组合、{stat['validation_task_outputs']}份任务成品。", '',
        '[120组合主表](main_table_20methods_6datasets.csv) · [主表JSON](main_table_20methods_6datasets.json) · '
        '[本批24组合](new24_main_table.csv) · [全部360条验证记录](all_validation_instances.csv) · '
        '[兼容性](compatibility_20methods_6datasets.csv) · [能力登记](method_capabilities.csv)', '',
        '## 方法与比较条件', '',
        '| 方法 | 兼容范围和适配 | 额外依赖／边界 |', '|---|---|---|',
        '| RCV | OISST真实相邻格点；Power用无功功率作参考、有功功率作目标；Air用PM10作参考、PM2.5作目标。8步连续、非重叠窗口，仅改目标。 | 回归残差正交补偿；提案统计保持与精度／预算投影后统计误差分开；不把不同变量相关性说成物理方程。 |',
        '| Dataset DWT | OISST／Power／Air真实连续窗口；逐字段、同实体、8步窗口，Haar一级、4个系数一帧。 | 几何幅值参考，ratio=1.001、base=1刻度；仅已知帧边界实数分支，未实现原复数同步与裁剪重同步。 |',
        '| Ontology-guided | 六数据集使用负／零／正数值状态关系；OISST另加入原p90与HotSpot点状态的区间交集。一般数据逐字段圆形直方图QIM。 | 嵌入读取原状态及科学参考；这些一般关系是明确的计算约束，不是完整领域本体或用途标准。 |',
        '| Medical CP | 本批仅D01二分类；开发集16分位离散化、信息增益、弱CP字段选择和固定16粒子×24轮PSO。每记录一个掩码消息位，按比例修改选中字段。 | 需要开发标签；eta／beta侧信息可以恢复所选原值，单列为标签知情＋Original等价辅助信息组；非盲检测。 |', '',
        'RCV／DWT不把信用、Wine的无序记录或Bike的已生成滞后特征表解释为原始时间序列。'
        'Medical CP不把回归标签临时转为类别，也不向嵌入器提供测试标签。'
        '所有不兼容组合保留记录与原因。D01仅一个真实数据集；同一数据多次密钥重复不增加数据集数量。', '',
        '新方法逐数据集复用此前输入、阶段划分、嵌入支持、密钥／64位消息、错误密钥抽样、最大扰动、精度和任务基线。'
        '四项均为64信息位／64编码位；旧QIM仍为64信息位／240编码位。'
        '约束知情与标签知情组增加了信息，不与标签无关方法直接作无条件排名。', '',
        'Medical CP只用D01 development字段和标签拟合，fit_lock.json在全部嵌入前冻结。'
        '拟合中的0.5个百分点CP及0.02刻度均值／标准差限制是工程选择条件，不是科学用途容差；验证CP只作评估，不反向选择beta。'
        '负值字段的正仿射偏移与30步SST帧改为13字段表格行均明确登记。'
        '模型参数文件、Original等价侧信息与参数JSON分别计字节；接口隔离不等于操作系统沙箱。', '',
        '每组合1开发、3校准、3验证。校准3×99组错误密钥；阈值只使用负例和正确密钥原件，不使用水印正例。'
        '验证每份199组，同一错误密钥测原件和成品，任一接受即算该组误报。'
        '检测通过要求成品接受、原件拒绝、单侧95%条件误报上界≤5%；0/199上界仍约1.494%。这是逐成品条件检查，不是总体FPR或同时保证。', '',
        '## 本批结果', '',
        '| 数据集 | 方法 | 任务完成 | 检测通过 | 消息BER | 简要状态 |', '|---|---|---:|---:|---|---|']
    for g in new:
        lines.append(f"| {g['dataset']} | {g['method']} | {g['task_instances']}/3 | {g['detection_pass']}/3 | {g['message_ber'] or '—'} | {g['status_counts']} |")
    lines+=['', 'D01信用、D03单车、D04日尺度OISST、D08 Wine、D09用电、D10空气质量；逐次原因见兼容性表。', '',
        '| 数据集 | 方法 | ΔAUC／ΔRMSE | MHW成员改变／DHW最大变化 | 额外检查 |', '|---|---|---|---|---|']
    for g in new:
        if not g['task_instances']:continue
        metric='ΔAUC='+g['delta_auc'] if g['dataset']=='D01' else 'ΔRMSE='+g['delta_rmse'] if g['dataset']!='D04' else '—'
        science=g['mhw_membership_changed']+'；'+g['dhw_max_change']+' ℃·周' if g['dataset']=='D04' else '—'
        extra=('CP变化='+g['CP_max_difference_pp']+'百分点' if g['method']=='Medical-CP' else
               '关系违反='+g['relation_violations'] if g['method']=='Ontology-guided' else '详见逐次统计／投影记录')
        lines.append(f"| {g['dataset']} | {g['method']} | {metric} | {science} | {extra} |")
    lines+=['', '变化量为候选减原件，范围为三次最小—最大值，不是置信区间。负ΔRMSE不支持普遍有益结论。'
        '在相同时间轴、阈值及事件规则下，全部超阈值状态保持可保持MHW事件日期与持续时间；类别和强度仍需另测。'
        'HotSpot点状态保持不保证DHW累计值与分级保持。'
        '任务评分先于水印检测，检测失败的成品仍保留全部任务指标。', '',
        '## 验收与解释范围', '',
        f"新增{stat['new_detection_pass_instances']}/{stat['new_validation_task_outputs']}份成品通过登记检测检查；"
        f"{stat['new_detection_all_three_combinations']}个新增组合三次均通过。"
        '所有方法当前仅一个固定参数配置，没有用验证结果调参。失败结果只限定于当前实现、数据结构、精度与预算。', '',
        'DWT在OISST为3/3、用电及空气质量为0/6；Medical CP在信用分类为3/3。RCV为0/9，Ontology为0/18。'
        'Medical CP的离散CP变化为0，仅限当前固定分位边界的信息增益统计，不能替代分类性能或总体信息保持。', '',
        '[提案／保存成品控制](implementation_controls.json)在每个兼容序列／关系组合固定检查第0次重复：'
        'RCV与DWT六个组合的连续提案均完整解出64位，保存后仅OISST的DWT仍完整解码；'
        '因此这些失败发生在共同精度／预算／字段投影之后，尚未单独分离各因素。'
        'Ontology在实际输入的提案阶段已存在消息错误，后续投影未改变其值；不能把其失败归因于存储量化。'
        '已知信号的Ontology对照能正确解出64位，支持实现基本功能；不证明当前固定搜索能满足真实输入上的全部目标。'
        '控制实验不新增benchmark数据集，也没有改变任何参数、拟合或阈值。', '',
        '[协议](../../docs/RP1_Method_Extension_Protocol_v2.md) · [完整回放](verification.json) · '
        '[共享条件](shared_conditions_audit.json) · [历史保留](preservation.json) · '
        '[验收](delivery_validation.json) · [最终审计](final_audit.json) · [材料清单](manifest.json)', '',
        '## Material Passport', '',
        '- 数据：复用六数据集冻结输入；没有新增来源、科学阈值或数据集顺序决定。',
        '- 方法：四个具名适配；代码、固定参数、开发拟合与检测阈值分别冻结。',
        '- 证据：成品回读、侧信息、任务数组、原件与错误密钥对照、约束／统计／CP审计和逐项回放。',
        '- 范围：20/33接入当前协议；尚有13项，不主张完整33方法结果或通用科学可用性。', '']
    (OUT/'report.md').write_text('\n'.join(lines));print(json.dumps(stat,ensure_ascii=False),flush=True)


if __name__=='__main__':write_report()
