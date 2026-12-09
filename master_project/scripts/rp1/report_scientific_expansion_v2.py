"""Merge the three scientific uses into existing experiment2 and registry without rewriting history."""
from pathlib import Path
from collections import defaultdict
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import scientific_expansion_v2 as s
io=s.io
R=s.REP;O=s.OUT
OLD=ROOT/'reports/rp1_scientific_existing_v1'
def rng(v):
    a=[float(x) for x in v if x not in (None,'')]
    return [min(a),max(a)] if a else None
def fmt(v):
    if v is None:return 'NA'
    if isinstance(v,list):return '～'.join(f'{x:.6g}' for x in v) if v[0]!=v[1] else f'{v[0]:.6g}'
    return str(v)
def main():
    verify=io.read(O/'verification.json');assert verify['status']=='passed'
    oldmaster=io.rows(OLD/'three_experiments_master.csv');oldexp=io.rows(OLD/'experiment2_main.csv')
    masters={(r['dataset'],r['method']):r for r in oldmaster}
    primary={(r['dataset'],r['method']):r for r in oldexp if r['module']=='primary'}
    arts=[];details=[]
    for d in s.DIDS:
        arts+=io.rows(R/f'artifacts_{d}.csv');details+=io.rows(R/f'details_{d}.csv')
    aa=defaultdict(list);gg=defaultdict(list)
    for a in arts:aa[(a['dataset'],a['method'])].append(a)
    for r in details:gg[(r['dataset'],r['method'])].append(r)
    batch=defaultdict(list)
    for r in io.rows(R/'gas_batch_difference.csv'):
        if r['comparison']=='watermark' and r['touched']=='True':batch[r['method']].append(r)
    ranges=[];methods=[]
    for (d,m),rr in sorted(gg.items()):
        base=masters[(d,m)];group=defaultdict(list);mr={};ar=aa[(d,m)]
        for r in rr:group[(r['scope'],r['comparison'],r['metric'])].append(r)
        for (scope,comp,metric),rows in sorted(group.items()):
            assert len(rows)==3
            x=dict(dataset=d,method=m,scope=scope,comparison=comp,metric=metric,unit=rows[0]['unit'],
                credentials=3,range_meaning='min-max across saved credentials; not independent input repetitions or confidence interval')
            for k in ['mean','rms','mean_deviation','p95_abs','max_abs','different_records','different_fraction','valid_n','undefined_n','n']:
                x[k+'_range']=rng([r.get(k) for r in rows])
            ranges.append(x);mr['/'.join([scope,comp,metric])]={k:v for k,v in x.items() if k.endswith('_range') or k=='unit'}
        scope='support_touched_complete_days' if d=='D10' else 'embedding_support'
        pm,pk=s.PRIMARY[d];v=mr[scope+'/watermark/'+pm]
        changed=[r for r in rr if r['scope']==scope and r['comparison']=='watermark' and r.get('different_records') and int(r['different_records'])>0]
        row=dict(dataset=d,dataset_name=s.NAMES[d],method=m,use=s.USES[d],credentials=3,
            positive_detected=int(base['experiment1_detected']),positive_evaluated=int(base['experiment1_evaluated']),
            negative_false_count=base['negative_false_count'],negative_family_count=base['negative_family_count'],
            unmarked_accepts=base['unmarked_accepts'],unmarked_tests=base['unmarked_tests'],
            other_accepts=base['other_accepts'],other_tests=base['other_tests'],
            information_bits=base['information_bits'],coded_bits=base['coded_bits'],auxiliary_bytes=base['auxiliary_bytes'],
            original_required=base['original_required'],comparison_group=base['comparison_group'],
            field_checks=base['field_checks'],budget_checks=base['budget_checks'],
            support_records=rng([a['support_records'] for a in ar]),full_numeric_records=int(ar[0]['full_records']),
            actual_modified_records=rng([a['actual_modified_records'] for a in ar]),
            actual_modified_cells=rng([a['actual_modified_cells'] for a in ar]),
            evaluation_scope=scope,primary_metric=pm,primary_aggregation=pk,primary_watermark_effect=v[pk+'_range'],primary_unit=v['unit'],
            valid_evaluation_units=v['valid_n_range'],scientific_metric_ranges=mr,
            observed_condition='one_or_more_defined_outputs_changed' if changed else 'no_change_in_defined_outputs',
            judgment='Measured output changes only; no universal acceptance tolerance or independent peak truth',
            limits=s.LIMITS[d],source_records=[a['record'] for a in ar],per_record_files=[a['path'] for a in ar],protocol=io.rel(s.CFG))
        if d=='D10':
            row.update(complete_station_days=492,touched_complete_days=rng([a['touched_complete_days'] for a in ar]),
                support_hours_excluded=rng([a['support_hours_excluded'] for a in ar]))
        if d=='D20':
            row.update(modified_selected_lead_records=rng([a['modified_selected_lead_records'] for a in ar]),
                selected_leads=['II','V5'],peak_timing='per-record mean matched displacement, then mean across defined records; unmatched outputs reported separately')
            if row['modified_selected_lead_records'][1]==0:row['observed_condition']='selected_leads_unchanged; no perturbation test for these leads'
        if d=='D22':
            br=batch[m]
            row.update(batch_pairs_per_credential=len(br)//3,
                batch_difference_error_range=rng([r['response_difference_rmse'] for r in br]),
                batch_difference_relative_range=rng([r['relative_response_difference'] for r in br]),
                batch_detail='reports/rp1_scientific_expansion_v2/gas_batch_difference.csv')
        methods.append(row)
    assert len(methods)==87 and len(arts)==261 and len(details)==23184
    io.csvwrite(R/'method_comparison.csv',methods);io.csvwrite(R/'metric_ranges.csv',ranges);io.csvwrite(R/'artifact_index.csv',arts)
    additions=[]
    for line,m in enumerate(methods,2):
        key=m['dataset'],m['method'];r=dict(primary[key])
        r.update(evidence_id=hashlib.sha256(('scientific-expansion-v2/'+'/'.join(key)).encode()).hexdigest()[:16],
            module='scientific_expansion_v2',module_name='响应结构、日级计算与峰提取',use=m['use'],input_variant='primary_saved_input',
            metric=m['primary_metric'],raw='原始派生量见逐记录文件',represented='表示差异单列',watermarked='相对表示对照的水印增量',
            delta=fmt(m['primary_watermark_effect']),affected=m['evaluation_scope']+'; '+str(m['valid_evaluation_units']),
            output_change=io.js(m['scientific_metric_ranges']),task_condition=m['judgment'],limits=m['limits'],
            source_table=io.rel(R/'method_comparison.csv'),source_csv_line=line,source_sha256=io.sha(R/'method_comparison.csv'),
            scientific_details=io.rel(R/f"details_{m['dataset']}.csv"),
            positive_detection=f"{m['positive_detected']}/{m['positive_evaluated']}",
            detection_reference='reports/rp1_statistics_core_v1/experiment1_main.csv')
        additions.append(r)
    io.csvwrite(R/'experiment2_main.csv',oldexp+additions)
    lookup={(m['dataset'],m['method']):m for m in methods};merged=[]
    for r in oldmaster:
        x=dict(r);m=lookup.get((r['dataset'],r['method']))
        x.update(scientific_expansion_v2_status='evaluated' if m else 'not_in_this_supplement',
            scientific_expansion_v2_use=m['use'] if m else '',scientific_expansion_v2_metric=m['primary_metric'] if m else '',
            scientific_expansion_v2_effect=io.js(m['primary_watermark_effect']) if m else '',
            scientific_expansion_v2_conditions=m['observed_condition'] if m else '',
            scientific_expansion_v2_details=io.rel(R/'method_comparison.csv') if m else '')
        merged.append(x)
    io.csvwrite(R/'three_experiments_master.csv',merged)
    written=io.rows(R/'experiment2_main.csv');master=io.rows(R/'three_experiments_master.csv')
    assert len(written)==1143 and len(master)==880 and len({r['evidence_id'] for r in written})==1143
    for a,b in zip(oldexp,written):
        for k,v in a.items():assert b[k]==v,(k,v,b[k])
    for a,b in zip(oldmaster,master):
        for k,v in a.items():assert b[k]==v,(k,v,b[k])
    report=['# Gas、Beijing Air与PTB-XL科学用途补充','',
        '状态：三项已完成并通过复核。复用261份现有水印成品、87个方法—数据集组合。没有新增数据集、水印嵌入、水印检测、模型训练、模型推理或攻击。固定XQRS信号计算属于本轮评价。','',
        '| 数据集 | 兼容方法 | 已有成品 | 评价范围与内容 |','|---|---:|---:|---|',
        '| Gas Sensor Drift | 26 | 78 | 完整4364条验证记录；方法输入128/256条；响应向量、传感器排序；6气体×3批次、18个批次对 |',
        '| Beijing Air | 30 | 90 | 16797条小时记录中，492个完整站点日期、11808条小时记录；6种污染物日均值、峰值与峰值时间 |',
        '| PTB-XL | 31 | 93 | 完整2198条数值记录；方法输入32/256条；固定II、V5导联的峰位置与间隔 |','',
        '2.3基础数据集覆盖10→12；独特方法—数据集覆盖291→347（新增Gas26＋Air30；PTB31为深化，不重复计数）。项目总规模仍为22数据集、40方法、880登记组合。实验二1056条历史证据逐字段保留，追加87条后为1143条；这些不是1143次独立实验。','',
        '[87项方法比较与适用条件](method_comparison.csv) · [逐指标范围](metric_ranges.csv) · [1143条实验二统一表](experiment2_main.csv) · [880行三实验索引](three_experiments_master.csv) · [逐份来源](artifact_index.csv)','',
        '## 预检与冻结定义','',
        '- Gas：按官方16传感器×8特征顺序映射；向量变化以训练批次1—5的字段标准差归一化。通道排序只在同一种特征的16传感器之间比较，Spearman平均秩处理并列值，常量排序标NA。跨批次比较同气体响应均值向量的差异，不混合气体类别。原始标准化尺度只计算一次，不训练新模型。',
        '- Air：732个站点日期中492个完整、240个缺小时。仅完整日进入评价，无插值。日均值与最大值单位μg/m³；峰值用全部并列小时集合、最早小时和三种输入都具有唯一峰值的子集分别描述。不是空气质量等级评价。',
        '- PTB：WFDB4.3.1 XQRS默认参数、100Hz、固定II/V5，不按水印效果选导联或调参。每条信号的内部初始化/阈值更新是固定算法的一部分，没有训练机器学习模型。原始4396个记录×导联中4个没有足够峰计算间隔，单列未定义。没有人工峰标注，因此只报告算法输出一致性，不报告准确率。',
        '- 峰匹配：按时间顺序最大化匹配数，再最小化总位移；允许5采样点=50ms，这是匹配规则，不是用途容差。相邻间隔只比较两边都连续的匹配峰，不跨越漏匹配峰。未匹配比例与匹配位置误差同时报告；两个输出均为空时匹配类指标NA。采样点间隔10ms，记录平均误差可以小于10ms，不表示更高时间分辨率。','',
        '依据：[UCI Gas字段定义](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)、[UCI Beijing Air时间与单位](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)、[WFDB固定算法与峰匹配接口](https://wfdb.readthedocs.io/en/latest/processing.html#wfdb.processing.xqrs_detect)。字段与数据规模另由本地prepared/metadata哈希核查。','',
        '## 比较条件','',
        '每项保留原始→表示、表示→水印、原始→水印三种对照。Gas/PTB同时给出嵌入输入范围和完整数值验证范围；完整范围的未修改记录保持原值，不用它们稀释后的均值替代输入范围结果。Air分完整验证日和至少含一个嵌入输入记录的完整日，并列出落在不完整日期中的输入小时数。Gas批次差异是在整个气体—批次组上计算，单列实际输入条数；不当作整批记录都被修改。',
        '各方法的输入条数、消息量、辅助信息、预算和表示方式可能不同，表格保留这些条件，不给无条件总排名。正例检测与负例误接受只复用历史结果；3/3正例不自动表示完整检测协议通过。零水印保留原有核验与同值用途结果，本轮不重复计算。','',
        '## 代表结果','',
        '下表为表示后无水印→水印增量；范围为同输入上的三组保存凭据最小—最大值，不是置信区间。','',
        '| 数据集 | 方法 | 正例检测 | 嵌入输入记录 | 主指标及范围 |','|---|---|---|---:|---|']
    for d in s.DIDS:
        for name in ['QIM','HGW','NSHGW','ATBaM-adapted']:
            m=lookup.get((d,name))
            if m:report.append(f"| {s.NAMES[d]} | {name} | {m['positive_detected']}/{m['positive_evaluated']} | {fmt(m['support_records'])} | {m['primary_metric']} [{m['primary_aggregation']}] = {fmt(m['primary_watermark_effect'])} {m['primary_unit']} |")
    report+=['',
        '- Gas/QIM：256条输入中，归一化响应RMSE约0.00577—0.00581个训练标准差；第一类响应特征的16通道排序改变153—170条，第二类改变254—255条。小的综合数值误差不保证排序保持。这里的排序含并列关系变化，不等于气体分类失败。跨批次响应差异的变化另见明细；缺逐记录浓度，不能把批次差异全部归因为仪器漂移。',
        '- Air/QIM：492个完整站点日的PM2.5日均值变化RMSE为0.0884—0.0903 μg/m³。最早峰值小时改变16—21日，峰值小时集合改变32—36日；三种输入都具有唯一峰值的子集中仅0—2日改变。因此不能把所有最早小时变化解释为唯一峰整体移动。',
        '- PTB/QIM：256条输入中，II导联峰序列改变62—69条，V5改变49—68条。II导联逐记录未匹配峰比例的平均值约2.26%—2.93%；已匹配峰的平均位移很小，不能因此忽略峰数和未匹配输出的变化。',
        '- PTB：Shehab、SDHSW、RCV、ATBaM三组凭据均未修改本轮选择的II/V5通道；Huang在第0、2组未修改，第1组有32条所选导联被修改。未修改配置的零变化仅表示这些通道未改动，不能用于证明其他导联的峰结构保持。原12导联波形评价继续保留。',
        '- Air/HGW：日级计算量保持，但已有正例检测0/3。用途结果保持不能替代有效水印；ATBaM正例3/3但历史负例误接受仍登记在条件表中。','',
        '## 全方法主表','',
        '以下主指标只是入口，全部30项Air、10项PTB、3项Gas记录级指标及Gas批次对指标均在CSV中；不把一个指标替代整个任务。']
    for d in s.DIDS:
        report+=['',f'### {s.NAMES[d]}','','| 方法 | 正例检测 | 输入条数 | 评分单位数 | 主指标变化 | 范围说明 |','|---|---|---:|---:|---|---|']
        for m in methods:
            if m['dataset']!=d:continue
            note=m['observed_condition']
            if d=='D20' and m['modified_selected_lead_records'][1]==0:note='II/V5未被修改；不能代表其他导联'
            elif d=='D10':note=f"完整日{fmt(m['touched_complete_days'])}；排除输入小时{fmt(m['support_hours_excluded'])}"
            report.append(f"| {m['method']} | {m['positive_detected']}/{m['positive_evaluated']} | {fmt(m['support_records'])} | {fmt(m['valid_evaluation_units'])} | {fmt(m['primary_watermark_effect'])} | {note} |")
    report+=['','## 固定算法与并列值的解释','',
        'Gas并列排序记录数见[排序背景](gas_rank_tie_context.csv)，Air唯一峰与并列峰分母见[峰值背景](air_peak_tie_context.csv)。这些解释均使用现有输入，未改变评分定义。',
        '固定XQRS在9个已知中心的合成高斯脉冲上输出9个位置，并准确反映整体平移1采样点产生的10ms相对变化；但输出位置相对脉冲中心偏移−70ms。因此本轮评价的是固定算法输出一致性，不是实际R峰的绝对定位精度。没有根据此探针修正算法或重调参数。[完整功能探针](../../results/rp1_scientific_expansion_v2/peak_algorithm_probe.json)',
        '', '## 验证与复算','',
        f"通过{verify['source_hashes']}个冻结来源哈希、{verify['artifact_hashes']}个输出成品哈希及{verify['aggregate_rows']}条指标汇总复算。独立核对Air全部{verify['air_independent_day_views']}个日期视图的日均值、最大值与并列峰；Gas全部{verify['gas_independent_scalar_records']}条配对响应误差、{verify['gas_centroid_views']}个组均值视图和{verify['gas_rank_samples']}条排序抽样；PTB抽样重算{verify['ptb_signal_reruns']}条信号，另用线性分配核对{verify['ptb_match_checks']}次匹配的最大匹配数与最小位移。不是第三方独立复现，也不是峰标注准确率验证。",'',
        '[冻结协议](../../configs/rp1/scientific_expansion_v2/protocol.json) · [预检](precheck.csv) · [复核](../../results/rp1_scientific_expansion_v2/verification.json) · [Gas批次对](gas_batch_difference.csv) · [原始PTB输出检查](ptb_clean_diagnostics.csv) · [排除的Air日期](air_excluded_days.csv)','',
        '复核已有结果：','',
        '    .venv/bin/python scripts/rp1/verify_scientific_expansion_v2.py',
        '    .venv/bin/python scripts/rp1/report_scientific_expansion_v2.py','',
        '首次执行使用prepare→precheck→run --dataset D10/D20/D22。完成标记阻止覆盖运行；隔离WFDB及依赖位于本轮runtime/deps，包版本保存在协议，不改变原有模型环境。继承表的历史相对路径仍按inherited_relative_path_base解析。',
        '',
        '当前结论限定在已有输入、表示、参数和这套计算规则内；未增加通用可用性阈值。后续如需扩展PTB导联或修改峰算法，应作为明确的新评价条件，不能替换本轮结果。']
    (R/'report.md').write_text('\n'.join(report)+'\n')
    io.write(O/'integration.json',dict(status='passed',old_task_rows_preserved=1056,new_task_rows=87,total_task_rows=1143,
        registry_rows=880,old_registry_fields_preserved=True,scientific_datasets_before=10,scientific_datasets_after=12,
        unique_scientific_compatible_pairs_before=291,unique_scientific_compatible_pairs_after=347,
        new_compatible_pairs=56,deepened_existing_pairs=31,new_artifacts_created_by_embedding=0,
        metric_rows=len(details),metric_ranges=len(ranges),batch_difference_rows=4212,
        output_sha256={io.rel(R/n):io.sha(R/n) for n in ['method_comparison.csv','metric_ranges.csv','artifact_index.csv','experiment2_main.csv','three_experiments_master.csv','report.md']},
        reporting_script_sha256=io.sha(Path(__file__))))
    print('INTEGRATED: 87 new use rows; preserved1056; total1143; registry880; unique science pairs347',flush=True)
if __name__=='__main__':main()
