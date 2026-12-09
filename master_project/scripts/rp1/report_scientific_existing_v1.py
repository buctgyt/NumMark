"""Integrate four scientific uses without rewriting frozen source results."""
from pathlib import Path
from collections import defaultdict
import hashlib,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as io
from scripts.rp1 import scientific_existing_v1 as s
R=s.REPORT;O=s.OUT
def rng(v):
    a=[float(x) for x in v if x not in ('',None)]
    return [min(a),max(a)] if a else None
def fmt(x):
    if x is None:return 'NA'
    if isinstance(x,list):return '～'.join(f'{v:.7g}' for v in x) if x[0]!=x[1] else f'{x[0]:.7g}'
    return str(x)
def main():
    check=io.read(O/'verification.json');assert check['status']=='passed'
    details=io.rows(R/'scientific_details.csv');idx=io.rows(R/'artifact_index.csv')
    oldmaster=io.rows(s.MASTER);oldexp=io.rows(ROOT/'reports/rp1_statistics_core_v1/experiment2_main.csv')
    masters={(r['dataset'],r['method']):r for r in oldmaster}
    primary={(r['dataset'],r['method']):r for r in oldexp if r['module']=='primary'}
    grouped=defaultdict(list);art=defaultdict(list)
    for r in details:grouped[(r['dataset'],r['method'])].append(r)
    for r in idx:art[(r['dataset'],r['method'])].append(r)
    methods=[];ranges=[]
    for key,rr in sorted(grouped.items()):
        did,m=key;base=masters[key];aa=art[key];mr={};gg=defaultdict(list)
        for row in rr:gg[(row['scope'],row['comparison'],row['metric'])].append(row)
        for (scope,comp,metric),vv in sorted(gg.items()):
            assert len(vv)==3
            x=dict(dataset=did,method=m,scope=scope,comparison=comp,metric=metric,unit=vv[0]['unit'],repeats=3,
                   range_meaning='three credentials on same input; not confidence interval')
            for k in ['mean','rms','mean_deviation','p95_abs','max_abs','different_records','different_fraction','valid_n','undefined_n','n']:
                x[k+'_range']=rng([r.get(k) for r in vv])
            ranges.append(x);mr['/'.join([scope,comp,metric])]=x
        pm,pk=s.PRIMARY[did];v=mr['embedding_support/watermark/'+pm]
        methods.append(dict(dataset=did,dataset_name=s.NAMES[did],method=m,use=s.USES[did],repeats=3,
            positive_detected=int(base['experiment1_detected']),positive_evaluated=int(base['experiment1_evaluated']),
            negative_false_count=base['negative_false_count'],negative_family_count=base['negative_family_count'],
            unmarked_accepts=base['unmarked_accepts'],unmarked_tests=base['unmarked_tests'],
            other_accepts=base['other_accepts'],other_tests=base['other_tests'],
            information_bits=base['information_bits'],coded_bits=base['coded_bits'],auxiliary_bytes=base['auxiliary_bytes'],
            original_required=base['original_required'],comparison_group=base['comparison_group'],
            support_records=rng([a['support_records'] for a in aa]),full_records=int(aa[0]['full_records']),
            actual_modified_records=rng([a['actual_modified_records'] for a in aa]),
            actual_modified_cells=rng([a['actual_modified_cells'] for a in aa]),field_checks=base['field_checks'],budget_checks=base['budget_checks'],
            primary_metric=pm,primary_aggregation=pk,primary_watermark_effect=v[pk+'_range'],
            primary_unit='Top20成员替换比例' if did=='D21' else v['unit'],
            scientific_metric_ranges=mr,scope_limit=s.LIMITS[did],
            condition_judgment='Measured change only; no universal usability threshold',
            source_records=[a['record'] for a in aa],per_record_files=[a['path'] for a in aa],protocol=io.rel(s.CFG)))
    assert len(methods)==112
    io.csvwrite(R/'method_comparison.csv',methods);io.csvwrite(R/'metric_ranges.csv',ranges)
    additions=[]
    for line,m in enumerate(methods,2):
        key=m['dataset'],m['method'];x=dict(primary[key])
        x.update(evidence_id=hashlib.sha256(('scientific-existing-v1/'+'/'.join(key)).encode()).hexdigest()[:16],
            module='scientific_existing_v1',module_name='科学计算与信号补充',use=m['use'],input_variant='primary_saved_input',metric=m['primary_metric'],
            raw='原始派生量及逐记录结果见per_record_files；排序一致性参考=1',
            represented='原始→表示误差见scientific_metric_ranges/representation',
            watermarked='表示→水印增量见scientific_metric_ranges/watermark',
            delta=fmt(m['primary_watermark_effect']),
            affected='embedding_support; '+str(m['support_records'])+' records; '+s.LIMITS[m['dataset']],
            output_change=io.js(m['scientific_metric_ranges']),task_condition='Only measured changes; no invented application tolerance',
            limits=s.LIMITS[m['dataset']],source_table=io.rel(R/'method_comparison.csv'),source_csv_line=line,
            source_sha256=io.sha(R/'method_comparison.csv'),
            statistics_details='reports/rp1_statistics_core_v1/statistics/'+m['dataset']+'.csv.gz',
            scientific_details=io.rel(R/'scientific_details.csv'),positive_detection=f"{m['positive_detected']}/{m['positive_evaluated']}",
            detection_reference='reports/rp1_statistics_core_v1/experiment1_main.csv',
            inherited_relative_path_base='reports/rp1_statistics_core_v1')
        additions.append(x)
    inherited=[dict(r,inherited_relative_path_base='reports/rp1_statistics_core_v1') for r in oldexp]
    io.csvwrite(R/'experiment2_main.csv',inherited+additions)
    lookup={(r['dataset'],r['method']):r for r in methods};combined=[]
    for r in oldmaster:
        x=dict(r,inherited_relative_path_base='reports/rp1_statistics_core_v1')
        m=lookup.get((r['dataset'],r['method']))
        x.update(scientific_existing_status='evaluated_existing_candidates' if m else 'not_in_this_supplement',
                 scientific_existing_use=m['use'] if m else '',
                 scientific_existing_effect=io.js(m['primary_watermark_effect']) if m else '',
                 scientific_existing_metric=m['primary_metric'] if m else '',
                 scientific_existing_details=io.rel(R/'method_comparison.csv') if m else '')
        combined.append(x)
    io.csvwrite(R/'three_experiments_master.csv',combined)
    written=io.rows(R/'experiment2_main.csv');wm=io.rows(R/'three_experiments_master.csv')
    assert len(written)==1056 and len(wm)==880
    for a,b in zip(oldexp,written):
        for k,v in a.items():assert b[k]==v,(k,v,b[k])
    for a,b in zip(oldmaster,wm):
        for k,v in a.items():assert b[k]==v,(k,v,b[k])
    assert len({r['evidence_id'] for r in written})==1056
    report=['# 四个现有数据集的科学计算与信号评价补充','',
      '状态：已执行并通过复核。复用336份现有成品，完成112个方法—数据集组合。没有新增数据集、嵌入、检测调用、模型训练、推理或攻击。','',
      '| 数据集 | 方法 | 成品 | 新增评价 |','|---|---:|---:|---|']
    for d in s.DATASETS:
        mm=[m for m in methods if m['dataset']==d]
        report.append(f"| {s.NAMES[d]} | {len(mm)} | {len(mm)*3} | {s.USES[d]} |")
    report+=['','科学计算与信号评价的基础覆盖由6个数据集扩展到10个；整体仍为22数据集、40方法、880登记组合。原944条用途证据完整保留，新增112条，共1056条；这些不是1056次独立实验。科学用途基础兼容组合由179增至291；独立输入、连续事件等补充条件另列。','',
      '[四项方法比较](method_comparison.csv) · [逐指标三次范围](metric_ranges.csv) · [8820条指标明细](scientific_details.csv) · [1056条实验二主表](experiment2_main.csv) · [880行三实验索引](three_experiments_master.csv)','',
      '## 计算定义与限制','',
      '| 数据 | 计算 | 指标与解释 |','|---|---|---|',
      '| RNA-Seq | 512字段内Top20集合与Spearman排序 | 稳定排序按原字段顺序处理并列；Top20重合率和秩相关；集合不变不等于内部排序不变 |',
      '| HAR | 加速度/角速度三轴合向量；去均值、Hann128、单边FFT、排除DC | 合向量RMSE、主频差Hz、归一化谱总变差TV；频率分辨率0.390625Hz，不解释为步频或轨迹恢复 |',
      '| Household Power | P×1000/60−三个分表电量 | 采样分钟分表外电量误差Wh；不是小时/全天电量；负值翻转只作派生量诊断 |',
      '| Concrete | Water/Cement；Water/(Cement+Slag+FlyAsh) | 两种无量纲比值变化；不补造骨料吸水校正、不设强度合格门槛 |','',
      'Concrete公式依据：[ACI质量比定义](https://www.concrete.org/frequentlyaskedquestions.aspx?faqid=756)、[FHWA胶凝材料范围](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/pccp/04150/chapt9.cfm)、[UCI字段单位](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)。Household Power公式来自[UCI官方说明](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)；HAR采样和窗口依据[官方数据说明](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)。','',
      '每项分开原始→表示、表示→水印、原始→水印，给出完整数值验证范围和嵌入支持范围，不只在数值已改变的位置评分。相对误差对接近零分母标NA；频谱在三种视图共同有效位置评分并另列定义变化；精确数值变化不是损害阈值。','',
      '## RNA-Seq已有结果复用','',
      '72份保存的Top20汇总全部与旧公式复算一致；SelfID、MomentCorr原缺少的6份从现有成品补齐。旧结果为完整120条记录相对原始输入的总变化，本轮增加嵌入支持范围与表示对照。固定并列处理后的结果与旧公式在78份中均一致。新增Spearman区分集合保持与排序变化。[复用核对](rna_legacy_reuse.csv)','',
      '## 代表结果：同配置三组凭据','',
      '下列均为嵌入支持范围内、表示后无水印→水印的变化。区间是三个凭据的最小—最大值，不是置信区间。不同方法输入范围、消息量、辅助信息仍不同，不据此形成全方法排名。','',
      '| 数据集 | 方法 | 正例检测 | 输入记录 | 主要科学计算变化 |','|---|---|---|---:|---|']
    for d in s.DATASETS:
        for name in ['QIM','HGW','ATBaM-adapted','MomentCorr']:
            m=lookup.get((d,name))
            if m:report.append(f"| {m['dataset_name']} | {name} | {m['positive_detected']}/{m['positive_evaluated']} | {fmt(m['support_records'])} | {m['primary_metric']} [{m['primary_aggregation']}]={fmt(m['primary_watermark_effect'])} {m['primary_unit']} |")
    report+=['','## 主要观察','',
      '- RNA-Seq/QIM：嵌入支持范围64条记录中，三组凭据分别有11、11、14条的Top20集合改变；ATBaM的Top20集合均保持，但Spearman揭示8—16条记录内部排序改变。两种指标不能互相替代。',
      '- HAR/QIM：2947个窗口中有655—681个加速度合向量主频改变；HGW三组均未改变主频。QIM第0组的655个变化中，654个来自坐/站/躺三类；这些类别原有去均值信号幅度较小，说明主频跳变必须结合信号幅度解释，不能直接当作步频错误或整体损害。[按原始活动类别的背景分析](har_activity_context.csv)',
      '- Household Power/QIM：派生电量变化RMSE为0.1091—0.1096 Wh/采样分钟。HGW该量保持，但正例检测0/3；结果保持不能替代有效水印。',
      '- Concrete/QIM：水胶比变化RMSE为0.001145—0.001303；ATBaM为0.0002284—0.0002716，但输入范围分别163与81条，不据此直接排名。水灰比与水胶比已分开登记。',
      '',
      '上述是固定已有配置的配对结果；未提供应用容差，不给出普遍可用／不可用结论。']
    report+=['','正例检测复用保存判定；负例误接受保留在CSV中。正例3/3不表示全部有效性检查都通过；未改变某科学量也不能单独证明方法有效。','',
             '## 全方法结果','','完整CSV含全部指标、两种范围、三个对照与比较条件。']
    secondary={'D09':('negative_residual_flip','different_records'),'D13':('water_cement_ratio_delta','rms'),
               'D14':('acc_peak_frequency_delta','different_records'),'D21':('spearman_rank','mean_deviation')}
    for d in s.DATASETS:
        sk,sv=secondary[d];report+=['',f'### {s.NAMES[d]}','',
            '| 方法 | 正例检测 | 支持记录数 | 主指标变化 | 补充指标：'+sk+' / '+sv+' |','|---|---|---:|---|---|']
        for m in [a for a in methods if a['dataset']==d]:
            second=m['scientific_metric_ranges']['embedding_support/watermark/'+sk][sv+'_range']
            report.append(f"| {m['method']} | {m['positive_detected']}/{m['positive_evaluated']} | {fmt(m['support_records'])} | {fmt(m['primary_watermark_effect'])} | {fmt(second)} |")
    report+=['','## 验证与复算','',
      f"通过1044个输入/代码文件哈希检查、336个结果文件哈希检查和8820条汇总复算；独立重算电量/配比{check['independent_scalar_records']}条视图记录；HAR/RNA每份取最多5条，共{check['independently_sampled_HAR_RNA_records']}条，分别使用SciPy periodogram、spearmanr及Python排序核对。不是第三方独立复现，也没有声称独立复算全部HAR时间点。",'',
      '[冻结协议](../../configs/rp1/scientific_existing_v1/protocol.json) · [执行记录](../../results/rp1_scientific_existing_v1/execution.json) · [验证记录](../../results/rp1_scientific_existing_v1/verification.json) · [逐记录文件与来源](artifact_index.csv) · [HAR按受试者汇总](har_subject_summary.csv)','',
      '复核命令：','',
      '    .venv/bin/python scripts/rp1/scientific_existing_v1.py test',
      '    .venv/bin/python scripts/rp1/verify_scientific_existing_v1.py',
      '    .venv/bin/python scripts/rp1/report_scientific_existing_v1.py','',
      '首次计算使用prepare→run，完成后禁止覆盖运行；复核直接读取现有结果。继承主表中的旧相对路径按inherited_relative_path_base解析，原主表及历史指标未改写。零水印保持原注册/核验结果，不新增同值用途计算。','',
      '没有新增数据集或通用可用性阈值；新增四项只扩展实验二2.3。正式鲁棒性仍仅Forest CoverType，参数与正式攻击的共同条件缺口仍保留。']
    (R/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    io.write(O/'integration.json',dict(status='passed',old_task_rows_preserved=944,new_task_rows=112,total_task_rows=1056,
         old_registry_rows_preserved=880,datasets_total=22,methods_total=40,scientific_datasets_before=6,scientific_datasets_after=10,
         scientific_primary_compatible_pairs_before=179,scientific_primary_compatible_pairs_after=291,metric_ranges=len(ranges),
         output_sha256={io.rel(R/n):io.sha(R/n) for n in ['method_comparison.csv','metric_ranges.csv','experiment2_main.csv','three_experiments_master.csv','report.md']},
         reporting_script_sha256=io.sha(Path(__file__))))
    print('INTEGRATED 112 combinations; preserved944 task rows; total1056; registry880',flush=True)
if __name__=='__main__':main()
