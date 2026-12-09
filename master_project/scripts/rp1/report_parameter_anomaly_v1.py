"""Publish source-linked parameter, anomaly and applicability tables."""
from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import parameter_anomaly_v1 as b
from watermark.benchmark.numerical_timeseries_v1 import class_metrics
read,write,sha,rel,csvwrite=b.read,b.write,b.sha,b.rel,b.csvwrite
OUT,REPORT=b.OUT,b.REPORT


def extent(values):
    a=[float(v) for v in values if v is not None]
    return dict(min=min(a),median=float(np.median(a)),max=max(a)) if a else None


def range_text(value,digits=4):
    if value is None:return '—'
    lo,hi=value['min'],value['max']
    return f'{lo:.{digits}g}' if lo==hi else f'{lo:.{digits}g}–{hi:.{digits}g}'


def parameter_tables():
    rows=[];summary=[];anomalies=read(OUT/'anomaly_results.json')
    for p in b.profiles():
        for repeat in range(3):
            source=b.record_path(p,'validation',repeat);r=read(source);c=b.context(p,'validation');rep=c['rep']
            arr=b.util.npload(source.parent/'candidate.npz',r);y=arr['values'];np.testing.assert_array_equal(arr['indices'],c['idx'])
            delta=y-c['represented'];ticks=rep.encode(y).reshape(c['x'].shape);diag=r['diagnostics'];pos=r['positive']
            det=r.get('detection_validation',r.get('validation'));_,_,key,payload=b.credentials(p,'validation',repeat)
            method=b.instance(p,c,'validation');side=read(source.parent/'side.json')
            if p['method']=='AK':
                selected=len(list(method._ak_cells(key)));units=selected;redundancy=None;unit_name='keyed_presence_checks';coded=0
                covered=None;redundancy_min=None;redundancy_max=None
            elif p['method']=='QIM':
                selected=y.size;units=y.size;coded=240;unit_name='scalar_cells_per_coded_bit'
                counts=np.array([len(v) for v in np.array_split(np.arange(y.size),240)])
                redundancy=float(counts.mean());redundancy_min=int(counts.min());redundancy_max=int(counts.max());covered=64
            elif p['method']=='ATBaM-adapted':
                counts=np.asarray(diag['votes_per_message_position']);selected=diag['selected_cells'];units=selected;coded=64
                unit_name='selected_scalar_votes_per_information_bit';redundancy=float(counts.mean())
                redundancy_min=int(counts.min());redundancy_max=int(counts.max());covered=int((counts>0).sum())
            else:
                rawdata,ii,jj,gg,ss,counts=method._dct_groups(method._array(c['x']),key,side)
                # v4 diagnostics count selected rows per bit. Independent
                # transform decisions are groups, not those individual cells.
                groups=np.bincount(np.flatnonzero(counts)%64,minlength=64)
                selected=len(ii);units=int((counts>0).sum());coded=64;unit_name='nonempty_transform_groups_per_information_bit'
                redundancy=float(groups.mean());redundancy_min=int(groups.min());redundancy_max=int(groups.max());covered=int((groups>0).sum())
            pred=b.util.npload(source.parent/'prediction.npz')['prediction'];a=c['a'];fullidx=np.flatnonzero((a['split']==3)&a['eligible'])
            assert len(pred)==len(fullidx)
            classes=b.util.npload(b.DATA.parent/'model.npz')['classes'];metrics=class_metrics(a['target'][fullidx],pred,classes)
            # The saved represented classifier control is checked explicitly,
            # never assumed to be the truth despite its perfect accuracy here.
            control=(b.util.npload(b.sci.OUT/'baselines/D15/validation/controls.npz')['represented_prediction']
                if p['method'] in ('AK','QIM') else b.im2.control('D15','validation')[1]['represented_prediction'])
            baseline=class_metrics(a['target'][fullidx],control,classes)
            an=next(v for v in anomalies if v['profile']==b.tag(p) and v['repeat']==repeat)
            row=dict(dataset='D15',method=p['method'],axis=p['axis'],value=p['value'],repeat=repeat,
                source_record=rel(source),source_sha256=sha(source),candidate_sha256=sha(source.parent/'candidate.npz'),
                saved_array_sha256=b.fp(y),input_indices_sha256=b.fp(c['idx']),input_ticks_sha256=b.fp(c['x']),
                key_sha256=__import__('hashlib').sha256(key).hexdigest(),payload_sha256=__import__('hashlib').sha256(payload).hexdigest(),
                support_cycles=len(c['idx']),numeric_rows=len(c['x']),scalar_cells=y.size,information_bits=p['information_bits'],coded_bits=coded,
                selected_cells=selected,selected_cell_fraction=selected/y.size,selected_numeric_row_fraction=(selected/len(c['x']) if p['method']=='AK' else None),
                independent_embedding_units=units,redundancy_unit=unit_name,redundancy_mean=redundancy,redundancy_min=redundancy_min,redundancy_max=redundancy_max,
                covered_information_positions=covered,changed_cells=int(np.count_nonzero(delta)),modified_cell_fraction=float(np.mean(delta!=0)),
                modified_cycle_fraction=float(np.any(delta!=0,axis=(1,2)).mean()),nrmse=float(np.sqrt(np.mean((delta/rep.std)**2))),
                physical_rmse=float(np.sqrt(np.mean(delta**2))),physical_max_abs=float(abs(delta).max()),
                max_tick_change=float(abs(ticks-c['x']).max()),projection_changed_cells=r.get('projection_changed_cells'),
                detector_score=pos['score'],detector_threshold=det['threshold'],detection_pass=det['detection_checks_pass'],
                negative_families=det.get('families',det.get('wrong_family_count')),
                negative_false=det.get('false_families',det.get('wrong_family_false_count')),
                conditional_false_upper=det.get('conditional_rate_upper',det.get('conditional_upper95')),
                ber=pos.get('message_ber'),erased_bits=pos.get('erased_bits'),full_message=pos.get('payload_match'),
                paper_full_message=pos.get('paper_payload_match'),paper_detection_pass=r.get('paper_validation',{}).get('detection_checks_pass'),
                field_pass=r['field_constraints_pass'],budget_pass=r['budget_pass'],side_bytes=r['side_bytes'],
                original_required=bool(r.get('original_required',r.get('capability',{}).get('original_access',False))),
                classifier_accuracy=metrics['accuracy'],classifier_accuracy_delta_pp=100*(metrics['accuracy']-baseline['accuracy']),
                classifier_macro_f1=metrics['macro_f1'],classifier_flips=int(np.count_nonzero(pred!=control)),
                anomaly_decision_changes=an['full']['decision_changes'],anomaly_score_delta_rmse=an['full']['score_delta_rmse'],
                anomaly_fpr_delta_pp=100*an['full']['deltas']['fpr'],anomaly_recall_delta_pp=100*an['full']['deltas']['recall'],
                embed_seconds=r.get('embed_seconds'),pipeline_seconds=r.get('seconds'),reuse=p['status']=='reuse_existing',
                note=p.get('coupled_factor') or 'fixed inputs; parameter changes selection/grouping; no payload-length capacity claim')
            rows.append(row)
        rs=rows[-3:]
        summary.append(dict(dataset='D15',method=p['method'],axis=p['axis'],value=p['value'],support_cycles=rs[0]['support_cycles'],
            information_bits=p['information_bits'],coded_bits=rs[0]['coded_bits'],repeats=3,
            detection_pass=sum(v['detection_pass'] for v in rs),full_message_pass=None if not p['information_bits'] else sum(v['full_message'] for v in rs),
            paper_full_message_pass=None if p['method'] not in ('ATBaM-adapted','DCT2010-relational-adapted') else sum(v['paper_full_message'] for v in rs),
            paper_detection_pass=None if p['method'] not in ('ATBaM-adapted','DCT2010-relational-adapted') else sum(v['paper_detection_pass'] for v in rs),
            field_pass=sum(v['field_pass'] for v in rs),budget_pass=sum(v['budget_pass'] for v in rs),
            redundancy_unit=rs[0]['redundancy_unit'],ranges={k:extent(v[k] for v in rs) for k in
                ('selected_cells','modified_cell_fraction','modified_cycle_fraction','nrmse','physical_rmse','physical_max_abs','redundancy_mean','redundancy_min',
                 'covered_information_positions','ber','erased_bits','classifier_accuracy_delta_pp','classifier_flips','anomaly_score_delta_rmse','anomaly_fpr_delta_pp')},
            classifier_decisions_preserved=sum(v['classifier_flips']==0 for v in rs),anomaly_decisions_preserved=sum(v['anomaly_decision_changes']==0 for v in rs),
            joint_detection_constraints_classifier=sum(v['detection_pass'] and v['field_pass'] and v['budget_pass'] and v['classifier_flips']==0 for v in rs),
            sources=[v['source_record'] for v in rs],reuse=rs[0]['reuse'],inference='3 paired credentials on fixed inputs; descriptive range, not a confidence interval'))
    csvwrite(REPORT/'parameter_details.csv',rows);csvwrite(REPORT/'parameter_main_table.csv',summary);write(REPORT/'parameter_main_table.json',summary)
    return rows,summary


def anomaly_tables():
    records=read(OUT/'anomaly_results.json');oldrows={(r['dataset'],r['method']):r for r in b.util.rows(b.util.INDEX)}
    detail=[];summary=[]
    for r in records:
        for scope in ('full','affected'):
            q=r[scope]
            detail.append(dict(method=r['method'],profile=r['profile'],repeat=r['repeat'],scope=scope,
                record=r['record'],model_sha256=r['model_sha256'],threshold=r['threshold'],
                normal_in_support=r['normal_in_support'],anomaly_in_support=r['anomaly_in_support'],
                before=q['metrics_before'],after=q['metrics_after'],deltas=q['deltas'],
                decision_changes=q['decision_changes'],score_delta_rmse=q['score_delta_rmse'],score_delta_mean=q['score_delta_mean'],
                score_delta_abs_p50=q['score_delta_abs_p50'],score_delta_abs_p95=q['score_delta_abs_p95'],score_delta_abs_max=q['score_delta_abs_max'],
                limitations=r['limitation']))
    for name in sorted({r['method'] for r in records if r['profile']=='current'}):
        rs=[r for r in records if r['method']==name and r['profile']=='current'];old=oldrows[('D15',name)]
        nondegrade=lambda v:all(v['full']['deltas'][k]>=0 for k in ('auroc','ap','recall')) and v['full']['deltas']['fpr']<=0
        detectors=[read(ROOT/v['record']).get('detection_validation',read(ROOT/v['record']).get('validation'))['detection_checks_pass'] for v in rs]
        summary.append(dict(dataset='D15',method=name,repeats=3,support_cycles=rs[0]['support_samples'],
            normal_in_support=rs[0]['normal_in_support'],anomaly_in_support=rs[0]['anomaly_in_support'],
            detection_pass=int(old['detection_pass']),information_bits=old['information_bits'],full_message_recovered=old['full_message_recovered'],
            side_bytes=old['side_bytes'],original_required=old['original_required'],
            fields_pass=old['field_check_pass'],budget_pass=old['budget_check_pass'],
            metrics={k:extent(r['full']['metrics_after'][k] for r in rs) for k in ('auroc','ap','fpr','recall')},
            deltas={k:extent(r['full']['deltas'][k] for r in rs) for k in ('auroc','ap','fpr','recall')},
            decision_changes=extent(r['full']['decision_changes'] for r in rs),
            score_delta_rmse=extent(r['full']['score_delta_rmse'] for r in rs),score_delta_abs_max=extent(r['full']['score_delta_abs_max'] for r in rs),
            decisions_preserved=sum(r['full']['decision_changes']==0 for r in rs),metrics_nondegraded=sum(nondegrade(r) for r in rs),
            joint_detection_and_decisions_preserved=sum(d and r['full']['decision_changes']==0 for d,r in zip(detectors,rs)),
            modified_normal_fpr_evaluable=rs[0]['normal_in_support']>0,
            limitation=rs[0]['limitation']+'; validation discrimination saturated; no population threshold guarantee',
            records=[r['record'] for r in rs]))
    csvwrite(REPORT/'anomaly_details.csv',detail);csvwrite(REPORT/'anomaly_main_table.csv',summary);write(REPORT/'anomaly_main_table.json',summary)
    return summary


def robustness_tables():
    source=read(OUT/'robustness/index.json');rows=[];summary=[]
    for e in source:
        r=read(ROOT/e['record']);p=r['positive'];v=r['validation']
        rows.append(dict(method=e['method'],value=e['parameter_value'],attack=r['attack'],level=r['level'],repeat=r['repeat'],
            source_record=e['record'],reused=e['reused'],detection_pass=v['detection_checks_pass'],
            positive_accepted=v['positive_accepted'],false_families=v['wrong_family_false_count'],negative_families=v['wrong_family_count'],
            full_message=p.get('payload_match'),ber=p.get('message_ber'),erased_bits=p.get('erased_bits'),
            paper_full_message=p.get('paper_payload_match'),
            classifier_control_accuracy=r['task_control']['accuracy'],classifier_marked_accuracy=r['task_marked']['accuracy'],
            classifier_watermark_delta_pp=100*(r['task_marked']['accuracy']-r['task_control']['accuracy']),
            class_flips=r['class_flips'],watermark_nrmse=r['watermark_nrmse'],processing_nrmse=r['processing_nrmse']))
    keys=sorted({(r['method'],r['value'],r['attack'],r['level']) for r in rows})
    for name,value,attack,level in keys:
        rs=[r for r in rows if (r['method'],r['value'],r['attack'],r['level'])==(name,value,attack,level)]
        assert len(rs)==3
        summary.append(dict(method=name,value=value,attack=attack,level=level,repeats=3,
            detection_pass=sum(v['detection_pass'] for v in rs),full_message_pass=sum(v['full_message'] for v in rs),
            ber=extent(v['ber'] for v in rs),classifier_control_accuracy=extent(v['classifier_control_accuracy'] for v in rs),
            classifier_watermark_delta_pp=extent(v['classifier_watermark_delta_pp'] for v in rs),
            class_flips=extent(v['class_flips'] for v in rs),reused=sum(v['reused'] for v in rs)))
    csvwrite(REPORT/'robustness_details.csv',rows);csvwrite(REPORT/'robustness_main_table.csv',summary);write(REPORT/'robustness_main_table.json',summary)
    return summary


def unify(parameters,anomalies,robust):
    prior=b.util.rows(b.util.INDEX);a={r['method']:r for r in anomalies};p=defaultdict(list)
    for r in parameters:p[r['method']].append(r)
    science={(r['dataset'],r['method']):r for r in b.util.rows(ROOT/'reports/rp1_evaluation_revision_v1/scientific_use_extension.csv')}
    for r in prior:
        did,name=r['dataset'],r['method']
        r['extension_scientific_metrics']=science.get((did,name))
        r['extension_parameter_conditions']=p.get(name) if did=='D15' else None
        r['extension_anomaly_condition']=a.get(name) if did=='D15' else None
        r['extension_robustness_parameters']=[v for v in robust if v['method']==name] if did=='D15' and name in ('QIM','ATBaM-adapted') else None
        r['extension_scope']='same saved inputs; parameter-specific calibration; cooler novelty model trained only on clean normal training input; no independent-data claim'
        r['extension_application_verdict']='conditional comparisons only; no registered actual-use tolerance'
    csvwrite(REPORT/'use_impact_main_table.csv',prior)
    compact=[]
    for r in prior:
        an=r['extension_anomaly_condition'];ps=r['extension_parameter_conditions']
        compact.append({**{k:r.get(k) for k in ['dataset','dataset_name','method','group','status','information_bits','coded_bits',
            'detection_pass','full_message_recovered','field_check_pass','budget_check_pass','side_bytes','original_required','support_samples',
            'primary_metric','current_affected_joint_scenarios','current_comparison_group','baseline_limitations','records']},
            'anomaly_decisions_preserved':an['decisions_preserved'] if an else None,
            'anomaly_joint_detection_and_decisions':an['joint_detection_and_decisions_preserved'] if an else None,
            'anomaly_false_positive_rate':an['metrics']['fpr'] if an else None,
            'anomaly_modified_normal_evidence':an['modified_normal_fpr_evaluable'] if an else None,
            'anomaly_limitation':an['limitation'] if an else None,
            'parameter_values':[v['value'] for v in ps] if ps else None,
            'parameter_comparison':'parameter_main_table.csv' if ps else None,
            'scientific_extension':'../rp1_evaluation_revision_v1/scientific_use_extension.csv' if r['extension_scientific_metrics'] else None,
            'actual_use_standard':None,'interpretation':'conditions tested on recorded inputs, not a universal usable/unusable label'})
    csvwrite(REPORT/'applicability_main_table.csv',compact)
    return prior


def publish():
    b.lock();details,params=parameter_tables();anomaly=anomaly_tables();robust=robustness_tables();unify(params,anomaly,robust)
    execution=[]
    for p in b.profiles():
        records=[]
        for phase,n in [('development',1),('calibration',3),('validation',3)]:
            for repeat in range(n):
                q=b.record_path(p,phase,repeat)
                records.append(dict(phase=phase,repeat=repeat,record=rel(q),sha256=sha(q)))
        execution.append(dict(method=p['method'],axis=p['axis'],value=p['value'],
            status='completed_reused' if p['status']=='reuse_existing' else 'completed_new',records=records))
    write(OUT/'execution_index.json',dict(status='complete',original_design=rel(b.DESIGN),profiles=execution,
        note='The previous design_only document stays immutable. This execution index records completed status.'))
    baseline=read(OUT/'anomaly_model/record.json');current=[r for r in read(OUT/'anomaly_results.json') if r['profile']=='current']
    lines=['# 参数权衡、冷却器异常检测与统一适用条件', '',
        '本批完成4种方法的12个参数配置比较、31种现有方法的冷却器异常检测评价，以及819行用途表的增量合并。方法/数据集规模仍为34项直接数值水印＋5项零水印、21个数据集。', '',
        '| 交付 | 实际范围 | 复用与新增 |','|---|---|---|',
        '| 参数权衡 | 12配置、36份验证成品；6个新配置 | 42份首次嵌入（开发6、校准18、验证18）；6配置复用 |',
        '| 异常检测 | 31方法×3成品＝93项现有记录；另36项参数配置视图 | 129条关联记录对应117份不同输入成品；无任务专用嵌入 |',
        '| 最小鲁棒性对照 | QIM/ATBaM×3参数×4攻击×2强度×3重复＝144条 | 48条原评价复用，96条新增评分；无攻击专用嵌入 |',
        '| 统一用途表 | 原819行全部保留；关联参数、异常检测及上一批60行科学指标扩展 | 未把参数配置、指标数量算成新增方法或数据集 |','',
        '## 1. 参数权衡', '',
        '所有曲线内输入记录、数值表示、消息和密钥保持配对。QIM/AK使用169个完整周期，ATBaM/DCT使用64个周期；两组不能直接作为相同输入条件排名。QIM同时改变预算上限与量化强度，是联合配置响应。AK为存在性检测，信息位数为0，不报告虚假的消息恢复率。', '',
        '| 方法 | 参数 | 检测通过 | 完整消息 | 实际修改单元比例 | nRMSE | 分类准确率变化(pp) | 平均冗余 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in params:
        rr=r['ranges'];pct={k:100*v for k,v in rr['modified_cell_fraction'].items()}
        lines.append(f"| {r['method']} | {r['value']} | {r['detection_pass']}/3 | {str(r['full_message_pass'])+'/3' if r['full_message_pass'] is not None else '不适用'} | {range_text(pct)}% | {range_text(rr['nrmse'])} | {range_text(rr['classifier_accuracy_delta_pp'])} | {range_text(rr['redundancy_mean'])} |")
    lines += ['', '冗余单位分列：QIM为每编码位参与的数值单元（64信息位→240编码位）；ATBaM为每信息位的选中单元投票；DCT为每信息位的非空变换组。AK仅报告密钥检查数。不同单位不横向相加。DCT旧诊断中的“每位投票”实际上计入单元数，本表另算独立变换组数，避免夸大冗余。消息长度固定为64位，本轮不是可变消息长度容量实验。', '',
        '[逐成品指标](parameter_details.csv) · [12配置主表](parameter_main_table.csv) · [参数曲线](parameter_curves.png)', '',
        '三个具体发现：①QIM上限2/5均保持分类准确率，上限10下降3.55–5.92个百分点；本批攻击点未观察到提高上限带来的额外检测或完整恢复收益。②AK间隔从1增至4，修改单元比例从约12.5%降至3%，检测和分类决策均保持。③DCT平均分组大小8/16/32的完整恢复分别为0/3、3/3、2/3，增加分组冗余不保证改善完整恢复。', '',
        'ATBaM间隔2虽然完整消息恢复3/3，共同检测检查只有2/3：第2号成品的59组错误凭据中出现1组误接受，条件误接受率单侧上界为7.79%，超过协议5%目标。间隔4共同评分为3/3，但原文默认填值评分为2/3；两种评分结果均在主表中保留，不能仅根据正例恢复判断核验有效。', '',
        '间隔增大并不保证检测率单调下降；分组变大也不保证完整消息恢复。本批保留相反结果和失败配置，不使用验证数据重新选参数。3次结果是同一输入上的凭据重复，不视为3个独立数据集，也不作为总体成功率置信区间。', '',
        '## 2. 异常检测任务', '',
        '任务为冷却器异常检测：100为正常，3/20为异常，不解释为整机健康。仅以训练划分437个正常周期拟合240维标准化参数并建立近邻参考；分数为20个最近正常周期的平均欧氏距离除以√240。参数预先固定，无验证集选型。开发集55个正常周期的95%分位数（higher）冻结阈值，严格大于阈值时报警。', '',
        f"阈值为 **{baseline['threshold']:.12g}**。评分同一份原始输入、按嵌入范围表示后的无水印对照和水印输入，分开报告表示变化、水印增量与总变化。", '',
        '| 原始输入划分 | 正常/异常 | AUROC | AP | 误报率 | 召回率 |','|---|---:|---:|---:|---:|---:|']
    for r in baseline['baselines']:lines.append(f"| {r['phase']} | {r['normal']}/{r['anomaly']} | {r['auroc']:.4f} | {r['ap']:.4f} | {100*r['fpr']:.2f}% | {100*r['recall']:.2f}% |")
    lines += ['', '其中检测校准划分仅作为任务质量诊断，未用于拟合异常模型或其阈值；该划分5/31个正常周期误报（16.13%），验证划分0/54。因此开发集分位数不是跨配置5%误报保证。当前验证集分离明显，AUROC/AP饱和会掩盖阈值决策变化，需保留分数分布和误报变化。', '',
        '| 当前配置 | 检测通过 | AUROC/AP | 误报率 | 决策改变数 | 分数变化RMSE | 修改范围包含正常样本 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in anomaly:
        lines.append(f"| {r['method']} | {r['detection_pass']}/3 | {range_text(r['metrics']['auroc'])}/{range_text(r['metrics']['ap'])} | {range_text({k:100*v for k,v in r['metrics']['fpr'].items()})}% | {range_text(r['decision_changes'])} | {range_text(r['score_delta_rmse'])} | {'是' if r['modified_normal_fpr_evaluable'] else '否'} |")
    lines += ['', '**反例：Ontology-guided的AUROC/AP保持1，但三份成品新增14、16、13个正常样本误报（25.93%、29.63%、24.07%），召回仍为1。** 这支持“排序保持不代表固定阈值用途保持”，但不能据此将该方法在所有用途判为不可用。', '',
        '其余30项当前配置的验证决策保持；其中12项只修改64个异常周期，对正常样本无修改，不能提供修改正常样本后的误报证据。对这些方法，受影响范围AUROC/AP/FPR为不适用，完整验证集指标仍单独报告；所有现有方法均保留其原检测成功或失败状态。', '',
        '[原始模型质量表](anomaly_clean_baseline.csv) · [31方法主表](anomaly_main_table.csv) · [全范围/受影响范围明细](anomaly_details.csv) · [分数变化图](anomaly_scores.png)', '',
        '## 3. 水印强度与鲁棒性并列评价', '',
        '仅Hydraulic，删除/更新/替换/置零分别使用30%、70%。删除和替换按完整60秒周期；更新/置零按数值单元。复用既有掩码、同字段训练值、开发集替换周期及公开ID规则；沿用未攻击时冻结的阈值，负例仍按原方法协议检查。结果包括完整消息、检测检查和处理后无水印任务对照。', '',
        '| 方法 | 参数 | 8项攻击配置中检测3/3 | 完整消息3/3 |','|---|---:|---:|---:|']
    for name in ('QIM','ATBaM-adapted'):
        for value in sorted({r['value'] for r in robust if r['method']==name}):
            rs=[r for r in robust if r['method']==name and r['value']==value]
            lines.append(f"| {name} | {value} | {sum(r['detection_pass']==3 for r in rs)}/8 | {sum(r['full_message_pass']==3 for r in rs)}/8 |")
    lines += ['', 'ATBaM间隔从1增至4将修改比例降至约四分之一，但8项攻击配置中三次均完整恢复的配置从5项降至2项。这是本批实际观察到的“修改密度—攻击后消息恢复”权衡；检测检查与完整消息恢复需分列。', '',
        'QIM三个强度均未通过删除后的检测，当前接收端按接收数组长度生成位置映射，删除会改变映射；增大强度未修复这一结构问题。更新/置零后的无水印对照分类准确率已降至31.95%（169周期），因此检测仍通过和水印额外损失为0均不能解释为数据仍满足分类用途。其他攻击下的检测结果也需结合完整消息和任务变化理解。', '',
        '[48行攻击配置表](robustness_main_table.csv) · [144条评分来源](robustness_details.csv) · [鲁棒性与任务曲线](robustness_curves.png)', '',
        '## 4. 统一适用条件', '',
        '[819行完整用途表](use_impact_main_table.csv)保留原字段，并关联本轮结果；[819行精简适用条件表](applicability_main_table.csv)列出检测、消息量、辅助信息、输入范围、异常检测条件及参数证据。没有实际用途容差时，不新增普遍“可用/不可用”结论。精确决策保持与指标不下降仅是明确命名的可选对照条件。', '',
        '本轮参数结论限于4方法、一个数据集和既定参数点；异常检测限于固定近邻模型、同一试验台和当前划分。训练数据用途、跨设备/新输入泛化、其他消息长度、未测攻击强度均未由本轮自动验证。零水印不新增鲁棒性评价。', '',
        '## 复核与运行', '',
        '默认DCT与旧实现逐元素一致；嵌入间隔检查选点包含关系，分组参数检查组数与删除后接收端辅助信息。最终核验另行检查全部成品哈希、校准阈值来源、固定输入和凭据、指标独立计算及旧819行字段保持。', '',
        '首次运行有两项工程错误：AK能力字段中的set无法序列化、环境缺少sklearn。已登记[执行修订](../../configs/rp1/parameter_anomaly_v1/execution_amendments.json)：恢复两份已保存AK开发成品并逐选点核对，没有再次嵌入；AUROC/AP按含平票的数学定义实现。实验参数、划分和阈值规则不变。', '',
        '入口：`scripts/rp1/parameter_anomaly_v1.py`（prepare/parameters/baseline/anomaly），`parameter_robustness_v1.py`，`report_parameter_anomaly_v1.py`，`verify_parameter_anomaly_v1.py`。', '',
        '旧最小设计文档保持原记录；实际执行状态与全部84条开发/校准/验证来源见[执行索引](../../results/rp1_parameter_anomaly_v1/execution_index.json)。复核结果见[verification.json](../../results/rp1_parameter_anomaly_v1/verification.json)，包含运行环境与不重新嵌入的验证范围。', '',
        '## Material Passport', '',
        '类型：本地数值实验执行与描述性验证。依据：冻结协议、原始成品、参数配置、模型与逐记录评分；无外部模型上传、无新增人工判断或专业领域容差。实验已执行；复核范围和运行环境见verification.json，不能据此声称总体适用性认证。','']
    REPORT.mkdir(parents=True,exist_ok=True);(REPORT/'report.md').write_text('\n'.join(lines))
    write(OUT/'publication_receipt.json',dict(parameter_profiles=12,parameter_validation_records=36,new_embeddings=42,
        current_anomaly_records=93,parameter_anomaly_records=36,unique_anomaly_candidate_inputs=117,
        robust_records=144,robust_reused=48,robust_new=96,unified_rows=819,
        current_decision_changes=sum(r['full']['decision_changes'] for r in current),
        tables={rel(p):sha(p) for p in REPORT.glob('*.csv')}))
    print('PUBLISHED',REPORT,flush=True)


if __name__=='__main__':publish()
