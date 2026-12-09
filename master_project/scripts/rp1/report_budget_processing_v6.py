"""Verify and summarize E1/E2; all OISST deltas use matched saved task channels."""
from pathlib import Path
import sys,json,csv,hashlib
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import budget_processing_v6 as b
from scripts.rp1.numerical_methods_v2 import read,write,sha,clean
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
from watermark.benchmark.runner import detect_case
OUT=b.OUT;REPORT=ROOT/'reports/rp1_budget_processing_v6'
def csvout(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (REPORT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in clean(r).items()})
def equal(a,c):
    if isinstance(a,dict):
        assert set(a)==set(c),(set(a),set(c))
        for k in a:equal(a[k],c[k])
    elif isinstance(a,list):
        assert len(a)==len(c)
        for x,y in zip(a,c):equal(x,y)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):assert np.isclose(a,c,rtol=1e-10,atol=1e-12),(a,c)
    else:assert a==c,(a,c)
def scalars(d,prefix=''):
    out={}
    for k,v in d.items():
        kk=prefix+k
        if isinstance(v,dict):out.update(scalars(v,kk+'.'))
        elif isinstance(v,(int,float)) and not isinstance(v,bool):out[kk]=v
    return out
def comparison(did,ref,pred):
    if did=='D04':
        from scripts.rp1.prepare_legacy_grids_v4 import event_metrics
        rr=event_metrics(ref,pred)
        rr['mhw_membership_changed_cell_days']=int(np.count_nonzero(ref[...,0]!=pred[...,0]))
        rr['mhw_category_changed_cell_days']=int(np.count_nonzero(ref[...,1]!=pred[...,1]))
        rr['heat_stress_changed_cell_days']=int(np.count_nonzero(ref[...,3]!=pred[...,3]))
        return rr
    diff=pred-ref
    result=dict(changed_output_values=int(np.count_nonzero(diff)),output_values=diff.size,
       output_rmse=float(np.sqrt(np.mean(diff**2))),output_mae=float(np.mean(abs(diff))),
       output_abs_q50=float(np.quantile(abs(diff),.5)),output_abs_q95=float(np.quantile(abs(diff),.95)),
       output_abs_q99=float(np.quantile(abs(diff),.99)),output_abs_max=float(abs(diff).max()))
    if did in ('D01','D15'):
        x=pred>=.5 if did=='D01' else pred;y=ref>=.5 if did=='D01' else ref
        result['changed_labels']=int(np.count_nonzero(x!=y))
    return result
def primary(did,tm,cm,paired):
    if did=='D04':return paired['mhw_membership_changed_fraction']*100
    if did in ('D01','D15'):return (tm['accuracy']-cm['accuracy'])*100
    return (tm['rmse_K']-cm['rmse_K'])/abs(cm['rmse_K'])*100
def core_meta(r):
    v=r.get('detection_validation')
    return dict(detection_pass=None if v is None else v['detection_checks_pass'],positive_score=r.get('positive',{}).get('score'),
        threshold=v['threshold'] if v else r.get('original_detection_validation',{}).get('threshold'),
        message_ber=r.get('positive',{}).get('message_ber'),payload_match=r.get('positive',{}).get('payload_match'),
        false_families=v['false_families'] if v else None,conditional_rate_upper=v['conditional_rate_upper'] if v else None,
        information_bits=r['information_bits'],side_bytes=r['side_bytes'],original_required=r['original_required'],
        field_constraints_pass=r['field_constraints_pass'],parameters=r['method_parameters'],identity=r['method_capability']['identity'],
        pipeline_seconds=r.get('seconds'))
def budget_records():
    rows=[];long=[];checked=set()
    for d in b.DS:
        for m in b.METHODS:
            base=b.readnp(b.baseline(d,m,'validation')/'controls.npz')['represented_prediction']
            bm=read(b.baseline(d,m,'validation')/'record.json')['represented_task']
            for cap in (2,5,10):
                reused=cap==10 or m=='HGW'
                for repeat in range(3):
                    path=b.source(d,m)[2]['validation',repeat] if reused else OUT/'budget'/d/m/f'cap{cap}'/'validation'/f'r{repeat}'/'record.json'
                    r=b.verify_record(path);pred=b.readnp(path.parent/'prediction.npz')['prediction']
                    comp=comparison(d,base,pred)
                    row=dict(dataset=d,method=m,budget_cap=cap,repeat=repeat,reused=reused,effective_cap=10 if m in ('HGW','WATERMILL') else cap,executed_duplicate=(m=='WATERMILL' and cap!=10),record_path=b.rel(path),
                        **core_meta(r),budget_pass=r['budget_pass'],nrmse=r['watermark_normalized_rmse'],max_tick_change=r['max_tick_change'],
                        task_metrics=r['task_metrics'],represented_task_metrics=bm,paired_outputs=comp,
                        primary_change=primary(d,r['task_metrics'],bm,comp),primary_unit='relative_RMSE_pct' if d=='D18' else 'pp',
                        primary_definition='paired MHW membership change' if d=='D04' else 'marked minus represented task primary metric')
                    rows.append(row)
                    for metric,value in scalars(r['task_metrics']).items():
                        cv=scalars(bm).get(metric)
                        long.append(dict(experiment='budget',dataset=d,method=m,setting=f'cap{cap}',repeat=repeat,metric=metric,
                            marked=value,processed_control=None,represented_control=cv,marked_minus_control=None if cv is None else value-cv,
                            note='differences of original-reference diagnostics; direct channel comparisons in paired_outputs',record_path=b.rel(path)))
                    if path not in checked:
                        v=r['detection_validation'];cal=[read(ROOT/p) for p in r['calibration_records']]
                        equal(v['threshold'],freeze_threshold(cal));equal(v,summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],v['threshold']))
                        if not reused:
                            assert len(r['null_trials'])==398
                            assert r['configuration_sha256']==sha(b.CONFIG) and r['budget_cap']==cap
                        checked.add(path)
    return rows,long
def processing_records():
    rows=[];long=[]
    for d,m in b.PAIRS:
        for op in ['q2','q4']+(['keep75','keep50'] if d!='D04' else []):
            for repeat in range(3):
                path=OUT/'processing'/d/m/op/f'r{repeat}'/'record.json';r=b.verify_record(path)
                assert r['configuration_sha256']==sha(b.CONFIG)
                arrays=b.readnp(path.parent/'prediction.npz')
                mark,proc,rep=[arrays[k] for k in ('marked_prediction','processed_control_prediction','represented_control_prediction')]
                added=comparison(d,proc,mark);processing=comparison(d,rep,proc);total=comparison(d,rep,mark)
                if r['detection_validation']:
                    v=r['detection_validation']
                    equal(v['threshold'],r['original_detection_validation']['threshold'])
                    equal(v,summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],v['threshold']))
                    assert len(r['null_trials'])==398
                else:assert r['detection_status']=='unsupported_compact_subset' and op.startswith('keep')
                row=dict(dataset=d,method=m,operation=op,repeat=repeat,record_path=b.rel(path),**core_meta(r),
                    detection_status=r['detection_status'],original_detection_pass=r['original_detection_validation']['detection_checks_pass'],
                    retained_fraction=r['retained_fraction'],retained_samples=r['retained_samples'],
                    processed_control_field_constraints_pass=r['processed_control_field_constraints_pass'],
                    processed_nrmse=r['processing_control_normalized_rmse'],added_nrmse=r['watermark_vs_processed_control_normalized_rmse'],
                    task_metrics=r['task_metrics'],processed_control_task_metrics=r['processed_control_task_metrics'],
                    represented_control_task_metrics=r['represented_control_task_metrics'],
                    added_outputs=added,processing_outputs=processing,total_outputs=total,
                    added_primary_change=primary(d,r['task_metrics'],r['processed_control_task_metrics'],added),
                    processing_primary_change=primary(d,r['processed_control_task_metrics'],r['represented_control_task_metrics'],processing),
                    total_primary_change=primary(d,r['task_metrics'],r['represented_control_task_metrics'],total),
                    primary_unit='pp',detector_limitation=r.get('detector_limitation'),receiver_boundary=r.get('receiver_boundary'))
                rows.append(row)
                mm,cm,bm=map(scalars,[r['task_metrics'],r['processed_control_task_metrics'],r['represented_control_task_metrics']])
                for metric,value in mm.items():
                    cv=cm.get(metric);rv=bm.get(metric)
                    long.append(dict(experiment='processing',dataset=d,method=m,setting=op,repeat=repeat,metric=metric,
                        marked=value,processed_control=cv,represented_control=rv,marked_minus_control=None if cv is None else value-cv,
                        processing_minus_represented=None if cv is None or rv is None else cv-rv,
                        note='same retained targets; OISST direct pairwise channels separately retained',record_path=b.rel(path)))
    return rows,long
def aggregate(rows,setting,variables):
    groups=[]
    keys=sorted({(r['dataset'],r['method'],r[setting]) for r in rows})
    for d,m,s in keys:
        rs=[r for r in rows if (r['dataset'],r['method'],r[setting])==(d,m,s)]
        row=dict(dataset=d,method=m,**{setting:s},records=len(rs),detection_pass=sum(r['detection_pass'] is True for r in rs),
            detector_evaluable=sum(r['detection_pass'] is not None for r in rs),field_pass=sum(r['field_constraints_pass'] for r in rs),
            information_bits=rs[0]['information_bits'],original_required=rs[0]['original_required'],
            side_bytes_min=min(r['side_bytes'] for r in rs),side_bytes_max=max(r['side_bytes'] for r in rs),
            record_paths=[r['record_path'] for r in rs])
        for k in variables:
            vals=[r[k] for r in rs]
            row.update({k+'_min':min(vals),k+'_median':float(np.median(vals)),k+'_max':max(vals)})
        if setting=='budget_cap':row.update(reused=rs[0]['reused'],effective_cap=rs[0]['effective_cap'],executed_duplicate=rs[0]['executed_duplicate'],budget_pass=sum(r['budget_pass'] for r in rs))
        groups.append(row)
    return groups
def fmt(v):return f'{v:.5g}'
def rng(r,k):return fmt(r[k+'_min'])+' ～ '+fmt(r[k+'_max'])
def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    cfg=b.lock();budget,long1=budget_records();proc,long2=processing_records()
    assert len(budget)==108 and len(proc)==60
    stages=list((OUT/'budget').glob('*/*/cap*/*/r*/record.json'));assert len(stages)==112
    for p in stages:
        r=b.verify_record(p);assert r['configuration_sha256']==sha(b.CONFIG)
        if r['phase']=='calibration':assert len(r['null_trials'])==198
    bs=aggregate(budget,'budget_cap',['nrmse','primary_change','max_tick_change','pipeline_seconds'])
    ps=aggregate(proc,'operation',['processed_nrmse','added_nrmse','added_primary_change','processing_primary_change','total_primary_change','retained_fraction'])
    summary=dict(registered_budget_settings=36,new_executed_budget_settings=16,new_effective_budget_settings=8,total_effective_budget_settings=20,original_cap10_reused=12,
       inactive_HGW_lower_cap_settings_reused=8,new_budget_stage_records=112,new_budget_validation_records=48,new_effective_budget_validation_records=24,watermill_duplicate_validation_records=24,watermill_duplicate_stage_records=56,
       source_identity_replayed_stage_records=91,processed_saved_validation_records=60,
       processing_detection_evaluable=sum(r['detection_pass'] is not None for r in proc),
       processing_detection_pass=sum(r['detection_pass'] is True for r in proc),
       processing_native_subset_unsupported=sum(r['detection_pass'] is None for r in proc),
       new_processing_embeddings=0,new_training_runs=0,
       precision_detection_pass=sum(r['detection_pass'] is True for r in proc if r['operation'].startswith('q')),
       subset_detection_pass=sum(r['detection_pass'] is True for r in proc if r['operation'].startswith('keep')),
       existing_source_files_rehashed=len(cfg['source_files']),
       budget_validation_rows_with_reuse=108,distinct_budget_validation_artifacts=len({r['record_path'] for r in budget}),effective_budget_validation_artifacts=60,
       note='E1/E2 supplement existing24-method20-dataset panel; no extra method or dataset; reuse and unsupported are separate')
    for name,rows in [('budget_records',budget),('processing_records',proc),('budget_main_table',bs),('processing_main_table',ps),('task_metrics',long1+long2)]:
        write(REPORT/(name+'.json'),rows);csvout(name+'.csv',rows)
    write(REPORT/'summary.json',summary)
    lines=['# 预算权衡与实际数据处理验证 v6','',
       '本批完成已登记的 E1、E2：预算扫描覆盖4个数据集×3种方法×3档上限；处理验证覆盖6个代表组合。结果描述当前实现、固定任务和已保存数据，不赋予通用“科学可用”标签。','',
       '## 执行规模与协议','',
       '- 36个预算配置：12个原10刻度配置精确复核后复用；HGW另8个低预算配置与原成品逐份相同，去重；实际执行16个低预算配置的开发、3次校准、3次验证，共112份新阶段记录，其中48份正式验证。事后完整对账发现WATERMILL的8个低预算配置与原成品、侧信息、预测及全部检测结果相同：保留56份冗余阶段记录（含24份验证），但不作为新增有效证据。最终是20个有效预算配置，其中新增8个QIM配置、24份有效新增验证。',
       '- 处理实验复用18份原成品，完成36份精度处理和24份完整记录/窗口保留，共60份处理记录；未重新嵌入。48份能够调用原检测器；12份因原接口索引不支持紧凑子集而明确登记限制，未伪造检测分数。',
       '- 保持原量化单位、数据划分、模型、消息和密钥派生。每个新预算配置单独校准；处理实验保持原阈值。校准99组、验证199组条件负例；这不是总体误报率或同时置信保证。',
       '- 初始身份检查覆盖13个来源组合的91份阶段成品，逐份重建候选、侧信息、方法参数并核对891个源文件。重放只是复用审计，不计为新增独立实验。',
       '- QIM/WATERMILL/HGW均为64信息位消息核验，但具体侧信息与索引依赖不同；本表保留比较条件。保留50%/75%完整记录仅使用一个预登记、方法间共享的确定性子集；重复对应原嵌入，不等于多次随机删行。','',
       '## 预算主表','',
       'nRMSE相对同表示未水印输入，按训练SD归一化。D01/D15主指标是分类准确率变化（百分点）；D04为直接配对MHW成员变化比例（百分点）；D18为相对原对照RMSE的变化百分比。负误差变化不解释为真实性能提升。HGW与WATERMILL的三档成品相同，不是三个独立有效参数点。执行后才识别WATERMILL重复属于本批去重不充分，不能隐藏这部分计算开销。','',
       '| 数据 | 方法 | 上限 | 检测 | 字段/预算 | nRMSE中位数 | 主指标变化范围 | 执行状态 |','|---|---|---:|---:|---|---:|---|---|']
    for r in bs:lines.append(f'| {r["dataset"]} | {r["method"]} | {r["budget_cap"]} | {r["detection_pass"]}/3 | {r["field_pass"]}/3；{r["budget_pass"]}/3 | {fmt(r["nrmse_median"])} | {rng(r,"primary_change")} | {"复用" if r["reused"] else ("已执行/重复" if r["executed_duplicate"] else "新增有效")} |')
    lines+=['','## 处理前后主表','','q2/q4是保存精度降至原单位的2/4倍。keep75/keep50按原身份保留完整记录/窗口及原顺序，不补齐缺失值。任务对照在相同保留目标上评分；删除的记录没有预测，不把覆盖率损失伪装成准确率损失。','',
       '“处理影响”比较处理后的未水印输出与未处理对照；“水印新增影响”比较处理后的水印输出与处理后的未水印输出。对于OISST，这两项直接对比事件成员，不采用两个原参考误差率相减；两者不必可加。完整MHW类别、DHW、热应激和输出变化分布见机器可读表。','',
       '| 数据 | 方法 | 操作 | 检测通过/可评 | 任务处理影响范围 pp | 水印新增任务影响范围 pp | 保留比例 |','|---|---|---|---:|---|---|---:|']
    for r in ps:lines.append(f'| {r["dataset"]} | {r["method"]} | {r["operation"]} | '+(f'{r["detection_pass"]}/{r["detector_evaluable"]}' if r['detector_evaluable'] else '不支持（3条）')+f' | {rng(r,"processing_primary_change")} | {rng(r,"added_primary_change")} | {fmt(r["retained_fraction_median"])} |')
    lines+=['','## 本批发现与下一步','',
       '- Hydraulic/QIM：原10刻度准确率降低3.55—5.92个百分点；降为2或5刻度后，三次检测均通过、准确率均为100%。这给出了可供独立确认的候选区间；尚未证明换数据或换模型也成立。',
       '- OISST/QIM：三档均检测3/3通过；MHW成员变化从10刻度的1.636%—1.654%降到2刻度的0.389%—0.440%。降低预算减少但未消除事件变化，没有把它判为科学可用。',
       '- ERA5/QIM：数值扰动随预算增加，但RMSE变化不是严格单调；5刻度包含正负变化，不能从三次结果挑出一次误差降低声称水印提高预测性能。',
       '- 精度处理：QIM在D01/D04/D15以及Dataset-DWT在D15的2q/4q处理均检测通过；D01/WATERMILL和D04/HGW均失败。精度兼容性与原成品检测成功是不同证据。',
       '- 记录保留：D01/D15的QIM共12次原接收端检测全部失败；WATERMILL和Dataset-DWT另12次为当前接口不支持。后者不能与实际检测失败混成同一通过率分母。',
       '- OISST单独降低未水印输入精度至2q/4q，MHW成员已经分别改变0.211%和0.404%；这是处理本身的损失。HGW在4q处理后的MHW新增变化为0，但检测失败，说明任务变化小不能替代检测证据。',
       '- 反例保留：HGW未经额外处理时MHW成员不变，但一个重复仍改变一个MHW类别和一个热应激单元，DHW也有非零变化；不能把主表零变化写成所有科学结果完全保持。',
       '- 最小后续批次：冻结Hydraulic/QIM的2刻度候选及5个新密钥/消息重复；将新增成品同时做已测q2/q4处理，填补“低预算与精度处理能否同时满足”的组合缺口。复用本批干净对照；不重跑24×20全矩阵。接收端重同步若开发，必须作为新接口版本单列。',
       '- 本批E2仅处理原10刻度成品；没有测试2刻度QIM的处理鲁棒性。上述交互缺口明确保留，避免从两张表拼接未验证结论。',
       '','## 方法边界与失败解释','',
       '- QIM：使用原检测核心直接读入删行后的紧凑数组。核心按当前数组长度重建置乱与标量抖动索引，不提供原记录身份重同步。删行结果只代表当前接收端，不是QIM算法家族不可支持删除的证明。',
       '- WATERMILL：侧信息中的成对位置引用原布局。当前接收端在紧凑子集上索引越界；6份保留实验均列为“不支持”。没有更改侧信息或填回原数值。',
       '- Dataset-DWT：当前已登记时间块引用原完整窗口布局。6份保留实验出现同类接口限制；没有拼接缺失时间或重嵌入。',
       '- 精度操作后不再执行原预算/边界投影，否则会把实际处理修复成另一个操作。原预算仅用于E1嵌入；E2分别登记处理后字段检查和相对处理对照的变化。',
       '- HGW与WATERMILL当前编码修改量很小，放宽全局预算不会自动提高检测或改变任务。WATERMILL已保存的成对位位置为低有效位，三档预算的整个处理链一致。本次证明的是这些已测配置的预算不活跃，不是完成两种方法自身全部参数扫描。',
       '- 3次嵌入重复、一个保留子集和两个量化档位只支持已测条件。预算曲线可产生候选配置；如果据此选择配置，仍需事先冻结结论后独立确认，不在同批验证上宣称最优。',
       '- 本批没有新增训练、数据集或方法；未顺带开展D16边界修正、神经多初始化、容量扫描或剩余方法身份补齐。','',
       '## 文件与复算','',
       '- [预算逐次数据](budget_records.csv) · [预算主表](budget_main_table.csv)',
       '- [处理逐次数据](processing_records.csv) · [处理主表](processing_main_table.csv)',
       '- [全部任务标量](task_metrics.csv) · [规模](summary.json)',
       '- [协议](../../configs/rp1/budget_processing_v6/protocol.json) · [来源身份核查](../../results/rp1_budget_processing_v6/source_identity_audit.json)',
       '- [WATERMILL重复对账](../../results/rp1_budget_processing_v6/watermill_duplicate_audit.json)',
       '- [独立复核](verification.json) · [预算图](budget_curves.png) · [处理对照图](processing_comparison.png)','',
       '运行：先执行 scripts/rp1/budget_processing_v6.py prepare，再 run --workers 12；已完成记录按哈希复用。汇总入口 scripts/rp1/report_budget_processing_v6.py；图表入口 scripts/rp1/plot_budget_processing_v6.py。使用项目.venv运行实验/汇总；绘图使用现有faiss_env中的matplotlib，不改动冻结依赖。']
    (REPORT/'report.md').write_text('\n'.join(lines)+'\n')
    write(REPORT/'reconciliation.json',dict(status='pass',stage_records_checked=len(stages),budget_rows=108,processing_rows=60,
      source_files_rehashed=len(cfg['source_files']),thresholds_and_conditional_diagnostics_recomputed=True,
      outputs_same_scoring_positions=True,task_metric_rows=len(long1)+len(long2)))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
