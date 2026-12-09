"""Build provenance-preserving formal tables, never pool unlike protocols."""
import csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_comparison_v9 as r
from scripts.rp1 import zero_evaluation_v1 as z
OUT=ROOT/'reports/rp1_literature_comparison_v9'

def csvwrite(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for x in rows for k in x))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def main():
    r.check_frozen();OUT.mkdir(parents=True,exist_ok=True)
    controls={d:r.read(r.OUT/'controls'/d/'validation'/'record.json') for d in r.DATASETS}
    names={d:r.old.load(d)[1].get('name',r.old.load(d)[1].get('dataset_name',d)) for d in r.DATASETS}
    names.update(D14='UCI HAR',D15='Hydraulic',D16='Appliances',D19='CAMELS-US')
    rows=[];combos=[];tasks=[];development=[]
    for method,datasets in r.PANEL.items():
        for did in datasets:
            folder=r.OUT/'execution'/did/method
            baseline=controls[did];records=[]
            for repeat in range(3):
                path=folder/'validation'/f'r{repeat}'/'record.json';rec=r.read(path);v=rec['validation']
                reused=folder.is_symlink();source=path.resolve().relative_to(ROOT)
                row=dict(dataset=did,dataset_name=names[did],method=method,repeat=repeat,
                  status='evaluated_including_failures',source=str(source),reused=reused,
                  timing_comparable=not (did=='D20' and method=='SensorStream' and repeat==0),
                  timing_caveat='wall time includes deliberate scheduler pause; exclude from algorithm-time comparison' if did=='D20' and method=='SensorStream' and repeat==0 else 'wall-clock measured with parallel execution; excludes prior training',
                  protocol='literature-adaptation-v8' if reused else 'literature-comparison-v9',
                  protocol_sha256=rec['protocol_sha256'],detection_group=rec['null_kind'],
                  detector_information='fixed original-derived beta + key + candidate' if method=='ECGMetadata' else ('public candidate identifier' if method=='SelfID' else 'key + public representation'),
                  information_bits=rec['information_bits'],threshold=v['threshold'],score=rec['positive']['score'],
                  positive_accepted=v['positive_accepted'],detection_pass=v['detection_checks_pass'],
                  unmarked_score=rec['unmarked']['score'],other_data_score=rec['other_data']['score'],
                  unmarked_accepted=v['unmarked_accepted'],other_data_accepted=v['other_data_accepted'],
                  failure_reasons=[label for condition,label in [(not v['positive_accepted'],'positive_rejected'),(v['unmarked_accepted'],'unmarked_accepted'),(v['other_data_accepted'],'other_data_accepted'),(v['conditional_upper95']>.05,'conditional_false_upper_exceeds_5percent'),(not rec['budget_pass'],'budget_failed'),(not rec['field_constraints_pass'],'field_constraints_failed')] if condition],
                  payload_recovered=rec['positive']['payload_match'],message_ber=rec['positive']['message_ber'],
                  null_families=v['families'],false_families=v['false_families'],conditional_upper95=v['conditional_upper95'],
                  budget_pass=rec['budget_pass'],field_constraints_pass=rec['field_constraints_pass'],
                  normalized_rmse=rec['watermark_normalized_rmse'],changed_cells=rec['changed_cells'],
                  support_samples=rec['support_samples'],support_cells=rec['support_cells'],
                  affected_score_samples=rec['affected_scored_samples'],total_score_samples=rec['total_scored_samples'],
                  affected_prediction_change_rmse=None if did=='D04' else rec['affected_prediction_change_rmse'],
                  original_task=baseline['original_metrics'],represented_task=baseline['represented_metrics'],
                  task_metrics=rec['task_metrics'],task_constraints=rec['task_constraints'],
                  auxiliary_bytes=rec['side_bytes'],total_pipeline_seconds=rec['seconds'],embed_seconds=rec['embed_seconds'],
                  three_inputs_detection_seconds=rec['detection_three_inputs_seconds'],task_seconds=rec['task_seconds'],
                  judgment='conditional detection and descriptive task changes; no invented use tolerance',
                  boundary='ECG fixed-beta wrong-key diagnostic; not complete valid-credential FPR' if method=='ECGMetadata' else 'no population or simultaneous false-rate guarantee')
                rows.append(row);records.append(row)
                for metric,val in rec['task_metrics'].items():
                    before=baseline['represented_metrics'].get(metric);orig=baseline['original_metrics'].get(metric)
                    if all(isinstance(x,(float,int)) and not isinstance(x,bool) for x in (val,before,orig)):
                        tasks.append(dict(dataset=did,method=method,repeat=repeat,metric=metric,
                            original=orig,represented=before,watermarked=val,delta_vs_represented=val-before,delta_vs_original=val-orig,
                            source=str(source),scope='entire fixed validation task; see affected-score support separately'))
            dev=r.read(folder/'development/r0/record.json')
            if method=='MomentCorr':
                development.append(dict(dataset=did,method=method,stage='development_only',
                    pre_projection_min_correlation=dev['diagnostics'].get('pre_projection_min_correlation'),
                    post_projection_min_correlation=dev['positive']['score'],
                    changed_by_projection=dev['projection_changed_cells'],support_cells=dev['support_cells'],
                    parameter_changes=0,interpretation='finite search and frozen budget; failure retained, no validation tuning'))
            combos.append(dict(dataset=did,dataset_name=names[did],method=method,status='complete',
                protocol=records[0]['protocol'],comparison_group=records[0]['detection_group'],
                validation_records=3,detection_pass=sum(x['detection_pass'] for x in records),
                payload_recovered=sum(x['payload_recovered'] is True for x in records) if method!='MomentCorr' else None,
                field_constraints_pass=sum(x['field_constraints_pass'] for x in records),budget_pass=sum(x['budget_pass'] for x in records),
                information_bits=records[0]['information_bits'],original_required=method=='ECGMetadata',
                support_samples=records[0]['support_samples'],support_cells=records[0]['support_cells'],
                watermark_normalized_rmse=[x['normalized_rmse'] for x in records],
                side_bytes=[x['auxiliary_bytes'] for x in records],pipeline_seconds=[x['total_pipeline_seconds'] for x in records],
                time_semantics='full per-artifact wall time including null trials and IO; see timing_excluded_repeats; reused records retain original measured times',
                timing_excluded_repeats=[x['repeat'] for x in records if not x['timing_comparable']],
                task_metrics=[x['task_metrics'] for x in records],original_task=baseline['original_metrics'],represented_task=baseline['represented_metrics'],
                task_constraints=[x['task_constraints'] for x in records],records_paths=[x['source'] for x in records],
                detection_condition=records[0]['boundary'],reused=records[0]['reused']))
    compatibility=[]
    for method in r.PANEL:
        for did in r.DATASETS:
            compatible=did in r.PANEL[method]
            reason='' if compatible else ('ECG-specific Fourier/statistics profile requires complete ECG records; no cross-domain relabeling' if method=='ECGMetadata' else 'no registered temporal sequence or fewer than required10 extrema history; do not treat table row order or spatial index as time')
            compatibility.append(dict(dataset=did,dataset_name=names[did],method=method,status='complete' if compatible else 'incompatible',reason=reason))
    with (ROOT/'reports/rp1_scope_literature_v2/retained_v5_main_table.csv').open(encoding='utf-8-sig') as f: historical=list(csv.DictReader(f))
    for row in historical:
        row['formal_view_source']='historical_retained21';row['comparison_warning']='historical support/null protocol retained; not a pooled common-protocol ranking'
    new={ (x['dataset'],x['method']):x for x in combos }
    merged=historical+[dict(new.get((c['dataset'],c['method']),c),formal_view_source='four_adaptations_v8_v9',comparison_warning='32/16/0bit and original-statistic conditions differ; consult grouped table') for c in compatibility]
    assert len(merged)==500 and len({(x['dataset'],x['method']) for x in merged})==500
    csvwrite(OUT/'formal_main_table.csv',merged);csvwrite(OUT/'four_method_combinations.csv',combos)
    csvwrite(OUT/'validation_records.csv',rows);csvwrite(OUT/'task_metric_changes.csv',tasks)
    csvwrite(OUT/'four_method_compatibility.csv',compatibility);csvwrite(OUT/'moment_development_diagnostics.csv',development)
    # Explicit method registry for formal admission, not an original-paper identity claim.
    contracts=r.read(ROOT/'configs/rp1/literature_adaptation_v8/method_contracts.json')
    registry=[]
    for method in r.PANEL:
        registry.append(dict(method=method,identity='declared_literature_adaptation',contract=contracts[method],
            admission='formal comparison including failures',compatible_datasets=r.PANEL[method],
            excluded_datasets=[d for d in r.DATASETS if d not in r.PANEL[method]],
            source_hash=r.sha(Path(r.methods.__file__)),parameters_changed_since_v8=False,
            limitation='conditional wrong-key/fixed-beta diagnostic only; not full credential-level detection validation' if method=='ECGMetadata' else contracts[method]['limitations']))
    r.write(OUT/'method_registry.json',registry)
    zr=z.prior.read(z.OUT/'cases.json');zs=z.prior.read(z.OUT/'summary.json')
    zerotable=[]
    for method in ['Camara2014-adapted','CanonicalHash']:
        for case in z.CASES:
            rr=[x for x in zr if x['method']==method and x['case']==case and x['phase']=='validation']
            valid=[x for x in rr if x['applicable']]
            zerotable.append(dict(method=method,case=case,valid_trials=len(valid),not_applicable=len(rr)-len(valid),
                accepted=sum(x['accepted'] for x in valid),passed=sum(x['passed'] for x in valid),
                expected_accept=z.CASES[case][1],phase='validation_exposed_data_diagnostics'))
    csvwrite(OUT/'zero_results.csv',zerotable)
    csvwrite(OUT/'zero_costs.csv',r.read(z.OUT/'cost_replay.json'))
    verification=r.read(r.OUT/'verification.json') if (r.OUT/'verification.json').exists() else {'status':'pending'}
    counts=Counter(x['status'] for x in merged)
    summary=dict(direct_methods=25,datasets=20,registered_combinations=500,complete_combinations=counts['complete'],
        incompatible_combinations=counts['incompatible'],new_method_combinations=49,reused_new_method_combinations=12,
        newly_executed_combinations=37,new_embeddings=259,new_validation_records=111,
        new_method_validation_total=len(rows),new_method_detection_pass=sum(x['detection_pass'] for x in rows),
        historical_validation_records=1002,all_validation_records=1002+len(rows),
        zero=zs,zero_verification=r.read(z.OUT/'verification.json'),verification=verification)
    r.write(OUT/'summary.json',summary)
    text='''# 新增四项方法正式比较与零水印专用评价

## Material Passport

日期：2026-10-23。类型：适配扩展、真实数据执行、冻结成品复用与本地复核。目标：检测、扰动、约束、任务变化和成本同时登记；合理失败保留。当前四项均为已声明文献适配，不是原论文完美复现。无新增数据源，不重复运行已完成组合，不声称全数据量覆盖或统一总排名。

## 1. 交付规模

'''
    text+=f"直接嵌入正式视图为 **25方法×20数据集=500个登记组合**，其中 **{counts['complete']}已评估（含失败）、{counts['incompatible']}结构不兼容**。已有21项的334完成组合按旧协议原样引用。四项新方法从12扩大到49个组合：本轮新执行37个、259次嵌入（每组合1开发+3校准+3验证）、111份验证；加上复用结果共147份验证，{summary['new_method_detection_pass']}份通过当前条件化检测检查。跨批合计1149份验证不是独立样本量。\n\n"
    text+='| 方法 | 兼容数据集数 | 验证份数 | 检测检查通过 | 消息完整恢复 |\n|---|---:|---:|---:|---:|\n'
    for m in r.PANEL:
        rr=[x for x in rows if x['method']==m]
        text+=f"| {m} | {len(r.PANEL[m])} | {len(rr)} | {sum(x['detection_pass'] for x in rr)}/{len(rr)} | {str(sum(x['payload_recovered'] is True for x in rr))+'/'+str(len(rr)) if m!='MomentCorr' else '仅存在性'} |\n"
    text+='\n新增四项的逐数据集检测检查（通过份数/3；不兼容不会记为检测失败）：\n\n| 数据集 | SelfID | MomentCorr | SensorStream | ECGMetadata |\n|---|---:|---:|---:|---:|\n'
    for did in r.DATASETS:
        cells=[]
        for m in r.PANEL:
            match=next((x for x in combos if x['dataset']==did and x['method']==m),None)
            cells.append(str(match['detection_pass'])+'/3' if match else '不兼容')
        text+='| '+did+' '+names[did]+' | '+' | '.join(cells)+' |\n'
    text+='''
[500组合正式主表](formal_main_table.csv)保留历史条件、全部任务字段和证据路径；[49组合四方法表](four_method_combinations.csv)方便横向查看；[147份验证记录](validation_records.csv)保留分数、阈值、负例、消息、实际修改范围、辅助信息和分项成本；[任务指标变化](task_metric_changes.csv)按数据集和指标单位展示；[80组合兼容登记](four_method_compatibility.csv)说明31个不兼容项。

20数据集：Credit Default、Bike、OISST、PDEBench、Wine、Power、Beijing Air、Online Shoppers、Shuttle、Concrete、HAR、Hydraulic、Appliances、Superconductivity、ERA5、CAMELS、PTB-XL、RNA-Seq、Gas Sensor Drift、HIGGS。SelfID和MomentCorr按数值字段接入20项；SensorStream仅OISST/Power/Air/HAR/Hydraulic/Appliances/CAMELS/PTB-XL八项；ECGMetadata仅PTB-XL。真实物理场数组保持数值数据身份，没有加入图像水印算法。

## 2. 比较协议与方法能力

四项保持v8的参数、训练表示、每字段1%训练标准差且≤10刻度预算；1开发+3校准+3验证，校准39组、验证59组替代凭据。阈值只从校准负例冻结；三次改变密钥/消息，不等于三份独立数据。冻结阈值后未按验证结果修改参数。完整消息恢复与检测检查分列。MomentCorr是0位存在性；SelfID为32位公开标识；SensorStream为16位密钥消息；ECGMetadata为32位测试标识且需要原始派生beta。

v9按结构固定修改范围：最多512条表格记录、64个时间窗、32个完整ECG/网格块，且最多该阶段可选输入的一半，为其他数据负例保留不重叠输入。PDEBench仅4条轨迹/阶段，使用2条修改、2条负例；不能据此主张跨物理系统稳定性。样本选择不是全库随机抽样。新数据结构展平仅用于数值方法，保存、任务计算保持原始结构；SensorStream不跨记录/实体边界连接时间。

原21项的修改支持、消息量、检测负例数量与v8/v9未全部一致。正式纳入意味着同一份可追溯比较视图，**不意味着已经完成25项在完全相同统计功效和修改覆盖率下的排名**。报告按协议、功能、辅助信息及支持范围分组；不同数据集的RMSE不平均排名。SensorStream/PTB-XL验证r0在运行中为无冲突并行调度而暂停，原始墙钟耗时保留并标记不可用于算法成本比较，不伪造扣除暂停后的纯计算时间；其他分项耗时和辅助文件大小照实记录。要检验同条件优劣，应从明确研究问题选择需要重跑的匹配配置。

## 3. 失败与解释边界

MomentCorr的开发阶段投影前后相关性见[开发诊断](moment_development_diagnostics.csv)。固定目标与预算投影可能冲突；保留失败，并不为了主表通过而放宽预算。这里只诊断并扩展固定配置，不代表参数搜索已经穷尽。

ECGMetadata沿用v8成品，消息可恢复仍不等于完整检测检查通过。现有错误密钥测试固定了原始派生beta，而beta本身依赖分段；因此只支持已声明的条件化诊断，不给整篇论文或所有有效凭据组合下的误报保证。原始派生辅助量和成本完整保留。该限制在正式方法登记和主表中明确标记，没有伪造新的独立验证。

所有任务使用原始数据冻结模型/科学定义。OISST分别解释MHW/DHW指标，混合输出向量RMSE不参与用途评价。Appliances按六步滚动输入计算受影响评分位置。字段预算/范围检查不等于全部科学关系约束通过；空的任务约束字典表示该接口未提供相应诊断，不能当全部通过。没有领域用途容差时，结果仅说明变化大小与具体事件/预测变化。

## 4. 零水印专用评价

[专用协议](../../docs/RP1_Zero_Watermark_Protocol_v1.md)区分脆弱完整性、鲁棒来源核验和精确哈希参照。当前只有Camara2014-adapted一个文献零水印实现；CanonicalHash不计新增baseline。稳健组的参数/校准/验证与处理条件已定义，尚无本轮可执行方法，不能填充成绩。

复用36份注册证书，按专用协议执行14类测试，共504次核验，另对18份Camara登记执行1062次错误密钥核验。验证标签下252次挑战来自既有已曝光数据，属于追加诊断，不是新独立盲测；没有新增嵌入、注册或重复任务训练。

| 验证阶段操作 | Camara接受/有效次数 | 精确哈希接受/有效次数 | 期望 |
|---|---:|---:|---|
'''
    for case in z.CASES:
        a=next(x for x in zerotable if x['case']==case and x['method']=='Camara2014-adapted')
        b=next(x for x in zerotable if x['case']==case and x['method']=='CanonicalHash')
        text+=f"| {case} | {a['accepted']}/{a['valid_trials']} | {b['accepted']}/{b['valid_trials']} | {'接受' if a['expected_accept'] else '拒绝'} |\n"
    text+='''
有效修改分母单独统计，无数值变化的精度处理不计检出成功。Camara转置碰撞继续保留为有效失败；这是已知分组的白盒案例。注册证书摘要外部冻结，篡改后自行重算证书哈希也不应通过；本地登记模拟不等于可信认证机构或法律所有权证明。核验用时逐例保留，证书大小与原流程总耗时在旧记录中，单独注册重放计时在[零水印成本表](zero_costs.csv)中；不把本轮核验耗时称注册耗时。详见[零水印结果表](zero_results.csv)。

## 5. 核验与后续

'''
    text+=f"本地复核状态：`{verification['status']}`；详见[复核记录](../../results/rp1_literature_comparison_v9/verification.json)。采用保存成品检测重算及每组合首份验证成品/任务重放；共享适配代码，不冒称外部独立审查。冻结源文件与数据摘要核对，历史文件不覆盖。准备阶段变量命名错误及零水印插入ID构造错误已保留尝试记录，均未作为检测失败统计。\n\n"
    text+='''下一步应按这份主表选择同条件代表配置，补真实精度处理/抽样的检测与任务联合验证；ECG先明确可配对凭据条件再注册独立验证，不复用已曝光结果调参。稳健零水印待完整原文机制后接入。避免为了统一排名把全部历史组合无差别重跑。

复算命令：

```bash
.venv/bin/python scripts/rp1/literature_comparison_v9.py prepare
.venv/bin/python scripts/rp1/literature_comparison_v9.py run --workers 4
.venv/bin/python scripts/rp1/verify_literature_comparison_v9.py
.venv/bin/python scripts/rp1/zero_evaluation_v1.py
.venv/bin/python scripts/rp1/report_literature_comparison_v9.py
```

已有结果存在时复用冻结成品；预检查与执行设置项目临时目录及OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1。直接嵌入run硬超时3600秒，零水印600秒；报告只读结果。方法来源和适配合同见[正式登记](method_registry.json)。
'''
    (OUT/'report.md').write_text(text)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
