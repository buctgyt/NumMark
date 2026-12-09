"""D25 grouped comparison and additive880-row project tables."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import dem_benchmark_v1 as d
u=d.u;OUT=d.OUT;REPORT=d.REPORT

def bounds(x):
    a=[v for v in x if v is not None];return [min(a),max(a)] if a else None
def table(rows,keys):return '\n'.join(['| '+' | '.join(keys)+' |','| '+' | '.join(['---']*len(keys))+' |']+['| '+' | '.join(str(r.get(k,'')) for k in keys)+' |' for r in rows])

def main():
    cfg=d.lock();allrec=[u.read(p) for p in sorted((OUT/'execution').rglob('record.json'))];valid=[r for r in allrec if r['phase']=='validation']
    assert len(allrec)==168 and len(valid)==84 and len({r['method'] for r in valid})==28
    bymethod={m:[r for r in valid if r['method']==m] for m in dict.fromkeys(r['method'] for r in valid)}
    main=[];detail=[];newmaster=[];newapp=[];compat=[]
    for row in cfg['methods']:
        name=row['method'];status='complete' if name in bymethod else row['status']
        base=dict(dataset='D25',dataset_name='DEM Terrain Tiles N40W106',method=name,group=row['group'],status=status,reason=row.get('reason',''),
            source_protocol='dem-benchmark-v1',application_verdict='not_assigned_no_registered_application_tolerance',source_table=u.rel(REPORT/'dem_main_table.csv'),
            primary_metric='slope_change_rmse_degrees',dem_evidence=u.rel(REPORT/'dem_main_table.csv'),
            actual_use_standard='not supplied;1m is embedding budget,1degree is near-flat diagnostic threshold')
        if name not in bymethod:
            newmaster.append(base);newapp.append(dict(base,interpretation=row['reason']));compat.append(row);continue
        rr=bymethod[name];paths=[OUT/'execution'/name/'validation'/f'r{r["repeat"]}'/'record.json' for r in rr]
        nn=[]
        for r,p in zip(rr,paths):
            s=r['task']['all_interior'];aff=r['task']['changed_input_stencil'];det=r['detection_validation'];npath=OUT/'normalized'/name/f'r{r["repeat"]}.json'
            norm=dict(dataset='D25',dataset_name=base['dataset_name'],method=name,repeat=r['repeat'],record=u.rel(p),record_sha256=u.sha(p),
                source_protocol='dem-benchmark-v1',artifact_layout='candidate.npz values64x64 native grid; row_ids4096 flattened; no leading sample axis',
                original_input=u.rel(d.DATA/'prepared.npz'),original_array='validation',control_record=u.rel(OUT/'baselines/validation/record.json'),
                detection_pass=det['detection_checks_pass'],full_message_recovered=r['positive'].get('payload_match'),information_bits=r['information_bits'],side_bytes=r['side_bytes'],
                declared_field_check=r['field_pass'],declared_embedding_budget_check=r['budget_pass'],original_required=r['original_required'],
                support_samples=4096,support_unit='numeric_grid_cells',full_scored_samples=3844,score_unit='interior_grid_positions',
                affected_scored_samples=aff['positions'],scopes=dict(full=s,affected=aff),dem_task=r['task'],
                original_task_reference='deterministic clean terrain outputs; no independent survey truth',application_verdict=base['application_verdict'])
            d.write(npath,norm);nn.append(u.rel(npath))
            detail.append(dict(method=name,repeat=r['repeat'],comparison_group=('presence' if r['information_bits']==0 else str(r['information_bits'])+'bit')+('/original-required' if r['original_required'] else '/no-original')+('/public-reference' if not r['capability'].get('secret_key',True) else '/secret-key'),
                detection_pass=det['detection_checks_pass'],threshold=det['threshold'],score=r['positive']['score'],claim_valid=r['positive']['claim_valid'],
                clean_accepted=det['unmarked_correct_key_accepted'],other_accepted=det['other_content_accepted'],false_families=det['false_families'],conditional_false_rate_upper=det['conditional_rate_upper'],
                full_message=r['positive'].get('payload_match'),ber=r['positive'].get('message_ber'),erased_bits=r['positive'].get('erased_bits'),information_bits=r['information_bits'],
                side_bytes=r['side_bytes'],original_required=r['original_required'],original_reference_bytes=r['original_reference_bytes'],
                budget_m=1,field_pass=r['field_pass'],budget_pass=r['budget_pass'],modified_cells=r['task']['modified_cells'],modified_fraction=r['task']['modified_fraction'],
                elevation_rmse_m=r['task']['elevation_m']['rmse'],elevation_abs_max_m=r['task']['elevation_m']['max'],
                slope_rmse_degrees=s['slope_degrees']['rmse'],slope_p95_degrees=s['slope_degrees']['p95'],slope_max_degrees=s['slope_degrees']['max'],
                aspect_mae_degrees=s['aspect_degrees']['mae'],aspect_p95_degrees=s['aspect_degrees']['p95'],aspect_max_degrees=s['aspect_degrees']['max'],
                near_flat_aspect_mae_degrees=s['aspect_original_slope_lt1_degrees']['mae'],nonflat_aspect_mae_degrees=s['aspect_original_slope_ge1_degrees']['mae'],
                aspect_defined_pairs=s['aspect_degrees']['n'],aspect_became_undefined=s['aspect_became_undefined'],aspect_became_defined=s['aspect_became_defined'],
                changed_stencil_positions=aff['positions'],changed_stencil_slope_rmse=aff['slope_degrees']['rmse'],
                proposal_budget_exceed_cells=r['proposal_budget_exceed_cells'],projection_changed_cells=r['projection_changed_cells'],
                embed_seconds=r['embed_seconds'],positive_detection_seconds=r['positive_detection_seconds'],negative_detection_seconds=r['null_detection_seconds'],task_seconds=r['task_seconds'],record=u.rel(p)))
        dd=[r for r in detail if r['method']==name]
        coded_bits=240 if name=='QIM' else 112 if name=='Zhou2007-BCH-core-adapted' else rr[0]['information_bits']
        summary=dict(method=name,comparison_group=dd[0]['comparison_group'],repeats=3,coded_bits=coded_bits,detection_passes=sum(r['detection_pass'] for r in dd),
            full_messages=sum(bool(r['full_message']) for r in dd) if rr[0]['information_bits'] else None,information_bits=rr[0]['information_bits'],
            side_bytes=bounds([r['side_bytes'] for r in rr]),original_reference_bytes=rr[0]['original_reference_bytes'],
            modified_fraction=bounds([r['modified_fraction'] for r in dd]),elevation_rmse_m=bounds([r['elevation_rmse_m'] for r in dd]),
            slope_rmse_degrees=bounds([r['slope_rmse_degrees'] for r in dd]),aspect_mae_degrees=bounds([r['aspect_mae_degrees'] for r in dd]),
            near_flat_aspect_mae_degrees=bounds([r['near_flat_aspect_mae_degrees'] for r in dd]),nonflat_aspect_mae_degrees=bounds([r['nonflat_aspect_mae_degrees'] for r in dd]),
            embed_seconds=bounds([r['embed_seconds'] for r in dd]),positive_detection_seconds=bounds([r['positive_detection_seconds'] for r in dd]),
            projected_cells=bounds([r['projection_changed_cells'] for r in dd]),field_passes=sum(r['field_pass'] for r in rr),budget_passes=sum(r['budget_pass'] for r in rr),
            failed_detection_reasons=[dict(repeat=r['repeat'],positive_rejected=not r['detection_validation']['positive_accepted'],clean_accepted=r['detection_validation']['unmarked_correct_key_accepted'],
                other_accepted=r['detection_validation']['other_content_accepted'],false_rate_limit_exceeded=not r['detection_validation']['conditional_rate_supported']) for r in rr if not r['detection_validation']['detection_checks_pass']])
        main.append(summary)
        newmaster.append(dict(base,repeats=3,comparison_group=summary['comparison_group'],information_bits=rr[0]['information_bits'],coded_bits=coded_bits,side_bytes=[r['side_bytes'] for r in rr],
            original_required=rr[0]['original_required'],support_samples=[4096]*3,full_scored_samples=3844,dem_support_unit='numeric_grid_cells; score unit interior grid positions',
            detection_pass=summary['detection_passes'],full_message_recovered=summary['full_messages'],field_check_pass=summary['field_passes'],budget_check_pass=summary['budget_passes'],
            finite_outputs_pass=3,dem_finite_outputs_definition='slope finite; aspect finite where defined, flat positions explicitly excluded and counted',watermark_nrmse=[r['normalized_rmse'] for r in rr],pipeline_seconds=[r['seconds'] for r in rr],
            detection_conditions=[r['detection_validation'] for r in rr],records=[u.rel(p) for p in paths],normalized_records=nn,
            native_task_metrics=[r['task'] for r in rr],full_raw_primary=[0]*3,full_represented_primary=[0]*3,full_watermarked_primary=[r['slope_rmse_degrees'] for r in dd],
            dem_task_conditions='integer1m budget;64x64 single validation region;62x62 common terrain outputs; no application tolerance'))
        newapp.append(dict(base,information_bits=summary['information_bits'],coded_bits=coded_bits,detection_pass=summary['detection_passes'],full_message_recovered=summary['full_messages'],
            field_check_pass=summary['field_passes'],budget_check_pass=summary['budget_passes'],side_bytes=summary['side_bytes'],original_required=rr[0]['original_required'],
            support_samples=4096,current_comparison_group=summary['comparison_group'],records=[u.rel(p) for p in paths],
            science_coverage_status='DEM_slope_aspect_completed',science_coverage_report=u.rel(REPORT/'report.md'),
            science_coverage_scope='one64x64 region,3credentials; all and changed-stencil outputs separated',task_change=summary,
            interpretation='descriptive numerical task effects, no universal usable/unusable verdict'))
        compat.append(dict(row,status='evaluated_including_failures',capability=rr[0]['capability'],parameters=rr[0]['parameters'],validation_records=3,
            mapping_amendment='real64x64 square predictor; original single-column failure retained' if name=='SDHSW' else ''))
    main.sort(key=lambda r:(r['comparison_group'],r['method']))
    u.csvwrite(REPORT/'dem_main_table.csv',main);u.csvwrite(REPORT/'dem_details.csv',detail);u.csvwrite(REPORT/'compatibility_final.csv',d.clean(compat))
    for filename,added in [('use_impact_main_table.csv',newmaster),('applicability_main_table.csv',newapp)]:
        original=u.rows(d.OLD/filename);u.csvwrite(REPORT/filename,original+added);after=u.rows(REPORT/filename)
        assert len(after)==880 and all(all(a[k]==b[k] for k in a) for a,b in zip(original,after[:840]))
    registry=u.rows(ROOT/'reports/rp1_evaluation_revision_v1/dataset_task_metric_registry.csv')
    registry.append(dict(dataset='D25',name='DEM Terrain Tiles N40W106',domain='地形高程数值网格',use='坡度与坡向计算',task_type='deterministic_spatial_derivation',
        evaluation_mode='fixed_numeric_algorithm',primary_metric='slope_change_rmse_degrees',native_metric_names=['elevation_rmse_m','slope_change_rmse_degrees','circular_aspect_change_degrees'],
        scientific_evaluation='all and changed-stencil common interior; flat/near-flat behavior separated',evaluated_direct_methods=28,
        source_metadata=u.rel(d.DATA/'metadata.json'),application_tolerance='not supplied',limitations='one validation region; no flow routing;6zero registration pending'))
    u.csvwrite(REPORT/'dataset_task_metric_registry.csv',registry)
    cross=u.rows(ROOT/'reports/rp1_relational_query_v1/original_dataset_crosswalk.csv')
    for row in cross:
        if row['method']=='DEM-DCT':
            row.update(current_datasets=u.js(['D04','D07','D25']),relationship='D25新增同类数值高程与地形用途；不是原论文同源5m数据',
                current_counterparts='D25 Terrain Tiles N40W106 integer elevation; D04/D07 historical numerical grid adaptations',
                covered='D25真实二维高程嵌入、检测、坡度与坡向计算；原论文来源定位保留',
                actual_gap='原论文中国5m区域与文件仍未识别；D25仅一个64x64验证区，未评价等高线/汇流或跨区域泛化',
                action='use reports/rp1_dem_benchmark_v1/report.md; do not relabel as original-source reproduction')
    u.csvwrite(REPORT/'original_dataset_crosswalk.csv',cross)
    d.write(d.CFG.parent/'dataset_registry.json',dict(dataset='D25',metadata=u.rel(d.DATA/'metadata.json'),prepared=u.rel(d.DATA/'prepared.npz'),
        runner=u.rel(Path(d.__file__)),task_function='terrain/task',artifact_layout='native64x64 grids;flatten4096x1 only at algorithm interface',
        baseline_directory=u.rel(OUT/'baselines'),records=u.rel(OUT/'execution'),methods=40,direct_evaluated=28,direct_incompatible=6,zero_pending=6))
    passed=sum(r['detection_pass'] for r in detail);allpass=[r['method'] for r in main if r['detection_passes']==3];no=[r['method'] for r in main if r['detection_passes']==0]
    maxs=max(detail,key=lambda r:r['slope_rmse_degrees']);maxa=max(detail,key=lambda r:r['aspect_max_degrees'])
    dem=next(r for r in main if r['method']=='DEM-DCT')
    display=[dict(方法=r['method'],信息位=r['information_bits'],检测=f"{r['detection_passes']}/3",高程RMSE米=[round(v,5) for v in r['elevation_rmse_m']],
        坡度RMSE度=[round(v,5) for v in r['slope_rmse_degrees']],坡向MAE度=[round(v,5) for v in r['aspect_mae_degrees']],修改比例=[round(v,4) for v in r['modified_fraction']]) for r in main]
    report=f'''# DEM正式接入与地形计算比较

## Material Passport
模式：run；数据D25；输入与评价协议已冻结；复核见verification.json。无论文文本编辑，无新增攻击或零水印鲁棒性实验。

本批完成28种兼容直接方法的168份首次成品（84校准＋84验证），另6种直接方法按输入要求不兼容登记。项目增加1个数值高程数据集：40方法、22数据集、880登记组合。D25的6种零水印仅登记待核验，没有注册，不计成功或失败。旧840行全部字段保持。

## 数据与共同条件

使用Mapzen/Tilezen Terrain Tiles公开N40W106 HGT数值瓦片。保留原1米整数，不转换成灰度图、不制造小数精度。训练区域256×256；开发、检测校准、验证、两份不同内容负例各64×64，区域互不重叠且相隔数百网格。选址在运行前按固定偏移给出，不依据检测或地形变化结果选择。预检中心256×256不作为正式验证区域。

所有方法接收同一4096个高程值；公开ID由原始网格行列组成，坐标与划分保护。表格方法展平成4096×1；DEM-DCT/ST-Mark使用真实空间邻接，SDHSW使用真实64×64矩阵。栅格列是同一高程字段的不同空间位置，不伪称64个物理字段或时间步。

每单元最多改动1米，这是整数存储下最小非零改动的实验场景，不是应用容差。原生提议先四舍五入到整数，再截断至原始±1米及有效HGT范围。原生提议超预算数、投影改变数与最终成品结果分开记录。原始输入与无水印表示完全相同，因此本批表示误差为0。参数没有按验证结果调整。

每种方法在校准区嵌入3份，在同一验证区用3组凭据独立嵌入3份。检测阈值仅来自校准成品；39组校准/59组验证错误凭据、正确凭据无水印及不同内容负例。59组零误接受对应条件单侧95%上界约4.95%，并非总体FPR保证。ST-Mark、SelfID是公共参考/消息检查，单列，不称秘密密钥所有权验证。三次凭据不是三个独立地区。

## 地形评价

坡度为高程中心差分在当地WGS84东西/南北距离下的梯度幅度，经atan转成度；坡向为下坡方向、从北顺时针计角。所有方法在共同62×62内部位置评分，不补边界。坡向使用[-180,180)最短角差，避免359度→1度误算358度。平坦点坡向未定义，前后变为未定义/有定义的数量分别保留；原坡度小于1度的区域单列仅作敏感性诊断。

同时报告全部3844位置和实际被修改邻居影响的差分位置。修改中心值不一定直接影响该中心的中心差分，影响集合按四个邻居依赖计算，不用水印修改比例代替任务影响范围。该离散计算本身有频率响应限制，不能把坡度保持解释为所有地形运算均保持；没有做汇流、河网或流向模型。

## 分组比较结果

{table(display,['方法','信息位','检测','高程RMSE米','坡度RMSE度','坡向MAE度','修改比例'])}

区间为三份成品最小/最大值。以上为展示表，正式分组条件、消息恢复、辅助信息、原始数据访问和成本见[完整主表](dem_main_table.csv)，逐成品分数、错误凭据、位错误与地形指标见[明细](dem_details.csv)。不同信息位数、原始访问和公共参考条件之间不作统一强弱排名。

84份验证中{passed}份满足各自冻结检测条件；{len(allpass)}种方法三份全部通过：{', '.join(allpass)}。三份均未通过的方法：{', '.join(no)}。全部成品均满足1米整数预算与声明字段范围，任务保持与检测通过仍需分别检查。

DEM-DCT为16位、需要原始数值的现有适配，三次检测{dem['detection_passes']}/3；高程RMSE范围{dem['elevation_rmse_m']}米，坡度RMSE{dem['slope_rmse_degrees']}度。该实现复用16个中频系数、密钥符号、非盲残差DCT，采用现有统一系数权重与共同预算，不声称完整复现原论文地形/HVS加权，也不是原中国5米数据同源复现。

最大坡度RMSE案例为{maxs['method']} r{maxs['repeat']}：高程RMSE{maxs['elevation_rmse_m']:.6f}米、坡度RMSE{maxs['slope_rmse_degrees']:.6f}度。最大单点坡向角差案例为{maxa['method']} r{maxa['repeat']}：{maxa['aspect_max_degrees']:.6f}度，需结合近水平位置分组、定义域变化及均值判断，不能只用最大值断言不可用。

## 适配边界与失败保留

- Dataset-DWT、Energy-frequency-NN、SensorStream的当前接口需要真实时间序列；DEM不提供时间。
- RCV需要多个物理字段及对应参考关系；本数据仅有高程。
- ECGMetadata需要心电元数据；Medical-CP需要真实分类标签。均不通过虚构字段/标签凑兼容数量。
- 这些是本批输入与当前实现的边界，不是证明原方法永远无法做其他适配。
- SDHSW首次标量列布局在嵌入前出现零有效列错误；已修复为真实空间矩阵映射，复用未改动的二维预测/直方图算法。原错误、旧代码及修订哈希保留，未生成失败成品后反复选优。
- ST-Mark仅为空间单帧适配，原有0.01度坐标舍入和20tick规则保留；不支持时序稳定性结论。不为提高分组覆盖或检测率改变地理坐标精度。
- 低预算后的量化/截断可能破坏原生水印结构；本表评价最终保存的整数成品，不能用投影前恢复结果代替。

无新增鲁棒性实验。耗时为当前CPU运行的墙钟时间，4进程并发，含环境波动；嵌入、单次正确检测、负例验证和任务计算分开，不宣称严格硬件效率排名。辅助信息文件字节与非盲原始数值数组字节分别登记。

## 文件入口

[40方法状态](compatibility_final.csv) · [22数据集任务登记](dataset_task_metric_registry.csv) · [880行用途表](use_impact_main_table.csv) · [880行适用条件表](applicability_main_table.csv) · [数据与适配入口](../../configs/rp1/dem_benchmark_v1/dataset_registry.json) · [冻结协议](../../configs/rp1/dem_benchmark_v1/protocol.json) · [复核](../../results/rp1_dem_benchmark_v1/verification.json)。

[提供方格式说明](https://github.com/tilezen/joerd/blob/master/docs/formats.md)声明WGS84/EGM96参考；[数据来源](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md)和[署名](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)已本地保存。多来源产品的地理参考依提供方说明，本批没有独立测量真值，也不将其标为纯SRTM。
'''
    (REPORT/'report.md').write_text(report)
    d.write(OUT/'execution_receipt.json',dict(direct_methods_considered=34,direct_evaluated=28,direct_incompatible=6,zero_pending=6,new_embeddings=168,calibration=84,validation=84,detection_passes=passed,all_three_pass_methods=allpass,
        formal_methods=40,formal_datasets=22,registered_combinations=880,old_rows_preserved=840,new_models=0,new_attacks=0,new_zero_registrations=0))
    print('REPORT COMPLETE',passed,'of84 detection;',len(allpass),'methods all3',flush=True)
if __name__=='__main__':main()
