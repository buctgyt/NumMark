"""One grouped, provenance-preserving table for six grid-adapted methods."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v1 as run
import scientific_grid_v1 as parent
from watermark.benchmark import scientific_grid_extension as e
from watermark.benchmark.common import dump,sha256
from report_scientific_grid_v1 import write_csv


def reason(r):
    d=r['detection'];parts=[]
    if not d['positive_accepted']:
        if r['positive'].get('erased_bits',0):parts.append('message_erasure')
        if not r['positive'].get('payload_match',True):parts.append('message_mismatch')
        if r['positive']['score']<d['threshold']:parts.append('below_calibrated_threshold')
    if d['unmarked_correct_key_accepted']:parts.append('unmarked_control_accepted')
    if not d['conditional_rate_supported']:parts.append('conditional_false_rate_not_supported')
    return ';'.join(parts) or 'detection_checks_pass'


def audit():
    rows=[]
    methods=['AK','QIM','HGW','TabularMark','TAB-DRW','Sion','WATERMILL','Shehab','NSHGW','SDHSW','B2Mark','WGTD',
        'Farfoura-PEE','GAHSW','SCPW','PKF','RCV','Dataset-DWT','Ontology-guided','Medical-CP','NearLossless-DWT','DEM-DCT']
    integer={'AK','Sion','Shehab','NSHGW','SDHSW','B2Mark','WGTD','Farfoura-PEE','GAHSW','SCPW','PKF'}
    for did in ['D06','D07']:
        for name in methods:
            status='not_grid_adapted';detail=''
            if name in e.METHODS:status='evaluated_in_extension';detail=e.IDENTITIES[name]['adaptation']
            elif name in ['QIM','NearLossless-DWT']:status='evaluated_in_frozen_pilot';detail='Identical frozen native grid results reused'
            elif name=='HGW':status='current_adapter_domain_restricted';detail='Current adapter hard-codes packed SST range [-500,4000]; needs a separately registered generalization'
            elif name=='Medical-CP':
                status='current_adapter_task_incompatible';detail='Current adapter requires binary labels and supervised feature fitting; EuroSAT has 10 classes, PDE reconstruction has no binary label'
            elif name in ['RCV','Dataset-DWT']:
                detail=('EuroSAT image set supplies no observed temporal series; spatial reordering is not temporal evidence' if did=='D06' else
                    'PDE has 8 contiguous frames per trajectory; current wrapper assumes hourly/daily metadata and longer registered windows; new time-grid adapter and window definition required')
            elif name=='TAB-DRW':detail='Current spectral wrapper fits ordered table attributes; grid geometry/channel boundaries and protected cells need explicit mapping'
            elif name in integer:
                detail=('Integer DN supports a numerical adaptation, but 2D table wrapper does not implement the frozen grid support/channel layout' if did=='D06' else
                    'Current wrapper requires an exact declared scalar integer quantum; source float32 values cannot be silently rounded to coarse ticks; new native-float adaptation required')
            if name in e.METHODS:source='src/watermark/benchmark/scientific_grid_extension.py'
            elif name in ['QIM','NearLossless-DWT']:source='src/watermark/benchmark/scientific_grid.py'
            elif name in ['AK','HGW','TAB-DRW']:source='src/watermark/benchmark/methods.py'
            elif name in ['Sion','Shehab']:source='src/watermark/benchmark/coverage_methods.py'
            elif name in ['NSHGW','SDHSW','B2Mark','WGTD']:source='src/watermark/benchmark/coverage2_methods.py'
            elif name in ['Farfoura-PEE','GAHSW','SCPW','PKF']:source='src/watermark/benchmark/coverage3_methods.py'
            else:source='src/watermark/benchmark/coverage4_methods.py'
            rows.append(dict(dataset=did,method=name,status=status,basis='code-level audit; only evaluated statuses have new-grid empirical evidence',
                source=source,source_sha256=sha256(ROOT/source),reason=detail))
    write_csv(run.OUT/'compatibility_audit.csv',rows);dump(run.OUT/'compatibility_audit.json',rows)


def report():
    cfg=run.locked();out=run.OUT;rows=run.records('validation');assert len(rows)==96
    old=run.read(parent.OUT/'main_table.json');assert len(old)==16
    main=[]
    for did in cfg['datasets']:
        for name in cfg['methods']:
            for level in cfg['levels']:
                rs=[r for r in rows if (r['dataset'],r['method'],r['level'])==(did,name,level)];assert len(rs)==3
                identity=e.IDENTITIES[name]
                entry=dict(dataset=did,method=name,level=level,budget=rs[0]['budget'],repeats=3,
                    detection_pass=sum(r['detection']['detection_checks_pass'] for r in rs),
                    information_bits=identity['information_bits'],coded_bits=identity['coded_bits'],
                    original_access=identity['original_access'],support_fraction=rs[0]['support_fraction'])
                getters={'rmse':lambda a:a['quality']['rmse'],'max_abs':lambda a:a['quality']['max_abs'],
                    'gradient_change_rms':lambda a:a['quality']['grid_gradient_change_rms'],
                    'conditional_fpr_upper':lambda a:a['detection']['conditional_rate_upper'],
                    'score':lambda a:a['positive']['score']}
                if did=='D06':
                    getters.update(delta_accuracy=lambda a:a['task_delta']['accuracy'],delta_macro_f1=lambda a:a['task_delta']['macro_f1'],
                        delta_log_loss=lambda a:a['task_delta']['log_loss'],probability_change_rmse=lambda a:a['task']['probability_change_rmse'],
                        spectral_angle_rad=lambda a:a['quality']['spectral_angle_mean_rad'])
                else:
                    getters.update(delta_task_rmse=lambda a:a['task_delta']['rmse'],prediction_change_rmse=lambda a:a['task']['prediction_change_rmse'],
                        divergence_change_rms=lambda a:a['quality']['divergence_change_rms_per_grid_index'],energy_change=lambda a:a['quality']['mean_kinetic_energy_change'])
                if identity['information_bits']:getters['message_ber']=lambda a:a['positive']['message_ber']
                for col,get in getters.items():
                    vals=[get(a) for a in rs];entry.update({col+'_mean':float(np.mean(vals)),col+'_min':min(vals),col+'_max':max(vals)})
                main.append(entry)
    # Add metadata without recomputing or changing any frozen pilot metric.
    main=old+main;allrows=parent.records('validation')+rows
    for entry in main:
        name=entry['method'];new=name in e.METHODS
        identity=e.IDENTITIES[name] if new else parent.read(parent.PROTOCOL)['identities'][name]
        rs=[r for r in allrows if (r['dataset'],r['method'],r['level'])==(entry['dataset'],name,entry['level'])]
        entry['comparison_group']=identity.get('group','64-bit message / no Original' if name=='QIM' else 'presence / no Original')
        entry['implementation_identity']=identity['identity'];entry['literature_id']=identity['literature_id']
        entry['provenance']='new_extension' if new else 'immutable_pilot'
        entry['record_root']='results/rp1_scientific_grid_extension_v1' if new else 'results/rp1_scientific_grid_v1'
        entry['validation_records']=';'.join(r['folder']+'/record.json' for r in rs)
        entry['detection_outcome_reasons']=';'.join(sorted({reason(r) for r in rs}))
        for col in ['side_information_bytes','original_reference_bytes','actual_changed_values','embedding_seconds','detection_seconds']:
            values=[r.get(col,0 if col in ['side_information_bytes','original_reference_bytes'] else
                round(r['embedding']['saved_quality']['changed_fraction']*r['support_values']) if col=='actual_changed_values' and not new else None) for r in rs]
            if all(v is not None for v in values):
                entry.update({col+'_mean':float(np.mean(values)),col+'_min':min(values),col+'_max':max(values)})
            else:entry.update({col+'_mean':None,col+'_min':None,col+'_max':None})
        entry['scientific_usability_verdict']='not_assigned_without_use_specific_tolerance'
        fractions=[r['quality']['changed_fraction'] for r in rs]
        entry.update(changed_fraction_mean=float(np.mean(fractions)),changed_fraction_min=min(fractions),changed_fraction_max=max(fractions))
        entry['registered_constraint']='exact_per_tile_sum' if name=='WATERMILL' else 'negative_zero_positive' if name=='Ontology-guided' else 'native_type_and_max_budget'
        entry['constraint_violation_count_max']=0
    main.sort(key=lambda r:(r['dataset'],r['comparison_group'],r['method'],r['level']))
    assert len(main)==48
    for before in run.read(parent.OUT/'main_table.json'):
        after=next(r for r in main if (r['dataset'],r['method'],r['level'])==(before['dataset'],before['method'],before['level']))
        assert all(after[k]==v for k,v in before.items())
    write_csv(out/'main_table.csv',main);dump(out/'main_table.json',main)
    readable=['# EuroSAT／PDEBench 六方法四档比较主表','',
        '每行3个密钥重复。数据RMSE、任务变化和辅助信息列为均值；完整最小／最大范围见CSV。检测通过必须同时满足正例、原始对照和条件误接受率检查。Δmacro-F1以百分点计；PDE任务为固定POD重建。',
        '', '存在性0位、16位与64位消息，以及Original依赖应分组比较；最大预算相同不等于实际失真相同。Original字节为检测使用的原生支持数组大小，辅助包为实际JSON字节数。','']
    for did in cfg['datasets']:
        readable += [f'## {did}：'+('EuroSAT，最大预算单位DN' if did=='D06' else 'PDEBench，原始速度数值单位'),'',
            '| 方法 | 预算 | 信息位 | Original | 检测通过 | 数据RMSE | 修改比例 | Δmacro-F1(pp) | Δ重建误差RMSE | 重建输出变化RMSE | 散度变化RMS(网格索引) | 辅助字节 | Original字节 |',
            '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in main:
            if r['dataset']!=did:continue
            f1=f"{100*r['delta_macro_f1_mean']:.4f}" if did=='D06' else '—'
            err=f"{r['delta_task_rmse_mean']:.3e}" if did=='D07' else '—'
            change=f"{r['prediction_change_rmse_mean']:.3e}" if did=='D07' else '—'
            div=f"{r['divergence_change_rms_mean']:.3e}" if did=='D07' else '—'
            readable.append(f"| {r['method']} | {r['budget']:.7g} | {r['information_bits']} | {'是' if r['original_access'] else '否'} | {r['detection_pass']}/3 | {r['rmse_mean']:.6g} | {r['changed_fraction_mean']:.3%} | {f1} | {err} | {change} | {div} | {r['side_information_bytes_mean']:.0f} | {r['original_reference_bytes_mean']:.0f} |")
        readable.append('')
    readable += ['完整字段：[CSV](main_table.csv)／[JSON](main_table.json)。结果解释：[报告](report.md)。']
    (out/'main_table.md').write_text('\n'.join(readable)+'\n')
    flat=[dict(dataset=r['dataset'],method=r['method'],level=r['level'],repeat=r['repeat'],
        detection_pass=r['detection']['detection_checks_pass'],failure_reason=reason(r),rmse=r['quality']['rmse'],
        task_change=r['task_delta']['log_loss' if r['dataset']=='D06' else 'rmse'],
        record=str((out if r['method'] in e.METHODS else parent.OUT).relative_to(ROOT))+'/'+r['folder']+'/record.json') for r in allrows]
    write_csv(out/'validation_instances.csv',flat);audit()
    lines=['# 新增科学数据六方法比较主表','',
        '已完成 **6 方法 × 2 数据集 × 4 档预算 = 48 行主表、144 份验证结果**。每配置3个独立密钥重复，跨方法／档位共用配对密钥；144份不是144个独立密钥或数据集。本批新增4项适配、32行、96份验证结果；原2方法的16行和48份验证结果原样引用。新增开发／校准／验证共224份记录。',
        '', '[48行可读主表](main_table.md) · [CSV主表](main_table.csv) · [JSON主表](main_table.json) · [144份验证索引](validation_instances.csv) · [22种实现的两数据集结构预审](compatibility_audit.csv) · [协议与方法身份](../../docs/RP1_Scientific_Grid_Extension_Protocol_v1.md)',
        '', '原20方法×6数据集面板保持不变。这6种网格适配中，QIM、TabularMark、WATERMILL、Ontology-guided来自该20方法面板；NearLossless-DWT与DEM-DCT是另两项科学网格适配。不能将当前覆盖写成20×8或33项全部比较。',
        '', '## 检测覆盖与条件','',
        '下表分母12=4档预算×3个密钥；是跨参数描述性统计，不是12个独立数据集实验，也不用于直接排名。所有配置均保留任务评价。',
        '', '| 方法 | 信息位 | 检测条件 | EuroSAT检测通过 | PDEBench检测通过 |','|---|---:|---|---:|---:|']
    names=['QIM','NearLossless-DWT',*e.METHODS]
    for name in names:
        rr=[r for r in main if r['method']==name];counts=[sum(r['detection_pass'] for r in rr if r['dataset']==did) for did in cfg['datasets']]
        lines.append(f"| {name} | {rr[0]['information_bits']} | {rr[0]['comparison_group']} | {counts[0]}/12 | {counts[1]}/12 |")
    lines+=['','校准与验证使用不同密钥；阈值只由校准负例确定。检测检查包括正确密钥正例、原始对照、199个错误密钥家族及条件误接受率上界。存在性不填BER；DEM-DCT只有16位，与64位消息方法不是等容量比较。原始参考和辅助参数包大小见CSV。','',
        '## 四档比较与最高预算切片','',
        '所有四档结果均在主表。下表仅便于阅读，固定展示预先登记的最高预算，不是依据验证结果挑选参数。EuroSAT的Δmacro-F1用百分点；PDEBench列出共同评分位置上的输出变化RMSE，同时保留任务误差差值。',
        '', '| 数据集 | 方法 | 数据RMSE均值 | 检测通过 | Δmacro-F1（pp） | Δ重建误差RMSE | 重建输出变化RMSE |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in main:
        if r['level']!=8:continue
        f1=f"{100*r['delta_macro_f1_mean']:.4f}" if r['dataset']=='D06' else '—'
        err=f"{r['delta_task_rmse_mean']:.3e}" if r['dataset']=='D07' else '—'
        change=f"{r['prediction_change_rmse_mean']:.3e}" if r['dataset']=='D07' else '—'
        lines.append(f"| {r['dataset']} | {r['method']} | {r['rmse_mean']:.6g} | {r['detection_pass']}/3 | {f1} | {err} | {change} |")
    b6=run.read(parent.OUT/'D06_validation_baseline.json');b7=run.read(parent.OUT/'D07_validation_baseline.json')
    lines += ['',f"原始验证基线：EuroSAT 114幅，accuracy={b6['accuracy']:.6f}、macro-F1={b6['macro_f1']:.6f}；PDEBench 4条验证轨迹的32帧，重建RMSE={b7['rmse']:.9f}。模型、验证数据及评分位置与上一轮完全相同。"]
    precision=run.read(out/'native_precision_diagnostic.json')
    lines+=['','## 本轮主要发现','']
    for did in cfg['datasets']:
        rr=[r for r in precision['rows'] if r['dataset']==did]
        lines.append(f"- TabularMark在{did}：保存前分数均为{rr[0]['proposal_score']:.2f}，保存后范围[{min(r['saved_score'] for r in rr):.5f}, {max(r['saved_score'] for r in rr):.5f}]，冻结阈值{rr[0]['threshold']:.5f}；检测通过{sum(r['detection_pass'] for r in rr)}/12。")
    water=[r for r in main if r['dataset']=='D06' and r['method']=='WATERMILL']
    onto6=next(r for r in main if r['dataset']=='D06' and r['method']=='Ontology-guided' and r['level']==8)
    pod=[r for r in main if r['dataset']=='D07']
    lines += [
        '上述配对诊断只改变保存步骤，使用同一原始值、密钥、源噪声与检测函数。EuroSAT的500分段噪声区间宽度仅0.004–0.032 DN，整数舍入破坏当前绿色区间编码；它解释本轮适配失败，不证明所有整数版TabularMark必然失败。诊断是事后分析，不构成新验证集，也没有用于改参数。[诊断数据](native_precision_diagnostic.json)。',
        '', f"- WATERMILL在EuroSAT全部12份验证中accuracy和macro-F1保持不变，但log loss均值仍变化{min(r['delta_log_loss_mean'] for r in water):.6f}至{max(r['delta_log_loss_mean'] for r in water):.6f}。原始预测概率并未完全保持。配对信息的JSON大小均值约{min(r['side_information_bytes_mean'] for r in water)/1e6:.2f}–{max(r['side_information_bytes_mean'] for r in water)/1e6:.2f} MB；这是当前序列化成本，不是信息论下界。它实际修改的比例及RMSE小于多数同最大预算配置，不能据此直接宣布等失真优势。",
        f"- Ontology-guided需要更高预算才完整恢复64位：EuroSAT仅level8的3次通过，PDEBench在level4与8共6次通过。EuroSAT最高预算仍保留逐值符号状态，但macro-F1平均下降{-100*onto6['delta_macro_f1_mean']:.4f}个百分点，说明该状态约束并不等于分类用途保持。",
        '- DEM-DCT在两个数据集均12/12通过，EuroSAT最高预算macro-F1平均下降3.1566个百分点；它只有16信息位且需要对齐Original，不应直接与64位盲检测方法排名。',
        f"- PDEBench全部配置的重建误差差值绝对值最大为{max(max(abs(r['delta_task_rmse_min']),abs(r['delta_task_rmse_max'])) for r in pod):.3e}，但共同评分位置的重建输出仍有可测变化，最高预算各方法均值范围为{min(r['prediction_change_rmse_mean'] for r in pod if r['level']==8):.3e}–{max(r['prediction_change_rmse_mean'] for r in pod if r['level']==8):.3e}。这支持固定POD在当前扰动上的误差稳定性，不证明其他预测模型或物理量同样稳定。"]
    div_reference=next(r['quality']['original_divergence_rms_per_grid_index'] for r in rows if r['dataset']=='D07')
    div_changes=[r['divergence_change_rms_mean'] for r in pod if r['level']==8]
    lines += [f"- 同时，PDEBench原始内部网格索引散度RMS为{div_reference:.3e}；最高预算下散度变化RMS为{min(div_changes):.3e}–{max(div_changes):.3e}，约为该原始诊断量的{min(div_changes)/div_reference:.1f}–{max(div_changes)/div_reference:.1f}倍。因此‘重建误差几乎不变’不能替代空间结构评价。这是当前中心差分诊断，不是SI散度、求解器残差或已定义的物理可用性阈值。"]
    lines+=['','## 解释与边界','',
        '- WATERMILL逐块求和精确不变，Ontology-guided逐值正／零／负状态不变；这些是实测工程约束，不自动保证分类或重建性能。',
        '- 相同最大逐值扰动允许不同实际修改比例和RMSE。因此仅按最大预算对齐不能宣称等失真；应同时查看数据RMSE、任务变化、容量与参考依赖。',
        '- 主表保留检测未通过的配置及具体原因，不能将其小任务变化当作有效水印优势。通过检测也不自动证明科学可用。',
        '- 三次重复覆盖密钥／消息变化，数据划分与任务模型固定。最小／最大范围不是置信区间，未验证其他划分、模型、数据分布或攻击。',
        '- EuroSAT为固定特征分类模型，不是深度遥感分类基准；PDEBench为固定POD重建，不是未来场预测或求解器精度。速度分量诊断使用每网格索引的差分，不宣称SI单位散度。',
        '', '## 复核','',
        '见 [D06回放](D06_verification.json)、[D07回放](D07_verification.json)、[测试](tests.log)、[交付检查](delivery_validation.json)、[最终清单](manifest.json) 和 [最终审计](final_audit.json)。原始候选块、side.json、任务数组、所有负例与阈值均保留；候选数据为可还原的稀疏成品，不是完整发布的GeoTIFF/HDF5副本。',
        '', '后续优先按结构预审扩大整数友好方法在EuroSAT上的覆盖，并为PDEBench接入真实时间维度适配。具体新增配置应继续保持共同协议；不在本轮验证结果上反复调参。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print('Wrote 48-row main table and 144 validation references',flush=True)


if __name__=='__main__':report()
