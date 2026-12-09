"""Separate comparable panels while retaining every frozen parent metric."""
import csv,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v2 as run
from report_scientific_grid_v1 import write_csv
from report_scientific_grid_extension_v1 import reason
from watermark.benchmark.common import dump,sha256


def aggregate(rs,cfg,eid):
    r0=rs[0];did=r0['dataset'];name=r0['method'];identity=cfg['identities'][name];exp=cfg['experiments'][eid]
    row=dict(dataset=did,experiment=eid,method=name,level=r0['level'],budget=r0['budget'],repeats=3,
        detection_pass=sum(r['detection']['detection_checks_pass'] for r in rs),information_bits=identity['information_bits'],
        coded_bits=identity['coded_bits'],original_access=identity['original_access'],comparison_group=identity['group'],
        implementation_identity=identity['identity'],literature_id=identity['literature_id'],support_fraction=r0['support_fraction'],
        support_mode=exp['support'],comparison_panel='EuroSAT-spatial' if eid=='E06' else 'PDE-temporal-support' if eid=='T07' else 'matched-RMSE-'+did,
        parameter_strength=exp['settings'].get('strengths',{}).get(name,r0['budget']),provenance='new_extension_v2',
        record_root=str(run.OUT.relative_to(ROOT)),validation_records=';'.join(r['folder']+'/record.json' for r in rs),
        detection_outcome_reasons=';'.join(sorted({reason(r) for r in rs})),
        scientific_usability_verdict='not_assigned_without_use_specific_tolerance')
    getters={'rmse':lambda a:a['quality']['rmse'],'max_abs':lambda a:a['quality']['max_abs'],
        'gradient_change_rms':lambda a:a['quality']['grid_gradient_change_rms'],
        'conditional_fpr_upper':lambda a:a['detection']['conditional_rate_upper'],'score':lambda a:a['positive']['score'],
        'changed_fraction':lambda a:a['quality']['changed_fraction']}
    for col in ['side_information_bytes','original_reference_bytes','actual_changed_values','embedding_seconds']:
        getters[col]=lambda a,col=col:a[col]
    if did=='D06':
        getters.update(delta_accuracy=lambda a:a['task_delta']['accuracy'],delta_macro_f1=lambda a:a['task_delta']['macro_f1'],
            delta_log_loss=lambda a:a['task_delta']['log_loss'],probability_change_rmse=lambda a:a['task']['probability_change_rmse'],
            spectral_angle_rad=lambda a:a['quality']['spectral_angle_mean_rad'])
    else:
        getters.update(delta_task_rmse=lambda a:a['task_delta']['rmse'],prediction_change_rmse=lambda a:a['task']['prediction_change_rmse'],
            divergence_change_rms=lambda a:a['quality']['divergence_change_rms_per_grid_index'],energy_change=lambda a:a['quality']['mean_kinetic_energy_change'])
    if identity['information_bits']:getters['message_ber']=lambda a:a['positive']['message_ber']
    for col,get in getters.items():
        values=[get(a) for a in rs];row.update({col+'_mean':float(np.mean(values)),col+'_min':min(values),col+'_max':max(values)})
    return row


def report():
    cfg=run.locked();out=run.OUT;new=run.records('validation');assert len(new)==108
    diagnostic=run.read(out/'temporal_diagnostics.json')
    parent=run.read(run.previous.OUT/'main_table.json');main=[]
    for old in parent:
        r=dict(old,experiment='S'+old['dataset'][1:],support_mode='spatial',
            comparison_panel='EuroSAT-spatial' if old['dataset']=='D06' else 'PDE-original-spatial',parameter_strength=old['budget'])
        main.append(r)
    for eid,exp in cfg['experiments'].items():
        for name in exp['methods']:
            for level in exp['levels']:
                rs=[r for r in new if (r['experiment'],r['method'],r['level'])==(eid,name,level)];assert len(rs)==3
                row=aggregate(rs,cfg,eid)
                if eid=='T07':
                    exposure=[r['changed_pod_input_values'] for r in diagnostic['exposure'] if r['method']==name and r['level']==level]
                    assert len(exposure)==3
                    row.update(pod_changed_input_values_min=min(exposure),pod_changed_input_values_max=max(exposure),
                        task_evaluation_boundary='POD input untouched; zero output change is structural' if max(exposure)==0 else 'POD input perturbed')
                main.append(row)
    assert len(main)==84
    for old in parent:
        r=next(r for r in main if r['experiment']=='S'+old['dataset'][1:] and r['method']==old['method'] and r['level']==old['level'])
        assert all(r[k]==v for k,v in old.items())
    main.sort(key=lambda r:(r['comparison_panel'],r['comparison_group'],r['method'],r['level']))
    write_csv(out/'main_table.csv',main);dump(out/'main_table.json',main)
    subsets={'eurosat_10_methods': [r for r in main if r['comparison_panel']=='EuroSAT-spatial'],
        'pde_temporal_4_methods':[r for r in main if r['experiment']=='T07'],
        'matched_rmse':[r for r in main if r['experiment'] in ('M06','M07')]}
    assert [len(v) for v in subsets.values()]==[40,16,4]
    for name,rs in subsets.items():write_csv(out/f'{name}.csv',rs)
    pairs=[]
    for eid in ['M06','M07']:
        for repeat in range(3):
            a=next(r for r in new if (r['experiment'],r['repeat'],r['method'])==(eid,repeat,'QIM'))
            b=next(r for r in new if (r['experiment'],r['repeat'],r['method'])==(eid,repeat,'WATERMILL'))
            assert a['key_sha256']==b['key_sha256'] and a['message_hex']==b['message_hex']
            gap=abs(a['quality']['rmse']-b['quality']['rmse'])/b['quality']['rmse']
            pairs.append(dict(dataset=a['dataset'],experiment=eid,repeat=repeat,qim_rmse=a['quality']['rmse'],watermill_rmse=b['quality']['rmse'],
                relative_rmse_gap=gap,within_registered_10pct=gap<=.1,qim_detection_pass=a['detection']['detection_checks_pass'],
                watermill_detection_pass=b['detection']['detection_checks_pass'],
                qim_task_change=a['task_delta']['macro_f1' if a['dataset']=='D06' else 'rmse'],
                watermill_task_change=b['task_delta']['macro_f1' if b['dataset']=='D06' else 'rmse'],
                qim_side_bytes=a['side_information_bytes'],watermill_side_bytes=b['side_information_bytes']))
    write_csv(out/'matched_rmse_pairs.csv',pairs);dump(out/'matched_rmse_pairs.json',pairs)
    flat=[]
    for r in main:
        for path in r['validation_records'].split(';'):
            full=ROOT/r['record_root']/path;record=run.read(full)
            flat.append(dict(experiment=r['experiment'],dataset=r['dataset'],method=r['method'],level=r['level'],repeat=record['repeat'],
                detection_pass=record['detection']['detection_checks_pass'],failure_reason=reason(record),record=str(full.relative_to(ROOT))))
    assert len(flat)==252;write_csv(out/'validation_instances.csv',flat)
    with (run.previous.OUT/'compatibility_audit.csv').open() as f:audit=list(csv.DictReader(f))
    for row in audit:
        if (row['dataset']=='D06' and row['method'] in cfg['experiments']['E06']['methods']) or (row['dataset']=='D07' and row['method'] in ['RCV','Dataset-DWT']):
            row.update(status='evaluated_in_extension_v2',source='src/watermark/benchmark/scientific_grid_extension2.py',
                source_sha256=sha256(ROOT/'src/watermark/benchmark/scientific_grid_extension2.py'),reason=cfg['identities'][row['method']]['adaptation'],
                evidence='results/rp1_scientific_grid_extension_v2/report.md')
    write_csv(out/'compatibility_audit_updated.csv',audit)
    readable=['# 科学数据方法比较：84行分组主表','',
        '四个面板分开比较；每行3个密钥重复，跨方法／预算配对。均值与极值不是置信区间；完整范围、检测条件、科学指标、参数强度及结果路径见CSV。不存在全表统一排名。',
        '', '[CSV](main_table.csv) · [报告](report.md) · [逐次验证](validation_instances.csv)','']
    for panel in ['EuroSAT-spatial','PDE-original-spatial','PDE-temporal-support','matched-RMSE-D06','matched-RMSE-D07']:
        readable += ['## '+panel,'',
            '| 方法 | 上限 | 实际参数强度 | 信息位 | Original | 检测 | 数据RMSE | Δmacro-F1(pp) | Δ重建误差 | 输出变化RMSE | 散度变化RMS(网格索引) | 辅助字节 | 任务评价边界 |',
            '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in main:
            if r['comparison_panel']!=panel:continue
            d06=r['dataset']=='D06';f1=f"{r['delta_macro_f1_mean']*100:.4f}" if d06 else '—'
            err=f"{r['delta_task_rmse_mean']:.3e}" if not d06 else '—'
            change=f"{r['prediction_change_rmse_mean']:.3e}" if not d06 else '—'
            div=f"{r['divergence_change_rms_mean']:.3e}" if not d06 else '—'
            boundary='POD采样输入未改变，不能推断抗扰动性' if r.get('pod_changed_input_values_max')==0 else '固定模型／当前样本'
            readable.append(f"| {r['method']} | {r['budget']:.7g} | {r['parameter_strength']:.7g} | {r['information_bits']} | {'是' if r['original_access'] else '否'} | {r['detection_pass']}/3 | {r['rmse_mean']:.6g} | {f1} | {err} | {change} | {div} | {r['side_information_bytes_mean']:.0f} | {boundary} |")
        readable.append('')
    (out/'main_table.md').write_text('\n'.join(readable)+'\n')
    lines=['# 第二批科学数据方法扩展结果','',
        '**EuroSAT已扩大到10方法；PDEBench新增RCV、Dataset-DWT时间序列适配，并与同时间支持上的QIM、二维DWT比较；另完成两数据集的相近RMSE独立验证。**',
        '', '[84行分组主表](main_table.md) · [CSV](main_table.csv) · [EuroSAT40行](eurosat_10_methods.csv) · [PDE时间支持16行](pde_temporal_4_methods.csv) · [相近RMSE逐对结果](matched_rmse_pairs.csv) · [协议](../../docs/RP1_Scientific_Grid_Extension_Protocol_v2.md)',
        '', '本批36个配置、252份开发／校准／验证记录，其中108份验证成品。原48行／144份验证结果不改动，合并索引84行／252份验证结果。不能将跨面板或预算的重复当作独立数据集，也不是20方法×8数据集全覆盖。',
        '', '## EuroSAT：新增四方法','',
        '所有10方法使用同一划分、同一每图64块支持、同一四档预算和固定分类器。下表分母12=4预算×3密钥；最高预算为8 DN。',
        '', '| 方法 | 信息位 | 检测通过 | 8 DN数据RMSE | 8 DN Δmacro-F1(pp) | 8 DN辅助字节 |',
        '|---|---:|---:|---:|---:|---:|']
    for name in sorted({r['method'] for r in subsets['eurosat_10_methods']}):
        rr=[r for r in subsets['eurosat_10_methods'] if r['method']==name];high=next(r for r in rr if r['level']==8)
        lines.append(f"| {name} | {high['information_bits']} | {sum(r['detection_pass'] for r in rr)}/12 | {high['rmse_mean']:.6g} | {100*high['delta_macro_f1_mean']:.4f} | {high['side_information_bytes_mean']:.0f} |")
    lines += ['','AK、PKF为存在性方法；NSHGW、GAHSW为64位消息方法并携带直方图辅助信息。原DEM-DCT只有16位且需要Original。因容量、参考依赖、实际失真和侧信息不同，不做单一名次排序。',
        '', '## PDEBench：真实时间结构接入','',
        '实际源配置的窗口是8帧，现有数据已满足；前次较保守的“需要更长窗口”判断已由代码与真实时间检查修正。本轮无需下载更多数据。见[预检](temporal_precheck.json)与[更新后的结构预审](compatibility_audit_updated.csv)。',
        '', '每条轨迹的8帧固定相同空间支持。QIM／二维DWT已在相同支持上重跑；旧逐帧随机支持结果保留在单独面板。空间／时间适配区别来自嵌入机制，任务仍统一为固定POD重建。',
        '', '| 方法 | 检测通过 | 最高预算数据RMSE | 重建输出变化RMSE | 散度变化RMS（网格索引） | 被修改的POD输入值数（最少） |',
        '|---|---:|---:|---:|---:|---:|']
    for name in cfg['experiments']['T07']['methods']:
        rr=[r for r in subsets['pde_temporal_4_methods'] if r['method']==name];high=next(r for r in rr if r['level']==8)
        lines.append(f"| {name} | {sum(r['detection_pass'] for r in rr)}/12 | {high['rmse_mean']:.6g} | {high['prediction_change_rmse_mean']:.3e} | {high['divergence_change_rms_mean']:.3e} | {min(r['pod_changed_input_values_min'] for r in rr)} |")
    rcv=[r for r in new if r['method']=='RCV'];proposal=np.max([r['embedding']['proposal_max_moment_errors'] for r in rcv],axis=0)
    saved=np.max([r['embedding']['saved_max_moment_errors'] for r in rcv],axis=0)
    lines += ['',f"RCV验证记录中，投影前均值／方差／协方差最大误差分别为{proposal.tolist()}；原生保存与预算投影后为{saved.tolist()}。它们是当前序列上的实测量，不应将投影前保持性质直接推广至成品。",
        '', '**RCV的重建输出零变化有明确的结构原因：**当前配对只修改奇数列目标，而固定POD只采样偶数行／偶数列，12份RCV验证成品改变的POD输入值均为0。因此该任务尚不能验证RCV在受扰动观测输入上的表现，不能把零变化写成抗扰动或科学可用性证据。任务评分数值保留，但主表已标记这一边界。未来若要支持该结论，需要预登记覆盖采样位置的目标选择对照。',
        '', 'RCV源阶段诊断也显示每个验证密钥有207/512组未完成目标位生成，保存前已不能恢复完整消息；保存前后解码结果相同，不能将失败只归因于float32。当前4档预算对同一密钥产生完全相同成品，所以这些预算行不增加独立证据。[输入影响与源阶段诊断](temporal_diagnostics.json)。',
        '', '## 相近实际RMSE的独立验证','',
        'QIM与WATERMILL同为64位。QIM强度仅由开发集64候选选择；随后使用新命名空间的校准／验证密钥，不使用旧验证结果选参数。验收目标是逐对实际RMSE差距≤10%，并分别报告检测、任务与辅助信息。',
        '', '| 数据集 | QIM强度 | 开发集RMSE差距 | 验证RMSE差距范围 | 达到≤10% | QIM检测 | WATERMILL检测 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for eid in ['M06','M07']:
        rr=[r for r in pairs if r['experiment']==eid];s=cfg['experiments'][eid]['selection']['selected']
        lines.append(f"| {rr[0]['dataset']} | {s['strength']:.7g} | {s['relative_gap']:.2%} | {min(r['relative_rmse_gap'] for r in rr):.2%}–{max(r['relative_rmse_gap'] for r in rr):.2%} | {sum(r['within_registered_10pct'] for r in rr)}/3 | {sum(r['qim_detection_pass'] for r in rr)}/3 | {sum(r['watermill_detection_pass'] for r in rr)}/3 |")
    lines += ['', '相近RMSE只控制一个总体误差量，不等于相同修改位置、最大扰动、误差分布或辅助信息。不同指标仍需一起解读；未达到10%者不能称作匹配成功。',
        '', f"EuroSAT相近RMSE验证中，两种方法均3/3通过检测；QIM的macro-F1下降{min(-100*r['qim_task_change'] for r in pairs if r['dataset']=='D06'):.4f}–{max(-100*r['qim_task_change'] for r in pairs if r['dataset']=='D06'):.4f}个百分点，WATERMILL三次均不变。这说明相近总体RMSE下仍可能出现不同分类结果。WATERMILL配对JSON约1.25MB、QIM无私有辅助包，不能忽略这个成本差异。",
        '', '## 复核与范围','',
        '[E06回放](E06_verification.json) · [T07回放](T07_verification.json) · [M06回放](M06_verification.json) · [M07回放](M07_verification.json) · [测试](tests.log) · [交付检查](delivery_validation.json) · [最终审计](final_audit.json)',
        '', '复核重新嵌入、逐值检查原生候选、恢复NSHGW／GAHSW、复算任务数组、阈值和所有错误密钥检测；相近RMSE的开发集选择也重放。所有失败保留任务结果，不以失败为由改变已冻结参数。',
        '', '结论限定于固定样本、固定模型、四档预算和未受攻击成品；3次密钥重复不代表跨数据划分稳定性。散度采用内部网格索引差分，不是SI散度或求解器残差。尚未验证预测模型、攻击鲁棒性或操作用途容差。']
    (out/'report.md').write_text('\n'.join(lines)+'\n');print('Wrote84 main rows,252 validation references',flush=True)


if __name__=='__main__':report()
