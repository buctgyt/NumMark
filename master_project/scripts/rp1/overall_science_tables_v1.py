"""Readable subset of preserved science outputs; scopes remain separate."""
from collections import defaultdict
import json

METRICS={
 'D04':['mhw_membership_changed_fraction','dhw_change_rmse_C_weeks'],
 'D07':['temporal_increment_change_rmse','grid_index_divergence_change_rmse'],
 'D09':['unmetered_energy_delta'],'D10':['PM2.5__daily_mean_delta','PM2.5__unique_peak_shift'],
 'D13':['water_binder_ratio_delta'],'D14':['acc_magnitude_rmse','acc_peak_frequency_delta'],
 'D18':['temperature_temporal_increment_change_rmse_K','temperature_increment'],
 'D19':['q_mean','runoff_depth32_mm'],'D20':['support_watermark_rmse_mV','II__sequence_changed'],
 'D21':['top20_overlap'],'D22':['standardized_response_rmse'],
 'D25':['all_interior.slope_degrees.rmse','all_interior.aspect_degrees.rmse']}

def build(science,names,out,write,num,rng,table):
    panels=defaultdict(list)
    for r in science:
        if r['metric'] not in METRICS.get(r['dataset'],[]):continue
        if r['comparison'] in ['representation','total']:continue
        if r['scope']=='full_validation_numeric':continue
        key=tuple(r[k] for k in ['dataset','metric','scope','comparison','unit','provenance','exact_primary_record_match','method'])
        panels[key].append(r)
    result=[]
    for key,rr in sorted(panels.items()):
        d,metric,scope,comparison,unit,provenance,matched,m=key
        stat='mean' if metric=='top20_overlap' else 'different_fraction' if metric.endswith('sequence_changed') else 'rms'
        values=[]
        for r in rr:
            if num(r.get('value')) is not None:values.append(float(r['value']))
            elif num(r.get(stat)) is not None:values.append(float(r[stat]))
            elif r.get(stat+'_range'):values.extend(float(x) for x in json.loads(r[stat+'_range']) if num(x) is not None)
        result.append(dict(dataset=d,metric=metric,scope=scope,comparison=comparison,unit=unit,provenance=provenance,
            exact_primary_record_match=matched,method=m,statistic=stat if not any(r['value'] for r in rr) else 'saved_scalar',
            min_value=min(values) if values else None,max_value=max(values) if values else None,
            rows=len(rr),source_records=sorted({r['source_record'] for r in rr if r['source_record']}),
            interpretation='saved-output range in explicit scope; not confidence interval or pooled ranking'))
    write('scientific_selected_outputs.csv',result)
    text='# 科学计算全方法阅读表：按评价范围分组\n\n选取每个数据集1—2类输出，列出所有具有对应数值的实现。每张表固定指标、范围、对照和来源类型，相同方法可能出现在不同表。其余指标保留在完整索引。未重新计算原始科学数组，不把不同范围合成总分。\n\n数值为已存输出最小—最大值，不是置信区间。watermark指相对表示后无水印输入，其他对照按原定义解释。单位未提供时不自行补造，查看指标名及原任务定义。\n\n'
    for d in sorted(METRICS):
        text+=f'## {d} {names[d]}\n\n'
        present={r['method'] for r in result if r['dataset']==d and r['min_value'] is not None}
        allmethods={r['method'] for r in science if r['dataset']==d};missing=sorted(allmethods-present)
        text+=f'科学评价登记{len(allmethods)}项实现；本页所选输出具备可读数值{len(present)}项。'
        if missing:text+='所选列尚缺可直接展开数值：'+', '.join(missing)+'。这不表示输出为0或没有其他科学评价。'
        text+='\n\n';gg=defaultdict(list)
        for r in result:
            if r['dataset']==d:gg[tuple(r[k] for k in ['metric','scope','comparison','unit','provenance','exact_primary_record_match','statistic'])].append(r)
        for key,rr in gg.items():
            metric,scope,comparison,unit,provenance,matched,stat=key
            text+=f'**指标：{metric}；统计量：{stat}；范围：{scope}；对照：{comparison}；单位：{unit or "原字段未提供，见定义"}。**\n\n来源：{provenance}；是否可直接对应当前主任务记录：{matched}。不能仅按数据集名称继承检测结果。\n\n'
            text+=table(['方法','数值范围'],[[r['method'],rng([r['min_value'],r['max_value']]) if r['min_value'] is not None else '所选统计量缺数值'] for r in rr])
    (out/'scientific_grouped_results.md').write_text(text)
