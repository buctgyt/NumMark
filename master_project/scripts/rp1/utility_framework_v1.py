"""Read-only reanalysis of frozen recovery outputs; no embedding or parameter search.

Run with .venv/bin/python scripts/rp1/utility_framework_v1.py.
Outputs are a separate report, never replacement of historical observations.
"""
from pathlib import Path
import csv, hashlib, itertools, json, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_utility_framework_v1'
REC = ROOT / 'results/rp1_recovery_evaluation_v1/uses'
EPS = 1e-12  # numerical tie only, NOT an application acceptance threshold

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def sig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def dump(name,x):
    (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def frame(name,rows):
    f=pd.DataFrame(rows);f.to_csv(OUT/name,index=False,encoding='utf-8-sig');return f

def avg(x):return float(np.mean(x))

SCIENCE = {
 'D07':('divergence','rmse','空间散度变化RMSE','源网格差分单位'),
 'D09':('unmetered_energy_delta','rms','采样分钟分表外电量变化RMSE','Wh'),
 'D10':('PM2.5__daily_mean_delta','rms','完整日PM2.5均值变化RMSE','μg/m³'),
 'D13':('water_binder_ratio_delta','rms','水胶比变化RMSE','无量纲'),
 'D14':('acc_spectrum_tv','mean','加速度频谱TV均值','0—1'),
 'D18':('temperature_increment','rmse','温度时间增量变化RMSE','K'),
 'D19':('runoff_depth32_mm','rmse','32日累计流量变化RMSE','mm'),
 'D20':('time_derivative','rmse','波形时间差分变化RMSE','mV/s'),
 'D21':('top20_overlap','mean','Top20集合损失','%'),
 'D22':('delta_R_sensor_rank_loss','mean','传感器响应排序损失','0—2'),
}

def mapping():
    src=ROOT/'reports/rp1_experiment2_metric_definitions/metric_definitions.csv'
    rows=[]
    for r in csv.DictReader(src.open(encoding='utf-8-sig')):
        n=int(r['definition_id'].split('-')[1]);dup={25:'E2-03',36:'E2-22'}.get(n,'')
        family=('基础数值与统计' if n in (23,24) else '模型训练' if n>=51 else
                '重新聚类' if n in (49,50) else '科学计算与信号' if n in (3,22) or 25<=n<=45 else '固定模型预测')
        role=('解释指标' if n in (23,24) else '去重引用' if dup else
              '补充指标' if n==50 else '用途主指标')
        status=('历史独立输入，不能并入当前成功配置' if n in (32,51,52) else
                '当前成功配置已有结果，按具体用途匹配' )
        rows.append(dict(r,family=family,role=role,canonical_id=dup or r['definition_id'],duplicate_of=dup,
                         current_result_status=status,
                         result_source=('results/rp1_training_use_v1/details.json' if n>=51 else
                          'results/rp1_use_depth_v1' if n==32 else
                          'results/rp1_recovery_evaluation_v1/supplement' if n in (35,49,50) else
                          'results/rp1_recovery_evaluation_v1/uses'),
                         interpretation=('输出保持，不等于准确性' if family=='科学计算与信号' or n==50 else
                          '解释修改，不替代用途指标' if n in (23,24) else '对真实目标的性能变化')))
    assert len(rows)==52 and len({r['definition_id'] for r in rows})==52
    frame('metric_mapping.csv',rows)
    return rows

def main():
    OUT.mkdir(parents=True,exist_ok=True);definitions=mapping()
    registry=ROOT/'configs/rp1/minimum_budget_v1/selected_configurations.json'
    selected={(r['dataset'],r['method']):r for r in read(registry)['configurations']}
    task=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/task_comparison.csv')
    names=task.set_index('dataset')['dataset_name'].to_dict()
    records=[];audit=[];rows=[];products={};fingerprints={};history_checks=[]
    for p in sorted(REC.glob('*/*/record.json')):
        r=read(p);d,n=r['dataset'],r['method'];reg=selected[d,n]
        assert r['status']=='complete'
        cs=r['checks'];audit_error=[]
        for c,sel in zip(cs,reg['configurations'],strict=True):
            assert c['repeat']==sel['repeat']
            expected=sel['artifact_sha256']['candidate.npz'];actual=sha(ROOT/sel['saved_product'])
            assert c['saved_product']==sel['saved_product']
            assert actual==expected==c['artifact_sha256'],(d,n,c['repeat'])
            products[d,n,c['repeat']]=actual
        assert len(cs)==3
        # A frozen task's reference values and exact scoring size are part of the group.
        controls=[c['task']['watermark']['reference_metrics'] for c in cs]
        assert len({sig(z) for z in controls})==1
        scoring=[c['task']['watermark']['scored_entries'] for c in cs]
        assert len(set(scoring))==1
        cols=[]
        for par in r.get('parameters',[]):
            pp=par.get('p',{})
            if 'selected_original_columns' in pp:cols=pp['selected_original_columns']
        # Group is a conditional comparison of configurations, not proof of algorithm causality.
        group=dict(dataset=d,input_sha256=r['input_sha256'],indices_sha256=sig(r.get('input_indices')),
                   message_bits=r['message_bits'],scored_entries=scoring[0],
                   primary_metric=cs[0]['task']['watermark']['primary_metric'],reference_sha256=sig(controls[0]))
        gid=sig(group)[:16]
        strict=sig(dict(group,original_required=r.get('original_required'),
                        permitted_columns=cols or 'native_all',export_policy=r['export_policy'],
                        side_class='nonempty' if max(c['side_bytes'] for c in cs)>3 else 'empty'))[:16]
        audit.append(dict(dataset=d,method=n,group_id=gid,restricted_group_id=strict,**{k:v for k,v in group.items() if k!='dataset'},
                    export_policy=r['export_policy'],original_required=r.get('original_required'),
                    permitted_columns=json.dumps(cols or 'native_all'),side_bytes_mean=avg([c['side_bytes'] for c in cs]),
                    saved_products_checked=3,config_source=str(registry.relative_to(ROOT)),record=str(p.relative_to(ROOT)),
                    audit='selected artifact hashes matched; fixed controls and scoring checked'))
        row=dict(dataset=d,dataset_name=names[d],method=n,group_id=gid,restricted_group_id=strict,
                 message_bits=r['message_bits'],input_rows=r['input_shape'][0],
                 input_shape=str(r['input_shape']),scored_entries=scoring[0],original_required=r.get('original_required'),
                 parameter=r['parameter'],parameter_value=r['parameter_value'],
                 primary_metric=cs[0]['task']['watermark']['primary_metric'],
                 task_change=avg([c['task']['watermark']['primary'] for c in cs]),
                 task_min=min(c['task']['watermark']['primary'] for c in cs),task_max=max(c['task']['watermark']['primary'] for c in cs),
                 total_task_change=avg([c['task']['total']['primary'] for c in cs]),
                 representation_task_change=avg([c['task']['representation']['primary'] for c in cs]),
                 BER=0,source=str(p.relative_to(ROOT)))
        distortion=[];mean_delta=[];var_delta=[];changed=[];field_changes=[]
        for c in cs:
            sd=dict(zip(c['distortion']['field_names'],c['distortion']['training_std']))
            stats=[x for x in c['validation_statistics'] if x['comparison']=='watermark']
            valid=[x for x in stats if sd[x['field']]>0]
            assert valid
            distortion.append(float(np.sqrt(np.mean([(x['rmse']/sd[x['field']])**2 for x in valid]))))
            mean_delta.append(avg([abs(x['mean_change'])/sd[x['field']] for x in valid]))
            var_delta.append(avg([abs(x['variance_change'])/sd[x['field']]**2 for x in valid]))
            changed.append(avg([x['modified_fraction'] for x in stats]))
            field_changes.append([x['field'] for x in stats if x['modified_fraction']>0])
        row.update(nrmse_full=avg(distortion),mean_shift_scaled=avg(mean_delta),variance_shift_scaled=avg(var_delta),
                   modified_fraction_full=avg(changed),modified_fields=json.dumps(sorted(set(sum(field_changes,[])))),
                   nrmse_input=avg([c['distortion']['total_nrmse'] for c in cs]),side_bytes_mean=avg([c['side_bytes'] for c in cs]))
        if d in SCIENCE:
            key,metric,label,unit=SCIENCE[d]
            vals=[c['science']['watermark'][key][metric] for c in cs]
            if d=='D21':vals=[100*(1-x) for x in vals]
            row.update(science_metric=label,science_unit=unit,science_change=avg(vals),science_min=min(vals),science_max=max(vals),
                       science_path=f'watermark.{key}.{metric}',
                       science_scope='same saved product; purpose-specific scoring set, not identical to model output dimensions')
        row['task_harm']=max(0,row['task_change'])
        row['all_repeats_task_equal']=all(abs(c['task']['watermark']['primary'])<=EPS for c in cs)
        records.append(r);rows.append(row)
        if len(rows)%100==0:print('verified',len(rows),flush=True)
    assert len(rows)==529
    a=frame('comparison_audit.csv',audit);df=frame('configuration_metrics.csv',rows)
    pairrows=[];groups=[];choices=[]
    for gid,g in df.groupby('group_id'):
        if len(g)<2:continue
        first=g.iloc[0];metrics=['nrmse_full','mean_shift_scaled','variance_shift_scaled']
        for metric in metrics:
            for target in ['task_change']+(['science_change'] if 'science_change' in g and g['science_change'].notna().all() else []):
                x,y=g[metric],g[target]
                rho=float(spearmanr(x,y).statistic) if x.nunique()>1 and y.nunique()>1 else None
                groups.append(dict(dataset=first.dataset,group_id=gid,methods=len(g),predictor=metric,target=target,spearman=rho,
                                  interpretation='descriptive association of frozen configurations; no p value or causal attribution'))
        for x,y in itertools.combinations(g.to_dict('records'),2):
            dr=x['nrmse_full']-y['nrmse_full'];dt=x['task_harm']-y['task_harm']
            direction='tie' if abs(dr)<=EPS or abs(dt)<=EPS else 'agree' if dr*dt>0 else 'reverse'
            pairrows.append(dict(dataset=first.dataset,primary_metric=first.primary_metric,group_id=gid,method_a=x['method'],method_b=y['method'],
                                nrmse_a=x['nrmse_full'],nrmse_b=y['nrmse_full'],task_a=x['task_change'],task_b=y['task_change'],
                                task_harm_difference=dt,relation=direction,
                                same_restricted_conditions=x['restricted_group_id']==y['restricted_group_id'],
                                repeat_ranges_separated=x['task_max']<y['task_min']-EPS or y['task_max']<x['task_min']-EPS))
        for metric in metrics:
            best=g.loc[(g[metric]-g[metric].min()).abs()<=EPS]
            target_best=float(g.task_harm.min())
            choices.append(dict(dataset=first.dataset,group_id=gid,method_count=len(g),selector=metric,
                                selected_methods=';'.join(best.method),tied_methods=len(best),
                                selected_task_harm_best=float(best.task_harm.min()),selected_task_harm_worst=float(best.task_harm.max()),
                                task_optimal_harm=target_best,
                                excess_harm_best=float(best.task_harm.min()-target_best),
                                excess_harm_worst=float(best.task_harm.max()-target_best),
                                task_optimal_methods=';'.join(g.loc[(g.task_harm-target_best).abs()<=EPS,'method']),
                                task_unit=first.primary_metric,selection_evaluation='retrospective same-table check, NOT held-out validation'))
        if 'science_change' in g and g.science_change.notna().all():
            best=g.loc[(g.task_harm-g.task_harm.min()).abs()<=EPS]
            choices.append(dict(dataset=first.dataset,group_id=gid,method_count=len(g),selector='task_harm_to_science',
                                selected_methods=';'.join(best.method),tied_methods=len(best),
                                selected_task_harm_best=float(best.science_change.min()),selected_task_harm_worst=float(best.science_change.max()),
                                task_optimal_harm=float(g.science_change.min()),
                                excess_harm_best=float(best.science_change.min()-g.science_change.min()),
                                excess_harm_worst=float(best.science_change.max()-g.science_change.min()),
                                task_optimal_methods=';'.join(g.loc[(g.science_change-g.science_change.min()).abs()<=EPS,'method']),
                                task_unit=first.science_unit,selection_evaluation='retrospective same-table check, NOT held-out validation'))
    pairs=frame('distortion_task_pairs.csv',pairrows);frame('within_group_correlations.csv',groups);frame('selection_comparison.csv',choices)
    blind=df[df.science_change.notna()].copy()
    blind['pattern']=np.where(blind.all_repeats_task_equal & (blind.science_min>EPS),'task_equal_science_changed',
                             np.where(blind.all_repeats_task_equal & (blind.science_max<=EPS),'both_unchanged',
                                      np.where((blind.task_harm>EPS)&(blind.science_min>EPS),'both_changed','other')))
    blind.to_csv(OUT/'model_science_comparison.csv',index=False,encoding='utf-8-sig')
    # Full-training historical products are a distinct experiment, not current configuration evidence.
    old=read(ROOT/'results/rp1_training_use_v1/details.json');hist=[];trainaudit=[]
    for r in old:
        d,n,i=r['dataset'],r['method'],r['watermark_repeat'];e=read(ROOT/r['embedding_record'])
        product=next(k for k in e['artifacts'] if k.endswith('candidate.npz'));h=sha(ROOT/product)
        assert h==e['artifacts'][product]
        cur=next(x for x in rows if (x['dataset'],x['method'])==(d,n))
        currec=next(x for x in records if (x['dataset'],x['method'])==(d,n))
        tr=read(ROOT/r['models'][0]['raw_model_record'])
        trainaudit.append(dict(dataset=d,method=n,repeat=i,historical_product=product,historical_sha256=h,
                           selected_sha256=products[d,n,i],same_saved_product=h==products[d,n,i],
                           historical_training_rows=tr['training_rows'],current_input_rows=cur['input_rows'],
                           historical_parameters=json.dumps(e['method_parameters']),current_parameters=json.dumps(currec['parameters']),
                           historical_message_bits=e['information_bits'],current_message_bits=cur['message_bits'],
                           historical_BER=e['positive'].get('message_ber'),
                           eligible_for_current_training_claim=False,
                           reason='different training/scoring split and products; cannot reuse as current-config retraining'))
        for model in r['models']:
            for kind in ['watermark','total']:
                change=model['changes'][kind]['primary_degradation']*(100 if d!='D19' else 1)
                hist.append(dict(dataset=d,method=n,repeat=i,model_seed=model['model_seed'],comparison=kind,
                                 training_change=change,training_unit='macroF1下降百分点' if d!='D19' else 'RMSE增加mm/day',
                                 current_fixed_task_change=cur['task_change'],current_fixed_task_unit=cur['primary_metric'],
                                 historical_BER=e['positive'].get('message_ber'),model_record=model['model_record'],
                                 comparable=False,reason='different products/parameters/input/model; descriptive side-by-side only'))
    frame('training_reuse_audit.csv',trainaudit);frame('historical_training_separate.csv',hist)
    summary=dict(metric_definitions=len(definitions),unique_definition_ids=len({x['canonical_id'] for x in definitions}),
                 duplicate_definition_ids=[x['definition_id'] for x in definitions if x['duplicate_of']],
                 current_configurations=len(df),verified_artifacts=len(products),datasets=df.dataset.nunique(),methods=df.method.nunique(),
                 multi_method_groups=int((df.groupby('group_id').size()>=2).sum()),
                 restricted_multi_method_groups=int((df.groupby('restricted_group_id').size()>=2).sum()),
                 numerical_tie_epsilon=EPS,epsilon_is_application_threshold=False,
                 distortion_task_pair_relations=pairs.relation.value_counts().to_dict(),
                 restricted_pair_relations=pairs[pairs.same_restricted_conditions].relation.value_counts().to_dict(),
                 model_science_patterns=blind.pattern.value_counts().to_dict(),
                 model_science_configurations=len(blind),model_science_datasets=blind.dataset.nunique(),
                 historical_training_artifacts=len(trainaudit),current_training_reusable=sum(x['same_saved_product'] for x in trainaudit),
                 no_new_embeddings=True,no_parameter_search=True,no_new_training=True,
                 interpretation='descriptive reanalysis; conditional selection, no universal usability threshold or independent recommendation validation')
    dump('summary.json',summary)
    src=[registry,Path(__file__),ROOT/'reports/rp1_experiment2_metric_definitions/metric_definitions.csv',ROOT/'results/rp1_training_use_v1/details.json']
    dump('sources.json',{str(p.relative_to(ROOT)):sha(p) for p in src})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
