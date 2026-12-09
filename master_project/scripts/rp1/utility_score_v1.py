"""Aggregate frozen utility results, without embedding, training or inference.

Run: .venv/bin/python scripts/rp1/utility_score_v1.py
All cross-dataset panels are chosen by input conditions/coverage, never scores.
"""
from pathlib import Path
import hashlib
import json
import itertools
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_utility_score_v1'
DOC = ROOT / 'docs'
SOURCES = {}

def read_csv(path):
    p = ROOT / path
    SOURCES[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p)

def read_json(path):
    p = ROOT / path
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())

def save(name, df):
    df.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig')

def dump(name, value):
    (OUT / (name + '.json')).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def md(df):
    def val(x):
        if pd.isna(x): return '—'
        if isinstance(x, (float, np.floating)): return f'{x:.6g}'
        return str(x).replace('|', '/').replace('\n', ' ')
    return '| ' + ' | '.join(df.columns) + ' |\n| ' + ' | '.join(['---']*len(df.columns)) + ' |\n' + '\n'.join('| '+' | '.join(val(x) for x in r)+' |' for r in df.itertuples(index=False, name=None))+'\n'

def norm(v):
    a = np.asarray(v, dtype=float)
    assert np.isfinite(a).all() and (a >= 0).all()
    lo, hi = a.min(), a.max()
    return np.full(a.shape, 100.) if hi == lo else 100*(1-(a-lo)/(hi-lo))

def rank_score(v):
    v = pd.Series(v)
    r = v.rank(method='average')
    if v.nunique() == 1: return np.full(len(v), 100.)
    return 100*(len(v)-r.to_numpy())/(len(v)-1)

# Frozen before scoring. One main metric per registered purpose; duplicates
# E2-25/E2-36 are references, not additional weights. Units remain explicit.
SCI = [
 ('E2-27','D07','watermark.speed.rmse','速度大小','原速度单位'),
 ('E2-28','D07','watermark.divergence.rmse','空间散度','源网格差分单位'),
 ('E2-41','D09','watermark.unmetered_energy_delta.rms','分表外电量','Wh'),
 ('E2-44','D10','watermark.PM2.5__daily_mean_delta.rms','PM2.5日均值','μg/m³'),
 ('E2-45','D10','watermark.PM2.5__peak_time_set_loss.mean','PM2.5峰值时间集合损失','0—1'),
 ('E2-42','D13','watermark.water_binder_ratio_delta.rms','水胶比','无量纲'),
 ('E2-39','D14','watermark.acc_magnitude_rmse.mean','加速度合向量RMSE均值','原加速度单位'),
 ('E2-40','D14','watermark.acc_spectrum_tv.mean','加速度频谱TV','0—1'),
 ('E2-29','D18','watermark.temperature_increment.rmse','温度时间增量','K'),
 ('E2-30','D18','watermark.temperature_adjacent_difference.rmse','温度空间差分','K'),
 ('E2-31','D19','watermark.runoff_depth32_mm.rmse','32日累计流量','mm'),
 ('E2-33','D20','watermark.waveform.rmse','波形','mV'),
 ('E2-34','D20','watermark.time_derivative.rmse','时间差分','mV/s'),
 ('E2-38','D21','watermark.top20_overlap.mean','Top20集合损失','%'),
 ('E2-43','D22','watermark.delta_R_sensor_rank_loss.mean','传感器响应排序损失','0—2'),
 ('E2-37','D25','watermark.all_interior.aspect_original_slope_ge1_degrees.rmse','坡向（原坡度至少1度）','度'),
]

def add_scores(df, grouping):
    out = []
    for _, g in df.groupby(grouping, sort=True):
        g = g.copy()
        assert g.method.nunique() == len(g)
        g['candidate_count'] = len(g)
        g['lower_loss'] = g.loss.min(); g['upper_loss'] = g.loss.max()
        g['loss_span'] = g.loss.max()-g.loss.min()
        g['no_discrimination'] = g.loss.nunique() == 1
        g['score'] = norm(g.loss) if len(g)>1 else np.nan
        g['rank_score'] = rank_score(g.loss) if len(g)>1 else np.nan
        g['raw_rank'] = g.loss.rank(method='min') if len(g)>1 else np.nan
        out.append(g)
    return pd.concat(out, ignore_index=True)

def aggregate(data, weight=.5, col='score'):
    # Metrics -> dataset -> family. Never pool metrics from different datasets.
    ds = data.groupby(['method','family','dataset'])[col].mean()
    f = ds.groupby(['method','family']).mean().unstack()
    for k in ['ML','SCI']:
        if k not in f: f[k]=np.nan
    f['combined'] = weight*f.ML+(1-weight)*f.SCI
    f['rank'] = f.combined.rank(method='min', ascending=False)
    f['ML_rank'] = f.ML.rank(method='min', ascending=False)
    f['SCI_rank'] = f.SCI.rank(method='min', ascending=False)
    return f.reset_index()

def select_panels(config):
    sets = {frozenset(g.method) for _,g in config.groupby('group_id') if len(g)>1}
    while True:
        extra = {a&b for a in sets for b in sets if len(a&b)>1}-sets
        if not extra: break
        sets |= extra
    candidates=[]
    for methods in sets:
        datasets=[d for d,g in config.groupby('dataset') if methods<=set(g.method) and g[g.method.isin(methods)].group_id.nunique()==1]
        if len(datasets)>=2: candidates.append((methods,datasets))
    covered=set(); panels=[]
    while candidates:
        candidates.sort(key=lambda x:(-len(x[0]-covered)*len(x[1]),-len(x[0])*len(x[1]),tuple(sorted(x[0]))))
        methods,datasets=candidates.pop(0)
        if not methods-covered: break
        panels.append(dict(panel=f'P{len(panels)+1:02d}',methods=sorted(methods),datasets=datasets))
        covered |= methods
    return panels

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cf=read_csv('reports/rp1_utility_framework_v1/configuration_metrics.csv')
    audit=read_csv('reports/rp1_utility_framework_v1/comparison_audit.csv')
    scientific=read_csv('reports/rp1_recovery_evaluation_v1/scientific_metrics.csv')
    scope=read_csv('reports/rp1_cross_dataset_rules_v1/scoring_scope_conditions.csv')
    pairs=read_csv('reports/rp1_utility_framework_v1/distortion_task_pairs.csv')
    model_science=read_csv('reports/rp1_utility_framework_v1/model_science_comparison.csv')
    definitions=read_csv('reports/rp1_utility_framework_v1/metric_mapping.csv')
    selected=read_json('configs/rp1/minimum_budget_v1/selected_configurations.json')
    reg={(r['dataset'],r['method']):r for r in selected['configurations']}
    assert len(cf)==529 and not cf.duplicated(['dataset','method']).any() and (cf.BER==0).all()
    records={}; identities={}; raw_tasks=[]; rows=[]
    for c in cf.to_dict('records'):
        r=read_json(c['source']); key=(c['dataset'],c['method']); records[key]=r
        for v,s in zip(r['checks'],reg[key]['configurations'],strict=True):
            assert v['artifact_sha256']==s['artifact_sha256']['candidate.npz']
            assert v['saved_product']==s['saved_product']
            identities[key+(v['repeat'],)]=(v['saved_product'],v['artifact_sha256'])
            t=v['task']['watermark']
            raw_tasks.append(dict(dataset=key[0],method=key[1],repeat=v['repeat'],**t))
        assert np.isclose(np.mean([v['task']['watermark']['primary'] for v in r['checks']]),c['task_change'],rtol=1e-10,atol=0)
        family='SCI' if c['dataset'] in ['D04','D25'] else 'ML'
        purpose={'D04':'E2-03','D25':'E2-22'}.get(c['dataset'],'TASK-'+c['dataset'])
        row=dict(c,purpose=purpose,family=family,label=c['primary_metric'],unit=c['primary_metric'],
                 signed_change=c['task_change'],loss=max(0,c['task_change']),value_min=c['task_min'],value_max=c['task_max'],
                 metric_source=c['source'],metric_path='checks.task.watermark.primary')
        rows.append(row)
        if key[0]=='D04':
            vals=[v['task']['watermark']['DHW_change_rmse'] for v in r['checks']]
            rows.append(dict(row,purpose='E2-26',label='DHW变化RMSE',unit='℃周',signed_change=np.mean(vals),loss=np.mean(vals),value_min=min(vals),value_max=max(vals),metric_path='checks.task.watermark.DHW_change_rmse'))
    science_repeats=[]
    lookup=cf.set_index(['dataset','method'])
    for purpose,d,path,label,unit in SCI:
        sub=scientific[(scientific.dataset==d)&(scientific.metric_path==path)].copy()
        assert not sub.empty,(d,path)
        for _,v in sub.iterrows():
            assert identities[(d,v['method'],v['repeat'])]==(v.saved_product,v.artifact_sha256)
        sub['value']=pd.to_numeric(sub.value)
        if purpose=='E2-38':sub['value']=100*(1-sub.value)
        assert (sub.value>=0).all()
        for m,g in sub.groupby('method'):
            assert set(g['repeat'])=={0,1,2} and len(g)==3
            c=lookup.loc[(d,m)].to_dict()
            rows.append(dict(c,dataset=d,method=m,purpose=purpose,family='SCI',label=label,unit=unit,
                signed_change=g.value.mean(),loss=g.value.mean(),value_min=g.value.min(),value_max=g.value.max(),
                metric_source='reports/rp1_recovery_evaluation_v1/scientific_metrics.csv',metric_path=path))
        sub['purpose']=purpose;science_repeats.append(sub)
    long=pd.DataFrame(rows)
    assert not long.duplicated(['dataset','method','purpose']).any()
    assert np.isfinite(long.loss).all()
    save('raw_task_repeats',pd.DataFrame(raw_tasks))
    save('raw_science_repeats',pd.concat(science_repeats,ignore_index=True))
    save('all_configuration_metrics',cf.merge(audit[['dataset','method','export_policy','permitted_columns']],on=['dataset','method'],validate='one_to_one'))
    save('purpose_values',long)
    dump('configuration_parameters', [dict(dataset=d,method=m,message_bits=r['message_bits'],
        input_shape=r['input_shape'],parameter=r['parameter'],parameter_value=r['parameter_value'],
        parameters=r['parameters'],export_policy=r['export_policy'],source=lookup.loc[(d,m),'source'])
        for (d,m),r in sorted(records.items())])
    full=add_scores(long,['group_id','purpose'])
    save('all_group_purpose_scores',full)
    group_rank=[]; selection=[]
    for gid,g in full.groupby('group_id'):
        ar=aggregate(g)
        for r in ar.to_dict('records'):group_rank.append(dict(r,group_id=gid,dataset=g.dataset.iloc[0],candidate_count=g.method.nunique()))
        if g.method.nunique()<2:continue
        one=cf[cf.group_id==gid].set_index('method')
        if 'ML' not in set(g.family):continue
        scores=ar.set_index('method')
        for selector in ['nrmse_full','task_harm','combined']:
            if selector=='combined':
                x=scores.combined.dropna()
                if x.empty:continue
                chosen=x.index[x==x.max()]
            else:
                x=one[selector]; chosen=x.index[x==x.min()]
            for purpose,h in g.groupby('purpose'):
                h=h.set_index('method'); vals=h.loc[chosen,'loss']
                selection.append(dict(dataset=g.dataset.iloc[0],group_id=gid,selector=selector,
                    selected_methods=';'.join(chosen),purpose=purpose,label=h.label.iloc[0],unit=h.unit.iloc[0],
                    selected_loss_best=vals.min(),selected_loss_worst=vals.max(),group_best_loss=h.loss.min(),
                    extra_loss_best=vals.min()-h.loss.min(),extra_loss_worst=vals.max()-h.loss.min(),
                    evaluation='retrospective same-result selection, not independent validation'))
    save('all_group_rankings',pd.DataFrame(group_rank));save('selection_actual_losses',pd.DataFrame(selection))
    selection_df=pd.DataFrame(selection)
    select_summary=[]
    for selector,g in selection_df.groupby('selector'):
        for fam,mask in [('ML',g.purpose.str.startswith('TASK')),('SCI',~g.purpose.str.startswith('TASK'))]:
            sub=g[mask]
            select_summary.append(dict(selector=selector,family=fam,groups=sub.group_id.nunique(),
                any_selected_excess_groups=sub[sub.extra_loss_worst>1e-12].group_id.nunique(),
                all_selected_excess_groups=sub[sub.extra_loss_best>1e-12].group_id.nunique()))
    save('selection_summary',pd.DataFrame(select_summary))
    # Only current Forest rows; join by dataset, input hash/indices, bits and size.
    costs=read_csv('reports/rp1_recovery_evaluation_v1/cost_comparison.csv')
    attacks=read_csv('reports/rp1_recovery_evaluation_v1/robustness_summary.csv')
    cr=costs[(costs.dataset=='D24')&(costs.input_rows==512)&(costs.message_bits==64)&costs.scale_rows.isna()]
    ar=attacks[(attacks.configuration=='selected')&(attacks.input_rows==512)&(attacks.message_bits==64)&(attacks.attack=='update')&(attacks.level==50)]
    joint=[]
    for m in ['HGW','NSHGW','QIM','GAHSW','SCPW']:
        c=cr[cr.method==m].iloc[0];a=ar[ar.method==m].iloc[0]
        ca=audit[(audit.dataset=='D24')&(audit.method==m)].iloc[0]
        indices=np.asarray(records['D24',m]['input_indices'],dtype=np.int64)
        array_hash=hashlib.sha256(str((indices.shape,indices.dtype.str)).encode()+np.ascontiguousarray(indices).tobytes()).hexdigest()
        # Cost code hashes arrays; audit code hashes JSON. Compare equivalent data,
        # not different serialization hashes. Native timing excludes scaled subsets.
        assert c.input_sha256==ca.input_sha256 and c.indices_sha256==array_hash
        for i in range(3):
            native=read_json(f'results/rp1_recovery_evaluation_v1/cost/D24/{m}/native/r{i}.json')
            assert native['matches_registered_product'] and native['ber']==0
        u=cf[(cf.dataset=='D24')&(cf.method==m)].iloc[0]
        joint.append(dict(method=m,rows=512,message_bits=64,macro_f1_drop_pp=u.task_change,
            update50_BER=a.BER_mean,embed_ms=1000*c.embed_seconds_median,
            extract_ms=1000*c.extract_seconds_median,side_bytes=u.side_bytes_mean,
            decoder_failure_fraction=a.decoder_failure_fraction))
    save('forest_selection_cost_attack',pd.DataFrame(joint))

    panels=select_panels(cf);dump('panels',panels)
    panel_results=[];detail=[];stability=[];panel_rows=[]
    for panel in panels:
        pid=panel['panel'];ms=panel['methods'];ds=panel['datasets']
        sub=long[long.method.isin(ms)&long.dataset.isin(ds)].copy()
        assert all(g.method.nunique()==len(ms) for _,g in sub.groupby(['dataset','purpose']))
        assert all(g.group_id.nunique()==1 for _,g in sub.groupby('dataset'))
        sub=add_scores(sub,['dataset','purpose']);sub['panel']=pid;detail.append(sub)
        base=aggregate(sub);base['panel']=pid
        counts={fam:sub[sub.family==fam].dataset.nunique() for fam in ['ML','SCI']}
        panel_rows.append(dict(panel=pid,methods=len(ms),datasets=len(ds),ML_datasets=counts['ML'],SCI_datasets=counts['SCI'],
                               dataset_ids=';'.join(ds),method_ids=';'.join(ms)))
        for w in [.25,.5,.75]:
            a=aggregate(sub,w);a['panel']=pid;a['variant']='weight';a['setting']=str(w);stability.extend(a.to_dict('records'))
        for d in ds:
            a=aggregate(sub[sub.dataset!=d]);a['panel']=pid;a['variant']='leave_dataset_out';a['setting']=d;stability.extend(a.to_dict('records'))
        a=aggregate(sub,col='rank_score');a['panel']=pid;a['variant']='rank_normalization';a['setting']='midrank';stability.extend(a.to_dict('records'))
        # Removing a competitor recomputes min/max, exposing dependence on candidate set.
        if len(ms)>2:
            for m in ms:
                ab=add_scores(sub[sub.method!=m],['dataset','purpose'])
                a=aggregate(ab);a['panel']=pid;a['variant']='leave_method_out';a['setting']=m;stability.extend(a.to_dict('records'))
        for r in base.to_dict('records'):
            c=cf[cf.method.eq(r['method'])&cf.dataset.isin(ds)]
            r.update(ML_datasets=counts['ML'],SCI_datasets=counts['SCI'],
              max_classification_drop_pp=c.loc[c.primary_metric.eq('macro_f1_drop_pp'),'task_harm'].max(),
              max_regression_increase_percent=c.loc[c.primary_metric.str.contains('relative|increase',case=False),'task_harm'].max(),
              side_bytes_min=c.side_bytes_mean.min(),side_bytes_max=c.side_bytes_mean.max(),
              message_bits_min=c.message_bits.min(),message_bits_max=c.message_bits.max())
            panel_results.append(r)
    st=pd.DataFrame(stability);rankings=pd.DataFrame(panel_results)
    for var,label in [('weight','weight'),('leave_dataset_out','LOO'),('rank_normalization','ranknorm')]:
        q=st[st.variant==var].groupby(['panel','method'])['rank'].agg(['min','max']).rename(columns={'min':label+'_rank_min','max':label+'_rank_max'})
        rankings=rankings.merge(q,on=['panel','method'],how='left',validate='one_to_one')
    counts=st[st.variant=='leave_dataset_out'].groupby(['panel','method'])['rank'].count().rename('LOO_valid_cases')
    rankings=rankings.merge(counts,on=['panel','method'],validate='one_to_one')
    rankings=rankings.sort_values(['panel','rank','ML_rank','method'])
    save('panel_rankings',rankings);save('panel_metric_scores',pd.concat(detail,ignore_index=True));save('ranking_stability',st);save('panel_coverage',pd.DataFrame(panel_rows))
    coverage=[]
    for m,g in cf.groupby('method'):
        applicable=full[full.method==m]
        coverage.append(dict(method=m,current_configurations=len(g),datasets=g.dataset.nunique(),
            ML_datasets=long[(long.method==m)&(long.family=='ML')].dataset.nunique(),
            SCI_datasets=long[(long.method==m)&(long.family=='SCI')].dataset.nunique(),
            comparable_datasets=applicable[applicable.candidate_count>1].dataset.nunique(),
            panels=';'.join(p['panel'] for p in panels if m in p['methods']),
            unranked_reason='' if any(m in p['methods'] for p in panels) else '没有同一对手在至少两个数据集满足共同条件；保留逐数据集排名'))
    save('method_coverage',pd.DataFrame(coverage))
    # Absolute differences, not just counts of reversals.
    strict=pairs[pairs.same_restricted_conditions].copy();save('omission_distortion_all_pairs',strict)
    psummary=strict.groupby(['dataset','primary_metric','relation']).agg(method_pairs=('method_a','size'),max_absolute_task_loss_gap=('task_harm_difference',lambda x:x.abs().max()),separated_repeat_ranges=('repeat_ranges_separated','sum')).reset_index()
    save('omission_distortion_by_dataset',psummary)
    save('omission_model_science_all',model_science)
    msrows=[]
    for d,g in model_science.groupby('dataset'):
        blind=g[g.pattern=='task_equal_science_changed'];same=g[g.pattern=='both_unchanged']
        msrows.append(dict(dataset=d,dataset_name=g.dataset_name.iloc[0],configurations=len(g),
            task_equal_science_changed=len(blind),both_unchanged=len(same),metric=g.science_metric.iloc[0],unit=g.science_unit.iloc[0],
            changed_min=blind.science_change.min(),changed_max=blind.science_change.max(),
            methods=';'.join(blind.method)))
    save('omission_model_science_summary',pd.DataFrame(msrows))
    scope=scope.merge(cf[['dataset','method','group_id','message_bits','input_rows']],on=['dataset','method'],validate='one_to_one')
    scope['input_rmse_gap_pp']=scope.input_task_rmse_increase_percent-scope.full_task_rmse_increase_percent
    scope['input_label_gap_pp']=scope.input_label_change_percent-scope.full_label_change_percent
    scope['modified_label_gap_pp']=scope.modified_label_change_percent-scope.full_label_change_percent
    save('omission_scoring_scope_all',scope)
    scsummary=scope.groupby(['dataset','dataset_name']).agg(configurations=('method','size'),
        input_rmse_greater=('input_rmse_gap_pp',lambda x:(x>1e-12).sum()),
        input_label_greater=('input_label_gap_pp',lambda x:(x>1e-12).sum()),
        max_input_rmse_gap_pp=('input_rmse_gap_pp','max'),max_input_label_gap_pp=('input_label_gap_pp','max'),
        max_modified_label_gap_pp=('modified_label_gap_pp','max')).reset_index()
    save('omission_scoring_scope_summary',scsummary)
    # Definition coverage is explicit: unscored supplementary uses are not zeros.
    used=set(long.purpose);definitions['score_status']=definitions.canonical_id.map(lambda x:'科学计算主分' if x in used else '另表，不计主综合分')
    for i,r in definitions.iterrows():
        if r.family=='固定模型预测' and int(r.definition_id[3:])<=24:definitions.loc[i,'score_status']='主任务分（科学计算主任务除外）'
    save('definition_score_scope',definitions)
    protocol=dict(version='v1',purpose='为数值型数据所有者提供方法及参数选择依据，保留扩展能力',
      configuration='current minimum-verified-budget, saved BER=0; frozen messages/inputs; not a globally optimal budget',
      loss='max(0, mean signed ML change); mean nonnegative scientific output difference',
      score='100*(1-(L-min)/(max-min)); exact equality => 100 for all; singleton => NA',
      aggregation='equal purposes per dataset, equal datasets per family, 0.5 ML + 0.5 SCI',
      comparison='same group_id: dataset/input+indices/message bits/task scoring+reference; method-specific auxiliary information/export policies remain disclosed',
      panel_selection='greedy maximize newly covered methods times common datasets; ties total pairs then method IDs; only inputs/coverage, no outcomes',
      missing='no imputation; complete common panels; absent family => combined NA',
      science_main_metrics=SCI,other_science=['D04 MHW membership','D04 DHW RMSE','D25 slope RMSE'],
      supplementary='training, anomaly, re-clustering, extra model, QRS and secondary signal metrics remain separate; no historical configurations mixed',
      stability=['ML weight .25/.5/.75','leave one dataset out, fixed normalization bounds','midrank normalization','leave one method out with recomputed bounds'],
      artifacts='CSV/JSON product identifiers matched to frozen registry; previous binary hash audit reused, binary files not rehashed this run',
      interpretation='relative retrospective scores, not usability percentages, confidence intervals, or independent prediction of new-data performance')
    dump('protocol',protocol);dump('sources',SOURCES)
    # Mathematical and completeness checks, including explicit zero/missing cases.
    assert np.array_equal(norm([0,0]),[100,100])
    assert np.array_equal(norm([0,1,2]),[100,50,0])
    assert np.allclose(norm([.001,.002,.004]),norm([1,2,4]))
    assert full.score.dropna().between(-1e-9,100+1e-9).all()
    assert rankings.combined.dropna().between(-1e-9,100+1e-9).all()
    for (pid,d,u),g in pd.concat(detail).groupby(['panel','dataset','purpose']):
        assert not g.score.isna().any()
        assert np.isclose(g.score.max(),100)
        if g.loss.nunique()>1:assert np.isclose(g.score.min(),0)
    verification=dict(configurations=len(cf),methods=cf.method.nunique(),datasets=cf.dataset.nunique(),
        matched_saved_products=len(identities),purpose_values=len(long),science_purposes=long[long.family=='SCI'].purpose.nunique(),
        ML_datasets=long[long.family=='ML'].dataset.nunique(),SCI_datasets=long[long.family=='SCI'].dataset.nunique(),
        multi_method_groups=sum(g.method.nunique()>1 for _,g in full.groupby('group_id')),
        panels=len(panels),methods_in_panels=len(set(m for p in panels for m in p['methods'])),
        checks='PASS: registry identities, source means, purpose uniqueness, complete panels, score bounds and normalization properties',
        new_embedding_runs=0,new_training_runs=0,new_attacks=0)
    dump('verification',verification)
    render(cf,long,full,rankings,panel_rows,coverage,msrows,scsummary,strict,scope,verification,model_science,pd.DataFrame(select_summary),pd.DataFrame(joint))
    print(json.dumps(verification,ensure_ascii=False,indent=2))

def render(cf,long,full,rankings,panels,coverage,msrows,scsummary,strict,scope,verification,model_science,select_summary,joint):
    # Separate concise report and complete tables; links are all local/reproducible.
    tables=['# RP1 用途综合得分：定义与完整排名\n\n更新：2026-11-04。来源为当前成功配置，不混入旧参数。\n',
      '## 1. 分数定义\n\nL：固定模型为 max(0, 三份现有成品的平均退化量)；科学计算为三份成品输出差异的均值。分类采用宏F1下降百分点，回归采用RMSE相对增加百分比；科学指标保留各自单位。\n\n',
      '$$s=100[1-(L-L_{min})/(L_{max}-L_{min})].$$\n\n同一组全部相等时统一100分，标注无区分度；单个候选无分数。100分仅表示组内相对最优，不等于输出未变化。先在每个数据集内对不同用途等权，再在每类内对数据集等权。\n\n',
      '$$S=0.5S_{ML}+0.5S_{SCI}.$$\n\n这是回顾性的相对排序协议，不是领域可用标准或已验证的新指标理论。不能把100分解释为可用率。不同组的分数不可横向比较。\n\n',
      'ML采用20个数据集的固定分类／回归／预测／POD主任务；SCI采用12个数据集的19项计算／信号主指标。原均值／方差、训练、异常检测、重新聚类、QRS及补充模型另表保留；它们没有被当作零损失填入主分。训练证据目前仅少量方法，不能据此让这些方法多得分。\n\n',
      '科学计算包括：OISST事件及DHW；PDE速度与散度；功率电量；空气日均值与峰时集合；混凝土水胶比；HAR合向量与频谱；ERA5时间／空间差分；CAMELS累计流量；PTB波形／差分；RNA Top20；Gas响应排序；DEM坡度／坡向（原坡度≥1°）。同一用途的RMSE/MAE不重复加权。\n\n',
      '比较条件固定输入、消息位数、评分范围及无水印参考。辅助信息字节数、原始访问、导出规则和实际修改范围逐项披露，不声称只改变算法的严格因果实验。可进一步限制条件的分析见遗漏报告。重复是已有消息／密钥重复，不作为独立数据集。\n\n',
      '## 2. 排名范围\n\n以下共同数据集组只根据比较条件与覆盖确定：依次最大化“新增覆盖方法数×共同数据集数”，不读取分数选组。各组包括其全部共同数据集。不是把同一方法在不同组的排名再次平均。\n\n',
      md(pd.DataFrame(panels)[['panel','methods','datasets','ML_datasets','SCI_datasets','dataset_ids']].rename(columns={'panel':'组','methods':'方法数','datasets':'数据集数','ML_datasets':'ML数据集','SCI_datasets':'SCI数据集','dataset_ids':'完整数据集ID'})),
      '\n## 3. 全部29种方法覆盖\n\n',md(pd.DataFrame(coverage).rename(columns={'method':'方法','current_configurations':'当前配置','datasets':'数据集','ML_datasets':'ML','SCI_datasets':'SCI','comparable_datasets':'有组内对手的数据集','panels':'跨数据集排名组','unranked_reason':'未排名原因'}))]
    for p in panels:
        r=rankings[rankings.panel==p['panel']]
        cols=['method','ML','SCI','combined','rank','max_classification_drop_pp','max_regression_increase_percent']
        tables += [f"\n## {p['panel']}：完整排名\n\n同组{p['methods']}种方法，{p['datasets']}个共同数据集；ML {p['ML_datasets']}个、SCI {p['SCI_datasets']}个。\n\n",
           md(r[cols].rename(columns={'method':'方法','ML':'ML分','SCI':'SCI分','combined':'综合分','rank':'名次','max_classification_drop_pp':'最大F1下降/百分点','max_regression_increase_percent':'最大RMSE增幅/%'}))]
        sr=r[['method','LOO_valid_cases','ranknorm_rank_min']].copy()
        for a,b,label in [('weight_rank_min','weight_rank_max','权重改变后名次'),('LOO_rank_min','LOO_rank_max','移除数据集后名次'),('side_bytes_min','side_bytes_max','辅助信息字节范围')]:
            sr[label]=[f'{x:.6g}—{y:.6g}' if pd.notna(x) else '—' for x,y in zip(r[a],r[b])]
        tables+=['\n稳定性与辅助信息：\n\n',md(sr.rename(columns={'method':'方法','LOO_valid_cases':'可计算的移除情形数','ranknorm_rank_min':'名次归一化后的排名'}))]
    tables+=['\n## 4. 完整结果与复算\n\n每个方法每个数据集的具体参数、消息长度、原始变化、修改字段、辅助信息均保留，不只展示入选案例。\n\n',
      '- [529配置与比较条件](../reports/rp1_utility_score_v1/all_configuration_metrics.csv)\n',
      '- [全部具体参数与输入形状](../reports/rp1_utility_score_v1/configuration_parameters.json)（parameter为空只表示没有独立搜索参数；完整parameters仍保留）\n',
      '- [全部用途原始变化及范围](../reports/rp1_utility_score_v1/purpose_values.csv)\n',
      '- [按22个数据集展开的全部方法数值表](RP1_Utility_Score_Raw_Results.md)\n',
      '- [逐数据集、逐用途、全部组内分数与排名](../reports/rp1_utility_score_v1/all_group_purpose_scores.csv)\n',
      '- [逐条件组ML／SCI／综合排名](../reports/rp1_utility_score_v1/all_group_rankings.csv)\n',
      '- [共同数据集排名CSV](../reports/rp1_utility_score_v1/panel_rankings.csv)\n',
      '- [逐项归一化上下界及原始差距](../reports/rp1_utility_score_v1/panel_metric_scores.csv)\n',
      '- [所有权重、移除数据集、名次归一化、移除方法结果](../reports/rp1_utility_score_v1/ranking_stability.csv)\n',
      '- [52项原定义与计分范围对应](../reports/rp1_utility_score_v1/definition_score_scope.csv)\n',
      '- [固定协议](../reports/rp1_utility_score_v1/protocol.json) · [复算脚本](../scripts/rp1/utility_score_v1.py) · [核验结果](../reports/rp1_utility_score_v1/verification.json)\n\n',
      '归一化会放大非常小的差距；原始变化列必须与排名一起阅读。全体并列不提供区分信息。换权重或移除数据集导致名次改变，说明选择依赖需求／数据，不能据一个总分宣称通用冠军。移除数据集后某一类为空时综合分记NA，名次范围仅统计可计算情形；P09只有一种可计算的移除情形，不能据此声称稳定。新增数据集沿用用途登记和计算接口，新增归一化上下界，不直接继承旧排名。\n']
    (DOC/'RP1_Utility_Composite_Score_Rankings.md').write_text(''.join(tables))
    raw=['# RP1 用途得分对应的原始结果：全部22个数据集\n\n更新：2026-11-04。529个当前成功配置；全部无攻击保存后BER=0。\n\n',
       '每表按比较条件组、组内用途名次、方法排序；组编号只在当前数据集内有效。两类都有时按综合分排序，只有一类时按该类用途分排序，不据此填补综合分。单个候选不排名。不同组不直接比较名次。任务变化为带符号均值，负值表示改善；SCI列为计算输出变化，不代表对真实目标的错误。三份已有成品的最小—最大值及完整参数见[用途明细](../reports/rp1_utility_score_v1/purpose_values.csv)和[参数表](../reports/rp1_utility_score_v1/configuration_parameters.json)。\n\n',
       '[综合得分定义与跨数据集排名](RP1_Utility_Composite_Score_Rankings.md)。主排名不包含原始表示转换造成的变化；这里只列X0→Xw水印增量。\n']
    for d,c in cf.groupby('dataset'):
        g=long[long.dataset==d]
        labels={p:(('宏F1下降/百分点' if h.primary_metric.iloc[0]=='macro_f1_drop_pp' else '预测RMSE相对增加/%') if p.startswith('TASK') else f'{h.label.iloc[0]} [{h.unit.iloc[0]}]') for p,h in g.groupby('purpose')}
        labels['E2-03']='MHW成员变化/%';labels['E2-22']='坡度变化RMSE/度'
        values=g.pivot(index='method',columns='purpose',values='signed_change').rename(columns=labels)
        base=c[['method','group_id','input_rows','message_bits','side_bytes_mean']].set_index('method')
        gids={gid:f'G{i+1:02d}' for i,gid in enumerate(sorted(c.group_id.unique()))}
        base['group']=base.group_id.map(gids)
        # Rank separately within each input/message/reference group.
        ranks=[]
        for gid,h in full[full.dataset==d].groupby('group_id'):
            a=aggregate(h).set_index('method')
            a['rank']=a['rank'].fillna(a['ML_rank']).fillna(a['SCI_rank'])
            ranks.append(a[['rank']])
        base=base.join(pd.concat(ranks)).join(values).sort_values(['group','rank','method'])
        base=base.drop(columns='group_id').reset_index()
        base=base.rename(columns={'method':'方法','input_rows':'输入首维','message_bits':'消息/bit','side_bytes_mean':'辅助字节均值','group':'比较组','rank':'组内用途名次'})
        basis='ML与SCI各50%' if set(g.family)=={'ML','SCI'} else ('ML用途分' if 'ML' in set(g.family) else 'SCI用途分')
        raw += [f'\n## {d} {c.dataset_name.iloc[0]}\n\n排序依据：{basis}。输入首维沿用登记形状：表格为行，序列或网格可能为帧／网格第一维，不等同总数值单元数。\n\n',md(base)]
    (DOC/'RP1_Utility_Score_Raw_Results.md').write_text(''.join(raw))
    report=['# RP1 用途评价遗漏分析与综合排名\n\n更新：2026-11-04。目标：为数值型数据所有者提供方法及参数选择依据，并具备扩展能力。\n\n',
      f"本轮复用{verification['configurations']}个当前配置、{verification['matched_saved_products']}份成品对应记录；新增嵌入、训练和攻击均为0。登记29种消息／指纹方法、22个数据集。零水印与仅检测接口不套用此BER前提的排名。\n\n",
      '## 1. 只看一种评价会遗漏什么\n\n',
      '| 仅看的结果 | 会遗漏什么 | 本轮完整分析 | 对选择的意义 |\n|---|---|---|---|\n',
      f'| 数值误差 | 误差更小的方法，任务退化未必更小 | 进一步限制条件后{len(strict)}个方法对：同序{sum(strict.relation=="agree")}、反序{sum(strict.relation=="reverse")}、并列{sum(strict.relation=="tie")}；这些不是独立试验 | 必须同时查任务实际差值；小幅反序不等于严重错误选择 |\n',
      f'| 模型得分 | 表达排序、频谱等其他计算输出 | 10个数据集{len(model_science)}个配置中，{sum(model_science.pattern=="task_equal_science_changed")}个模型得分保持而科学指标变化，{sum(model_science.pattern=="both_unchanged")}个两者均保持 | 用途涉及这些输出时，增加对应指标；仅分类用途可以继续并列 |\n',
      '| 全体平均值 | 被处理批次及读取其历史窗口的任务变化 | 完整覆盖20个固定任务数据集；下表逐数据集报告局部与总体差值 | 同时查全体和目标批次；不同方法局部样本不同，不直接据此公平排名 |\n\n',
      '### 模型得分与科学计算：全部10个数据集\n\n',
      md(pd.DataFrame(msrows).drop(columns=['methods']).rename(columns={'dataset':'数据集ID','dataset_name':'数据集','configurations':'配置数','task_equal_science_changed':'模型不变但计算变化','both_unchanged':'两者均不变','metric':'代表计算指标','unit':'单位','changed_min':'变化最小','changed_max':'变化最大'})),
      '\n这部分沿用已有代表指标以核对之前的发现；综合分另按19项科学用途等权计算，不能混淆两者的分母。\n\n',
      '### 完整评分与局部评分：全部20个数据集\n\n',md(scsummary.rename(columns={'dataset':'数据集ID','dataset_name':'数据集','configurations':'配置','input_rmse_greater':'相关记录RMSE增幅更大','input_label_greater':'相关记录标签变化更大','max_input_rmse_gap_pp':'RMSE增幅差最大/百分点','max_input_label_gap_pp':'标签变化差最大/百分点','max_modified_label_gap_pp':'修改记录标签差最大/百分点'})),
      '\n相关记录按输入／时间窗口依赖确定；实际修改记录由方法决定，是解释性诊断。空值表示该项无现有结果或任务不采用该指标，不是零；例如PTB-XL多标签任务未提供本表的单标签变化率。差值均为局部变化率减全体变化率；计数用1e-12数值容差，不是用途合格阈值。\n\n',
      '### 原始差异与反例\n\n',
      '- Appliances：GAHSW数值NRMSE 0.004325、NSHGW 0.014960；预测RMSE相对变化分别+0.009526%、−0.059216%。数值误差不能保证任务排名，但实际退化很小。\n',
      '- RNA-Seq同条件下Li2005、Sion、Zhang分类宏F1下降均为0；Top20集合损失分别0%、2.375%、0.166667%。如果目标是保留表达排序，可优先保留Li2005当前配置；只要求当前分类性能，则三者仍可并列。\n',
      '- Ontology在Beijing、ERA5、CAMELS全体RMSE增幅分别24.203%、58.5794%、0.0370869%，相关记录增幅36.3746%、117.831%、0.503037%。全体评分不能直接代表每批数据；HGW、NSHGW、QIM在Forest修改记录上的类别变化仍为0，作为反例。\n\n',
      '## 2. 综合得分与稳定性\n\n[完整定义与全部排名](RP1_Utility_Composite_Score_Rankings.md)。主分为机器学习与科学计算各占50%；先在同一数据集内对用途等权，再在每类内对数据集等权。跨数据集排名均固定共同方法及数据集；不能把组间100分直接比较。\n\n',
      md(rankings[rankings.panel.isin(['P01','P02'])][['panel','method','ML','SCI','combined','rank','weight_rank_min','weight_rank_max','LOO_rank_min','LOO_rank_max','ranknorm_rank_min']].rename(columns={'panel':'比较组','method':'方法','ML':'ML分','SCI':'SCI分','combined':'综合分','rank':'排名','weight_rank_min':'权重最好','weight_rank_max':'权重最差','LOO_rank_min':'移除数据集最好','LOO_rank_max':'移除数据集最差','ranknorm_rank_min':'名次归一化排名'})),
      '\n以上是覆盖较大的前两组；其余7组、全部29方法覆盖与不能跨数据集排名的原因见完整排名文档。该比较没有统一方法内部扰动参数，而是比较各自当前成功配置。辅助信息等要求应在使用时继续筛选。\n\n',
      '## 3. 增加评价后，实际选择怎样变化\n\n',
      md(select_summary.rename(columns={'selector':'选择依据','family':'被检查用途','groups':'条件组数','any_selected_excess_groups':'候选中有方法未达到该用途最小损失','all_selected_excess_groups':'候选全部未达到某项用途最小损失'})),
      '\n选择依据nrmse_full为全体数值误差最小，task_harm为主任务退化最小，combined为本组ML与SCI各50%的得分最高。每次保留全部并列；一组有多项科学用途时，只要其中一项存在额外损失即计入，但同组只计一次。ML仅有20个数据集，因此这里62组，不能与包含OISST/DEM科学主任务的69组混用。\n\n',
      '**完整评价不是让所有指标同时最好。** 在32个同时具有ML和SCI的多方法组中，按综合分选择仍有6组不能保证最低ML损失、4组不能保证每项SCI损失都最小。它在不同用途间分配权重；用途单一时应直接看对应分项。把本表当作回顾性取舍分析，不当作独立推荐准确率。\n\n',
      '## 4. 有证据支持的选择结论\n\n',
      '| 使用需求 | 当前结果与选择 | 代价、反例及范围 |\n|---|---|---|\n',
      '| 同时保持固定模型性能和科学计算结果，候选符合P01输入／消息条件 | Li et al. (2005)本地指纹适配综合93.1386分；在8方法、15共同数据集中第1。三组权重、逐个移除数据集、平均名次归一化均保持第1，可作为该组优先检查配置 | 不是通用冠军；Huang的SCI分88.7087高于Li的87.8161。只看科学计算时可能选Huang。Li在本组仍有非零输出变化；指纹功能、消息和提取需求须符合使用场景 |\n',
      '| 以用途保持为主，候选符合P02条件 | NSHGW 99.3503分、HGW 99.2632分，是7方法、17共同数据集中的前两名；ML权重75%时HGW第一，SCI权重75%时NSHGW第一 | 分差仅0.0871，不能据此排除另一种。移除单数据集后HGW名次可到第3；WATERMILL在该组ML分反而最高。依据具体用途、辅助信息与成本继续筛选 |\n',
      '| 需要保持RNA-Seq的Top20表达排序 | Li2005、Sion、Zhang当前同条件配置分类F1均保持；Top20集合损失为0%、2.375%、0.166667%。该用途下优先保留Li2005当前配置 | 若只运行当前分类器，三者仍可并列。零集合损失不表示全部表达值、全部排序均不变，也不是在全部方法中唯一最优 |\n',
      '| Forest发布后经常发生数值更新 | 相同512条输入、64位消息下，HGW、NSHGW、QIM、GAHSW、SCPW固定分类宏F1均未下降，其中GAHSW小幅改善；50%更新BER与成本见下表。抗更新优先时，GAHSW／SCPW比HGW／NSHGW更值得检查 | GAHSW嵌入更慢且辅助信息更大；GAHSW在局部类别保持要求下不能直接替代SCPW。结论仅针对本次更新规则与强度，不能推广成所有攻击的总排名 |\n\n',
      md(joint.rename(columns={'method':'方法','rows':'记录数','message_bits':'消息位数','macro_f1_drop_pp':'宏F1下降/百分点','update50_BER':'50%更新BER','embed_ms':'嵌入/ms','extract_ms':'提取/ms','side_bytes':'辅助信息/字节','decoder_failure_fraction':'解码失败比例'})),
      '\n这解释了三个主实验的关系：用途综合分帮助筛选数据影响较小的候选；具体攻击和成本仍可能改变最终选择。上述数字来自已保存的当前配置结果，不是重新计时或重新攻击。\n\n',
      '## 5. 综合分本身暴露出的限制\n\n',
      '- **两方法组容易形成极端分数。** 例如P03中Sion综合83.4615分，但其Bike任务RMSE仍增加258.636%；这个分数只说明相对Ontology的整体位置，不表示代价小。原始变化不可省略。\n',
      '- **归一化方式会影响前几名。** P04的min–max得分第一为WATERMILL，改用平均名次归一化后为NSHGW；因此不将该组第一名写成稳定推荐。\n',
      '- **极小变化也可被拉成很大的分差。** P01的PDEBench任务退化最大差只有约0.000007个百分点的RMSE相对增幅，却仍映射到0—100分；同一任务原始差值已完整附上。不靠人为可用阈值把它改写成严重损害。\n',
      '- **候选集合也影响排序。** P02去掉QIM并重新归一化，第一名由NSHGW变为HGW；首版因此固定比较集合和上下界，新方法加入时应发布新的比较版本。\n\n',
      '综合得分已实现并经过上述敏感性检查，适合概括相对位置；本轮没有证明它在所有场景优于平均名次，也没有证明它能自动推荐未测试的数据集。稳定分组结论与指定用途实例已经可以用于缩小候选范围。\n\n',
      '## 6. 分析文件与证据范围\n\n',
      '- [数值误差与任务反序：所有方法对](../reports/rp1_utility_score_v1/omission_distortion_all_pairs.csv) · [逐数据集统计及差异大小](../reports/rp1_utility_score_v1/omission_distortion_by_dataset.csv)\n',
      '- [模型与科学计算：全部配置](../reports/rp1_utility_score_v1/omission_model_science_all.csv)\n',
      '- [全体与局部：全部配置](../reports/rp1_utility_score_v1/omission_scoring_scope_all.csv)\n',
      '- [按数值误差、任务指标及综合分选择后，各用途的实际损失](../reports/rp1_utility_score_v1/selection_actual_losses.csv)\n\n',
      '所有选择比较均为已有结果上的回顾性检查。综合分在自己的目标上占优并不能证明新数据推荐有效；因此报告实际用途损失、权重敏感性、反例，不把排名变化自动写成研究优势。需要独立验证时，优先补已有ERA5独立年份当前QIM强度1，旧强度10不用于排除新配置。鲁棒性仍只引用Forest对应配置。\n']
    (DOC/'RP1_Utility_Omissions_and_Score_Analysis.md').write_text(''.join(report))

if __name__=='__main__':main()
