"""All-current-purpose analysis of saved results, with historical uses separate."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_experiment2_systematic_v1'
EPS=1e-12  # floating equality only, never a usefulness cutoff
def read(p):return json.loads((ROOT/p).read_text())
def save(n,x):
    d=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)
    d.to_csv(OUT/n,index=False,encoding='utf-8-sig');return d
def get(d,p):
    prefix,last=p.rsplit('.',1)
    if prefix in d:return d[prefix][last]  # names such as PM2.5 are literal field keys
    for k in p.split('.'):d=d[k]
    return d
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/configuration_metrics.csv')
    registry={(r['dataset'],r['method']):r for r in read('configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations']}
    metricmap=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/metric_mapping.csv')
    datasets=df[['dataset','dataset_name']].drop_duplicates().sort_values('dataset').dataset.tolist()
    primary={d:f'E2-{i+1:02}' for i,d in enumerate(datasets)}
    science={
     'D07':[(27,'speed.rmse'),(28,'divergence.rmse')],
     'D18':[(29,'temperature_increment.rmse'),(30,'temperature_adjacent_difference.rmse')],
     'D19':[(31,'runoff_depth32_mm.rmse')],
     'D20':[(33,'waveform.rmse'),(34,'time_derivative.rmse')],
     'D25':[(37,'all_interior.aspect_degrees.rmse')],
     'D21':[(38,'top20_overlap.mean')],
     'D14':[(39,'acc_magnitude_rmse.rms'),(40,'acc_spectrum_tv.mean')],
     'D09':[(41,'unmetered_energy_delta.rms')],
     'D13':[(42,'water_binder_ratio_delta.rms')],
     'D22':[(43,'standardized_response_rmse.rms')],
     'D10':[(44,'PM2.5__daily_mean_delta.rms'),(45,'PM2.5__peak_time_set_loss.mean')]}
    rows=[];anomaly=[];fixed=[];supp=[];acc=[];sources={};rawrecords={}
    def emit(r,ck,id,value,path,extra='',control=None,marked=None):
        rows.append(dict(definition_id=id,dataset=r.dataset,method=r.method,repeat=ck['repeat'],
            group=r.restricted_group_id,variant=extra,value=value,control=control,marked=marked,
            source=r.source,metric_path=path,artifact_sha256=ck['artifact_sha256']))
    for r in df.itertuples():
        rec=read(r.source);rawrecords[r.dataset,r.method]=rec
        sources[r.source]=hashlib.sha256((ROOT/r.source).read_bytes()).hexdigest()
        for ck,registered in zip(rec['checks'],registry[r.dataset,r.method]['configurations'],strict=True):
            assert ck['artifact_sha256']==registered['artifact_sha256']['candidate.npz']
            assert ck['saved_product']==registered['saved_product']
            t=ck['task']['watermark'];emit(r,ck,primary[r.dataset],t['primary'],'task.watermark.primary')
            ref,mark=t['reference_metrics'],t['marked_metrics']
            acc.append(dict(dataset=r.dataset,method=r.method,repeat=ck['repeat'],
                            reference_metrics=json.dumps(ref),marked_metrics=json.dumps(mark),
                            absolute_RMSE_change=t.get('rmse_absolute_change'),primary=t['primary']))
            if r.dataset=='D04':emit(r,ck,'E2-26',t['DHW_change_rmse'],'task.watermark.DHW_change_rmse')
            for no,path in science.get(r.dataset,[]):
                value=get(ck['science']['watermark'],path)
                if no==38:value=100*(1-value)
                emit(r,ck,f'E2-{no:02}',value,'science.watermark.'+path)
            if r.dataset=='D15':
                a=ck['supplementary']['anomaly']['watermark'];b=a['metrics_before'];w=a['metrics_after']
                emit(r,ck,'E2-46',100*(b['ap']-w['ap']),'supplementary.anomaly.watermark.ap',control=b['ap'],marked=w['ap'])
                emit(r,ck,'E2-47',100*(w['fpr']-b['fpr']),'supplementary.anomaly.watermark.fpr',control=b['fpr'],marked=w['fpr'])
                anomaly.append(dict(method=r.method,repeat=ck['repeat'],group=r.restricted_group_id,
                    auroc_before=b['auroc'],auroc_after=w['auroc'],AP_before=b['ap'],AP_after=w['ap'],
                    FPR_before=b['fpr'],FPR_after=w['fpr'],recall_before=b['recall'],recall_after=w['recall'],
                    score_delta_rmse=a['score_delta_rmse'],modified_normal=ck['supplementary']['modified_normal_records'],
                    modified_anomaly=ck['supplementary']['modified_anomaly_records'],normal=b['normal'],anomaly=b['anomaly'],
                    fixed_threshold=ck['supplementary']['threshold']))
            if r.dataset=='D21':
                a=ck['supplementary']['fixed_cluster']['watermark'];value=a['reference']['ari']-a['candidate']['ari']
                emit(r,ck,'E2-48',value,'supplementary.fixed_cluster.watermark.ARI')
                fixed.append(dict(method=r.method,repeat=ck['repeat'],ARI_drop=value,changed_assignments=a['changed_assignments'],
                    silhouette_delta=a['delta']['silhouette'],squared_distance_delta_rmse=a['squared_distance_delta_rmse']))
        if r.dataset in ['D12','D22','D20','D21']:
            path=f'results/rp1_recovery_evaluation_v1/supplement/{r.dataset}/{r.method}/record.json'
            sr=read(path);sources[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
            for ck,mainck in zip(sr['checks'],rec['checks'],strict=True):
                assert ck['candidate_sha256']==mainck['artifact_sha256']
                z=ck['comparisons']['watermark'];meta=dict(dataset=r.dataset,method=r.method,repeat=ck['repeat'],source=path)
                if r.dataset in ['D12','D22']:
                    supp.append(dict(**meta,kind='supplement_model',primary=z['macro_f1_drop_pp'],
                        original_model_primary=mainck['task']['watermark']['primary'],
                        control_F1=z['reference']['macro_f1'],marked_F1=z['watermarked']['macro_f1']))
                elif r.dataset=='D20':
                    for lead in ['II','V5']:
                        ss=z[lead+'__sequence_changed'];value=100*ss['mean']
                        emit(r,mainck,'E2-35',value,'supplement.'+lead+'__sequence_changed',extra=lead)
                        supp.append(dict(**meta,kind='peaks',lead=lead,primary=value,
                            unmatched_fraction=z[lead+'__unmatched_peak_fraction']['mean'],
                            matched_MAE_ms=z[lead+'__matched_peak_mae']['mean'],
                            valid_n=z[lead+'__unmatched_peak_fraction']['valid_n'],
                            undefined_n=z[lead+'__unmatched_peak_fraction']['undefined_n']))
                else:
                    for z1 in z:
                        loss=z1['original_external']['ari']-z1['candidate_external']['ari']
                        ploss=1-z1['partition']['ari']
                        if z1['pair']=='selected':
                            emit(r,mainck,'E2-49',loss,'supplement.recluster.external_ARI')
                            emit(r,mainck,'E2-50',ploss,'supplement.recluster.partition_ARI')
                        supp.append(dict(**meta,kind='recluster',pair=z1['pair'],primary=loss,
                            partition_loss=ploss,aligned_changes=z1['aligned_changes'],
                            reference_start=z1['reference_start'],candidate_start=z1['candidate_start'],
                            centroid_rmse=z1['centroid_rmse']))
    measures=save('purpose_measurements.csv',rows)
    means=measures.groupby(['definition_id','dataset','method','group','variant'],dropna=False).agg(
        mean=('value','mean'),minimum=('value','min'),maximum=('value','max'),defined=('value','count')).reset_index()
    save('purpose_configurations.csv',means)
    summary=means.groupby(['definition_id','dataset','variant'],dropna=False).agg(configurations=('method','size'),
        minimum=('mean','min'),median=('mean','median'),maximum=('mean','max')).reset_index()
    save('purpose_summary.csv',summary)
    save('anomaly.csv',anomaly);save('fixed_clustering.csv',fixed);save('supplementary.csv',supp);save('raw_task_scores.csv',acc)
    # Every current task, including total vs representation controls, remains accessible.
    dst=[]
    for (d,dname,metric),g in df.groupby(['dataset','dataset_name','primary_metric']):
        dst.append(dict(dataset=d,name=dname,metric=metric,methods=len(g),minimum=g.task_change.min(),
            median=g.task_change.median(),maximum=g.task_change.max(),
            max_method=g.loc[g.task_change.idxmax(),'method'],
            positive=int((g.task_change>EPS).sum()),zero=int((g.task_change.abs()<=EPS).sum()),
            negative=int((g.task_change < -EPS).sum()),
            max_total_task_change=g.total_task_change.max(),max_representation_task_change=g.representation_task_change.max()))
    save('all_dataset_overview.csv',dst)
    df.to_csv(OUT/'all_configurations.csv',index=False)
    # All pairwise differences within the previously audited restricted conditions, no universal method rank.
    pairs=[]
    for group,g in df.groupby('restricted_group_id'):
        for a,b in itertools.combinations(g.itertuples(),2):
            pairs.append(dict(dataset=a.dataset,group=group,metric=a.primary_metric,a=a.method,b=b.method,
                loss_a=a.task_change,loss_b=b.task_change,difference_a_minus_b=a.task_change-b.task_change,
                ranges_separate=bool(a.task_min>b.task_max+EPS or b.task_min>a.task_max+EPS),
                message_bits=a.message_bits,input_shape=a.input_shape,original_required=a.original_required,
                auxiliary_bytes_a=a.side_bytes_mean,auxiliary_bytes_b=b.side_bytes_mean,
                modified_fraction_a=a.modified_fraction_full,modified_fraction_b=b.modified_fraction_full,
                warning='native selected configurations; actual distortion/auxiliary bytes need not match'))
    save('within_condition_pairs.csv',pairs)
    # Exact matched-pair audit for the repeated Sion/Hu comparison; no unrelated inputs are pooled.
    pa=pd.DataFrame(pairs);sh=pa[((pa.a=='Sion')&(pa.b=='Hu2009-numeric-adapted'))|((pa.b=='Sion')&(pa.a=='Hu2009-numeric-adapted'))]
    save('sion_hu_matched.csv',sh)
    # Statistics already use a shared full scoring range; preserve the definition difference explicitly.
    save('statistics_scaled_summary.csv',df[['dataset','method','group_id','restricted_group_id','nrmse_full',
         'mean_shift_scaled','variance_shift_scaled','modified_fraction_full','task_change','primary_metric']])
    defs=[]
    for r in metricmap.itertuples():
        found=measures[measures.definition_id==r.definition_id]
        status='当前结果已按用途汇总' if len(found) else '单列原始结果，不混入当前配置'
        if r.definition_id in ['E2-23','E2-24']:status='354294条原始字段记录；本轮汇总同范围标准化解释指标'
        if r.definition_id in ['E2-25','E2-36']:status='重复定义，引用'+r.canonical_id
        if r.definition_id=='E2-51':status='当前Forest四方法有限训练结果单列；历史Forest/HIGGS训练配置另列'
        defs.append(dict(definition_id=r.definition_id,use=r.use,status=status,canonical=r.canonical_id,
                         current_method_dataset_pairs=len(found[['dataset','method']].drop_duplicates())))
    save('definition_coverage.csv',defs)
    old=pd.read_csv(ROOT/'reports/rp1_experiment2_defined_results_v1/measurements.csv')
    save('historical_continuous_events.csv',old[old.definition_id=='E2-32'])
    hist=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/historical_training_separate.csv')
    hist=hist[hist.comparison=='watermark']
    save('historical_training_summary.csv',hist.groupby(['dataset','method','training_unit']).training_change.agg(['mean','min','max','size']).reset_index())
    train=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/current_training_probe.csv')
    save('current_training_summary.csv',train.groupby(['method','model']).training_drop_pp.agg(['mean','min','max','size']).reset_index())
    legacy=pd.read_csv(ROOT/'reports/rp1_selection_tables_v3/user_results.csv')
    presence=legacy[legacy.function=='presence'].copy()
    assert len(presence)==110 and presence.method.nunique()==5
    save('presence_historical_results.csv',presence)
    # Keep units/metrics separate: the old scientific-output unit label combines distinct units.
    save('presence_historical_summary.csv',presence.groupby(['method','task_metric','loss_unit']).agg(
        configurations=('dataset','size'),minimum=('loss_mean','min'),median=('loss_mean','median'),
        maximum=('loss_mean','max'),native_accept_all=('native_accept_all','sum')).reset_index())
    zero=pd.read_csv(ROOT/'reports/rp1_conditional_analysis_v1/experiment1_zero_conditions.csv')
    save('zero_input_integrity.csv',zero)
    summary=dict(current_configurations=len(df),current_artifacts=3*len(df),definitions=52,
        purpose_rows=len(measures),current_unique_definitions=measures.definition_id.nunique(),
        compared_pairs=len(pairs),historical_training_comparisons=len(hist),supplement_rows=len(supp),
        registry_product_links_checked=3*len(df),presence_historical_pairs=len(presence),zero_registered_pairs=len(zero),
        zero_input_unchanged_verified=int(zero.input_unchanged.sum()),new_embeddings=0,new_model_fits=0,
        note='saved results and joins reanalyzed; not all predictions/science recomputed')
    (OUT/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    sources['configs/rp1/minimum_budget_v1/selected_configurations.json']=hashlib.sha256((ROOT/'configs/rp1/minimum_budget_v1/selected_configurations.json').read_bytes()).hexdigest()
    (OUT/'source_hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False));print(pd.DataFrame(dst).to_string(index=False));print(sh.to_string(index=False))

if __name__=='__main__':main()
