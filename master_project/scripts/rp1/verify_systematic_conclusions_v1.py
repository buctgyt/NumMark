"""Check aggregation, evidence links and the Shehab replay decomposition."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'reports/rp1_experiment2_systematic_v1'
M=ROOT/'reports/rp1_shehab_mechanism_v1'
def main():
    d=pd.read_csv(P/'all_configurations.csv');x=pd.read_csv(P/'purpose_measurements.csv')
    s=pd.read_csv(P/'purpose_configurations.csv');a=pd.read_csv(P/'anomaly.csv')
    assert len(d)==529 and not d.duplicated(['dataset','method']).any()
    assert d.dataset.nunique()==22 and d.method.nunique()==29 and (d.BER==0).all()
    ranking=pd.read_csv(P/'current_task_rankings.csv')
    assert set(zip(ranking.dataset,ranking.method))==set(zip(d.dataset,d.method))
    for _,g in ranking.groupby('dataset'):
        assert g.task_change.is_monotonic_increasing
        np.testing.assert_array_equal(g['rank'],g.task_change.round(12).rank(method='min').astype(int))
    for row in ranking.itertuples():
        rec=json.loads((ROOT/row.source).read_text())
        for field,out in [('reference_metrics','reference_score'),('marked_metrics','marked_score')]:
            scores=[c['task']['watermark'][field] for c in rec['checks']]
            key=next((k for k in ['macro_f1','rmse','rmse_Wh','rmse_K'] if k in scores[0]),None)
            if key is not None:
                assert np.isclose(np.mean([v[key] for v in scores]),getattr(row,out),atol=1e-12)
    science=pd.read_csv(P/'current_scientific_rankings.csv')
    assert len(science)==298 and science.dataset.nunique()==12
    for _,row in science.iterrows():
        for col in science.columns:
            if not col.startswith('E2-') or pd.isna(row[col]):continue
            definition,_,variant=col.partition('_')
            ref=s[(s.dataset==row.dataset)&(s.method==row.method)&(s.definition_id==definition)]
            ref=ref[ref.variant==variant] if variant else ref[ref.variant.isna()]
            assert len(ref)==1 and np.isclose(ref.iloc[0]['mean'],row[col],atol=1e-12)
    assert len(pd.read_csv(P/'current_model_rankings.csv'))==44
    assert len(pd.read_csv(P/'current_anomaly_rankings.csv'))==27
    assert len(pd.read_csv(P/'current_reclustering_rankings.csv'))==22
    assert len(x)==3390 and x.definition_id.nunique()==45
    assert x.value.notna().all()
    assert ((s.minimum<=s['mean']+1e-12)&(s['mean']<=s.maximum+1e-12)).all()
    assert (s.defined==3).all()
    for r in d.itertuples():
        rec=json.loads((ROOT/r.source).read_text());expected=np.mean([c['task']['watermark']['primary'] for c in rec['checks']])
        assert np.isclose(expected,r.task_change,atol=1e-10,rtol=1e-10)
    assert (a.auroc_before==1).all() and (a.auroc_after==1).all()
    assert (a.AP_before==1).all() and (a.AP_after==1).all()
    g=a.groupby('method').mean(numeric_only=True)
    assert g.loc['Shehab','FPR_after']==1 and np.isclose(g.loc['Ontology-guided','FPR_after'],21/54)
    assert len(g[g.modified_normal==0])==12
    assert len(g[(g.modified_normal>0)&(g.FPR_after==0)])==13
    assert (pd.read_csv(P/'fixed_clustering.csv').ARI_drop==0).all()
    old=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/distortion_task_pairs.csv')
    old=old[old.same_restricted_conditions]
    assert len(old)==625 and old.relation.value_counts().to_dict()=={'tie':277,'agree':251,'reverse':97}
    p=pd.read_csv(P/'within_condition_pairs.csv')
    assert len(p)==625
    assert all(d.set_index(['dataset','method']).loc[(r.dataset,r.a),'restricted_group_id']==
               d.set_index(['dataset','method']).loc[(r.dataset,r.b),'restricted_group_id'] for r in p.itertuples())
    r=pd.read_csv(M/'replay.csv');assert len(r)==546
    np.testing.assert_allclose(r.BER,r.wrong_fraction+r.erased_fraction,atol=1e-12)
    hist=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/robustness_details.csv',low_memory=False)
    keys=['configuration','repeat','attack','level','attack_seed']
    z=r.merge(hist[hist.method=='Shehab'][keys+['ber']],on=keys,validate='one_to_one')
    assert len(z)==546;np.testing.assert_allclose(z.BER,z.ber,atol=1e-9)
    means=pd.read_csv(M/'partition_summary.csv')
    for config in ['selected','upper']:
        m=means[(means.configuration==config)&(means.attack=='zero')].set_index('intended_bit')
        assert m.loc[0,'tail_mean']>m.loc[1,'tail_mean']
    hashes=json.loads((P/'source_hashes.json').read_text())
    for p,h in hashes.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    doc=ROOT/'docs/RP1_Three_Core_Empirical_Conclusions.md';links=0
    for p in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
        if p.startswith(('http://','https://','#')):continue
        assert (doc.parent/p.split('#')[0]).exists(),p
        links+=1
    paths=[doc,*[ROOT/'scripts/rp1'/p for p in ['experiment2_systematic_v1.py','shehab_reversal_diagnosis_v1.py',
        'render_systematic_conclusions_v1.py','plot_shehab_reversal_v1.py','experiment2_selection_tables_v1.py']],*P.glob('*.csv'),*M.glob('*.csv')]
    result=dict(status='verified',scope='aggregation and source-record hashes; native replay matched; no full task recomputation',
        current_configurations=529,purpose_measurements=3390,source_files_checked=len(hashes),within_condition_pairs=625,
        native_replays_matching=546,local_document_links=links,new_embeddings=0,new_model_fits=0,
        complete_task_ranking_rows=len(ranking),scientific_ranking_rows=len(science),
        output_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (P/'final_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='output_sha256'},ensure_ascii=False))
if __name__=='__main__':main()
