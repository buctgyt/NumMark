"""Independently check source metrics, published aggregation and local links."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_utility_score_v1'
sources=json.loads((OUT/'sources.json').read_text())
for name,digest in sources.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
raw=pd.read_csv(OUT/'purpose_values.csv')
rows=pd.read_csv(OUT/'all_configuration_metrics.csv')
task_values=0
for r in rows.to_dict('records'):
    record=json.loads((ROOT/r['source']).read_text())
    calculated=[]
    for c in record['checks']:
        t=c['task']['watermark'];before=t['reference_metrics'];after=t['marked_metrics']
        if t['primary_metric']=='macro_f1_drop_pp':
            v=100*(before['macro_f1']-after['macro_f1'])
        elif t['primary_metric']=='rmse_relative_increase_percent':
            key=next(k for k in before if k.startswith('rmse'))
            assert before[key]>0
            v=100*(after[key]-before[key])/before[key]
        else:continue
        assert np.isclose(v,t['primary'],rtol=1e-9,atol=1e-10),(r['dataset'],r['method'],v,t['primary'])
        calculated.append(v);task_values+=1
    if calculated:
        q=raw[(raw.dataset==r['dataset'])&(raw.method==r['method'])&raw.purpose.str.startswith('TASK')].iloc[0]
        assert np.isclose(q.loss,max(0,np.mean(calculated)),rtol=1e-9,atol=1e-10)

# Rebuild panel scores from original loss columns rather than published scores.
panels=json.loads((OUT/'panels.json').read_text())
rankings=pd.read_csv(OUT/'panel_rankings.csv')
checks=0
for panel in panels:
    group=raw[raw.method.isin(panel['methods'])&raw.dataset.isin(panel['datasets'])]
    for m in panel['methods']:
        family_scores={}
        for family in ['ML','SCI']:
            dataset_scores=[]
            g=group[group.family==family]
            for d in sorted(g.dataset.unique()):
                purpose_scores=[]
                for purpose,h in g[g.dataset==d].groupby('purpose'):
                    assert set(h.method)==set(panel['methods'])
                    a=float(h[h.method==m].loss.iloc[0]);lo=float(h.loss.min());hi=float(h.loss.max())
                    purpose_scores.append(100 if hi==lo else 100*(hi-a)/(hi-lo))
                dataset_scores.append(sum(purpose_scores)/len(purpose_scores))
            family_scores[family]=sum(dataset_scores)/len(dataset_scores) if dataset_scores else np.nan
        published=rankings[(rankings.panel==panel['panel'])&(rankings.method==m)].iloc[0]
        for family in ['ML','SCI']:
            assert np.isclose(published[family],family_scores[family],atol=1e-10,equal_nan=True)
        expected=.5*(family_scores['ML']+family_scores['SCI'])
        assert np.isclose(published.combined,expected,atol=1e-10,equal_nan=True)
        checks+=1
    f=rankings[rankings.panel==panel['panel']]
    assert np.array_equal(f['rank'].to_numpy(),f.combined.rank(method='min',ascending=False).to_numpy())

docs=['RP1_Utility_Omissions_and_Score_Analysis.md','RP1_Utility_Composite_Score_Rankings.md','RP1_Utility_Score_Raw_Results.md']
links=0
for name in docs:
    p=ROOT/'docs'/name
    for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if target.startswith(('https:','http:','#')):continue
        assert (p.parent/target.split('#')[0]).exists(),(name,target)
        links+=1
assert raw[['dataset','method']].drop_duplicates().shape[0]==529
assert len(set(rows.method))==29 and rows.dataset.nunique()==22
result=dict(status='PASS',source_files_hash_checked=len(sources),ML_repeats_recalculated=task_values,
            independent_panel_rows_recalculated=checks,local_links_checked=links,
            boundary='Result reanalysis only; no new embedding, decoding, training or attacks')
(OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
