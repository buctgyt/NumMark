"""Validate evidence joins, all saved training predictions, and delivered links."""
from pathlib import Path
import hashlib,json,re,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'artifacts/task_model_validation_v1_deps')]
from sklearn.metrics import f1_score,accuracy_score
from scripts.rp1.utility_framework_v1 import read,sha
P=ROOT/'reports/rp1_utility_framework_v1'

def main():
 s=read(P/'summary.json');d=pd.read_csv(P/'configuration_metrics.csv');a=pd.read_csv(P/'comparison_audit.csv')
 m=pd.read_csv(P/'metric_mapping.csv');pairs=pd.read_csv(P/'distortion_task_pairs.csv')
 assert len(m)==52 and m.definition_id.nunique()==52
 assert set(m.canonical_id)==set(m.definition_id)-{'E2-25','E2-36'}
 assert len(d)==len(a)==529 and not d.duplicated(['dataset','method']).any()
 assert d[['task_change','nrmse_full','mean_shift_scaled','variance_shift_scaled']].notna().all().all()
 assert all(0<=x<=1 for x in d.modified_fraction_full)
 assert int((d.groupby('group_id').size()>=2).sum())==s['multi_method_groups']
 assert pairs.relation.value_counts().to_dict()==s['distortion_task_pair_relations']
 p=pairs[pairs.same_restricted_conditions & pairs.repeat_ranges_separated & (pairs.relation=='reverse')]
 p=p[p.primary_metric=='rmse_relative_increase_percent']
 assert abs(p.task_harm_difference.abs().max()-.0095259316335)<1e-6
 # Do not infer that a zero aggregate F1 means unchanged predicted labels.
 sci=pd.read_csv(P/'model_science_comparison.csv')
 assert sci.pattern.value_counts().to_dict()==s['model_science_patterns']
 ex=d[(d.dataset=='D21') & d.method.isin(['Li2005-adapted','Sion','Zhang2011-numeric-adapted'])]
 assert ex.restricted_group_id.nunique()==1 and len(ex)==3
 assert np.allclose(ex.task_change,0,atol=1e-12,rtol=0)
 expected={'Li2005-adapted':0,'Sion':2.375,'Zhang2011-numeric-adapted':1/6}
 for _,r in ex.iterrows():assert abs(r.science_change-expected[r.method])<1e-8
 # Independently rescore each stored clean-test prediction.
 folder=ROOT/'results/rp1_utility_framework_v1/training_probe'
 proto=read(folder/'protocol.json');data=ROOT/'data/derived/covertype_v1/D24/prepared.npz'
 assert sha(data)==proto['prepared_sha256']
 with np.load(data,allow_pickle=False) as z:y=z['target'];split=z['split'];groups=z.get('group_ids')
 ix=np.asarray(read(ROOT/'results/rp1_recovery_evaluation_v1/uses/D24/QIM/record.json')['input_indices'])
 checked=0
 for record in folder.glob('*.json'):
  r=read(record)
  if 'prediction_file' not in r:continue
  assert r['protocol_sha256']==sha(folder/'protocol.json')
  predfile=ROOT/r['prediction_file'];assert sha(predfile)==r['prediction_sha256']
  with np.load(predfile,allow_pickle=False) as z:pr=z['prediction'];test=z['test_indices']
  assert np.all(split[test]==2) and not set(test)&set(ix)
  if groups is not None:assert not set(groups[test])&set(groups[ix])
  assert len(test)==proto['test_rows'] and len(pr)==len(test)
  assert abs(f1_score(y[test],pr,labels=np.arange(7),average='macro',zero_division=0)-r['metrics']['macro_f1'])<1e-14
  assert abs(accuracy_score(y[test],pr)-r['metrics']['accuracy'])<1e-14
  checked+=1
 assert checked==39
 t=pd.read_csv(P/'current_training_probe.csv');assert len(t)==36
 assert np.allclose(t.training_drop_pp,100*(t.training_macro_f1_raw-t.training_macro_f1_wm),atol=1e-12)
 assert np.allclose(t.fixed_drop_pp,0,atol=1e-12)
 # Main frozen products still identify every supplemental training source.
 for _,r in t.drop_duplicates('source_product').iterrows():assert sha(ROOT/r.source_product)==r.artifact_sha256
 pk=read(P/'pkf_identity_probe.json')
 assert pk['author_embedding_numeric_match'] and pk['author_reordered_embedding_max_difference']<1e-10
 assert pk['local_reordered_embedding_max_difference']>1e-3
 assert pk['production_products_changed']==0
 missing=[];links=0
 docs=['RP1_Utility_Evaluation_Framework.md','RP1_Utility_Necessity_Validation.md','RP1_PKF_Identity_Audit.md']
 for name in docs:
  path=ROOT/'docs'/name
  for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
   if link.startswith(('https://','http://','#')):continue
   links+=1
   if not (path.parent/link.split('#')[0]).exists():missing.append((name,link))
 assert not missing,missing
 sources=read(P/'sources.json')
 for path,h in sources.items():assert sha(ROOT/path)==h
 # Record all produced comparison tables and implementations for future verification.
 inputs=[*P.glob('*.csv'),*P.glob('*.json'),*[ROOT/'docs'/x for x in docs],
         *[ROOT/'scripts/rp1'/x for x in ['utility_framework_v1.py','utility_training_probe_v1.py','utility_pkf_identity_probe_v1.py','report_utility_framework_v1.py','verify_utility_framework_v1.py']]]
 hashes={str(x.relative_to(ROOT)):sha(x) for x in inputs if x.name!='verification.json'}
 result=dict(status='verified',scope='hash/selection joins, recomputed summaries, 39 prediction rescoring; not all old science rerun',
             mapping_rows=52,current_pairs=529,saved_artifacts_checked_in_analysis=1587,
             training_predictions_rescored=checked,training_pairs=36,local_links_checked=links,
             missing_links=missing,source_sha256=hashes)
 (P/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False))

if __name__=='__main__':main()
