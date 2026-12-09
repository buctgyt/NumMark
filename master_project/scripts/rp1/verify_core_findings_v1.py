"""Independent checks of the descriptive findings and immutable source files."""
from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,math,itertools,statistics
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_core_findings_v1'
def rows(n):return list(csv.DictReader((OUT/n).open(encoding='utf-8-sig')))
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-12),(a,b)
manifest=json.loads((OUT/'source_manifest.json').read_text())
for p,h in manifest.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
base=list(csv.DictReader((ROOT/'reports/rp1_full_comparison_audit_v1/all_combinations.csv').open(encoding='utf-8-sig')))
groups=list(csv.DictReader((ROOT/'reports/rp1_full_comparison_audit_v1/comparison_groups.csv').open(encoding='utf-8-sig')))
ids={x['condition_group'] for x in groups if int(x['combinations'])>=2}
b=rows('panel_configurations.csv');assert len(b)==459 and len(ids)==76
assert {(x['dataset'],x['method']) for x in b}=={(x['dataset'],x['method']) for x in base if x['condition_group'] in ids}
mods=defaultdict(list)
for x in rows('modification_records.csv'):
 same(x['actual_modified_fraction'],float(x['actual_modified_cells'])/float(x['numeric_support_cells']));mods[x['dataset'],x['method']].append(float(x['actual_modified_fraction']))
by=defaultdict(list)
for x in b:
 assert len(mods[x['dataset'],x['method']])==3
 same(x['modified_fraction_mean'],statistics.mean(mods[x['dataset'],x['method']]))
 before=json.loads(x['represented_task']);after=json.loads(x['watermarked_task'])
 if x['task_metric']=='macro_f1':loss=[100*(u-v) for u,v in zip(before,after)]
 elif x['task_metric']=='rmse':loss=[100*(v-u)/u for u,v in zip(before,after)]
 else:loss=[v-u for u,v in zip(before,after)]
 same(x['loss_mean'],statistics.mean(loss))
 if x['ber_mean']:by[x['condition_group']].append(x)
assert len(by)==54 and sum(map(len,by.values()))==391
expected=set()
for gid,v in by.items():
 for aa,bb in itertools.combinations(sorted(x['method'] for x in v),2):expected.add((gid,aa,bb))
pairs=rows('message_pair_comparisons.csv');assert len(pairs)==len(expected)
assert {(x['condition_group'],x['method_a'],x['method_b']) for x in pairs}==expected
available=bad=0;badsets=set()
for v in by.values():
 valid=lambda x:float(x['ber_max'])==0 and x['field_check']=='3' and x['budget_check']=='3'
 if not any(valid(x) for x in v):continue
 available+=1;lowest=min(float(x['nrmse_mean']) for x in v)
 if not any(valid(x) for x in v if abs(float(x['nrmse_mean'])-lowest)<=1e-15):bad+=1;badsets.add(v[0]['dataset'])
assert (available,bad,len(badsets))==(42,21,14)
q=[x for x in b if x['task_metric']=='macro_f1' and x['ber_mean'] and all(abs(v)<1e-12 for v in json.loads(x['loss_values']))]
assert len(q)==141 and sum(float(x['ber_max'])>0 for x in q)==76
science=rows('terrain_recalculation.csv');assert len(science)==24
for x in science:
 raw=json.loads((ROOT/x['source_record']).read_text());same(x['slope_change_rmse_degrees'],raw['task'][x['scope']]['slope_degrees']['rmse'])
for x in rows('receiver_ber_recalculation.csv'):same(x['ber'],x['ber_recomputed'])
summary=json.loads((OUT/'summary.json').read_text());assert all(summary[k]==0 for k in ['new_embeddings','new_detector_calls','new_training','new_attacks'])
result=dict(passed=True,status='VERIFIED descriptive arithmetic and saved-array diagnostics; not independent validation of causal or population claims',
 source_files_unchanged=len(manifest),panel_configurations_checked=len(b),message_pairs_checked=len(pairs),task_means_checked=len(b),
 modification_records_checked=sum(map(len,mods.values())),terrain_values_checked=len(science),receiver_ber_values_checked=len(rows('receiver_ber_recalculation.csv')),
 all_panels_retained=True,new_embedding_or_inference_execution=False)
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
