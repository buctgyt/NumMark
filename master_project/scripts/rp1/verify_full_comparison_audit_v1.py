"""Independent structural, raw-record and immutability checks for the audit."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib,math

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_full_comparison_audit_v1'
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

master=rows(ROOT/'reports/rp1_interface_uses_v1/three_experiments_master.csv')
allrows=rows(OUT/'all_combinations.csv');primary=rows(OUT/'primary_records.csv')
assert len(allrows)==880
assert {(r['dataset'],r['method']) for r in allrows}=={(r['dataset'],r['method']) for r in master}
assert len({r['dataset'] for r in allrows})==22 and len({r['method'] for r in allrows})==40
by=defaultdict(list)
for r in primary:
    p=ROOT/r['source_record'];raw=read(p)
    assert sha(p)==r['source_sha256']
    v=raw.get('detection_validation',raw.get('validation',{}))
    assert str(v['detection_checks_pass'])==r['detection_checks_pass']
    assert str(raw.get('field_constraints_pass',raw.get('field_pass')))==r['field_pass']
    assert str(raw['budget_pass'])==r['budget_pass']
    assert raw['information_bits']==int(r['information_bits'])
    if r['ber']!='':assert math.isclose(float(r['ber']),raw['positive']['message_ber'],abs_tol=1e-12)
    by[r['dataset'],r['method']].append(r)
assert len(primary)==1917 and len(by)==639 and all(len(v)==3 for v in by.values())
groups=defaultdict(list)
for r in allrows:
    if r['condition_group']:
        rr=by[r['dataset'],r['method']]
        checks=all(x['detection_checks_pass']=='True' for x in rr)
        assert r['saved_correctness_all']==str(checks)
        if r['function']!='presence':
            bs=[float(x['ber']) for x in rr]
            assert r['exact_message_all']==str(all(b==0 for b in bs))
            assert math.isclose(float(r['ber_mean']),sum(bs)/3,abs_tol=1e-12)
        before=json.loads(r['represented_task']);after=json.loads(r['watermarked_task']);delta=json.loads(r['delta_values'])
        assert all(math.isclose(b-a,d,rel_tol=1e-12,abs_tol=1e-14) for a,b,d in zip(before,after,delta))
        groups[r['condition_group']].append(r)
for gid,rs in groups.items():
    assert len({r['conditions'] for r in rs})==1
    assert len({r['function'] for r in rs})==1
    assert len({r['information_bits'] for r in rs})==1
    assert len({r['reference_access'] for r in rs})==1
    assert len({r['task_metric'] for r in rs})==1
pairrows=rows(OUT/'within_group_comparisons.csv')
assert len(pairrows)==sum(len(rs)*(len(rs)-1)//2 for rs in groups.values())
assert len({(r['condition_group'],r['method_a'],r['method_b']) for r in pairrows})==len(pairrows)
recovered=rows(OUT/'recovered_conditions.csv')
assert len(recovered)==49 and Counter(r['origin'] for r in recovered)=={'recovered_interface_records_and_config':21,'recovered_dem_protocol_and_artifacts':28}
use=rows(OUT/'use_evidence.csv');assert len(use)==1183
assert all(r['primary_watermark_join']=='forbidden_without_matching_artifact' for r in use if r['module']!='primary')
assert all(len(json.loads(r['current_primary_record_links']))==3 for r in use if r['module']=='primary')
zero=rows(OUT/'zero_comparison.csv');assert len(zero)==132 and sum('degener' in r['status'] for r in zero)==8
for r in zero:
    for p in json.loads(r['source_records']):
        rec=read(ROOT/p)
        if 'modified_cells' in rec:assert rec['modified_cells']==0
lookup={(r['dataset'],r['method']):r for r in allrows}
assert lookup['D25','Huang2009-cluster-adapted']['reference_access']=='four_private_original_center_vectors'
assert all(r['reference_access']=='original_derived_magnitude_statistics' for r in allrows if r['method']=='ECGMetadata' and r['condition_group'])
assert all(r['reference_access']=='original_equivalent_side_information' for r in allrows if r['method']=='Medical-CP' and r['condition_group'])
assert {(r['dataset'],r['method']) for r in allrows if r['information_bits']=='2'}=={('D13','Shehab'),('D21','Shehab')}
cost=rows(OUT/'cost_record_audit.csv');separate=rows(OUT/'separate_cost_robustness.csv')
assert len(cost)==231 and sum(r['status']=='complete' for r in cost)==230
assert len(separate)==40 and sum(bool(r['cost_source_record']) for r in separate)==33
for r in separate:
    assert r['cost_join_to_primary_or_selected'].startswith('not established')
manifest=read(OUT/'source_manifest.json')
for p,h in manifest.items():assert sha(ROOT/p)==h,p
summary=read(OUT/'summary.json')
assert summary['input_panels']==len(groups)
assert summary['combinations_in_multi_method_panels']==sum(len(v) for v in groups.values() if len(v)>1)
assert summary['exact_message_but_saved_checks_not_all']==sum(r['exact_message_all']=='True' and r['saved_correctness_all']=='False' for r in allrows)
result=dict(passed=True,registered_combinations=880,primary_records_independently_checked=1917,
            source_files_unchanged=len(manifest),recovered_conditions=49,panels=len(groups),descriptive_pairs=len(pairrows),
            no_supplement_inherits_primary_watermark=True,new_embeddings=0,new_training=0,new_attacks=0,
            cost_configurations_registered=231,cost_configurations_complete=230,
            limitation='Record/condition audit, not full algorithm reproduction or new population validation')
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
