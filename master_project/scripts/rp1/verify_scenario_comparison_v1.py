"""Independent saved-output checks; no detector or experiment calls."""
from pathlib import Path
import csv,hashlib,json,re
from urllib.parse import unquote
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_scenario_comparison_v1'
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader((ROOT/p).open(encoding='utf-8-sig')))
def expected(stage):
    b=hashlib.sha256(json.dumps(['fair-validation-v1','D24',stage,0,'message'],separators=(',',':')).encode()).digest()[:8]
    return np.unpackbits(np.frombuffer(b,np.uint8)),hashlib.sha256(b).hexdigest()

v=read('reports/rp1_scenario_comparison_v1/verification.json')
for p,h in v['source_sha256'].items():assert sha(p)==h,p
for p,h in v['outputs'].items():assert sha(p)==h,p
assert v['script_sha256']==sha('scripts/rp1/scenario_comparison_v1.py')
frozen=read('configs/rp1/fair_validation_v1/protocol.json')
for p,h in frozen['sources'].items():assert sha(p)==h,p
d=read('results/rp1_scenario_comparison_v1/receiver_diagnostics.json')
assert d['plan_sha256']==sha('results/rp1_scenario_comparison_v1/diagnostic_plan.json')
assert len(d['oracle'])==16 and len(d['record_operations'])==12
for r in d['oracle']+d['record_operations']:
    bits,ph=expected(r['input']);original=read(r['source_record'])
    assert ph==original['payload_sha256']
    got=np.array(r['decoder_bits']);assert got.shape==(64,)
    assert np.isin(got,[-1,0,1]).all()
    assert abs(float(np.count_nonzero(got!=bits)/64)-r['ber'])<1e-12
    assert original['candidate_sha256']==r['candidate_sha256']
for r in d['record_operations']:
    original=read(r['source_record'])
    if r['method']=='ATBaM-adapted' and r['operation']=='shuffle_rows_keep_ids':
        assert r['decoder_bits']==original['positive']['bits']
    if r['method']=='QIM' and r['operation']=='rewrite_ids_keep_rows':
        assert r['decoder_bits']==original['positive']['bits']
p='reports/rp1_scenario_comparison_v1/'
conditions=rows(p+'comparison_conditions.csv');sc=rows(p+'scenario_main.csv')
assert len(conditions)==44 and len(sc)==22
groups=rows(p+'all_embedding_condition_groups.csv');assert len(groups)==748
assert sum(r['condition_metadata_structured']=='False' and r['condition_group']!='' for r in groups)==49
assert len(rows(p+'scenario_attacks.csv'))==16
for r in sc:
    for label,src in zip('AB',json.loads(r['source_records'])):
        original=read(src)
        assert float(r['ber_'+label])==original['positive']['message_ber']
        assert float(r['nrmse_'+label])==original['nrmse']
    assert not r['controlled_cost_same_configuration']
    if r.get('strict_classification_preservation')=='True':
        assert r['validated_check_condition']=='True' and r['exact_message_both']=='True'
        assert max(float(r['task_loss_pp_A']),float(r['task_loss_pp_B']))<=1e-10
for path in [OUT/'report.md',OUT/'P0_conditions.md',OUT/'README.md']:
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        target=target.split('#')[0]
        if target and not re.match('[a-z]+:',target):
            resolved=(path.parent/unquote(target)).resolve()
            if resolved==ROOT/'results/rp1_scenario_comparison_v1/independent_verification.json':continue
            assert resolved.exists(),target
summary=dict(passed=True,source_hashes=len(v['source_sha256']),frozen_experiment_sources=len(frozen['sources']),
             independently_checked_decoder_outputs=28,scenario_configurations=22,changed_frozen_sources=0,
             new_detector_calls_in_verification=0)
(ROOT/'results/rp1_scenario_comparison_v1/independent_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
