"""Post-run artifact consistency checks. No embedding, detection or task fitting."""
import csv,json,hashlib
from pathlib import Path
base=Path(__file__).resolve().parents[1]
results=base/'results/mvp_v0.2.1'
artifacts=base/'artifacts/mvp_v0.2.1'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(name):
    with open(results/name) as f:return list(csv.DictReader(f))
state=json.loads((results/'mvp_conditions.json').read_text())
assert state['provenance']['scope_completed']=='MVP_ONLY_STOPPED'
assert state['provenance']['legacy_sources_unchanged']
assert state['constraints']['lstm_training_count']==0
assert len(state['conditions'])==6
assert json.loads((results/'tests.json').read_text())['passed']
level1=read('level1_metrics.csv');level2=read('level2_metrics.csv')
tasks=read('sdeim_deterministic.csv');detection=read('detection_metrics.csv')
for c in state['conditions']:
    name=c['Method']
    if c['status']=='infeasible':continue
    assert sha(artifacts/name/'candidate.npy')==c['candidate_sha256']
    m=next(r for r in level1 if r['Method']==name)
    assert m['unit']=='degC'
    assert float(m['max_abs'])<=.01
    if c['status']=='matched':assert .00095<=float(m['RMSE'])<=.00105
    t=next(r for r in tasks if r['Method']==name)
    assert int(t['test_weeks'])==57 and int(t['B_rank'])==100
    assert 0<=int(t['CPQR_overlap'])<=100
    assert any(r['Method']==name and r['Metric']=='POD.300.projection_distance' for r in level2)
    if name=='NW':continue
    assert {r['Case'] for r in detection if r['Method']==name}=={'watermarked_correct','original_correct','watermarked_wrong'}
    for p in (artifacts/name/'access_audit').glob('*.audit.json'):
        audit=json.loads(p.read_text());assert audit['returncode']==0 and not audit['violations']
        assert not audit['truth_payload_supplied']
        files=audit['allowed_data_files']
        if name!='POD-REF':assert not any('sidecar' in x or '/fit/' in x for x in files)
assert (base/'reports/mvp_v0.2.1/OceanWaterBench_MVP_Report_v0.2.1.md').exists()
print(json.dumps({'status':'passed','conditions':len(state['conditions']),
                  'level1_rows':len(level1),'level2_rows':len(level2),
                  'detection_rows':len(detection),'task_rows':len(tasks)},indent=2))
