"""Verify extracted values, aggregation, source immutability and result links."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_experiment2_defined_results_v1'
def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-13),(a,b)

def main():
    manifest=json.loads((OUT/'source_manifest.json').read_text())
    rows=read('measurements.csv'); summaries=read('summaries.csv'); coverage=read('definition_result_index.csv')
    assert len(coverage)==52 and all(int(r['result_rows'])>0 for r in coverage)
    definitions=list(csv.DictReader((ROOT/'reports/rp1_experiment2_metric_definitions/metric_definitions.csv').open(encoding='utf-8-sig')))
    doc=(ROOT/'docs/RP1_Experiment2_Metric_Definitions.md').read_text()
    docrows={}
    for line in doc.splitlines():
        if line.startswith('| E2-'):
            cells=[c.strip() for c in line.strip('|').split('|')]
            docrows[cells[0]]=cells
    assert len(docrows)==52
    for r,d in zip(coverage,definitions):
        assert r['definition_id']==d['definition_id']
        cells=docrows[r['definition_id']]
        assert cells[1]==d['use']==r['use']
        assert cells[2]==d['metric_and_formula']==r['metric']
        assert cells[3]==d['control'] and cells[4]==d['scoring_scope'] and cells[5]==d['direction']
    assert len(read('primary_tasks.csv'))==639
    assert len({r['dataset'] for r in rows if 25<=int(r['definition_id'][-2:])<=45})==12
    keys=['definition_id','dataset','method','metric','unit','comparison','scope','condition','value_kind']
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
        if r['change']: assert math.isfinite(float(r['change']))
        if r['value_kind']=='stored_range': assert r['change']==''
        i=int(r['definition_id'][-2:])
        if i in [23,24]:close(r['change'],abs(float(r['after'])-float(r['before'])))
        if i in [46,51]:close(r['change'],100*(float(r['before'])-float(r['after'])))
        if i==47:
            close(r['change'],100*(float(r['after'])-float(r['before'])))
            assert int(r['scoring_n'])==int(r['normal_scored'])
        if i in [48,49]:close(r['change'],float(r['before'])-float(r['after']))
        if i==52:close(r['change'],float(r['after'])-float(r['before']))
        if i==32:close(r['change'],100*int(r['changed_days'])/int(r['scoring_n']))
    for s in summaries:
        rr=groups[tuple(s[k] for k in keys)]
        close(s['change_min'],min(float(r['minimum']) for r in rr))
        close(s['change_max'],max(float(r['maximum']) for r in rr))
        if s['value_kind']=='per_record':close(s['change_mean'],np.mean([float(r['change']) for r in rr]))
        else: assert not s['change_mean']
    # No repeated references masquerading as additional anomaly repetitions.
    a=[r for r in rows if r['definition_id'] in ['E2-46','E2-47']]
    assert len(a)==len({(r['definition_id'],r['source']) for r in a})
    events=[r for r in summaries if r['definition_id']=='E2-32']
    assert len(events)==12
    assert all(re.fullmatch(r'station=\d{8}',r['condition']) for r in events)
    assert all(int(r['records'])==1 for r in events if r['method']=='ECGMetadata')
    assert len({r['method'] for r in summaries if r['definition_id']=='E2-25'})==32
    assert all(r['value_kind']=='per_record' for r in rows)
    stats=read('statistics_summary.csv');si=read('statistics_index.csv')
    assert len(si)==22 and sum(int(r['field_records']) for r in si)==144588
    assert len({(r['dataset'],r['method']) for r in stats})==639
    for r in stats:
        for k in ['mean','variance']:
            before,after=float(r[k+'_before']),float(r[k+'_after'])
            tolerance=32*np.finfo(float).eps*max(1,abs(before),abs(after))
            assert abs(float(r[k+'_signed_change'])-(after-before))<=tolerance
            assert float(r[k+'_abs_min'])<=float(r[k+'_abs_change'])+1e-12<=float(r[k+'_abs_max'])+2e-12
        assert int(r['records'])==3
    # Independently reuse the established PDE output function, without invoking
    # any experiment entry point or importing its heavyweight dependencies.
    mod=ast.parse((ROOT/'scripts/rp1/evaluation_revision_v1.py').read_text())
    f=next(n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name=='pde_quantities')
    ns={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),'pde_quantities','exec'),ns)
    recomputed=read('recomputed_array_pairs.csv'); checks=0
    for dataset in ['D07','D18','D19']:
        r=next(r for r in recomputed if r['dataset']==dataset and r['method']=='QIM' and r['repeat']=='0')
        with np.load(ROOT/r['candidate']) as z: ids=z['indices'];w=z['values'].astype(float)
        with np.load(ROOT/r['control']) as z:
            lookup={int(v):i for i,v in enumerate(z['indices'])}
            a=z['represented'].astype(float)[[lookup[int(v)] for v in ids]]
        if dataset=='D07':
            aa,bb=ns['pde_quantities'](a),ns['pde_quantities'](w)
            diffs={'E2-27':bb['speed']-aa['speed'],'E2-28':bb['divergence']-aa['divergence']}
        elif dataset=='D18':
            d=w-a;g=d.reshape(-1,4,4,8,5)[...,0]
            diffs={'E2-29':d[...,0][...,1:]-d[...,0][...,:-1],
                   'E2-30':np.concatenate([(g[:,1:]-g[:,:-1]).reshape(len(g),-1),
                                           (g[:,:,1:]-g[:,:,:-1]).reshape(len(g),-1)],axis=1)}
        else:diffs={'E2-31':(w[...,-1]-a[...,-1]).sum(1)}
        for did,delta in diffs.items():
            # Explicitly include unchanged records, instead of only checking the
            # sqrt(support/full) shortcut used by the extraction script.
            full=np.zeros((int(r['full']),)+delta.shape[1:]);full[:len(delta)]=delta
            expected=np.sqrt(np.mean(full*full))
            row=next(x for x in rows if x['definition_id']==did and x['source']==r['candidate'] and x['scope']=='full_validation')
            close(row['change'],expected);checks+=1
    files=[ROOT/'docs/RP1_Experiment2_Defined_Results.md',ROOT/'docs/RP1_Experiment2_Metric_Definitions.md']+list(OUT.rglob('*.md'))
    links=0; linked_text={}
    for path in files:
        for url in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if url.startswith(('http:','https:')):continue
            target,_,anchor=url.partition('#'); dest=(path.parent/target).resolve()
            assert dest.is_file(),(path,url)
            if anchor:
                if dest not in linked_text: linked_text[dest]=dest.read_text()
                assert f'id="{anchor}"' in linked_text[dest],(path,url)
            links+=1
    for p,sha in manifest['sources'].items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha,p
    verdict=dict(passed=True,definition_rows=52,primary_combinations=639,
                 primary_datasets=22,scientific_datasets=12,measurements=len(rows),summaries=len(summaries),
                 formula_checks='All saved before/after pairs and all aggregates checked',
                 independent_array_formula_checks=checks,recomputed_array_pairs=len(recomputed),
                 source_hashes_checked=len(manifest['sources']),local_links_checked=links,
                 duplicate_anomaly_entries_removed=manifest['duplicate_anomaly_entries_removed'],
                 definition_document_rows_matched=52,statistics_partial=False,
                 statistics_pairs=639,statistics_field_records=144588,
                 recovered_scientific_ranges=manifest['restored_scientific_metric_ranges'],
                 new_embedding_training_detection_attack_runs=0,
                 limitation='Numerical extraction verified; no significance or universal usability claim')
    (OUT/'verification.json').write_text(json.dumps(verdict,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(verdict,ensure_ascii=False))

if __name__=='__main__':main()
