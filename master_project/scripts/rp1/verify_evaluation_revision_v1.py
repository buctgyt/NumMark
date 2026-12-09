"""Delivery integrity and numeric consistency checks; no experiment execution."""
from pathlib import Path
from collections import defaultdict, Counter
import json
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.rp1 import evaluation_revision_v1 as b
R,O=b.REPORT,b.OUT


def main():
    original=b.rows(b.INDEX);reg=b.rows(R/'parameter_registry.csv')
    assert len(original)==len(reg)==819
    assert {(r['dataset'],r['method']) for r in original}=={(r['dataset'],r['method']) for r in reg}
    detail=b.rows(R/'validation_details.csv');assert len(detail)==1770
    expected={p for r in original if r['group']!='zero_watermark' and r['normalized_records'] for p in b.parse(r['records'])}
    assert {r['record'] for r in detail}==expected
    assert all(len(b.parse(r['records']))==3 for r in reg if r['parameter_status']=='from_three_saved_validation_records')
    methods=b.rows(R/'method_parameter_summary.csv');assert len(methods)==39
    assert sum(int(r['evaluated']) for r in methods if r['group']!='zero_watermark')==590
    assert sum(int(r['evaluated']) for r in methods if r['group']=='zero_watermark')==98
    assert sum(int(r['encoding_degenerate']) for r in methods)==7
    assert all(r['source'] for r in methods)
    sources={}
    for name in ['registry_receipt.json','scientific_receipt.json','ml_precheck.json','publication_receipt.json']:
        for p,h in b.read(O/name)['sources'].items():
            assert b.sha(ROOT/p)==h,p
            sources[p]=h
    artifacts=b.read(O/'scientific_artifacts.json')
    required={p for r in original if r['dataset'] in ['D07','D19'] and r['group']!='zero_watermark' and r['normalized_records'] for p in b.parse(r['records'])}
    assert {r['record'] for r in artifacts}==required and len(required)==180
    summary=b.read(R/'scientific_use_extension.json');assert len(summary)==60
    metric=b.rows(R/'scientific_metrics.csv');assert len(metric)==9180
    definitions={(r['dataset'],r['metric']) for r in b.rows(R/'scientific_metric_dictionary.csv')}
    grouped=defaultdict(dict);nflag=0
    for r in metric:
        assert (r['dataset'],r['metric']) in definitions
        key=tuple(r[k] for k in ['dataset','method','repeat','scope','metric'])
        grouped[key][r['contrast']]=r
        delta=float(r['candidate_mean'])-float(r['reference_mean'])
        np.testing.assert_allclose(float(r['mean_signed']),delta,rtol=1e-9,atol=1e-11)
        if r['metric'] in ['high_flow_days','low_flow_days','zero_flow_days']:
            n=int(r['count']);changed=int(r['changed']);assert 0<=changed<=n
            np.testing.assert_allclose(float(r['rmse'])**2,changed/n,rtol=1e-12,atol=1e-15)
            np.testing.assert_allclose(float(r['mae']),changed/n,rtol=1e-12,atol=1e-15);nflag+=1
    for rr in grouped.values():
        assert set(rr)=={'representation','watermark','total'}
        # Signed aggregate changes add; error magnitudes and flip counts do not.
        v=float(rr['representation']['mean_signed'])+float(rr['watermark']['mean_signed'])
        np.testing.assert_allclose(v,float(rr['total']['mean_signed']),rtol=1e-8,atol=1e-11)
    prereg=b.read(ROOT/'configs/rp1/evaluation_revision_v1/minimal_parameter_design.json')
    assert prereg['status']=='design_only_not_executed' and prereg['profiles_total']==12 and prereg['new_profiles']==6
    assert prereg['new_embeddings_upper']==42 and prereg['new_validation_artifacts']==18
    cov=b.rows(R/'hydraulic_anomaly_artifact_coverage.csv');assert len(cov)==31
    assert sum(r['affected_scope_auc_defined']=='False' for r in cov)==12
    for p in [R/'report.md',ROOT/'docs/RP1_Experiment_Revision_Priorities_2026-10-25.md']:
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if not ref.startswith('http'):
                assert (p.parent/ref.split('#')[0]).exists(),(p,ref)
    artifacts_out=[p for parent in [R,O,ROOT/'configs/rp1/evaluation_revision_v1'] for p in parent.rglob('*')
                   if p.is_file() and p.name!='delivery_checks.json']
    assert not any(p.suffix in ['.npz','.npy','.pkl','.joblib'] for p in artifacts_out)
    b.write(O/'delivery_checks.json',dict(passed=True,registry_rows=819,validation_rows=1770,methods=39,datasets=21,
        scientific_pairs=60,scientific_artifacts=180,scientific_metric_rows=9180,
        signed_delta_chains_checked=len(grouped),boolean_disagreement_rows_checked=nflag,
        preserved_source_files=len(sources),no_new_embedding_model_or_prediction_arrays=True,
        methods_without_normal_modified_support=12,artifact_hashes={b.rel(p):b.sha(p) for p in artifacts_out},
        execution_code_hash=b.sha(ROOT/'scripts/rp1/evaluation_revision_v1.py'),
        publisher_code_hash=b.sha(ROOT/'scripts/rp1/report_evaluation_revision_v1.py'),
        verifier_code_hash=b.sha(Path(__file__))))
    print('DELIVERY_VERIFIED',len(sources),'source hashes;',len(grouped),'delta chains;',nflag,'flag comparisons')


if __name__=='__main__':main()
