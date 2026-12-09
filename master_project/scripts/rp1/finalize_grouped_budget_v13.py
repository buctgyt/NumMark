#!/usr/bin/env python3
"""Validate completion evidence and record the input lineage, without rerunning trials."""
from pathlib import Path
import grouped_budget_v13 as g
import verify_grouped_budget_v13 as v


def run():
    out=g.OUT;v.source_checks()
    checks={name:g.read(out/name) for name in ('verification_candidates.json','verification_reconstruction_weekly_2020.json','verification_reconstruction_weekly_2022.json','weekly2022_uncertainty/verification.json','remaining10/pilot_verification.json')}
    assert all(d['status']=='VERIFIED' for d in checks.values())
    assert sum(checks[k]['metrics'] for k in checks if k.startswith('verification_reconstruction'))==852
    assert checks['verification_candidates.json']['readbacks']==483
    assert g.read(out/'remaining10/verification.json')['entries']==10
    tests=(out/'test_results_final.txt').read_text();assert '25 passed' in tests and 'failed' not in tests and 'skipped' not in tests
    manifests=[g.CFG]+list((out/'reconstruction').glob('*/protocol.json'))+[out/'weekly2022_uncertainty/plan.json']+list((out/'remaining10/pilots').glob('*/protocol.json'))
    sources={}
    for manifest in manifests:
        for p,h in g.read(manifest).get('source_sha256',{}).items():
            assert g.sha(g.ROOT/p)==h,p
            if p in sources:assert sources[p]['sha256']==h
            else:sources[p]=dict(sha256=h,bytes=(g.ROOT/p).stat().st_size,recorded_in=[])
            sources[p]['recorded_in'].append(str(manifest.relative_to(g.ROOT)))
    extracts=[]
    for path in sorted((out/'data').glob('*/manifest.json')):
        record=g.read(path)
        for name,h in record['arrays'].items():assert g.sha(path.parent/name)==h
        extracts.append(dict(path=str(path.relative_to(g.ROOT)),sha256=g.sha(path),raw_source_records=len(record['sources']),arrays=record['arrays']))
    g.dump(out/'input_manifest.json',dict(created_utc=g.base.now(),record_type='post-run consolidated index; original timestamps/protocols remain authoritative',sources=sources,new_daily_extractions=extracts,
        raw_daily_check='date/grid/scale and raw file hashes recorded during extraction; all extracted arrays rehashed; no claim that all raw files were reread in finalization',
        model_training='existing fixed checkpoints and fitting assets; no v13 neural training',uncertainty='post-evaluation supplementation separately versioned; initial artifacts immutable'))
    result=dict(status='VERIFIED',created_utc=g.base.now(),checks=checks,source_files=len(sources),test_cases=25,neural_tests='CUDA; no skipped cases',input_manifest_sha256=g.sha(out/'input_manifest.json'),
        replay_scope='all483 readbacks; r0 of each of161 dataset/configurations embedded again;322 positive/Original detections;90 daily science replays; all852 reconstruction arrays and metrics;52 weekly source records and81 revised constraint verdicts; separate pilots replayed',
        preserved_initial_attempts=['verification_reconstruction_development.log','verification_supplements.log','test_results.txt'],
        verification_repairs='Initial checks rejected full audit metadata, an extra ancillary binary record, and a floating-point cosine exact-equality assertion. Original experiment files unchanged; final reconstruction replay and corrected scientific checks passed.',
        limits=['Three embedding repeats per dataset/configuration, not population certification','Only one fixed LSTM training seed and existing watermark checkpoints','MHW membership and DHW4/8 preservation are registered research requirements, not universal operational standards','Two separate pilots do not increase main23 membership'])
    g.dump(out/'verification.json',result)
    print('VERIFIED:483 candidates,852 reconstruction results,25 tests; input lineage recorded',flush=True)


if __name__=='__main__':run()
