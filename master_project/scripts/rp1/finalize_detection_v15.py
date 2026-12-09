"""Bind new evidence, preserved historical assets, and current navigation."""
import re
from pathlib import Path
import detection_audit_v15 as v
g=v.g
MUTABLE=['README.md','docs/README.md','results/README.md','docs/Project_Architecture.md',
         'docs/RP1_Research_Overview.md','docs/RP1_Experimental_Results_Overview.md',
         'docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md','configs/project_layout.json',
         'configs/rp1/rp1_current_baseline_scope.json']


def main():
    v.check_frozen()
    prior=g.read(v.a.OUT.parent/'delivery_manifest.json')
    changed=[]
    for name,record in prior['files'].items():
        if g.sha(g.ROOT/name)!=record['sha256']:
            changed.append(name)
    assert set(changed)<=set(MUTABLE),changed
    assert g.read(v.OUT/'prior_delivery_before_update.json')['mismatches']==[]
    reports=[g.read(v.OUT/f'verification_{m}.json') for m in ['MUSE','TableMark','TabWak','TimeWak']]
    assert all(r['status']=='VERIFIED' for r in reports)
    assert sum(r['records'] for r in reports)==6098
    assert sum(r['native_pairs_redetected'] for r in reports)==198
    assert sum(r['full_pairs_regenerated'] for r in reports)==58
    summary=g.read(v.OUT/'summary.json')
    assert summary['calibration_pairs']==1386 and summary['holdout_score_pairs']==4200 and summary['tablemark_pairs']==512
    count={'detection_intervals.csv':112,'test_scores.csv':4200,'key_mechanism.csv':7200,
           'tablemark_registries.csv':16,'identity_intervals.csv':384,'method_counts.csv':6,'thresholds.csv':14,'capabilities.csv':5,'inversion_diagnostics.csv':18}
    for name,n in count.items():
        assert len(g.core.rows(v.OUT/name))==n,(name,n)
    # Recount every displayed detection interval from underlying test records.
    for r in g.core.rows(v.OUT/'detection_intervals.csv'):
        base=v.OUT/'runs'/r['method']/f"site{r['site']}"/r['setting']
        rows=[g.read(p) for p in (base/'test').glob('r*/result.json')]
        cutoff=float(r['threshold']);metric=r['metric']
        values=[x['positive_score'] if metric=='positive' else x['unmarked_score'] if metric=='unmarked'
                else max(x['wrong_key_scores']) if metric=='wrong_key_family' else x['negative_family_score'] for x in rows]
        expected=v.binomial(sum(x>=cutoff for x in values),len(values))
        assert all(float(r[k])==value for k,value in expected.items()),r
    for r in g.core.rows(v.OUT/'tablemark_registries.csv'):
        base=v.OUT/'runs/TableMark'/f"site{r['site']}"/r['setting']
        rows=[g.read(p) for p in (base/'test').glob('r*/result.json')]
        restricted=r['variant']=='restricted15'
        if restricted:
            rows=[x for x in rows if x['buyer']!=0]
        assert len(rows)==int(r['n'])
        counted={k:0 for k in ['positive','unmarked','free_unmarked','wrong_template_family','negative_family','wrong_identity']}
        for x in rows:
            keep=lambda ids:[i for i in ids if not restricted or i!=0]
            marked=keep(x['marked_matches']);unmarked=keep(x['unmarked_matches']);free=keep(x['free_unmarked_matches'])
            wrong=any(keep(ids) for ids in x['wrong_template_matches'])
            counted['positive']+=x['buyer'] in marked
            counted['unmarked']+=bool(unmarked)
            counted['free_unmarked']+=bool(free)
            counted['wrong_template_family']+=bool(wrong)
            counted['negative_family']+=bool(unmarked or free or wrong)
            counted['wrong_identity']+=any(i!=x['buyer'] for i in marked)
        assert all(int(r[k])==value for k,value in counted.items()),r
    export=g.read(v.OUT/'native_export_check.json')
    assert export['status']=='VERIFIED' and g.sha(g.ROOT/export['source_result'])==export['source_result_sha256']
    tests=(v.OUT/'test_results.txt').read_text()
    assert '9 passed in 3.74s' in tests
    # The exact experiment sources remain frozen; post-processing source hashes
    # are bound at delivery without pretending they preceded the new tests.
    documents=[v.OUT/'README.md',v.OUT/'report.md',v.OUT/'source_and_implementation_audit.md',
        g.ROOT/'docs/RP1_Generative_Detection_Audit_v15.0.md']
    broken=[]
    for p in documents:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in target or target.startswith('#'):
                continue
            target=target.split('#')[0]
            if target.endswith(('verification.json','delivery_manifest.json')):
                continue
            if not (p.parent/target).exists():
                broken.append((str(p),target))
    assert not broken,broken
    record=dict(status='VERIFIED',created_utc=g.base.now(),scope='Four local generative adaptations;not main23 re-evaluation or new scientific usability certification',
        calibration_pairs=1386,holdout_pairs=4712,total_generated_pairs=6098,all_metadata_threshold_records_checked=6098,
        retained_native_pairs_redetected=198,full_recipe_regenerations=58,meaningful_tests_passed=9,
        per_method_verification=reports,table_rows=count,prior_file_count=prior['file_count'],
        prior_science_models_code_results_unchanged=True,changed_navigation=changed,broken_document_links=broken,
        detector_has_no_true_noise_input=True,model_training_seeds_added=0,new_real_calendar_years_added=0,
        raw_retention='198selected native pairs;all6098pairs have frozen domain and output hash;other pairs regenerated on demand',
        on_demand_native_export_verified=True,report_statistics_recounted=True,
        source_sha256=g.sha(__file__),protocol_sha256=g.sha(v.CFG))
    g.dump(v.OUT/'verification.json',record)
    files=set(p for p in v.OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json')
    files.update(g.ROOT/name for name in MUTABLE)
    files.update((g.ROOT/'scripts/rp1').glob('*v15.py'))
    files.update([v.CFG,g.ROOT/'tests/test_detection_audit_v15.py',documents[-1]])
    entries={str(p.relative_to(g.ROOT)):dict(sha256=g.sha(p),bytes=p.stat().st_size) for p in sorted(files)}
    g.dump(v.OUT/'delivery_manifest.json',dict(status='VERIFIED_DELIVERY',created_utc=g.base.now(),
        prior_manifest_sha256=g.sha(v.a.OUT.parent/'delivery_manifest.json'),file_count=len(entries),files=entries))
    print('VERIFIED',len(entries),'files;',record['holdout_pairs'],'holdout pairs;',record['full_recipe_regenerations'],'replays',flush=True)


if __name__=='__main__':main()
