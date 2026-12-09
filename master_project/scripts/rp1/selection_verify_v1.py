"""Integrity and pairing checks on the executed study, not synthetic benchmarks."""
from pathlib import Path
from collections import Counter
import sys, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_study_common_v1 as u, selection_forest_v1 as f

def main():
    checks={};cfg=f.frozen();checks['frozen_forest_sources']=len(cfg['sources'])
    for p,h in u.read(u.CFG/'aligned_protocol.json')['sources'].items():assert u.sha(ROOT/p)==h,p
    checks['aligned_sources_unchanged']=True
    c=f.context('validation');cal=f.context('calibration')
    assert not set(c['idx'])&set(cal['idx'])
    assert not set(c['a']['group_ids'][c['idx']])&set(cal['a']['group_ids'][cal['idx']])
    checks['calibration_validation_groups_disjoint']=True
    new=0;reuse=0;formal=0;calibration=0;digests={};counts=Counter()
    for name,v in f.PROFILES:
        saved=[]
        for phase,rs in [('calibration',range(3)),('validation',[2])]:
            for r in rs:
                d=u.read(f.path(name,v,phase,r)/'record.json');p=ROOT/d['candidate_path']
                assert u.sha(p)==d['candidate_sha256']
                cc=f.context(phase)
                with np.load(p) as a:
                    np.testing.assert_array_equal(a['indices'],cc['idx']);x=a['values']
                assert d['field_pass'] and d['budget_pass']
                np.testing.assert_array_less(abs(cc['rep'].encode(x)-cc['x']),np.broadcast_to(np.asarray(d['budget_ticks'])+1e-8,x.shape))
                digests[(name,v,phase,r)]=u.fingerprint(x)
                if d['reused_candidate']:reuse+=1
                else:
                    new+=1
                    if phase=='validation':formal+=1
                    else:calibration+=1
                if phase=='calibration':saved.append(d)
        d=u.read(f.path(name,v,'validation',2)/'record.json')
        threshold=float(np.nextafter(max(s for a in saved for s in [a['unmarked']['score'],a['other']['score']]+[x['score'] for x in a['null_trials']]),np.inf))
        assert threshold==d['validation']['threshold']
        wrong=sum(x['score']>=threshold for x in d['null_trials']);assert wrong==d['validation']['wrong_count']
        obs=u.read(u.OUT/'forest'/name/str(v)/'attacks.json')['observations'];assert len(obs)==750
        for row in obs:
            assert row['detected']==(row['score']>=threshold)
            assert row['clean_accepted']==(row['clean_score']>=threshold)
            assert row['other_accepted']==(row['other_score']>=threshold)
            assert row['wrong_family_accepted']==(row['wrong_score']>=threshold)
            assert abs(row['task_loss_pp']-100*(row['task_clean_f1']-row['task_marked_f1']))<1e-10
            assert 0<=row['ber']<=1
            if row['changed_cells']==0:assert abs(row['task_loss_pp'])<1e-10 and row['class_changes']==0
            if name=='ATBaM-adapted':assert row['class_changes']==0
            counts['attacks']+=1;counts['reused_attacks']+=row['reused_attack_scores']
        counts['qualified']+=d['eligible']
    for n in ('QIM','ATBaM-adapted'):
        rs=[u.read(f.path(n,v,'validation',2)/'record.json') for nn,v in f.PROFILES if nn==n]
        assert len({r['input_sha256'] for r in rs})==1 and len({r['payload_sha256'] for r in rs})==1
        assert len({digests[(n,r['value'],'validation',2)] for r in rs})==3
        assert len({r['nrmse'] for r in rs})==3
    checks['parameter_effect_on_saved_values']=True;checks['same_input_message_and_fixed_budget']=True;checks['thresholds_derived_only_from_calibration']=True
    for t in range(30):
        for attack in f.ATTACKS:
            prev=None
            for level in f.LEVELS:
                z=f.mapping(attack,level,t);sets=[set(z[k]) for k in ['deleted','updated','replaced','zeroed']]
                for i in range(4):
                    for j in range(i):assert not sets[i]&sets[j]
                if prev is not None:
                    for before,after in zip(prev,sets):assert before<=after
                prev=sets
                assert len(z['keep'])==512-len(z['deleted'])
                assert np.all(c['a']['split'][z['donors']]==1)
    checks['attack_masks_nested_disjoint_and_development_only_donors']=True
    g=u.rows(u.REPORT/'grouped_comparisons.csv');features=u.rows(u.REPORT/'dataset_features.csv');rep=u.rows(u.REPORT/'representative_condition_audit.csv')
    assert len(g)==639 and len(features)==22 and len(rep)==36
    assert all(r['payload_matches_qim']=='True' for r in rep if r['method']!='HGW')
    assert all(r['payload_matches_qim']=='False' for r in rep if r['method']=='HGW')
    equal=sum(r['same_reference_input']=='True' for r in g)
    assert equal==u.read(u.OUT/'analysis_verification.json')['reference_input_matched']
    # The metadata declares OISST time at axis1, ERA5 time at axis2.
    assert u.read(u.data_dir('D04')/'metadata.json')['layout'][1]=='daily_time'
    assert u.read(u.data_dir('D18')/'metadata.json')['layout'][2]=='6h_time'
    rows=u.rows(u.REPORT/'hydraulic_aligned_comparison.csv')
    assert len(rows)==4 and len({r['payload_sha256'] for r in rows})==1 and len({r['input_indices_sha256'] for r in rows})==1
    for p in (u.OUT/'aligned_hydraulic').glob('*/r*/record.json'):
        d=u.read(p);assert u.sha(p.parent/'candidate.npz')==d['candidate_sha256']
    checks['reference_inputs_and_native_time_axes']=True;checks['aligned_hydraulic_message_and_rows']=True
    assert new==16 and reuse==8 and formal==4 and calibration==12
    assert counts['attacks']==4500 and counts['reused_attacks']==1500 and counts['qualified']==4
    checks['execution_counts']=dict(counts,forest_new_calibration=calibration,forest_new_formal=formal,forest_reused_candidates=reuse,aligned_new_calibration=3,aligned_new_formal=1)
    files=list(u.REPORT.glob('*.csv'))+list(u.REPORT.glob('*.png'))+list(u.REPORT.glob('*.pdf'))+[u.REPORT/'report.md']
    u.write(u.OUT/'verification.json',dict(passed=True,checks=checks,output_sha256={u.rel(p):u.sha(p) for p in files},
        analysis_source_sha256=u.sha(ROOT/'scripts/rp1/selection_analysis_v1.py'),report_source_sha256=u.sha(ROOT/'scripts/rp1/selection_report_v1.py'),
        limitations=['No independent-dataset population inference','Attack intervals pointwise, not simultaneous','ATBaM1/4 diagnostic attacks only because baseline negative checks failed','Associations exploratory, no causal or multiple-testing claims']))
    print('VERIFIED',json.dumps(checks,ensure_ascii=False))

if __name__=='__main__':main()
