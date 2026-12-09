"""Verify complete16-method event coverage, preserving historical result hashes."""
from pathlib import Path
from collections import Counter
import csv,json
from prepare_daily_mhw_dhw_v1 import ROOT,sha,dump
OUT=ROOT/'results/rp1_event_state_common_v4'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def run():
    done=read(OUT/'completion.json')
    for p,h in done['inputs'].items():assert sha(ROOT/p)==h,p
    # Older completed experiment inputs are still unchanged.
    for p,h in read(ROOT/'results/rp1_event_state_common_v3/completion.json')['inputs'].items():assert sha(ROOT/p)==h,p
    cover=rows(OUT/'method_task_coverage.csv');daily=rows(OUT/'daily_point_results.csv');weekly=rows(OUT/'weekly_point_results.csv');states=rows(OUT/'weekly_state_results.csv')
    assert len(cover)==16 and len(daily)==55 and len(weekly)==93;dc=Counter(r['method'] for r in daily);wc=Counter(r['method'] for r in weekly);assert set(dc)==set(wc) and len(dc)==16
    for r in cover:assert r['scope']=='√' and int(r['weekly_five_state_tasks'])==wc[r['method']] and int(r['daily_MHW'])==int(r['daily_DHW'])==dc[r['method']]
    tasks={'regional_weekly_warm','nino34_weekly_proxy','relative_nino_retrospective','relative_nino_confirmed','IOD_retrospective','IOD_confirmed','grid_weekly_warm'}
    for r in weekly:assert {s['task'] for s in states if (s['branch'],s['point'])==(r['branch'],r['point'])}==tasks
    assert sum(r['complete_detection']=='True' for r in daily)==done['daily_complete_detection_configurations']
    for r in daily:
        assert int(r['MHW_label_denominator'])==2383124 and int(r['DHW_level_denominator'])==1079054
        assert abs(float(r['MHW_change_rate'])-int(r['MHW_label_changes'])/2383124)<1e-14;assert abs(float(r['DHW_change_rate'])-int(r['DHW_daily_level_changes'])/1079054)<1e-14
    ver=read(ROOT/'results/rp1_three_adapted_v4/saved_verification.json');assert ver['status']=='PASS' and ver['candidate_files']==144 and len(ver['reproduced'])==6
    for p,h in ver['inputs'].items():assert sha(ROOT/p)==h
    dump(OUT/'verification.json',dict(status='PASS',methods=16,weekly_points=93,daily_points=55,all_applicable_event_tasks_present=True,old_experiment_inputs_unchanged=True,new144_candidates_and_auxiliary_hashes_match=True,all_label_denominators_checked=True,verifier_sha256=sha(__file__)));print('PASS:16methods,93weekly,55daily',flush=True)
if __name__=='__main__':run()
