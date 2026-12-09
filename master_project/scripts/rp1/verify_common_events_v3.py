"""Check joined coverage and all immutable inputs, without changing experiments."""
from pathlib import Path
import csv,json
from collections import Counter
from prepare_daily_mhw_dhw_v1 import ROOT,sha,dump
OUT=ROOT/'results/rp1_event_state_common_v3'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def run():
    done=read(OUT/'completion.json')
    for p,h in done['inputs'].items():assert sha(ROOT/p)==h,p
    coverage=rows(OUT/'method_task_coverage.csv');daily=rows(OUT/'daily_point_results.csv');weekly=rows(OUT/'weekly_point_results.csv');states=rows(OUT/'weekly_state_results.csv')
    assert len(daily)==46 and len(weekly)==84 and len(coverage)==16
    dc=Counter(r['method'] for r in daily);wc=Counter(r['method'] for r in weekly);assert set(dc)==set(wc) and len(dc)==13
    assert len({(r['branch'],r['point']) for r in daily})==46 and len({(r['branch'],r['point']) for r in weekly})==84
    assert sum(r['complete_detection']=='True' for r in daily)==34
    for r in coverage:
        assert r['scope']=='√';method=r['method'];assert int(r['weekly_five_state_tasks'])==wc[method];assert int(r['daily_MHW'])==int(r['daily_DHW'])==dc[method]
        if not wc[method]:assert r['reason'] and r['status']=='尚未完成'
    tasks={r['task'] for r in states};assert len(tasks)==7 # five scientific tasks, with retrospective/confirmed variants
    expected={'regional_weekly_warm','nino34_weekly_proxy','relative_nino_retrospective','relative_nino_confirmed','IOD_retrospective','IOD_confirmed','grid_weekly_warm'}
    assert tasks==expected,tasks
    for r in weekly:assert {s['task'] for s in states if (s['branch'],s['point'])==(r['branch'],r['point'])}==expected
    for r in daily:
        assert int(r['MHW_label_denominator'])==2383124 and int(r['DHW_level_denominator'])==1079054
        assert abs(float(r['MHW_change_rate'])-int(r['MHW_label_changes'])/2383124)<1e-14
        assert abs(float(r['DHW_change_rate'])-int(r['DHW_daily_level_changes'])/1079054)<1e-14
    verified_files=0
    for folder in ['rp1_daily_mhw_dhw_v1','rp1_daily_remaining_v2','rp1_daily_ss_pkf_v3']:
        for r in read(ROOT/'results'/folder/'candidates.json'):
            assert sha(ROOT/r['path'])==r['sha256'];verified_files+=1
    assert verified_files==414
    checks=dict(status='PASS',weekly_points=84,daily_points=46,methods_with_both_cadences=13,registered_methods=16,explicit_implementation_gaps=3,daily_candidate_hashes_verified=verified_files,
        every_weekly_point_has_all_five_tasks=True,inputs_unchanged=True,all_denominators_checked=True,verifier_sha256=sha(__file__))
    dump(OUT/'verification.json',checks);print(checks,flush=True)
if __name__=='__main__':run()
