"""Read the frozen 13-method scope and unchanged full-period watermark candidates."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='4'
import csv,json
from pathlib import Path
import numpy as np
import event_state_coverage_v2 as c
import build_original_weekly_baselines_v4 as task
ROOT=c.ROOT; OUT=ROOT/'results/rp1_common_completion_v6';REG=ROOT/'configs/rp1/rp1_common_completion_v6.json'
SCOPE=ROOT/'configs/rp1/rp1_current_baseline_scope.json'
CONFIGS=['rp1_event_state_coverage_v2.json','rp1_weekly_b2_events_v3.json','rp1_weekly_detection_repair_events_v3.json','rp1_three_adapted_weekly_events_v4.json']
read=lambda p:json.loads(Path(p).read_text())
def dump(p,v):c.b.dump(Path(p),v)
def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def catalog():
    active={r['method'] for r in read(SCOPE)['active_methods']};ps=[p for n in CONFIGS for p in read(ROOT/'configs/rp1'/n)['points'] if p['method'] in active]
    expected=list(csv.DictReader((ROOT/'results/rp1_current_baseline_scope_v1/weekly_point_results.csv').open()))
    assert {(p['method'],p['point_id']) for p in ps}=={(r['method'],r['point']) for r in expected}
    assert len(ps)==79 and len({p['point_id'] for p in ps})==79 and len(active)==13
    return ps

def load():
    x,weeks,dates,coords,w,idx,selections=task.load()
    ds={a:c.prior.old.load_data(a,a+52) for a in range(1253,1617,52)}
    np.testing.assert_array_equal(x[1253:1617],np.concatenate([ds[a]['x'].T for a in ds]))
    return x,weeks,dates,coords,w,idx,selections,ds

def check_config():
    reg=read(REG)
    for p,h in reg['sources'].items():assert c.b.sha(ROOT/p)==h,p
    return reg
