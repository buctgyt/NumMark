"""Source-bound helpers for the 2026-10-31 method-selection study."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/rp1_selection_study_v1'
REPORT = ROOT / 'reports/rp1_selection_study_v1'
CFG = ROOT / 'configs/rp1/selection_study_v1'
PRIOR = ROOT / 'reports/rp1_experiment2_systematic_v1'

def clean(x):
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple, set)): return [clean(v) for v in x]
    return x

def write(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(d), ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)

def read(p): return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def parse(x):
    if x in ('', None): return None
    try: return json.loads(x)
    except (ValueError, TypeError): return x
def rel(p): return str(Path(p).resolve().relative_to(ROOT))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def fingerprint(a):
    a=np.asarray(a)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()
def csvwrite(p, rr):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rr: w.writerow({k:json.dumps(clean(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else clean(v) for k,v in r.items()})

NUM={'D11':'online_shoppers','D12':'shuttle','D13':'concrete','D14':'har','D15':'hydraulic','D16':'appliances','D17':'D17'}
def data_dir(d):
    if d in NUM: return ROOT/'data/derived/numerical_expansion_v1'/NUM[d]
    if d in ('D18','D19','D20'): return ROOT/'data/derived/scientific_expansion_v3'/d
    if d in ('D21','D22','D23'): return ROOT/'data/derived/domain_expansion_v5'/d
    if d=='D24': return ROOT/'data/derived/covertype_v1'/d
    if d=='D25': return ROOT/'data/derived/dem_v1'/d
    return ROOT/'data/derived/legacy_uniform_v4'/d

def control_dir(d, source):
    root=ROOT/str(source).split('/execution/')[0]
    for p in [root/'baselines'/d/'validation',root/'controls'/d/'validation']:
        if (p/'record.json').exists():return p
    raise FileNotFoundError((d,source))
