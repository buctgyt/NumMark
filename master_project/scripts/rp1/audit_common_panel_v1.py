"""Read-only historical evidence and common-support integrity audits."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from watermark.benchmark.common import sha256,dump
from watermark.benchmark import common_panel as panel
OUT=ROOT/'results/rp1_common_panel_v1'
def historical():
    mismatches=[];counts={}
    for name in ('rp1_uci_constraints_v2','rp1_coverage_batch1','rp1_coverage_batch2'):
        root=ROOT/'results'/name;manifest=panel.read(root/'manifest.json')
        for p,h in manifest.items():
            if sha256(root/p)!=h:mismatches.append(str(root/p))
        counts[name+'_artifacts']=len(manifest)
        lock=panel.read(root/'execution_lock.json')
        for p,h in lock['code'].items():
            if sha256(ROOT/p)!=h:mismatches.append(p)
        counts[name+'_code']=len(lock['code'])
    root=ROOT/'results/rp1_uci_oisst_pilot_v1';m=panel.read(root/'manifest.json')
    for section in ('inputs','code','artifacts'):
        for p,h in m[section].items():
            target=Path(p) if Path(p).is_absolute() else root/p if section=='artifacts' else ROOT/p
            if sha256(target)!=h:mismatches.append(str(target))
        counts['uci_pilot_'+section]=len(m[section])
    if mismatches:raise ValueError(mismatches)
    dump(OUT/'preservation.json',dict(unchanged=True,counts=counts,mismatches=mismatches,
         scope='frozen source, inputs and experiment artifacts; current navigation documents may be updated'))
    print(json.dumps(dict(historical_evidence_unchanged=True,counts=counts)))

if __name__=='__main__':historical()
