"""Final cross-file consistency, source-calibration and published-link checks."""
from pathlib import Path
import json, re, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import review_zero_robust_completion_v1 as rev
from watermark.benchmark.detection_protocol import freeze_threshold
read,write,sha=rev.read,rev.write,rev.sha

def main():
    v=read(rev.OUT/'verification.json');assert v['passed'] and sha(ROOT/v['review_code_path'])==v['review_code_sha256']
    s=read(rev.OUT/'summary.json');scope=read(ROOT/'configs/rp1/numerical_scope_v4/method_scope.json');assert scope['current_counts']==s
    assert s['new_robustness_datasets']==['D15'] and s['zero_robustness_run'] is False
    calproof=[]
    for name in rev.h.METHODS:
        sp=rev.h.source(name,0);base=sp.parents[2];paths=[base/'calibration'/f'r{k}'/'record.json' for k in range(3)]
        cal=[read(p) for p in paths]
        if name in rev.h.OLD16+rev.h.NEW3:threshold=freeze_threshold(cal)
        else:threshold=rev.h.cov.threshold_from(cal)
        for r in range(3):
            source=read(rev.h.source(name,r));assert source.get('detection_validation',source.get('validation'))['threshold']==threshold
            for p,h in source.get('calibration_records',{}).items():assert sha(ROOT/p)==h
            for op in rev.h.OPS:
                record=read(rev.h.OUT/'processing'/'D15'/name/op/f'r{r}'/'record.json');assert record['threshold']==threshold
        calproof.append(dict(method=name,threshold=threshold,calibration_records={str(p.relative_to(ROOT)):sha(p) for p in paths}))
    tables=read(rev.OUT/'tables.json');assert len(tables['zero'])==48 and len(tables['robustness'])==92
    assert len({(r['dataset'],r['method']) for r in tables['zero']})==48
    assert len({(r['dataset'],r['method'],r['operation']) for r in tables['robustness']})==92
    assert sum(r['reused_processing'] for r in tables['robustness'])==24
    assert read(rev.OUT/'execution_resolution.json')['unresolved_execution_errors']==0
    current=[ROOT/'CURRENT.md',ROOT/'docs/RP1_Benchmark_Overview_Current.md',ROOT/'docs/RP1_Applicability_Conditions_Current.md',
        ROOT/'docs/Project_Architecture_Current_v6.md',ROOT/'docs/RP1_Evaluation_Design_v1.md',rev.REPORT/'report.md']
    linkcount=0;bad=[]
    for p in current:
        for target in re.findall(r'\]\(([^\)]+)\)',p.read_text()):
            if target.startswith(('http:','https:','#','mailto:')):continue
            q=(p.parent/target.split('#')[0].strip('<>')).resolve();linkcount+=1
            if not q.exists():bad.append(dict(file=str(p.relative_to(ROOT)),target=target))
    assert not bad,bad
    files=current+list(rev.REPORT.glob('*.csv'))+[rev.OUT/'summary.json',rev.OUT/'verification.json',rev.OUT/'execution_resolution.json',
        ROOT/'configs/rp1/numerical_scope_v4/method_scope.json',ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv']
    write(rev.OUT/'delivery_check.json',dict(passed=True,source_calibrations_recomputed=23,source_calibration_proof=calproof,
        checked_local_links=linkcount,broken_links=[],published_files={str(p.relative_to(ROOT)):sha(p) for p in files},
        new_robustness_dataset_guard_pass=True,all_current_counts_consistent=True,unresolved_execution_errors=0))
    print('DELIVERY_VERIFIED',23,'source calibrations;',linkcount,'local links;',len(files),'published files')

if __name__=='__main__':main()
