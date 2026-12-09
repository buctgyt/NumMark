"""Independent checks of field statistics and three-experiment presentation."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,gzip,json,sys,time,hashlib,re
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as s
from scripts.rp1 import statistics_core_report_v1 as presentation
def readcsv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify():
    start=time.monotonic();cfg=json.loads(s.CFG.read_text());run=json.loads((s.OUT/'execution.json').read_text())
    assert run['status']=='complete' and run['protocol_sha256']==s.sha(s.CFG)
    for p,h in cfg['sources'].items():assert s.sha(ROOT/p)==h,p
    integration=json.loads((s.OUT/'integration.json').read_text())
    for p,h in integration['source_files'].items():assert s.sha(ROOT/p)==h,p
    # Formula and aggregate identity checks apply to EVERY published field row.
    all_count=0;keys=set();details={};formula_count=0
    for ds in run['datasets']:
        p=ROOT/ds['statistics_file'];assert s.sha(p)==ds['sha256']
        with gzip.open(p,'rt',encoding='utf-8',newline='') as f:rr=list(csv.DictReader(f))
        assert len(rr)==ds['detail_rows']
        byjob=defaultdict(list)
        for r in rr:
            k=(r['dataset'],r['method'],int(r['repeat']),r['scope'],r['field'])
            assert k not in keys;keys.add(k);all_count+=1
            byjob[(r['method'],int(r['repeat']))].append(r)
            for c,a,b in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                for metric in ['mean','variance']:
                    delta=float(r[b+'_'+metric])-float(r[a+'_'+metric])
                    assert delta==float(r[c+'_'+metric+'_delta'])
                    assert abs(delta)==float(r[c+'_'+metric+'_abs_delta'])
                    formula_count+=2
            assert int(r['n'])>0 and 0<=float(r['watermark_changed_fraction'])<=1
            assert float(r['raw_variance'])>=0 and float(r['represented_variance'])>=0 and float(r['watermarked_variance'])>=0
        details[ds['dataset']]=byjob
    # Independent dense NumPy calculations for every dataset AND every method.
    selected=[];seen_methods=set()
    for did in sorted(cfg['datasets']):
        jj=[j for j in cfg['jobs'] if j['dataset']==did and j['repeat']==0]
        chosen=[jj[0]]
        q=next((j for j in jj if j['method']=='QIM'),None)
        if q and q not in chosen:chosen.append(q)
        for j in jj:
            if j['method'] not in seen_methods and j not in chosen:chosen.append(j)
        selected+=chosen;seen_methods.update(j['method'] for j in chosen)
    assert len(seen_methods)==34
    numeric_checks=0;mask_checks=0
    for did in sorted(cfg['datasets']):
        raw,idx,fields,units,meta=s.load_dataset(did,cfg)
        for j in [j for j in selected if j['dataset']==did]:
            pos,rep,wm,si=s.get_triplet(j,raw,idx)
            full_r=np.asarray(raw,dtype=np.float64)
            full_b=full_r.copy();full_b[pos]=rep
            full_w=full_r.copy();full_w[pos]=wm
            expected=details[did][(j['method'],j['repeat'])]
            for scope,aa in [('embedding_support',[raw[pos],rep,wm]),('full_validation_numeric',[full_r,full_b,full_w])]:
                aa=[np.asarray(a,dtype=np.float64).reshape(-1,len(fields)) for a in aa]
                mask=np.logical_and.reduce([np.isfinite(a) for a in aa])
                records={r['field']:r for r in expected if r['scope']==scope}
                for i,field in enumerate(fields):
                    row=records[field];assert int(row['n'])==int(mask[:,i].sum());mask_checks+=1
                    for label,arr in zip(['raw','represented','watermarked'],aa):
                        vec=arr[mask[:,i],i]
                        # Different implementation: explicit full arrays, NumPy two-pass variance.
                        np.testing.assert_allclose(float(row[label+'_mean']),np.mean(vec),rtol=2e-11,atol=2e-11,
                                                   err_msg=f"{did}/{j['method']}/{scope}/{field}/{label}/mean")
                        np.testing.assert_allclose(float(row[label+'_variance']),np.var(vec,ddof=0),rtol=2e-11,atol=2e-11,
                                                   err_msg=f"{did}/{j['method']}/{scope}/{field}/{label}/var")
                        numeric_checks+=2
                    modified=np.count_nonzero((aa[2][:,i]!=aa[1][:,i])&mask[:,i])
                    assert int(row['watermark_changed_cells'])==modified
                    for label,arr in [('representation',aa[0]),('watermark',aa[1]),('total',aa[0])]:
                        v=arr[mask[:,i],i];scale=np.max(np.abs(v));mean=float(np.mean(v));var=float(np.var(v))
                        if abs(mean)<=1e-12*scale:assert row[label+'_mean_relative_delta']==''
                        if var<=(1e-12*scale)**2:assert row[label+'_variance_relative_delta']==''
            del full_b,full_w
        print('VERIFIED',did,'dense statistics',flush=True)
    # All detection rows bind the exact original positive decision, never a message flag.
    dd=readcsv(s.REPORT/'detection_details.csv')
    for row in dd:
        native=presentation.detection(row['record'])
        assert s.parse(row['positive_accepted'])==native['positive_accepted']
        assert row['record_sha256']==native['record_sha256']
    master=readcsv(s.REPORT/'three_experiments_master.csv');assert len(master)==880
    assert len({(r['dataset'],r['method']) for r in master})==880
    by=defaultdict(list)
    for d in dd:by[(d['dataset'],d['method'])].append(d)
    for r in master:
        aa=by[(r['dataset'],r['method'])]
        assert int(r['experiment1_detected'])==sum(s.parse(v['positive_accepted']) is True for v in aa)
        assert int(r['experiment1_evaluated'])==sum(s.parse(v['positive_accepted']) is not None for v in aa)
    tasks=readcsv(s.REPORT/'experiment2_main.csv')
    old=readcsv(ROOT/'reports/rp1_use_results_views_v1/grouped_use_results.csv')
    oldby={r['evidence_id']:r for r in old}
    assert len(tasks)==944 and not any(r['module']=='sql' for r in tasks)
    assert {r['evidence_id'] for r in tasks}=={r['evidence_id'] for r in old if r['module']!='sql'}
    for r in tasks:
        o=oldby[r['evidence_id']]
        for k in ['metric','raw','represented','watermarked','delta','output_change','source_table','source_sha256']:
            assert r[k]==o[k],(r['evidence_id'],k)
    forbidden={'full_message','full_message_recovered','full_message_rate','message_recovery','message_ber','ber_mean','bit_accuracy'}
    for filename in ['three_experiments_master.csv','experiment1_main.csv','experiment1_cost_conditions.csv','experiment2_main.csv','experiment3_main.csv']:
        rr=readcsv(s.REPORT/filename);assert not (set(rr[0])&forbidden),filename
    robust=readcsv(s.REPORT/'experiment3_main.csv')
    native=readcsv(ROOT/'reports/rp1_covertype_robustness_repeated_v2/main_table.csv')
    for a,b in zip([r for r in robust if r['kind']=='robustness'],native):
        for k in ['method','attack','level','status','observations','detected','detection_rate']:
            assert s.parse(a[k])==s.parse(b[k]),k
    assert all(run[k]==0 for k in ['new_embeddings','new_training','new_inference','new_attacks','new_detection'])
    report=s.REPORT/'report.md'
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if link.endswith('verification.json'):continue
        assert (report.parent/link).exists(),link
    s.write(s.OUT/'verification.json',dict(status='PASS',source_files=len(cfg['sources']),integration_sources=len(integration['source_files']),
        full_statistic_rows_checked=all_count,delta_identity_checks=formula_count,
        dense_independent_candidates=len(selected),dense_methods=len(seen_methods),dense_datasets=len(cfg['datasets']),
        mean_variance_checks=numeric_checks,mask_count_checks=mask_checks,
        original_detection_decisions_checked=len(dd),retained_task_rows=944,excluded_sql_rows=27,
        new_embeddings=0,new_training=0,new_inference=0,new_attacks=0,new_detection=0,
        script_sha256={str(p.relative_to(ROOT)):s.sha(p) for p in [Path(__file__),ROOT/'scripts/rp1/statistics_core_report_v1.py',ROOT/'scripts/rp1/statistics_core_v1.py']},
        output_sha256={str(p.relative_to(ROOT)):s.sha(p) for p in s.REPORT.rglob('*') if p.is_file()},seconds=time.monotonic()-start,
        numerical_comparison='dense independent NumPy mean/var ddof=0 versus merged moments; tolerance2e-11 for floating point accumulation only, not usability criteria'))
    print('PASS',all_count,'rows;',numeric_checks,'independent numeric checks;',len(dd),'native detection decisions',flush=True)
if __name__=='__main__':verify()
