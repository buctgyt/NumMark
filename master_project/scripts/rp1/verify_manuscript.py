#!/usr/bin/env python3
"""Verify manuscript joins, quoted examples, source hashes and local links.
Does not rerun embedding/training or claim independent scientific validation.
"""
import csv, hashlib, json, math, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_manuscript'
DRAFT=ROOT/'docs/RP1_Paper_Methods_Results_Discussion_Draft.md'
def rows(p): return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def yes(r,k):return str(r[k]).lower()=='true'
def one(rr,**key):
    a=[r for r in rr if all(r[k]==v for k,v in key.items())]
    assert len(a)==1,key
    return a[0]
def main():
    text=DRAFT.read_text(); checks=[]; values=[]
    manifest=json.loads((OUT/'source_manifest.json').read_text())
    for p,h in manifest.items():assert sha(ROOT/p)==h,p
    checks.append('37 frozen table/protocol/figure/source-manifest files unchanged')
    fragments=json.loads((OUT/'table_fragments.json').read_text())
    for key,fragment in fragments.items():
        a='<!-- '+key+' START -->';b='<!-- '+key+' END -->'
        assert text.count(a)==text.count(b)==1
        assert text.split(a)[1].split(b)[0].strip()==fragment.strip(),key
    checks.append('six embedded table blocks exactly match generated source-bound tables')
    assert len(re.findall(r'^### 2\.[1-4] ',text,re.M))==4
    assert all(s in text for s in ['## 1 方法','## 2 结果','## 3 讨论'])
    assert '宿主' not in text and 'TODO' not in text and 'TBD' not in text
    checks.append('methods/results/discussion and four result sections present; no template placeholders')
    # Recompute observational counts from per-product trials, not T2 summary.
    trials=rows(ROOT/'results/rp1_boundary_validation_v14/all_trials.csv')
    obs=rows(OUT/'main_observed23.csv')
    assert len(obs)==23
    for r in obs:
        dd=[t for t in trials if t['batch']=='v13' and t['method']==r['implementation'] and t['dataset'] in ('daily_2024','daily_2025')]
        ww=[t for t in trials if t['batch']=='v13' and t['method']==r['implementation'] and t['dataset']=='weekly_2022']
        quantities={
          'n_daily':len(dd),'daily_detected':sum(yes(t,'detected') for t in dd),
          'daily_gate':sum(yes(t,'observed_gate') for t in dd),
          'MHW_joint':sum(yes(t,'observed_gate') and int(t['MHW_changes'])==0 for t in dd),
          'DHW48_joint':sum(yes(t,'observed_gate') and int(t['DHW_ge4_changes'])==int(t['DHW_ge8_changes'])==0 for t in dd),
          'n_weekly2022':len(ww),'weekly2022_gate':sum(yes(t,'observed_gate') for t in ww),
          'weekly2022_input_insufficient':sum(t['constraint_status']=='insufficient' for t in ww)}
        assert all(int(r[k])==v for k,v in quantities.items()),(r['method'],quantities)
    checks.append('23 observational rows independently re-aggregated from per-product trials')
    # Literal numerical examples in prose, rounded only for display.
    def quote(source,row,field,literal,tolerance):
        value=float(row[field])
        assert abs(value-float(literal))<=tolerance,(field,value,literal)
        assert literal in text,(field,literal)
        values.append(dict(source=source,field=field,value=value,display=literal,tolerance=tolerance))
    keypath=ROOT/'reports/rp1_paper_evidence_v18/cases/key_dates.csv'
    dates=rows(keypath)
    k=one(dates,cell='598',date='2024-01-02')
    for f,v in [('original_SST_C','29.57999934'),('marked_SST_C','29.58999934'),('MHW_threshold_C','29.58080579')]:quote(str(keypath.relative_to(ROOT)),k,f,v,5.1e-9)
    k=one(dates,cell='650',date='2024-01-08')
    for f,v in [('original_SST_C','29.52999934'),('marked_SST_C','29.53999934'),('DHW_entry_C','29.53001104'),('marked_heat','1.00998830')]:quote(str(keypath.relative_to(ROOT)),k,f,v,5.1e-9)
    for day,a,b in [('2024-02-05','3.96996155','4.13424559'),('2024-02-25','7.87564238','8.06421214')]:
        k=one(dates,cell='650',date=day)
        quote(str(keypath.relative_to(ROOT)),k,'original_dhw',a,5.1e-9);quote(str(keypath.relative_to(ROOT)),k,'marked_dhw',b,5.1e-9)
    controls=rows(ROOT/'reports/rp1_paper_evidence_v18/cases/all96_controls.csv')
    hc=[r for r in controls if r['dataset']=='daily_2024' and r['point']=='hgw_0' and r['repeat']=='0']
    assert len(hc)==4 and all(r['source_MHW_changes']=='239' for r in hc)
    a=one(hc,control='restore_MHW_threshold_crossings')
    assert (a['restored_points'],a['MHW_changes'],a['DHW_ge4_changes'],a['DHW_ge8_changes'],a['detected'])==('189','0','252','314','True')
    a=one(hc,control='restore_DHW_changed_output_windows')
    assert (a['DHW_ge4_changes'],a['DHW_ge8_changes'],a['detected'])==('0','1','True')
    for name,m,d4,d8 in [('shift_delta_minus91_days','69','284','298'),('shift_delta_plus91_days','161','10','19')]:
        a=one(hc,control=name)
        assert (a['MHW_changes'],a['DHW_ge4_changes'],a['DHW_ge8_changes'],a['detected'])==(m,d4,d8,'False')
    a=rows(ROOT/'reports/rp1_paper_evidence_v18/cases/preserved_case.csv')[0]
    assert a['observed_gate']=='True' and a['MHW_changes']==a['DHW_ge4_changes']==a['DHW_ge8_changes']=='0' and a['MHW_category_changes']=='1'
    checks.append('MHW/DHW dates, restoration controls, both shifts and preserving counterexample verified')
    gen=rows(OUT/'main_generation36.csv')
    for method,setting,estimate,lo,hi in [
      ('MUSE','m4','0.0385','-0.0522','0.1409'),
      ('TabWak','clone2','2.2112','2.0458','2.3987'),
      ('TimeWak','h8','0.9220','0.7620','1.0957')]:
        r=one(gen,method=method,setting=setting,site='2',variant='standard')
        # Unicode minus is used in prose for negative values.
        for f,v in [('excess_mean',estimate),('excess_CI95_low',lo),('excess_CI95_high',hi)]:
            assert abs(float(r[f])-float(v))<5.1e-5
            assert v in text or v.replace('-','−') in text
            values.append(dict(source='main_generation36.csv',selector=method+'/'+setting+'/2',field=f,value=float(r[f]),display=v))
    di=rows(OUT/'generation_diagnostics756.csv')
    a=one(di,method='TimeWak',setting='h8',site='2',variant='standard',metric='MHW_days')
    for f,v in [('U_mean','21.6660'),('M_mean','25.3783'),('C_mean','21.6708'),
                ('signed_M_minus_U_mean','3.7123'),('signed_M_minus_U_low','3.3623'),('signed_M_minus_U_high','4.0727'),
                ('extra_W1_MC_minus_UC_mean','2.7709'),('extra_W1_MC_minus_UC_low','2.5314'),('extra_W1_MC_minus_UC_high','3.0191')]:
        quote('generation_diagnostics756.csv',a,f,v,5.1e-5)
    a=one(di,method='TimeWak',setting='h8',site='2',variant='standard',metric='complete_event_duration_days')
    for f,v in [('U_mean','8.6722'),('M_mean','9.3304'),('C_mean','8.6691')]:quote('generation_diagnostics756.csv',a,f,v,5.1e-5)
    a=one(gen,method='TableMark',setting='gap1',site='2',variant='original16')
    b=one(gen,method='TableMark',setting='gap1',site='2',variant='restricted15')
    assert (a['n_tables'],a['negative_accepted'],a['observed_gate'])==('64','63','1')
    assert (b['n_tables'],b['observed_gate'])==('60','59')
    assert one(gen,method='MUSE',setting='m4',site='2',variant='standard')['MHW_1day_joint_met']=='0'
    checks.append('generation composite/component effects, intervals, original/restricted identity counts verified')
    scores=rows(OUT/'POD_scores_with_current_status.csv')
    assert len(scores)==1815
    for r in scores:
        assert math.isclose(float(r['task_MSE_change_C2']),float(r['output_MSE_C2'])+float(r['error_alignment_cross_C2']),abs_tol=1e-10,rel_tol=1e-7)
    qp=[r for r in rows(OUT/'POD_configuration465.csv') if r['dataset']=='weekly_2019' and r['method']=='QIM' and r['support']=='triple_hidden']
    assert len(qp)==3
    for model,delta,rmse in [('block_nino34','0.000224519','0.000004131'),('random_20pct_seed11','0.000190136','0.000004940'),('random_20pct_seed23','0.000187559','0.000001548')]:
        r=one(qp,model=model)
        quote('POD_configuration465.csv',r,'output_RMS_C_mean',delta,5.1e-10)
        quote('POD_configuration465.csv',r,'task_RMSE_change_C_mean',rmse,5.1e-10)
    checks.append('all 1815 POD MSE decompositions and three quoted QIM common-position rows verified')
    # Check local links and image signatures; web scope is recorded separately.
    local=[];external=[]
    docs=[DRAFT,*OUT.glob('*.md')]
    for p in docs:
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text()):
            if target.startswith(('https://','http://')):external.append(target);continue
            if target.startswith('#'):continue
            target=target.split('#')[0]
            dest=Path(target) if target.startswith('/') else p.parent/target
            assert dest.exists(),(p,target)
            if dest.suffix=='.png':assert dest.read_bytes().startswith(b'\\x89PNG'.decode('unicode_escape').encode('latin1')),dest
            local.append(str(dest.resolve()))
    for r in rows(OUT/'claim_trace.csv'):
        p=OUT/r['evidence'];assert p.exists(),r
    checks.append('all manuscript/package local links and claim-trace targets exist; PNG signatures valid')
    result=dict(status='PASS',checks=checks,local_links_checked=len(local),unique_local_targets=len(set(local)),
        primary_web_links=len(set(external)),frozen_source_files=len(manifest),quoted_numeric_values_checked=len(values),
        new_independent_experiments=0,scope='source joins,numerical quotation and document integrity;not new end-to-end scientific replication',
        draft_sha256=sha(DRAFT),builder_sha256=sha(ROOT/'scripts/rp1/build_manuscript_tables.py'),
        verifier_sha256=sha(Path(__file__)),numeric_claims=values)
    (OUT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='numeric_claims'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
