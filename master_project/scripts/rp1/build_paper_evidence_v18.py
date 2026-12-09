"""Paper evidence tables and read-only case extraction from frozen RP1 results."""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,hashlib,math
import numpy as np
import grouped_budget_v13 as g
ROOT=g.ROOT;OUT=ROOT/'reports/rp1_paper_evidence_v18';SRC=ROOT/'results/rp1_generation_controls_v17'
SOURCES={}
def bind(p):
    p=Path(p);SOURCES[str(p.relative_to(ROOT))]=g.sha(p);return p
def rows(p):return g.core.rows(bind(p))
def read(p):return g.read(bind(p))
def csvout(name,rr):
    g.write_csv(OUT/name,rr)
def group(rr,keys):
    d=defaultdict(list)
    for r in rr:d[tuple(r[k] for k in keys)].append(r)
    return sorted(d.items())
def yes(r,k):return r[k]=='True'
def vals(rr,k):return ';'.join(sorted({r[k] for r in rr if r.get(k,'')!=''}))
def extrema(rr,k):
    a=[float(r[k]) for r in rr if r.get(k,'')!='']
    return min(a) if a else None,max(a) if a else None
def md(headers,rr):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
        ['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in rr])
def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'tables').mkdir(exist_ok=True);(OUT/'cases').mkdir(exist_ok=True)
    cfg=read(ROOT/'configs/rp1/grouped_budget_v13/protocol.json')
    active=read(ROOT/'configs/rp1/rp1_current_baseline_scope.json')['active_methods']
    main23=rows(SRC/'benchmark/main23_summary.csv')
    aliases={r['method']:r['display_method'] for r in rows(SRC/'benchmark/comparison_conditions.csv')}
    trials=rows(ROOT/'results/rp1_boundary_validation_v14/all_trials.csv')
    conditions=rows(SRC/'benchmark/comparison_conditions.csv');repeat=rows(ROOT/'results/rp1_boundary_validation_v14/repeat_summary.csv')
    daily=[r for r in trials if r['batch']=='v13' and r['dataset'] in ['daily_2024','daily_2025']]
    weekly=[r for r in trials if r['batch']=='v13' and r['dataset']=='weekly_2022']
    assert len(daily)==138 and len(weekly)==81 and len(aliases)==23
    details=[]
    for key,rr in group(daily,['method','dataset','point']):
        cr=next(x for x in conditions if (x['batch'],x['method'],x['dataset'],x['point'])==('v13',*key))
        lo,hi=extrema(rr,'side_bytes')
        details.append(dict(method=key[0],display_method=aliases[key[0]],dataset=key[1],point=key[2],
            n=len(rr),detected=sum(yes(x,'detected') for x in rr),gate=sum(yes(x,'observed_gate') for x in rr),
            MHW_joint=sum(yes(x,'observed_gate') and x['MHW_changes']=='0' for x in rr),
            DHW48_joint=sum(yes(x,'observed_gate') and x['DHW_ge4_changes']==x['DHW_ge8_changes']=='0' for x in rr),
            information_bits=cr['information_bits'],coded_bits=cr['coded_bits'],comparison_group=cr['comparison_group'],
            side_bytes_min=lo,side_bytes_max=hi,B1_met=cr['B1_met'],B2_met=cr['B2_met'],B3_met=cr['B3_met'],
            source='results/rp1_boundary_validation_v14/all_trials.csv',stage='frozen_selection_test'))
    csvout('tables/S1_daily_by_year.csv',details)
    scope=[];panel=[]
    for method,label in sorted(aliases.items(),key=lambda x:x[1]):
        dd=[r for r in daily if r['method']==method];ww=[r for r in weekly if r['method']==method]
        cc=[r for r in conditions if r['method']==method and r['stage']=='frozen_selection_test']
        dc=[r for r in cc if r['dataset'].startswith('daily')];wc=[r for r in cc if r['dataset'].startswith('weekly')]
        repeatrows=[r for r in repeat if r['method']==method and r['dataset'].startswith('daily')]
        scope.append(dict(method=label,implementation=method,comparison_group=vals(cc,'comparison_group'),
            daily_points=vals(dc,'point'),weekly_points=vals(wc,'point'),information_bits=vals(cc,'information_bits'),
            coded_bits=vals(cc,'coded_bits'),message_mode=vals(cc,'message_mode'),Original_required=vals(cc,'Original_required'),
            Original_equivalent_side=vals(cc,'Original_equivalent_side'),label_informed=vals(cc,'label_informed'),
            daily_side_bytes_min=min(float(r['side_bytes_min']) for r in dc),daily_side_bytes_max=max(float(r['side_bytes_max']) for r in dc),
            weekly_side_bytes_min=min(float(r['side_bytes_min']) for r in wc),weekly_side_bytes_max=max(float(r['side_bytes_max']) for r in wc),
            shared_model_bytes=vals(cc,'shared_model_bytes_max'),embedding_fit_bytes=vals(cc,'embedding_fit_bytes_max'),
            Original_native_bytes=vals(cc,'Original_native_bytes_max'),label_access_stage=vals(cc,'label_access_stage'),
            conditions_source='results/rp1_generation_controls_v17/benchmark/comparison_conditions.csv'))
        mr=next(r for r in main23 if r['method']==method)
        row=dict(method=label,implementation=method,comparison_group=vals(dc,'comparison_group'),information_bits=vals(dc,'information_bits'),
            n_daily=len(dd),daily_detected=sum(yes(r,'detected') for r in dd),daily_gate=sum(yes(r,'observed_gate') for r in dd),
            MHW_joint=sum(yes(r,'observed_gate') and r['MHW_changes']=='0' for r in dd),
            DHW48_joint=sum(yes(r,'observed_gate') and r['DHW_ge4_changes']==r['DHW_ge8_changes']=='0' for r in dd),
            n_weekly2022=len(ww),weekly2022_detected=sum(yes(r,'detected') for r in ww),
            weekly2022_gate=sum(yes(r,'observed_gate') for r in ww),
            weekly2022_input_insufficient=sum(r['constraint_status']=='insufficient' for r in ww),
            daily_B1_met=sum(int(r['B1_met']) for r in dc),daily_B2_met=sum(int(r['B2_met']) for r in dc),daily_B3_met=sum(int(r['B3_met']) for r in dc),
            repeated_2024_MHW=next((r['MHW_joint']+'/'+r['n'] for r in repeatrows if r['dataset']=='daily_2024'),'not repeated'),
            repeated_2025_MHW=next((r['MHW_joint']+'/'+r['n'] for r in repeatrows if r['dataset']=='daily_2025'),'not repeated'),
            limits=mr['observed_boundaries'],operational_verdict='not evaluated',
            scope='v13 two years x3,not independent-year probability;v14 repeats separate')
        for k,a,b in [('MHW_joint','MHW_member_joint',row['MHW_joint']),('DHW48_joint','DHW48_joint',row['DHW48_joint'])]:assert b==int(mr[a])
        panel.append(row)
    csvout('tables/T1_method_scope.csv',scope);csvout('tables/T2_all23_observed.csv',panel)
    csvout('tables/T2b_repeats.csv',[dict(r,display_method=aliases[r['method']],scope='conditional fixed annual input;v14 not pooled with v13') for r in repeat if r['dataset'].startswith('daily')])
    reconstruction=rows(SRC/'benchmark/reconstruction_summary.csv')
    recon=[r for r in reconstruction if r['stage']!='development'];assert sum(int(r['n']) for r in recon)==484
    csvout('tables/T3_reconstruction.csv',recon)
    csvout('tables/S2_reconstruction_tolerance.csv',rows(SRC/'benchmark/reconstruction_tolerance_summary.csv'))
    csvout('tables/S3_all_conditions.csv',conditions)
    use=rows(ROOT/'results/rp1_generation_usefulness_v16/use_comparison.csv')
    cs=rows(SRC/'control_summary.csv');det=rows(ROOT/'results/rp1_detection_audit_v15/detection_intervals.csv')
    tableid=rows(ROOT/'results/rp1_detection_audit_v15/tablemark_registries.csv')
    gen=[]
    for r in cs:
        key=tuple(r[k] for k in ['method','site','setting','variant'])
        u=next(x for x in use if tuple(x[k] for k in ['method','site','setting','variant'])==key)
        row=dict(r,detected=u['detected'],negative_accepted=u['negative_accepted'],observed_gate=u['observed_gate'],
            native_rows=u['native_rows'],function=u['function'],free_payload_bits=u['free_payload_bits'],
            registered_identities=u['registered_identities'],identity_choice_bits=u['identity_choice_bits'],
            detector_assets=u['detector_assets'],shared_neural_model_file_bytes=u['shared_neural_model_file_bytes'],
            MHW_1day_joint_met=u['MHW_1day_joint_met'],DHW_state_1day_joint_met=u['DHW_state_1day_joint_met'],
            DHW_peak_0p1Cweek_joint_met=u['DHW_peak_0p1Cweek_joint_met'],
            interval_scope='pointwise paired-triplet bootstrap;not simultaneous or equivalence')
        if r['method']!='TableMark':
            matched=[x for x in det if (x['method'],x['setting'],x['version'],x['metric'])==(r['method'],r['setting'],'new','negative_family') and (r['method']=='TimeWak' or x['site']==r['site'])]
            assert len(matched)==1;d=matched[0]
            row['negative_upper95_one_sided']=d['upper95_one_sided'];row['detector_unit']='joint four-site table negative family' if r['method']=='TimeWak' else 'table negative family'
        else:
            d=next(x for x in tableid if (x['site'],x['setting'],x['variant'])==(r['site'],r['setting'],r['variant']))
            assert d['negative_family']==u['negative_accepted']
            row['negative_upper95_one_sided']=None;row['detector_unit']='balanced fixed identities;no pooled binomial interval'
        gen.append(row)
    csvout('tables/T4_generation.csv',gen)
    csvout('tables/S4_generational_sample_size.csv',rows(SRC/'sample_size_summary.csv'))
    csvout('tables/S5_literature33.csv',rows(SRC/'benchmark/literature33_status.csv'))
    controls=rows(ROOT/'results/rp1_boundary_validation_v14/controls_comparison.csv')
    evidence=[]
    for r in controls:
        folder=ROOT/'results/rp1_boundary_validation_v14/controls'/r['dataset']/r['point']/f"r{int(r['repeat']):03d}"/r['control']
        m=read(folder/'metadata.json');read(folder/'metrics.json')
        evidence.append(dict(r,source=m['source'],control_path=str(folder.relative_to(ROOT)),
            restored_points=m['intervention'].get('restored_points'),targeted_output_points=m['intervention'].get('targeted_output_points'),
            source_metrics_sha256=m['source_metrics_sha256'],selection='All24 fixed source products x4 interventions;no outcome filtering'))
    csvout('cases/all96_controls.csv',evidence)
    csvout('cases/point_cases.csv',rows(ROOT/'results/rp1_boundary_validation_v14/mechanism_point_cases.csv'))
    csvout('cases/all23_threshold_trace.csv',rows(ROOT/'results/rp1_boundary_validation_v14/mechanism_trace_all23.csv'))
    # Read existing original arrays and three sparse products. No keys, embeddings, training or detector call.
    year=2024;dates=[];packed=[]
    for y in [2023,2024,2025]:
        folder=g.OUT/'data'/f'daily_{y}'
        dates.append(np.load(bind(folder/'dates.npy')));packed.append(np.load(bind(folder/'original.npy')))
    dates=np.concatenate(dates);q=np.concatenate(packed);ev=(dates>=np.datetime64('2024-01-01'))&(dates<np.datetime64('2025-01-01'))
    scale=read(g.core.REF/'extraction.json')['scale_factor']
    coords=dict(np.load(bind(g.core.REF/'coordinates.npz')))
    cl=dict(np.load(bind(g.core.REF/'mhw_climatology.npz')));mmm=np.load(bind(g.core.REF/'dhw_climatology.npz'))['mmm']
    bind(Path(g.science.__file__));bind(Path(g.base.__file__))
    src=g.OUT/'runs/daily_2024/hgw_0/r000'
    paths={'marked':src,'restore_MHW':ROOT/'results/rp1_boundary_validation_v14/controls/daily_2024/hgw_0/r000/restore_MHW_threshold_crossings',
        'restore_DHW':ROOT/'results/rp1_boundary_validation_v14/controls/daily_2024/hgw_0/r000/restore_DHW_changed_output_windows'}
    cells=[598,650];values={'original':q[:,cells].astype(float)*scale}
    for label,path in paths.items():
        bind(path/'candidate.npz');meta=read(path/'metadata.json')
        z=g.base.load_candidate(path,np.ascontiguousarray(q[ev].T));assert g.base.arrhash(z)==meta['packed_sha256']
        a=values['original'].copy();a[ev]=z[cells].T*scale;values[label]=a
    science={};events={}
    for label,a in values.items():
        member,category,event=g.science.mhw_events(dates,a,cl['seasonal'][:,cells],cl['threshold'][:,cells])
        hs,dhw,_,_=g.science.dhw_metrics(a,mmm[cells]);science[label]=dict(member=member,category=category,hs=hs,heat=np.where(hs>=1,hs,0),dhw=dhw)
        events[label]=[dict(e,original_cell=cells[e['cell']]) for e in event]
    # Compare the replayed changes against the original sparse changes for each selected cell.
    for label,path in paths.items():
        with np.load(bind(path/'scientific_changes.npz')) as saved:
            for metric,key,threshold in [('MHW','member',None),('DHW4','dhw',4),('DHW8','dhw',8)]:
                a=science['original'][key];b=science[label][key]
                if threshold is not None:a,b=a>=threshold,b>=threshold
                for j,cell in enumerate(cells):
                    changed=np.flatnonzero((a[:,j]!=b[:,j])&ev)
                    np.testing.assert_array_equal(changed,saved[metric+'_time'][saved[metric+'_cell']==cell])
    timelines=[]
    doy=g.science.calendar(dates)[2]
    for j,cell in enumerate(cells):
        for t,date in enumerate(dates):
            row=dict(cell=cell,date=str(date),lat=float(coords['lat'][cell]),lon=float(coords['lon'][cell]),scoring_2024=bool(ev[t]),
                MHW_threshold_C=cl['threshold'][doy[t],cell],MMM_C=mmm[cell],DHW_entry_C=mmm[cell]+1)
            for label,a in values.items():
                row[label+'_SST_C']=a[t,j]
                for name,z in science[label].items():row[label+'_'+name]=None if not np.isfinite(z[t,j]) else float(z[t,j])
            timelines.append(row)
    csvout('cases/full_context_timelines.csv',timelines)
    g.dump(OUT/'cases/full_context_events.json',dict(context='2023-01-01 through2025-12-31,score2024;display windows are crops after full-context calculation',
        source=str(src.relative_to(ROOT)),cells=cells,events=events,new_embedding=False,new_detection=False))
    special=[]
    for cell,date in [(598,'2024-01-02'),(650,'2024-01-08'),(650,'2024-02-05'),(650,'2024-02-25')]:
        row=next(x for x in timelines if x['cell']==cell and x['date']==date)
        special.append(dict(row,delta_SST_C=row['marked_SST_C']-row['original_SST_C'],
            delta_effective_heat_C=row['marked_heat']-row['original_heat'],
            delta_DHW_C_weeks=row['marked_dhw']-row['original_dhw']))
    csvout('cases/key_dates.csv',special)
    insufficient=Counter(r['dataset'] for r in trials if r['constraint_status']=='insufficient')
    assert dict(insufficient)=={'weekly_2020':28,'weekly_2022':12}
    csvout('errata.csv',[dict(id='E1',source='results/rp1_generation_controls_v17/benchmark/report.md',
        issue='Sentence groups40 uncertainty-insufficient products with2022',
        correction='40 across v13:28 development weekly2020 and12 test weekly2022;2022 unknown pointwise error values233 unchanged',
        numeric_source='results/rp1_boundary_validation_v14/all_trials.csv',frozen_source_edited=False),
        dict(id='E2',source='results/rp1_generation_controls_v17/benchmark/main23_summary.csv',
        issue='v14_repeats_separate alias join omitted8 repeat-summary rows for5 adapted methods',
        correction='Join by full implementation ID;T2b includes all8 daily rows,weekly supplement includes all4;original counts and source experiments unchanged',
        numeric_source='results/rp1_boundary_validation_v14/repeat_summary.csv',frozen_source_edited=False)])
    for p in [ROOT/'results/rp1_boundary_validation_v14/report.md',SRC/'report.md',SRC/'benchmark/claims.csv',
        SRC/'benchmark/report.md',SRC/'verification.json',SRC/'delivery_manifest.json']:
        bind(p)
    g.dump(OUT/'source_manifest.json',dict(created_utc=g.base.now(),sources=SOURCES,
        new_marked_embeddings=0,new_generated_controls=0,new_training=0,new_model_inference=0,
        new_detection_trials=0,analysis='Existing summaries reformatted and two cells in three existing products replayed scientifically for cases.'))
    g.dump(OUT/'summary.json',dict(observational_methods=23,literature_items=33,main_daily_test_products=138,
        main_weekly2022_test_products=81,supplementary_daily_products=240,supplementary_weekly2019_products=40,
        reconstruction_test_and_supplement_rows=484,all_original_reconstruction_rows=1012,
        generated_triplets_reused=4712,source_cases=24,mechanism_interventions_reused=96,
        full_context_cells=2,full_context_days=len(dates),full_context_csv_rows=len(timelines),
        uncertainty_insufficient_by_dataset=dict(insufficient),new_independent_experiments=0,
        tables={p.name:len(g.core.rows(p)) for p in (OUT/'tables').glob('*.csv')},source_files=len(SOURCES)))
    (OUT/'tables/T2_all23_observed.md').write_text('# T2 全23种观测方法：冻结配置测试\n\n'+
        md(['方法','信息位','日检测／n','日联合门槛／n','MHW保持／n','DHW4/8保持／n','周检测联合／n','周输入依据不足','新重复MHW 2024；2025'],
          [[r['method'],r['information_bits'],f"{r['daily_detected']}/{r['n_daily']}",f"{r['daily_gate']}/{r['n_daily']}",
            f"{r['MHW_joint']}/{r['n_daily']}",f"{r['DHW48_joint']}/{r['n_daily']}",f"{r['weekly2022_gate']}/{r['n_weekly2022']}",
            r['weekly2022_input_insufficient'],r['repeated_2024_MHW']+'；'+r['repeated_2025_MHW']] for r in panel])+
        '\n\n日为2024/2025各3次，分年见S1；周为2022各冻结配置3次。日／周不是同一成品，不能拼成联合科学通过。门槛为检测、登记负例拒绝与输入约束。新重复每年30次单列，方法间功能、预算和辅助信息不同，非总体排名。\n')
    print('PAPER TABLES',g.read(OUT/'summary.json'),flush=True)
if __name__=='__main__':main()
