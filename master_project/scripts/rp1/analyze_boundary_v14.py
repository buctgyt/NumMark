"""Keep all23 methods visible and append targeted evidence without pooling n."""
from collections import defaultdict
import numpy as np
from scipy.stats import beta
import boundary_validation_v14 as b
import report_grouped_budget_v13 as old
g=b.g;OUT=b.OUT

def ci(k,n):return [0. if k==0 else float(beta.ppf(.025,k,n-k+1)),1. if k==n else float(beta.ppf(.975,k+1,n-k))]

def main():
    cfg=g.read(g.CFG);groups={r['method']:r for r in cfg['groups']};prior=old.effective_rows(g.OUT,groups)
    rows=[g.read(p) for p in sorted((OUT/'runs').glob('*/*/r*/metrics.json'))]
    for r in prior:r['batch']='v13'
    for r in rows:
        r.update(batch='v14',artifact_path=str((OUT/'runs'/r['dataset']/r['point']/f'r{r["repeat"]:03d}').relative_to(g.ROOT)),constraint_status=old.constraint_status(r),actual_use_status='not_evaluated_no_sourced_operational_requirement')
        access=groups[r['method']];r.update(comparison_group=access['comparison_group'],Original_required=r['method']=='TabularMark',Original_equivalent_side=access['Original_equivalent_side'],label_informed=access['label_informed'],message_mode=access['message_mode'])
    g.write_csv(OUT/'all_trials.csv',prior+rows)
    summary=[]
    for dataset,point in sorted({(r['dataset'],r['point']) for r in rows}):
        rr=[r for r in rows if (r['dataset'],r['point'])==(dataset,point)];r=rr[0];n=len(rr)
        s={k:r[k] for k in ('dataset','point','method','comparison_group','information_bits','coded_bits','Original_required','Original_equivalent_side','label_informed','message_mode')}
        s.update(n=n,detected=sum(r['detected'] for r in rr),gate=sum(r['observed_gate'] for r in rr),side_bytes_min=min(r['side_bytes'] for r in rr),side_bytes_max=max(r['side_bytes'] for r in rr),input_RMS_max_C=max(r['input_RMS_C'] for r in rr),input_max_C=max(r['input_max_C'] for r in rr),negative_families=n)
        for bb in cfg['budgets']:s[bb['id']+'_met']=sum(g.budget_pass(r,bb) for r in rr)
        if r['branch']=='daily':
            for name,fields in [('MHW',['MHW_changes']),('MHW_category',['MHW_category_changes']),('DHW48',['DHW_ge4_changes','DHW_ge8_changes'])]:
                k=sum(x['observed_gate'] and all(x[f]==0 for f in fields) for x in rr);lo,hi=ci(k,n);s.update({name+'_joint':k,name+'_success_CP95_lower':lo,name+'_success_CP95_upper':hi})
            s['zero_failure_one_sided95_upper']=1-.05**(1/n)
        summary.append(s)
    g.write_csv(OUT/'repeat_summary.csv',summary)
    purposes=g.core.rows(g.OUT/'purpose_comparison.csv')
    for r in purposes:r['batch']='v13'
    for r in rows:
        if r['branch']!='daily':continue
        for task,key in [('MHW_membership','MHW_changes'),('MHW_category','MHW_category_changes'),('DHW_ge4','DHW_ge4_changes'),('DHW_ge8','DHW_ge8_changes')]:
            purposes.append({**{k:r[k] for k in ('dataset','point','method','repeat','batch','comparison_group','information_bits','side_bytes','detected','observed_gate','artifact_path','constraint_status')},'task':task,'changes':r[key],'joint_requirement_met':r['observed_gate'] and r[key]==0,'requirement':'registered exact-result preservation;not operational usability'})
    recon=g.core.rows(g.OUT/'reconstruction_all.csv')
    for r in recon:r['batch']='v13'
    newrecon=[g.read(p)['metrics'] for p in sorted((OUT/'reconstruction/weekly_2019').glob('*/*.json'))]
    for r in newrecon:
        r['batch']='v14';src=next(x for x in rows if (x['dataset'],x['point'],x['repeat'])==(r['dataset'],r['point'],r['repeat']))
        purposes.append({**{k:src[k] for k in ('dataset','point','method','repeat','batch','comparison_group','information_bits','side_bytes','detected','observed_gate','artifact_path','constraint_status')},'task':r['condition'],'output_RMS_C':r['output_RMS_C'],'task_RMSE_change_C':r['task_RMSE_change_C'],'joint_requirement_met':None,'requirement':'continuous changes and hypothetical tolerance;no operational threshold'})
    g.write_csv(OUT/'purpose_comparison.csv',purposes);g.write_csv(OUT/'reconstruction_all.csv',recon+newrecon)
    sensitivity=[]
    for r in newrecon:
        for tol in (0.,.0001,.001,.01,.05,.1):sensitivity.append(dict(**r,hypothetical_tolerance_C=tol,joint_requirement_met=r['observed_gate'] and r['output_RMS_C']<=tol,positive_RMSE_degradation_met=max(r['task_RMSE_change_C'],0)<=tol,operational=False))
    g.write_csv(OUT/'new_reconstruction_tolerance.csv',sensitivity)
    controls=[]
    for path in sorted((OUT/'controls').glob('*/*/r*/*/metrics.json')):
        r=g.read(path);src=g.read(g.OUT/'runs'/r['dataset']/r['point']/f'r{r["repeat"]:03d}'/'metrics.json')
        for k in ('MHW_changes','MHW_category_changes','DHW_ge4_changes','DHW_ge8_changes','DHW_max_C_weeks'):r['source_'+k]=src[k]
        r['MHW_change_count_differs']=r['MHW_changes']!=src['MHW_changes'];r['DHW48_change_count_differs']=(r['DHW_ge4_changes'],r['DHW_ge8_changes'])!=(src['DHW_ge4_changes'],src['DHW_ge8_changes']);controls.append(r)
    g.write_csv(OUT/'controls_comparison.csv',controls)
    methodrows=[]
    for method in sorted(groups):
        rr=[r for r in prior if r['method']==method and r['dataset'] in ('daily_2024','daily_2025')];ww=[r for r in prior if r['method']==method and r['dataset']=='weekly_2022'];new=[r for r in summary if r['method']==method]
        r=dict(method=method,comparison_group=groups[method]['comparison_group'],daily_v13_n=len(rr),daily_detected=sum(x['detected'] for x in rr),daily_gate=sum(x['observed_gate'] for x in rr),MHW_member_joint=sum(x['observed_gate'] and x['MHW_changes']==0 for x in rr),DHW48_joint=sum(x['observed_gate'] and x['DHW_ge4_changes']==x['DHW_ge8_changes']==0 for x in rr),weekly2022_v13_n=len(ww),weekly2022_detected=sum(x['detected'] for x in ww),weekly2022_gate=sum(x['observed_gate'] for x in ww),weekly2022_constraint_insufficient=sum(x['constraint_status']=='insufficient' for x in ww),v14_additional_n=sum(x['n'] for x in new),new_evidence=';'.join(x['dataset']+':'+x['point'] for x in new),evidence='purpose_comparison.csv;all_trials.csv;mechanism_trace_all23.csv',operational_status='未评价')
        reasons=[]
        if r['daily_detected']<len(rr):reasons.append('日检测失败')
        if any(x['null_accepted'] or x['correct_Original_accept'] for x in rr+ww):reasons.append('登记负例接受')
        if any(x['constraint_status']=='not_met' for x in rr+ww):reasons.append('产品约束超限')
        if r['weekly2022_constraint_insufficient']:reasons.append('2022周误差依据不足')
        if any(x['MHW_changes'] for x in rr):reasons.append('MHW成员改变')
        if any(x['DHW_ge4_changes'] or x['DHW_ge8_changes'] for x in rr):reasons.append('DHW4/8改变')
        if method=='AK':reasons.append('v14重复出现科学状态改变')
        r['observed_boundaries']='；'.join(reasons) or '见逐用途连续差异及访问条件';methodrows.append(r)
    assert len(methodrows)==23;g.write_csv(OUT/'main23_boundaries.csv',methodrows)
    g.dump(OUT/'analysis_summary.json',dict(main_methods=23,old_artifacts=len(prior),new_artifacts=len(rows),old_reconstruction=len(recon),new_reconstruction=len(newrecon),interventions=len(controls),purpose_rows=len(purposes),protocol_sha256=g.sha(b.CFG)))
    print('tables',len(prior),len(rows),len(purposes),flush=True)

def trace():
    rows=[];cases=[]
    for dataset in ('daily_2024','daily_2025'):
        s=b.state(dataset);x=s['q'].T*s['scale'];doy=g.science.calendar(s['dates'])[2][s['ev']];th=s['cl']['threshold'][doy];hs=x-s['mmm'];heat=np.where(hs>=1,hs,0);tropical=abs(s['c']['lat'])<=30
        for folder in sorted((g.OUT/'runs'/dataset).glob('*/r*')):
            met=g.read(folder/'metrics.json');z=g.base.load_candidate(folder,s['q']);y=z.T*s['scale'];change=y-x;ny=y-s['mmm'];nh=np.where(ny>=1,ny,0);dh=nh-heat
            cross=(x>th)!=(y>th);entry=((hs>=1)!=(ny>=1))&tropical[None,:]
            row=dict(dataset=dataset,point=met['point'],method=met['method'],repeat=met['repeat'],source=str(folder.relative_to(g.ROOT)),modified_values=int(np.count_nonzero(change)),MHW_point_threshold_crossings=int(cross.sum()),MHW_membership_changes=met['MHW_changes'],DHW_HotSpot_entry_crossings=int(entry.sum()),effective_heat_max_change_C=float(abs(dh[:,tropical]).max()),DHW_max_change_C_weeks=met['DHW_max_C_weeks'],DHW_ge4_changes=met['DHW_ge4_changes'],DHW_ge8_changes=met['DHW_ge8_changes'],max_input_change_C=float(abs(change).max()))
            rows.append(row)
            if met['point'] in b.DAILY:
                for kind,mask in [('MHW_threshold',cross),('DHW_entry',entry)]:
                    where=np.argwhere(mask)
                    if len(where):
                        t,c=where[np.argmax(abs(dh[mask]))] if kind=='DHW_entry' else where[0]
                        cases.append(dict(**row,case_type=kind,date=str(s['dates'][s['ev']][t]),cell=int(c),lat=float(s['c']['lat'][c]),lon=float(s['c']['lon'][c]),original_C=float(x[t,c]),marked_C=float(y[t,c]),point_change_C=float(change[t,c]),MHW_threshold_C=float(th[t,c]),DHW_entry_C=float(s['mmm'][c]+1),effective_heat_change_C=float(dh[t,c])))
        print('trace',dataset,flush=True)
    assert len(rows)==138 and len({r['method'] for r in rows})==23
    g.write_csv(OUT/'mechanism_trace_all23.csv',rows);g.write_csv(OUT/'mechanism_point_cases.csv',cases)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--trace',action='store_true');args=ap.parse_args()
    trace() if args.trace else main()
