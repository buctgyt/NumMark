"""Read saved predictions; separate protocols, preserve failures and coverage."""
from pathlib import Path
import argparse,csv,hashlib,importlib,json,sys
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import scientific_expansion_v3 as run
OUT=run.OUT/'reports';OLD=ROOT/'results/rp1_numerical_methods_v2'
NAMES={'D01':'UCI Credit Default','D03':'Bike Sharing','D04':'OISST daily','D07':'PDEBench','D08':'Wine Quality','D09':'Household Power','D10':'Beijing Air','D11':'Online Shoppers','D12':'Shuttle','D13':'Concrete','D14':'HAR','D15':'Hydraulic','D16':'Appliances','D17':'Superconductivity','D18':'ERA5','D19':'CAMELS-US','D20':'PTB-XL'}
def safe(o):
    if isinstance(o,dict):return {str(k):safe(v) for k,v in o.items()}
    if isinstance(o,(list,tuple,set)):return [safe(v) for v in o]
    if isinstance(o,np.ndarray):return safe(o.tolist())
    if isinstance(o,np.generic):return safe(o.item())
    if isinstance(o,float) and not np.isfinite(o):return None
    return o
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(safe(o),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def rel(p):return str(Path(p).relative_to(ROOT))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(safe(v),ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else safe(v) for k,v in r.items()})
def table():
    rows=[]
    for did in run.IDS:
        cp=run.CONFIG/f'{did}.json';cfg=read(cp) if cp.exists() else {};b=cfg.get('phases',{}).get('validation',{})
        for method in run.NAMES:
            paths=sorted((run.OUT/'execution'/did/method).glob('*/r*/record.json'));rr=[read(p) for p in paths]
            vv=sorted([r for r in rr if r['phase']=='validation' and 'detection_validation' in r],key=lambda r:r['repeat'])
            errors=[r for r in rr if r['status'] in ('execution_error','incompatible')]
            rep=vv[0] if vv else next((r for r in rr if 'method_parameters' in r),{})
            row=dict(dataset=did,dataset_name=NAMES[did],method=method,protocol='scientific-expansion-v3',
                status='complete' if len(vv)==3 else errors[-1]['status'] if errors else 'pending',records=len(rr),
                development_records=sum(r['phase']=='development' for r in rr),calibration_records=sum(r['phase']=='calibration' and 'null_trials' in r for r in rr),
                validation_records=len(vv),detection_pass=sum(r['detection_validation']['detection_checks_pass'] for r in vv),
                field_constraints_pass=sum(r['field_constraints_pass'] for r in vv),budget_pass=sum(r['budget_pass'] for r in vv),
                reason='; '.join(sorted({r.get('reason','') for r in errors})),method_parameters=rep.get('method_parameters'),capability=rep.get('method_capability'),
                information_bits=rep.get('information_bits'),original_required=rep.get('original_required'),
                time_semantics='full pipeline including detection/null trials/task/I/O; not pure embedding time',
                protocol_path=rel(cp) if cp.exists() else None,configuration_sha256=sha(cp) if cp.exists() else None,records_paths=[rel(p) for p in paths])
            for key in ('side_bytes','task_metrics','task_constraints','watermark_normalized_rmse','total_normalized_rmse','changed_input_samples','changed_scalar_cells'):row[key]=[r.get(key) for r in vv]
            row['pipeline_seconds']=[r['seconds'] for r in vv]
            for key in ('representation_normalized_rmse','support_samples','phase_eligible_samples','support_cells'):row[key]=b.get(key)
            for dest,src in [('original_task','clean_task'),('represented_task','represented_task'),('original_task_constraints','clean_task_constraints'),('represented_task_constraints','represented_task_constraints')]:row[dest]=b.get(src)
            rows.append(row)
    return rows
def generic(y,p,classes=None):
    if not len(y):return {'n':0}
    if classes is None:
        e=p-y;return dict(n=len(y),rmse=float(np.sqrt(np.mean(e**2))),mse=float(np.mean(e**2)),mae=float(np.mean(abs(e))))
    fs=[]
    for c in classes:
        den=np.sum(y==c)+np.sum(p==c);fs.append(float(2*np.sum((y==c)&(p==c))/den) if den else 0.)
    return dict(n=len(y),accuracy=float(np.mean(y==p)),macro_f1=float(np.mean(fs)))
def subset(did,a,y,p,mask,classes,threshold):
    if not mask.any():return {'n':0}
    if did=='D18':
        e=(p-y)[mask];truth=y[mask];weights=np.broadcast_to(np.cos(np.deg2rad(np.tile(a['latitude'],4)))[None,:],y.shape)[mask];den=np.sum((truth-truth.mean())**2)
        return dict(n=int(mask.sum()),rmse_K=float(np.sqrt(np.mean(e**2))),mse_K2=float(np.mean(e**2)),mae_K=float(np.mean(abs(e))),area_weighted_rmse_K=float(np.sqrt(np.sum(e**2*weights)/weights.sum())),r2=float(1-np.sum(e**2)/den) if den>0 else None)
    if did=='D20':
        m=importlib.import_module('scripts.rp1.prepare_ptbxl_v3');r=m.metrics(y[mask],p[mask],threshold);r['n']=int(mask.sum());return safe(r)
    r=generic(y[mask],p[mask],classes)
    if did=='D19':
        phase=(a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool));m=importlib.import_module('scripts.rp1.prepare_camels_v3')
        r.update(m.metrics(y[mask],p[mask],a['basin_id'][phase][mask]));r['mse_mm2_day2']=r.pop('mse')
    if did=='D16':r['unit']='Wh'
    return r
def constraint_attribution(did,names,meta,raw,represented,wm):
    integers,lo,hi=run.old.constraints(meta,names)
    states={label:x.reshape(-1,len(names)) for label,x in [('raw',raw),('represented',represented),('watermarked',wm)]}
    masks={}
    for label,x in states.items():
        integer=np.zeros_like(x,dtype=bool)
        if integers:integer[:,integers]=x[:,integers]!=np.rint(x[:,integers])
        masks[label]={'nonfinite':~np.isfinite(x),'below_lower':x<lo,'above_upper':x>hi,'noninteger':integer}
    out={}
    for kind in ('nonfinite','below_lower','above_upper','noninteger'):
        rawm,repm,wmm=[masks[s][kind] for s in ('raw','represented','watermarked')]
        out[kind]={s:int(masks[s][kind].sum()) for s in masks}
        out[kind].update(representation_added=int((repm&~rawm).sum()),representation_removed=int((rawm&~repm).sum()),watermark_added=int((wmm&~repm).sum()),watermark_removed=int((repm&~wmm).sum()),per_field={name:{s:int(masks[s][kind][:,j].sum()) for s in masks}|{'watermark_added':int((wmm[:,j]&~repm[:,j]).sum()),'watermark_removed':int((repm[:,j]&~wmm[:,j]).sum())} for j,name in enumerate(names) if any(masks[s][kind][:,j].any() for s in masks)},watermark_added_flat_positions=np.argwhere(wmm&~repm)[:12].tolist())
    if did=='D19':
        r,p,w=[x[:,3]>x[:,2] for x in states.values()]
        out['tmin_above_tmax']=dict(raw=int(r.sum()),represented=int(p.sum()),watermarked=int(w.sum()),representation_added=int((p&~r).sum()),representation_removed=int((r&~p).sum()),watermark_added=int((w&~p).sum()),watermark_removed=int((p&~w).sum()))
    out['position_semantics']='First12 newly violated [flattened support sample, field] positions; complete counts computed over all support values.'
    return out
def exposure():
    rows=[]
    for did in run.IDS:
        paths=[p for p in sorted((run.OUT/'execution'/did).glob('*/validation/r*/record.json')) if read(p).get('status')=='validation_complete_including_failures']
        if not paths:continue
        a,meta=run.load(did);phase=(a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool));y=a['target'][phase]
        with np.load(run.OUT/'baselines'/did/'validation'/'controls.npz',allow_pickle=False) as z:c=dict(z)
        classes=np.unique(a['target'][a['split']==0]) if did in ('D14','D15') else None;threshold=None
        if did=='D20':
            with np.load(run.entry(did)/'model.npz',allow_pickle=False) as z:threshold=z['threshold'].copy()
        for p in paths:
            r=read(p)
            with np.load(p.parent/'candidate.npz',allow_pickle=False) as z:idx=z['indices'];wm=z['values']
            with np.load(p.parent/'prediction.npz',allow_pickle=False) as z:prediction=z['prediction']
            assert np.array_equal(idx,c['indices']) and prediction.shape==c['clean_prediction'].shape==c['represented_prediction'].shape==y.shape
            if did=='D18':
                support=np.zeros((len(a['values']),a['values'].shape[1]),bool);support[idx]=True;changed=np.zeros_like(support);changed[idx]=np.any(wm!=c['represented'],axis=(-2,-1));unit='one location next-step prediction; 16 per time block'
            else:
                support=np.zeros(len(a['values']),bool);support[idx]=True;changed=np.zeros_like(support);changed[idx]=np.any(wm!=c['represented'],axis=tuple(range(1,wm.ndim)));unit='one eligible input record/window and its task output'
                if did=='D16':
                    def spread(b):return np.array([b[max(0,i-5):i+1].any() for i in range(len(b))])
                    support=spread(support);changed=spread(changed)
            observed=support[phase];actual=changed[phase];full=np.ones_like(observed);groups={}
            for name,mask in [('full_phase',full),('common_support_exposed',observed),('actually_watermark_changed_input',actual)]:
                g={label:subset(did,a,y,pred,mask,classes,threshold) for label,pred in [('raw',c['clean_prediction']),('represented',c['represented_prediction']),('watermarked',prediction)]}
                pp=prediction[mask];rp=c['represented_prediction'][mask];difference=pp!=rp
                g['prediction_value_changes_from_represented']=int(difference.sum())
                if did=='D20':g['label_decision_changes_from_represented']=int(((pp>=threshold)!=(rp>=threshold)).sum())
                if classes is None and mask.any():g['prediction_rmse_from_represented']=float(np.sqrt(np.mean((pp-rp)**2)))
                groups[name]=g
            rows.append(dict(dataset=did,method=r['method'],repeat=r['repeat'],record=rel(p),protocol='scientific-expansion-v3',scoring_unit=unit,
                full_task_samples=int(full.sum()),support_exposed_samples=int(observed.sum()),watermark_changed_input_samples=int(actual.sum()),
                support_exposed_fraction=float(observed.mean()),watermark_changed_input_fraction=float(actual.mean()),support_input_rows=len(idx),full_phase_input_rows=int(phase.sum()),metrics=groups,
                constraint_attribution=constraint_attribution(did,a['field_names'].astype(str).tolist(),meta,a['values'][idx],c['represented'],wm),
                note='Actual changed-input membership depends on method; use common support for method comparisons.'))
        run.load.cache_clear()
    write(OUT/'exposure.json',rows);flat=[]
    for r in rows:
        d={k:v for k,v in r.items() if k!='metrics'}
        for group,g in r['metrics'].items():
            key='macro_f1' if r['dataset'] in ('D14','D15','D20') else 'rmse_K' if r['dataset']=='D18' else 'rmse';d[group+'_metric']=key
            for state in ('raw','represented','watermarked'):d[group+'_'+state]=g[state].get(key)
            v=g['watermarked'].get(key);b=g['represented'].get(key);d[group+'_delta_vs_represented']=v-b if v is not None and b is not None else None
            d[group+'_prediction_value_changes']=g['prediction_value_changes_from_represented'];d[group+'_label_decision_changes']=g.get('label_decision_changes_from_represented')
        flat.append(d)
    csvwrite(OUT/'exposure.csv',flat);return rows
def inventory():
    cfg=read(ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json');historical=('D01','D03','D04','D07','D08','D09','D10');rows=[]
    protocols={d['id']:d for d in read(ROOT/'configs/rp1/method_extension_v2/protocol.json')['datasets']}
    for d in cfg['datasets']:
        did=d['id']
        if did not in historical:continue
        evidence=d.get('current_evidence',d.get('evidence'));prepared=d.get('prepared_data',d.get('task_protocol',{}).get('reference_path',protocols.get(did,{}).get('path')))
        if did=='D07':prepared='data/processed/benchmark/scientific_grid_v1/D07_validation.npz'
        rows.append(dict(dataset=did,name=NAMES[did],source=d['source_url'],structure=d['structure'],coverage='historical protocol only; not part of 18-method v2/v3 uniform panel',evidence=evidence,evidence_exists=bool(evidence and (ROOT/evidence).exists()),data_or_protocol=prepared,data_or_protocol_exists=bool(prepared and (ROOT/prepared).exists()),comparison_rule='Historical methods/representations/tasks are separate; no 18x17 completion claim'))
    oldcov={r['id']:r for r in csv.DictReader((ROOT/'results/rp1_numerical_expansion_v1/dataset_coverage.csv').open())}
    for did in [f'D{i}' for i in range(11,21)]:
        folder=run.entry(did);mp=folder/'metadata.json';m=read(mp) if mp.exists() else {};source=m.get('source',{})
        source_url=oldcov.get(did,{}).get('source') or (source.get('source_page') if isinstance(source,dict) else source) or m.get('source_page') or m.get('source_url')
        if did=='D18':source_url=source_url or 'https://github.com/google-research/weatherbench2'
        if did=='D20':source_url=source_url or 'https://physionet.org/content/ptb-xl/1.0.3/'
        rows.append(dict(dataset=did,name=NAMES[did],source=source_url,structure=oldcov.get(did,{}).get('structure',{'D18':'time block x location x time x variable','D19':'window x time x variable','D20':'record x time x lead'}.get(did)),coverage='v3 expanded/new protocol' if did in run.IDS else 'v2 protocol',evidence='results/rp1_scientific_expansion_v3/reports/current_main_table.csv',data_or_protocol=rel(folder/'prepared.npz'),data_or_protocol_exists=(folder/'prepared.npz').exists(),metadata_path=rel(mp),metadata_sha256=sha(mp) if mp.exists() else None,metadata=m,comparison_rule='Compare within dataset/protocol; raw task values not comparable across domains'))
    assert len(rows)==17 and len({r['dataset'] for r in rows})==17
    write(OUT/'dataset_inventory.json',rows);csvwrite(OUT/'dataset_inventory.csv',[{k:v for k,v in r.items() if k!='metadata'} for r in rows]);return rows
def plot_detection(rows):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/benchmark_stage3_tmp/matplotlib'))
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    datasets=[f'D{i}' for i in range(11,21)];lookup={(r['dataset'],r['method']):r for r in rows}
    values=np.full((len(run.NAMES),len(datasets)),np.nan)
    for i,method in enumerate(run.NAMES):
        for j,did in enumerate(datasets):
            r=lookup[(did,method)]
            if r['status']=='complete':values[i,j]=r['detection_pass']
    cmap=ListedColormap(['#f7fbff','#c6dbef','#6baed6','#2171b5']);cmap.set_bad('#dddddd')
    fig,ax=plt.subplots(figsize=(11.8,9));im=ax.imshow(values,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),aspect='auto')
    ax.set_yticks(np.arange(len(run.NAMES)),list(run.NAMES));ax.set_xticks(np.arange(len(datasets)),[d+'\n'+('v3' if d in run.IDS else 'v2') for d in datasets])
    for i,method in enumerate(run.NAMES):
        for j,did in enumerate(datasets):
            r=lookup[(did,method)];text=str(r['detection_pass']) if r['status']=='complete' else 'NA' if r['status']=='incompatible' else '...'
            ax.text(j,i,text,ha='center',va='center',fontsize=8,color='white' if r['status']=='complete' and r['detection_pass']==3 else 'black')
    ax.set_xticks(np.arange(-.5,len(datasets),1),minor=True);ax.set_yticks(np.arange(-.5,len(run.NAMES),1),minor=True);ax.grid(which='minor',color='white',linewidth=.6);ax.tick_params(which='minor',bottom=False,left=False)
    ax.set_title('Detection checks passed out of 3 validation repeats\nFixed method/data ordering; NOT a scientific-usability score',pad=14)
    fig.colorbar(im,ax=ax,ticks=[0,1,2,3],fraction=.025,pad=.025,label='Passed repeats / 3')
    legend='NA: incompatible'
    if any(r['status'] not in ('complete','incompatible') for r in rows):legend+='; ...: pending/error'
    ax.legend(handles=[Patch(facecolor='#dddddd',label=legend)],loc='upper left',bbox_to_anchor=(0,-.065),frameon=False)
    fig.text(.5,.015,'Current results mix separately frozen v2/v3 protocols. Do not pool repeats or compute an overall ranking.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.19,right=.92,top=.90,bottom=.12)
    for suffix in ('png','pdf'):fig.savefig(OUT/f'detection_pass_heatmap.{suffix}',dpi=220,bbox_inches='tight')
    plt.close(fig)
def plot_task_changes(exposures):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/benchmark_stage3_tmp/matplotlib'))
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(3,2,figsize=(13,16),sharey=True)
    for ax,did in zip(axes.flat,run.IDS):
        group=[e for e in exposures if e['dataset']==did]
        key='macro_f1' if did in ('D14','D15','D20') else 'rmse_K' if did=='D18' else 'rmse'
        unit='macro-F1 (negative = lower)' if key=='macro_f1' else 'RMSE, K (positive = higher error)' if did=='D18' else 'RMSE, mm/day (positive = higher error)' if did=='D19' else 'RMSE, Wh (positive = higher error)'
        for e in group:
            g=e['metrics']['common_support_exposed'];v=g['watermarked'].get(key);b=g['represented'].get(key)
            if v is None or b is None:continue
            delta=v-b;passed=read(ROOT/e['record'])['detection_validation']['detection_checks_pass'];i=list(run.NAMES).index(e['method'])+(e['repeat']-1)*.16
            ax.scatter(delta,i,color='#2166ac' if passed else '#b2182b',marker='o' if passed else 'x',s=18,linewidths=.8,alpha=.8)
        if group:
            present={e['method'] for e in group}
            for i,method in enumerate(run.NAMES):
                if method not in present:
                    records=[read(p) for p in (run.OUT/'execution'/did/method).glob('*/r*/record.json')]
                    label='NA: incompatible' if any(r.get('status')=='incompatible' for r in records) else 'Pending / no result'
                    ax.text(.98,i,label,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=7,color='#666666')
        ax.axvline(0,color='#555555',linestyle='--',linewidth=.8);ax.grid(axis='x',alpha=.2)
        ax.set_yticks(np.arange(len(run.NAMES)),list(run.NAMES));ax.set_ylim(len(run.NAMES)-.5,-.5);ax.tick_params(axis='y',labelsize=8,labelleft=True);ax.tick_params(axis='x',labelsize=8)
        n=group[0]['support_exposed_samples'] if group else 0
        ax.set_title(f'{did} {NAMES[did]} — common support n={n}',fontsize=10)
        ax.set_xlabel('Change vs represented control: '+unit,fontsize=8)
        if not group:ax.text(.5,.5,'Pending validation',transform=ax.transAxes,ha='center')
    fig.suptitle('Task changes on common support: all three repeats, including detection failures\nFixed method order; independent panel scales; no cross-dataset aggregate ranking',fontsize=13,y=.99)
    fig.legend(handles=[Line2D([],[],marker='o',color='#2166ac',linestyle='None',label='Detection checks passed'),Line2D([],[],marker='x',color='#b2182b',linestyle='None',label='Detection checks failed')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.015))
    fig.text(.5,.003,'PTB-XL: deterministic 256-record support, not the full phase. ERA5: location forecasts. No scientific-utility threshold implied.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.95])
    for suffix in ('png','pdf'):fig.savefig(OUT/f'task_changes_common_support.{suffix}',dpi=220,bbox_inches='tight')
    plt.close(fig)
def ecg_section(exposures):
    path=run.OUT/'ptbxl/signal_diagnostics.json'
    if not path.exists():return []
    a=read(path);q=[r for r in a['rows'] if r['method']=='QIM'];e=[r for r in exposures if r['dataset']=='D20' and r['method']=='QIM']
    lines=['## ECG数值信号诊断','',
        '[逐配置信号诊断JSON](../ptbxl/signal_diagnostics.json) · [CSV](../ptbxl/signal_diagnostics.csv)。这些诊断独立于分类任务与水印检测；未指定临床用途容差，不直接判定临床可用或不可用。','']
    if len(q)==len(e)==3:
        wave=[r['support_watermark_rmse_mV'] for r in q];residual=[r['support_einthoven_rmse_mV'] for r in q];base=a['baseline']['support']['raw']['einthoven_rmse_mV']
        changes=[r['metrics']['full_phase']['watermarked']['macro_f1']-r['metrics']['full_phase']['represented']['macro_f1'] for r in e]
        lines+=[f"QIM三次检测检查均通过；共同256条记录上的波形RMSE为 {min(wave):.9g}—{max(wave):.9g} mV，Einthoven导联关系残差RMS由原始 {base:.9g} mV变为 {min(residual):.9g}—{max(residual):.9g} mV，约为原始的 {min(residual)/base:.3g}—{max(residual)/base:.3g} 倍。完整2158条记录的macro-F1变化仅 {min(changes):.9g}—{max(changes):.9g}。这说明分类变化与导联关系变化提供不同证据，不构成临床不可用判定。",'',
            '其他方法的误差较小也不能直接判为更优：例如NSHGW仅修改共同256条中的部分记录，且消息功能、实际修改范围和辅助信息与其他方法不同，必须联同主表读取。','']
    return lines
def main():
    p=argparse.ArgumentParser();p.add_argument('--skip-exposure',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    newer=table();older=read(OLD/'main_table.json')
    for r in older:r.update(protocol='numerical-methods-v2',dataset_name=NAMES[r['dataset']],source_table=rel(OLD/'main_table.json'),time_semantics='full execution pipeline; not pure embedding time')
    combined=older+newer;assert len(older)==126 and len(newer)==108 and len(combined)==234
    oldmap={(r['dataset'],r['method']):r for r in older};current=[r for r in older if r['dataset'] not in run.IDS]+newer
    for r in current:
        if r['protocol']=='scientific-expansion-v3' and (r['dataset'],r['method']) in oldmap:r['previous_protocol_result']={'table':rel(OLD/'main_table.json'),'dataset':r['dataset'],'method':r['method'],'records':oldmap[(r['dataset'],r['method'])]['records_paths']}
    assert len(current)==180 and len({(r['dataset'],r['method']) for r in current})==180
    ee=[] if args.skip_exposure else exposure()
    constraint_rows=[]
    for e in ee:
        c=e['constraint_attribution'];constraint_rows.append(dict(dataset=e['dataset'],method=e['method'],repeat=e['repeat'],**{key:sum(v.get(key,0) for v in c.values() if isinstance(v,dict)) for key in ('raw','represented','watermarked','representation_added','representation_removed','watermark_added','watermark_removed')},details=c))
    csvwrite(OUT/'constraint_attribution.csv',constraint_rows);write(OUT/'constraint_attribution.json',constraint_rows)
    for r in newer:
        r['exposure_records']=[{'repeat':e['repeat'],'full':e['full_task_samples'],'common_support':e['support_exposed_samples'],'actually_modified':e['watermark_changed_input_samples'],'scoring_unit':e['scoring_unit']} for e in ee if e['dataset']==r['dataset'] and e['method']==r['method']]
        r['constraint_attribution']=[e for e in constraint_rows if e['dataset']==r['dataset'] and e['method']==r['method']]
    for name,rows in [('v3_main_table',newer),('protocol_history_index',combined),('current_main_table',current)]:write(OUT/(name+'.json'),rows);csvwrite(OUT/(name+'.csv'),rows)
    plot_detection(current)
    plot_task_changes(ee)
    sources=inventory();summary=dict(new_protocol_combinations=108,new_protocol_status=dict(Counter(r['status'] for r in newer)),history_index_rows=234,current_main_table_rows=180,current_dataset_count=10,source_inventory_rows=17,historical_protocol_source_count=7,source_evidence_files_present=sum(r['data_or_protocol_exists'] for r in sources),new_validation_records=sum(r['validation_records'] for r in newer),new_detection_pass=sum(r['detection_pass'] for r in newer),new_detection_all_three_combinations=sum(r['validation_records']==3 and r['detection_pass']==3 for r in newer),current_status=dict(Counter(r['status'] for r in current)),exposure_records=len(ee),datasets={})
    for did in run.IDS:
        rr=[r for r in newer if r['dataset']==did];ex=[e for e in ee if e['dataset']==did]
        summary['datasets'][did]=dict(status=dict(Counter(r['status'] for r in rr)),validation_records=sum(r['validation_records'] for r in rr),detection_pass=sum(r['detection_pass'] for r in rr),all_three_detection_methods=[r['method'] for r in rr if r['validation_records']==3 and r['detection_pass']==3],full_task_samples=ex[0]['full_task_samples'] if ex else None,common_support_samples=ex[0]['support_exposed_samples'] if ex else None,actually_changed_min=min((e['watermark_changed_input_samples'] for e in ex),default=None),actually_changed_max=max((e['watermark_changed_input_samples'] for e in ex),default=None))
    # A report check, not another experiment: full-scope metrics must reproduce
    # the already saved evaluation values using only the saved predictions.
    checks=[]
    for e in ee:
        r=read(ROOT/e['record']);g=e['metrics']['full_phase']['watermarked'];did=e['dataset']
        keys={'D14':[('accuracy','accuracy'),('macro_f1','macro_f1')],'D15':[('accuracy','accuracy'),('macro_f1','macro_f1')],'D16':[('rmse','rmse_Wh')],'D18':[('rmse_K','rmse_K'),('area_weighted_rmse_K','area_weighted_rmse_K')],'D19':[('rmse','rmse'),('median_basin_nse','median_basin_nse')],'D20':[('macro_f1','macro_f1'),('macro_auroc','macro_auroc'),('brier','brier')]}[did]
        for produced,saved in keys:
            assert np.isclose(g[produced],r['task_metrics'][saved],rtol=1e-11,atol=1e-12),(e['record'],produced,g[produced],r['task_metrics'][saved])
        checks.append(e['record'])
    write(OUT/'report_verification.json',dict(history_rows=234,current_rows=180,new_rows=108,current_unique_dataset_method_pairs=180,full_scope_metrics_reproduced=len(checks),record_paths=checks,source_evidence_files_present=summary['source_evidence_files_present'],no_reembedding=True,no_cross_protocol_repeat_pooling=True))
    write(OUT/'summary.json',summary)
    lines=['# 新科学数据与扩大修改范围：分协议比较','',f"v3登记108个方法—数据集组合；当前完成 {summary['new_protocol_status'].get('complete',0)} 个，正式验证 {summary['new_validation_records']} 份，其中检测检查通过 {summary['new_detection_pass']} 份。未完成和不兼容状态保留，检测失败不删除任务结果。",'',
        '当前主表覆盖10个数据集×18项方法=180个组合登记；历史索引为v2的126行加v3的108行=234行。D14—D16当前主表使用v3，并保留v2链接。两个协议的三次重复不合并成六次独立重复。','',
        'v3相对v2同时扩大共同修改范围，并更换seed、context及稳定原始row_ids。两批性能差异不能因果归因为覆盖率单一变量，也不作配对显著性检验。本轮用于说明旧稀疏修改证据的局限并提供新协议下的大范围实测；支持规模的单变量机制实验需另立配对协议。','',
        '来源矩阵共17个已取得来源，其中7个历史来源仅链接原协议；不能写成18方法×17数据源已完成。EuroSAT不属于当前核心范围，Sleep-EDF未接入，周尺度OISST历史版本不额外充数。','',
        '| 数据 | 完整组合/18 | 检测通过/验证 | 全量评分单元 | 共同修改范围 | 实际修改范围 |','|---|---:|---:|---:|---:|---:|']
    for did,s in summary['datasets'].items():lines.append(f"| {did} {NAMES[did]} | {s['status'].get('complete',0)}/18 | {s['detection_pass']}/{s['validation_records']} | {s['full_task_samples']} | {s['common_support_samples']} | {s['actually_changed_min']}—{s['actually_changed_max']} |")
    lines+=['','ERA5以位置的下一步预测为评分单元（每个时间块16个）；其余以完整记录/窗口为单元。PTB-XL每phase按固定身份规则选择至多256条完整记录，另列全量、共同范围和实际修改子集。D16考虑修改记录及其后五个任务起点。','',
        '## 对照与解释','',
        '- D16的原始验证数据无字段违规，共同定点表示先产生8处RH_out超过上界100的问题。53/54水印成品仍有字段违规，不应全部归因为水印新增损坏；具体新增/消除位置逐项记录在constraint_attribution.csv。该转换边界问题保留为适用性限制，不为通过检查重跑或调参。',
        '- raw、represented、watermarked分别为原始数据、共同表示控制和水印成品。额外水印误差对represented计算，表示误差另列。','- 三类范围复用已保存预测，没有重新嵌入或训练。实际修改子集由方法决定，仅作解释，不替代共同范围的比较。','- 分类子集macro-F1使用固定训练类别集合，子集中缺失类别按零计；PTB-XL某类没有正/负样本时该类AUROC记为null。子集分数仅作描述。','- PTB-XL多标签分类阈值仅在开发集选择后冻结，与水印检测校准阈值独立；ERA5报告多位置温度误差和面积加权误差；CAMELS报告流量误差及流域NSE。不同任务分数不混合排序。','- 字段边界与任务域诊断分别保留；1%训练标准差是实验预算，不是科学用途容差。','- pipeline_seconds包含嵌入、检测、负例试验、任务及I/O，不是纯嵌入耗时。','- 条件错误密钥验证不能推导总体FPR，本轮不含攻击鲁棒性或任务模型重训练。','',
        '## 文件','',
        '- v3_main_table.csv/json：108行本轮结果与状态。','- current_main_table.csv/json：180行当前分组主表。','- protocol_history_index.csv/json：234行分协议索引。','- exposure.csv/json：全量、共同范围、实际修改范围三对照任务结果。','- dataset_inventory.csv/json：17来源、实际文件与原协议入口；JSON保留完整准备元信息。','']
    lines+=['## 检测图','', '![18方法×10数据集检测通过次数](detection_pass_heatmap.png)','',
        'PNG与PDF由current_main_table直接生成，固定方法及数据ID顺序、不按结果排名；灰色为不兼容或尚未完成。仅表示三次独立验证中的检测检查通过次数，不是科学可用性图。v2/v3分协议展示，不据此进行跨协议总排名。','',
        '## 共同范围的任务变化图','', '![六数据集任务变化](task_changes_common_support.png)','',
        '每方法三次重复均保留，红叉为检测检查失败。各面独立坐标尺度和单位，不做跨数据总排名。PTB-XL只使用共同256条记录计算图中差值，完整验证集及实际修改子集另见exposure表。图中零点表示任务指标与同表示控制相同，不是科学用途容差。','',
        '## 完整验证集的任务变化范围','', '| 数据 | 指标 | 相对共同表示的最小变化 | 最大变化 |','|---|---|---:|---:|']
    for did in run.IDS:
        group=[e for e in ee if e['dataset']==did];key='macro_f1' if did in ('D14','D15','D20') else 'rmse_K' if did=='D18' else 'rmse'
        changes=[e['metrics']['full_phase']['watermarked'][key]-e['metrics']['full_phase']['represented'][key] for e in group]
        if changes:lines.append(f'| {did} | {key} | {min(changes):.9g} | {max(changes):.9g} |')
    lines+=['','本表为完整验证集，上图为共同修改范围；PTB-XL完整集可能稀释256条修改记录的影响，应结合上图和exposure对照。F1负变化表示下降，RMSE正变化表示误差增大；包含检测失败方法，不表示科学可用/不可用标准。','']
    lines+=ecg_section(ee)
    (OUT/'report.md').write_text('\n'.join(lines));print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
