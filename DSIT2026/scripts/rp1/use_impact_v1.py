"""Unify saved task outputs. No embedding, detector execution or model training."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import argparse, json, sys
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as cover
from scripts.rp1.review_covertype_expansion_v1 import csvread,csvwrite
read,write,sha=cover.read,cover.write,cover.sha
SOURCE=ROOT/'reports/rp1_hydraulic_joint_v3/direct_current_main_table.csv'
ZERO=ROOT/'reports/rp1_hydraulic_joint_v3/zero_current_main_table.csv'
OUT=ROOT/'results/rp1_use_impact_v1';REPORT=ROOT/'reports/rp1_use_impact_v1'
CFG=ROOT/'configs/rp1/use_impact_v1/protocol.json'
CLASS={'D01','D11','D12','D14','D15','D21','D22','D23','D24'}
LABEL={'D11','D12','D14','D15'}
NAMES={'D01':'Credit Default','D03':'Bike Sharing','D04':'OISST','D07':'PDEBench','D08':'Wine Quality','D09':'Household Power','D10':'Beijing Air','D11':'Online Shoppers','D12':'Shuttle','D13':'Concrete','D14':'HAR','D15':'Hydraulic','D16':'Appliances','D17':'Superconductivity','D18':'ERA5','D19':'CAMELS-US','D20':'PTB-XL','D21':'RNA-Seq','D22':'Gas Sensor Drift','D23':'HIGGS','D24':'Forest CoverType'}
UNITS={'D03':'rental count','D04':'component-specific','D07':'prepared velocity units','D08':'quality score','D09':'kW','D10':'microgram/m3','D13':'MPa','D16':'Wh','D17':'K','D18':'K','D19':'mm/day'}
SOURCES={};COUNTS=Counter()
def rel(p):return str(p.relative_to(ROOT))
def parse(v,default=None):
    if not v:return default
    try:return json.loads(v) if isinstance(v,str) else v
    except (ValueError,TypeError):return v
def evidence(p):
    p=Path(p);key=rel(p)
    if key not in SOURCES:SOURCES[key]=sha(p)
    return key
def npread(p):
    evidence(p)
    with np.load(p,allow_pickle=False) as a:return dict(a)
def artifact_check(record,p):
    expected=record.get('artifacts',{}).get(rel(p),record.get('artifacts',{}).get(p.name))
    if expected:assert sha(p)==expected,p
    evidence(p)

@lru_cache(None)
def data(did):
    directory=cover.directory(did);p=directory/'prepared.npz';evidence(p)
    with np.load(p,allow_pickle=False) as a:
        wanted=['split','target','eligible','task_input_indices','task_target_indices','basin_id']
        out={k:a[k] for k in wanted if k in a}
    mp=directory/'model.npz';evidence(mp)
    with np.load(mp,allow_pickle=False) as m:
        out['classes']=m['classes'] if 'classes' in m else (np.unique(out['target']) if did in CLASS else None)
        if did=='D20':out['decision_threshold']=m['threshold']
    if did in ('D09','D10'):
        tr=out['task_target_indices'];score=tr[out['split'][tr]==3]
        out['input_rows']=out['task_input_indices'][out['split'][tr]==3]
    else:score=np.flatnonzero((out['split']==3)&out.get('eligible',np.ones(len(out['split']),bool)))
    out['score_rows']=score;out['truth']=out['target'][score]
    return out

def control_path(row,p):
    group=p.parts[p.parts.index('results')+1];did=row['dataset'];root=ROOT/'results'/group
    if group=='rp1_coverage_scale_v1':return ROOT/'results/rp1_literature_comparison_v9/controls'/did/'validation'
    if group=='rp1_covertype_expansion_v1':return root/('capacity_controls' if 'Shehab-capacity2048' in str(p) else 'controls')/did/'validation'
    if group in ('rp1_literature_adaptation_v8','rp1_literature_comparison_v9'):return root/'controls'/did/'validation'
    return root/'baselines'/did/'validation'

@lru_cache(None)
def control(path):
    path=Path(path);record=read(path/'record.json');evidence(path/'record.json')
    ap=path/('arrays.npz' if (path/'arrays.npz').exists() else 'controls.npz')
    arrays=npread(ap);expected=record.get('arrays_sha256',record.get('controls_sha256'))
    if expected:assert sha(ap)==expected
    raw=arrays.get('original_prediction',arrays.get('clean_prediction'));rep=arrays['represented_prediction']
    origmetrics=record.get('original_metrics',record.get('clean_task',record.get('original_task',{}).get('metrics')))
    repmetrics=record.get('represented_metrics',record.get('represented_task',{}))
    if isinstance(repmetrics,dict) and 'metrics' in repmetrics:repmetrics=repmetrics['metrics']
    return record,arrays,raw,rep,origmetrics,repmetrics

@lru_cache(None)
def full_raw(did):
    if did=='D24':
        a=npread(cover.directory(did)/'validation_prediction.npz')
        np.testing.assert_array_equal(a['indices'],data(did)['score_rows'])
        return a['probability']
    for group in ('rp1_legacy_uniform_v4','rp1_domain_expansion_v5','rp1_numerical_methods_v2','rp1_scientific_expansion_v3'):
        p=ROOT/'results'/group/'baselines'/did/'validation'/'controls.npz'
        if p.exists():return npread(p)['clean_prediction']
    raise ValueError(('missing original prediction',did))

def affected_mask(did,idx):
    a=data(did);score=a['score_rows']
    if did in ('D09','D10'):return np.isin(a['input_rows'],idx).any(1)
    if did=='D16':return np.isin(score[:,None]-np.arange(6)[None,:],idx).any(1)
    return np.isin(score,idx)

def outputs(row,p,r):
    did=row['dataset'];cpath=control_path(row,p);cr,ca,x0,xrep,rawmetrics,repmetrics=control(str(cpath))
    cp=p.parent/'candidate.npz';artifact_check(r,cp)
    with np.load(cp,allow_pickle=False) as f:idx=f['indices']
    np.testing.assert_array_equal(idx,ca['indices'])
    pp=p.parent/('task_prediction.npz' if (p.parent/'task_prediction.npz').exists() else 'prediction.npz')
    artifact_check(r,pp);pa=npread(pp);marked=pa['prediction']
    if 'indices' in pa:np.testing.assert_array_equal(idx,pa['indices'])
    assert marked.shape==xrep.shape==x0.shape
    n=len(data(did)['score_rows'])
    # CoverType-family files deliberately store only the changed input support.
    # Reconstruct full phase with untouched original predictions; no model replay.
    partial='task_prediction.npz'==pp.name
    if partial:
        loc=np.searchsorted(data(did)['score_rows'],idx)
        np.testing.assert_array_equal(data(did)['score_rows'][loc],idx)
        raw=full_raw(did).copy();np.testing.assert_allclose(raw[loc],x0,rtol=1e-12,atol=1e-12)
        represented=raw.copy();represented[loc]=xrep
        mw=raw.copy();mw[loc]=marked
        x0,xrep,marked=raw,represented,mw
        COUNTS['full_predictions_reconstructed_from_saved_support']+=1
    assert len(marked)==n
    affected=affected_mask(did,idx)
    assert affected.any()
    outside=marked[~affected]-xrep[~affected]
    assert not outside.size or np.max(abs(outside))<=1e-12,(did,p,'unexpected effect outside dependency map')
    return x0,xrep,marked,affected,idx,cpath,rawmetrics,repmetrics

def labels(did,pred):
    if did=='D01':return (pred>=.5).astype(int)
    if did in LABEL:return pred
    if did in CLASS:return data(did)['classes'][pred.argmax(1)]
    if did=='D20':return pred>=data(did)['decision_threshold']
    return None

def auc(y,p):
    pos=np.asarray(y)==1;n=int(pos.sum());m=len(pos)-n
    return float((rankdata(p)[pos].sum()-n*(n+1)/2)/(n*m)) if n and m else None

def metrics(did,y,p):
    if did in CLASS:
        lab=labels(did,p);classes=data(did)['classes'];f1=[];recall=[]
        for c in classes:
            tp=int(((lab==c)&(y==c)).sum());den=int((lab==c).sum()+(y==c).sum());support=int((y==c).sum())
            f1.append(2*tp/den if den else 0.);recall.append(tp/support if support else None)
        out=dict(accuracy=float(np.mean(lab==y)),macro_f1=float(np.mean(f1)),balanced_accuracy_present_classes=float(np.mean([v for v in recall if v is not None])))
        if did=='D01':out['auroc']=auc(y,p)
        if did=='D23':out['auroc']=auc(y,p[:,1])
        return out
    if did=='D20':
        lab=labels(did,p);y=np.asarray(y,bool);tp=(lab&y).sum(0);fp=(lab&~y).sum(0);fn=(~lab&y).sum(0)
        au=[auc(y[:,j],p[:,j]) for j in range(y.shape[1])];valid=[v for v in au if v is not None]
        return dict(macro_f1=float(np.mean(2*tp/np.maximum(2*tp+fp+fn,1))),micro_f1=float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(),1)),
            macro_auroc=float(np.mean(valid)) if valid else None,exact_match=float(np.mean(np.all(lab==y,axis=1))),brier=float(np.mean((p-y)**2)))
    if did=='D04':return components(p,y)
    err=p-y;den=float(np.sum((y-y.mean())**2))
    return dict(rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),r2=float(1-np.sum(err**2)/den) if den else None)

def components(p,q):
    d=p-q
    return dict(mhw_membership_change_fraction=float(np.mean(d[...,0]!=0)),mhw_category_change_fraction=float(np.mean(d[...,1]!=0)),
        dhw_change_rmse_C_weeks=float(np.sqrt(np.mean(d[...,2]**2))),dhw_change_mae_C_weeks=float(np.mean(abs(d[...,2]))),
        heat_stress_level_change_fraction=float(np.mean(d[...,3]!=0)),trailing7_level_change_fraction=float(np.mean(d[...,4]!=0)))

def change(did,p,q):
    if did=='D04':
        out=components(p,q);out['mhw_membership_changed_cell_days']=int(np.count_nonzero(p[...,0]!=q[...,0]));out['scored_mhw_labels_preserved']=bool(np.array_equal(p[...,:2],q[...,:2]));return out
    delta=p.astype(float)-q.astype(float)
    out=dict(output_rmse=float(np.sqrt(np.mean(delta**2))),output_mae=float(np.mean(abs(delta))),output_abs_p95=float(np.quantile(abs(delta),.95)),output_abs_max=float(np.max(abs(delta))),output_identical=bool(np.array_equal(p,q)))
    if did in CLASS or did=='D20':
        a,b=labels(did,p),labels(did,q);flips=a!=b
        out.update(label_changed_records=int(np.any(flips,axis=1).sum()) if flips.ndim>1 else int(flips.sum()),
            label_changed_fraction=float(np.mean(np.any(flips,axis=1))) if flips.ndim>1 else float(np.mean(flips)),label_changes=int(flips.sum()),labels_identical=bool(not flips.any()))
        out['output_unit']='probability' if did not in LABEL else 'class code; numeric distance not semantically interpretable'
        if did in LABEL:
            for key in ('output_rmse','output_mae','output_abs_p95','output_abs_max'):out.pop(key)
    else:out['output_unit']=UNITS.get(did,'native units')
    return out

def constraint_state(value):return 'pass' if value is True else 'fail' if value is False else 'not_recorded'

def one(row,p):
    r=read(p);evidence(p);did=row['dataset'];raw,rep,marked,affected,idx,cp,rawnative,repnative=outputs(row,p,r)
    task=r.get('task',{});native=r.get('task_metrics',task.get('metrics',{}));primary='macro_f1' if did in CLASS or did=='D20' else 'rmse'
    y=data(did)['truth'];scopes={};long=[]
    for scope,mask in [('full',np.ones(len(y),bool)),('affected',affected)]:
        yy=y[mask];rr,bb,ww=raw[mask],rep[mask],marked[mask]
        triple={name:metrics(did,yy,pr) for name,pr in [('raw',rr),('represented',bb),('watermarked',ww)]}
        differences={name:change(did,a,b) for name,a,b in [('representation',bb,rr),('watermark',ww,bb),('total',ww,rr)]}
        drop={}
        for key in triple['raw']:
            vals=[triple[k].get(key) for k in ('raw','represented','watermarked')]
            higher=key in ('accuracy','macro_f1','micro_f1','balanced_accuracy_present_classes','macro_auroc','auroc','exact_match','r2')
            if all(v is not None for v in vals):
                orig,base,wm=vals;drep=base-orig;dwm=wm-base;dt=wm-orig
                loss=(-dwm if higher else dwm)
                if did=='D04':
                    # Event disagreement and RMSE are nonlinear. Measure each
                    # pair directly; subtracting two errors is not WM-only error.
                    drep=differences['representation'][key];dwm=differences['watermark'][key];dt=differences['total'][key];loss=None
                long.append(dict(dataset=did,method=row['method'],repeat=r['repeat'],scope=scope,metric=key,raw=orig,represented=base,watermarked=wm,
                    representation_delta=drep,watermark_delta=dwm,total_delta=dt,watermark_degradation=loss,
                    direction='preservation_distance' if did=='D04' else 'higher_better' if higher else 'lower_better',
                    reference_note='D04 deltas are directly computed pairwise distances, not signed differences and not additive' if did=='D04' else 'signed differences of task scores; positive degradation means worse',record=rel(p)))
                drop[key]=loss
        if did=='D04':
            w=differences['watermark'];conditions=dict(scored_mhw_labels_identical=constraint_state(w['scored_mhw_labels_preserved']))
            sensitivity=dict(mhw_changed_fraction={str(t):constraint_state(w['mhw_membership_change_fraction']<=t) for t in (0,.01,.05)},
                dhw_output_rmse_C_weeks={str(t):constraint_state(w['dhw_change_rmse_C_weeks']<=t) for t in (0,.01,.1)})
            loss=None
        else:
            loss=drop[primary];eps=1e-12*max(1,abs(triple['represented'][primary]))
            conditions=dict(no_primary_performance_degradation=constraint_state(loss<=eps),
                fixed_decisions_identical=constraint_state(differences['watermark'].get('labels_identical')),
                fixed_outputs_identical=constraint_state(differences['watermark'].get('output_identical')))
            if did in CLASS or did=='D20':
                sensitivity={'allowed_primary_drop_pp':{str(t):constraint_state(loss*100<=t+1e-10) for t in (0,1,5)}}
            else:
                base=triple['represented'][primary]
                sensitivity={'allowed_rmse_increase_percent':{str(t):constraint_state(loss<=base*t/100+eps) if base>0 else 'undefined_zero_reference' for t in (0,1,5)}}
        scopes[scope]=dict(scored_records=int(mask.sum()),scored_scalar_outputs=int(marked[mask].size),metrics=triple,paired_changes=differences,
            primary_metric='MHW labels + DHW separately' if did=='D04' else primary,watermark_primary_degradation=loss,
            scenario_conditions=conditions,sensitivity=sensitivity)
    # Independently recovered task metrics must agree with historical full scores.
    aliases={'rmse':'rmse_Wh' if did=='D16' else 'rmse_K' if did=='D18' else 'rmse','mae':'mae_Wh' if did=='D16' else 'mae_K' if did=='D18' else 'mae_mm_day' if did=='D19' else 'mae'}
    for source,mm in [('raw',rawnative),('represented',repnative),('watermarked',native)]:
        if not isinstance(mm,dict):raise ValueError(('missing historical task metrics',p,source))
        for key,val in scopes['full']['metrics'][source].items():
            oldkey=aliases.get(key,key)
            if oldkey in mm and val is not None and mm[oldkey] is not None:
                np.testing.assert_allclose(val,mm[oldkey],rtol=1e-8,atol=1e-10,err_msg=str((p,source,key)))
                COUNTS['historical_metric_comparisons']+=1
    validation=r.get('detection_validation',r.get('validation',{}))
    result=dict(dataset=did,dataset_name=NAMES[did],method=row['method'],repeat=r['repeat'],record=rel(p),record_sha256=sha(p),
        source_protocol=row.get('protocol'),comparison_group=row.get('comparison_group'),control_record=rel(cp/'record.json'),
        support_samples=len(idx),full_scored_samples=len(y),affected_scored_samples=int(affected.sum()),affected_fraction=float(affected.mean()),
        scopes=scopes,native_task_metrics=dict(raw=rawnative,represented=repnative,watermarked=native),
        native_task_constraints=r.get('task_constraints',task.get('task_constraints',{})),
        detection=validation,detection_pass=validation.get('detection_checks_pass'),information_bits=r.get('information_bits'),
        full_message_recovered=r.get('positive',{}).get('payload_match') if r.get('information_bits') else None,
        original_required=r.get('original_required',r.get('capability',{}).get('original_access',False)),side_bytes=r.get('side_bytes'),
        declared_field_check=constraint_state(r.get('field_constraints_pass')),declared_embedding_budget_check=constraint_state(r.get('budget_pass')),
        finite_outputs_check=constraint_state(bool(np.isfinite(marked).all())),
        watermark_nrmse=r.get('watermark_normalized_rmse'),seconds=r.get('seconds'),
        application_requirement_source=None,application_verdict='not_assigned_no_registered_application_tolerance',
        conditions_scope='scenario-relative observations; fail is not a blanket unusable label',
        evidence_action='saved_predictions_reused; paired deltas and affected-scope scoring recomputed; no model replay')
    write(OUT/'records'/did/row['method']/f"r{r['repeat']}.json",result)
    COUNTS['saved_validation_records_processed']+=1
    return result,long

def prepare():
    files={rel(SOURCE):sha(SOURCE),rel(ZERO):sha(ZERO),rel(Path(__file__)):sha(Path(__file__))}
    cfg=dict(version='use-impact-v1',datasets=NAMES,source_files=files,
        purpose='Posthoc harmonization of existing21dataset task evidence; not pre-registered independent validation.',
        common_primary='macro-F1 for classification including multilabel; RMSE for regression/reconstruction; OISST components separate; all native task metrics retained.',
        direction='signed candidate-minus-reference differences; positive degradation always means worse. Classification performance improvement is not failure.',
        comparison='original -> represented -> marked; full-phase and dependency-defined affected scope; do not select rows by observed prediction change.',
        fixed_scopes='D09/D10 stored lag indices; D16 six-input dependency; complete window/block for all other tasks. PDE score grid already frozen. CoverType support predictions merged with unchanged full predictions.',
        declared_rules='Reuse original field and embedding budget checks; finite task output required. These are protocol checks, not universal scientific use requirements.',
        scenario_rules='Exact output/decision preservation OPTIONAL scenario only. No-degradation with numerical1e-12 tolerance; 0/1/5percentagepoint macroF1 drop or0/1/5percent relativeRMSE increase illustrative only. OISST0/1/5percent changedMHW cells and0/0.01/0.1C-week DHW outputRMSE illustrative only.',
        application_requirements='No new application tolerance supplied. Do not label data universally usable/unusable or turn illustrative thresholds into domain standards.',
        zero='Separate unchanged-input branch, basic integrity evidence reused; no extra task model execution and no zero robustness.',
        uncertainty='Three saved key/message repeats on existing splits; descriptive ranges, no statistical significance or cross-dataset population claim.',
        new_embedding=0,new_training=0,new_attacks=0)
    if CFG.exists():assert read(CFG)==cfg
    else:write(CFG,cfg)
    print('FROZEN',flush=True)

def run():
    cfg=read(CFG)
    for p,d in cfg['source_files'].items():assert sha(ROOT/p)==d,p
    rows=csvread(SOURCE);allrows=[];long=[]
    for did in sorted(NAMES):
        for row in [r for r in rows if r['dataset']==did and r['status']=='complete']:
            pp=[ROOT/p for p in parse(row['records_paths']) if '/validation/' in p];assert len(pp)==3
            for p in sorted(pp):
                result,mm=one(row,p);allrows.append(result);long.extend(mm)
        print('DONE',did,sum(r['dataset']==did for r in allrows),dict(COUNTS),flush=True)
        data.cache_clear();control.cache_clear();full_raw.cache_clear()
    assert len(allrows)==1266
    write(OUT/'details.json',allrows);csvwrite(REPORT/'metric_deltas.csv',long)
    write(OUT/'computation_receipt.json',dict(passed=True,counts=dict(COUNTS),sources=SOURCES,
        protocol_sha256=sha(CFG),source_table_sha256=sha(SOURCE),new_embeddings=0,new_training=0,new_task_model_runs=0))
    print('ALL_COMPLETE',dict(COUNTS),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args();globals()[a.action]()
