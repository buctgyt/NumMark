"""All-data characterization and source-level audit of representative comparisons.

Features are measured on the registered QIM input as a fixed reference. A method
with different row IDs/shape is explicitly excluded from same-input associations.
No imputation of unknown precision, timing structure, or message provenance.
"""
from pathlib import Path
import sys, hashlib, json
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import skew, spearmanr
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_study_common_v1 as u

def digest_payload(did,source,r):
    folder=source.split('/')[1]
    kind={'rp1_legacy_uniform_v4':'legacy_uniform_v4','rp1_scientific_expansion_v3':'scientific_expansion_v3','rp1_domain_expansion_v5':'domain_expansion_v5'}
    if folder not in kind:return None
    cfg=ROOT/'configs/rp1'/kind[folder]/f'{did}.json'
    d=u.read(cfg);root=hashlib.sha256(d['seed'].encode()).digest();label=f'{did}/validation/r{r}'
    payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
    return hashlib.sha256(payload).hexdigest()

def feature_input(r):
    did=r['dataset'];source=u.parse(r['source_records'])[0]
    data_path=u.data_dir(did)/'prepared.npz'
    if did=='D25':
        with np.load(data_path) as a:
            raw=a['validation'].astype(float)[...,None];training=a['training'].astype(float)
        idx=np.arange(raw.size);rep=dict(quantum=[1],training_std=[training.std()],integer_fields=[True],columns=['elevation_m'])
        control=None;bound=np.array([1.]);represented=raw.copy()
    else:
        control=u.control_dir(did,source);cr=u.read(control/'record.json');rep=cr['representation']
        cp=control/('controls.npz' if (control/'controls.npz').exists() else 'arrays.npz')
        with np.load(cp) as a:idx=a['indices'].copy();represented=a['represented'].copy()
        with np.load(data_path) as a:raw=a['values'][idx]
        bound=np.asarray(cr.get('field_budget_ticks',np.minimum(10,np.floor(.01*np.array(rep['training_std'])/np.array(rep['quantum'])+1e-10))))
    return raw,represented,idx,rep,bound,data_path,control

def features(primary):
    ds=[];fields=[];refs={}
    for r in sorted((x for x in primary if x['method']=='QIM'),key=lambda x:x['dataset']):
        did=r['dataset'];raw,represented,idx,rep,bound,data_path,control=feature_input(r)
        p=raw.shape[-1];flat=np.asarray(raw).reshape(-1,p);std=np.asarray(rep['training_std']);q=np.asarray(rep['quantum']);ints=np.asarray(rep['integer_fields'])
        chosen=np.linspace(0,len(flat)-1,min(4096,len(flat)),dtype=int);sample=np.asarray(flat[chosen],float)
        iqr=np.quantile(sample,.75,axis=0)-np.quantile(sample,.25,axis=0)
        skewness=np.zeros(p);valid=np.std(sample,axis=0)>0
        if valid.any():skewness[valid]=np.abs(skew(sample[:,valid],axis=0,bias=False))
        duplicates=np.array([1-len(np.unique(sample[:,j]))/len(sample) for j in range(p)])
        qnorm=np.divide(q,std,out=np.full(p,np.nan),where=std>0)
        # Native temporal/spatial axes, never concatenate unrelated records.
        diff=None;adj='not_applicable'
        if did=='D25':diff=np.concatenate([np.diff(raw,axis=0).reshape(-1,p),np.diff(raw,axis=1).reshape(-1,p)]);adj='horizontal/vertical spatial neighbors'
        elif did in ('D04','D14','D15','D19','D20'):diff=np.diff(raw,axis=1).reshape(-1,p);adj='within-window time neighbors'
        elif did=='D18':diff=np.diff(raw,axis=2).reshape(-1,p);adj='time neighbors within ERA5 block; spatial axis retained'
        elif did=='D07':diff=np.diff(raw,axis=2).reshape(-1,p);adj='time neighbors at same PDE spatial location'
        elif did in ('D09','D10','D16'):
            with np.load(data_path) as a:
                keep=np.diff(idx)==1
                if 'entity' in a:keep &= a['entity'][idx][1:]==a['entity'][idx][:-1]
                if 'sample_index' in a:keep &= np.diff(a['sample_index'][idx])==1
            diff=np.diff(raw,axis=0)[keep].reshape(-1,p);adj='consecutive source indices; same entity if registered'
        adjacent=None if diff is None or not len(diff) else float(np.sqrt(np.mean((diff/np.where(std>0,std,1))**2)))
        corr=None
        if valid.sum()>1:
            co=np.corrcoef(sample[:,valid],rowvar=False);corr=float(np.median(abs(co[np.triu_indices(len(co),1)])))
        for j in range(p):fields.append(dict(dataset=did,field=rep['columns'][j],quantum=q[j],training_std=std[j],quantum_over_training_sd=qnorm[j],budget_ticks=bound[j],can_change=bool(bound[j]>=1),integer=bool(ints[j]),sample_duplicate_fraction=duplicates[j],sample_abs_skew=skewness[j],sample_iqr=iqr[j]))
        row=dict(dataset=did,dataset_name=r['dataset_name'],input_shape=list(raw.shape),numerical_fields=p,scalar_count=raw.size,
            sampled_numeric_rows=len(sample),precision_role='registered numerical representation, not inferred measurement resolution',
            integer_field_fraction=float(ints.mean()),quantum_sd_median=float(np.nanmedian(qnorm)),
            nonmodifiable_field_fraction=float(np.mean(bound<1)),duplicate_fraction_median=float(np.median(duplicates)),
            abs_skew_median=float(np.median(skewness)),interfield_abs_corr_median=corr,
            adjacency_kind=adj,adjacent_diff_training_sd_rmse=adjacent,
            precision_group='all_integer' if ints.all() else 'mixed_integer_real' if ints.any() else 'all_real',
            budget_group='has_zero_budget_fields' if np.any(bound<1) else 'all_numeric_fields_modifiable',
            source_data=u.rel(data_path),source_sha256=u.sha(data_path),reference_record=u.parse(r['source_records'])[0],
            control_path=u.rel(control) if control else 'native DEM grid',input_indices_sha256=u.fingerprint(idx),represented_sha256=u.fingerprint(represented))
        ds.append(row);refs[did]=(u.fingerprint(idx),list(raw.shape))
        print('FEATURES',did,raw.shape,flush=True)
    u.csvwrite(u.REPORT/'dataset_features.csv',ds);u.csvwrite(u.REPORT/'field_features.csv',fields)
    return ds,refs

def annotate(primary,ds,refs):
    features={r['dataset']:r for r in ds};out=[];cache={}
    for r in primary:
        source=u.parse(r['source_records'])[0];p=ROOT/source;rec=u.read(p)
        if source not in cache:
            with np.load(p.parent/'candidate.npz') as a:
                keys=a.files;v=a['values'] if 'values' in a else a['grid'] if 'grid' in a else a['candidate']
                ids=a['indices'] if 'indices' in a else np.arange(v.size)
                shape=list(v.shape);match=u.fingerprint(ids)==refs[r['dataset']][0] and shape==refs[r['dataset']][1]
                if r['dataset']=='D25':match=v.size==4096 # fixed registered native grid, checked separately in source protocol
            cache[source]=(match,shape)
        params=rec.get('method_parameters',rec.get('parameters',{}))
        # Representation domains are data descriptors, not algorithm hyperparameters.
        native={k:v for k,v in params.items() if k not in ['bounds_ticks','domains_ticks','range_ticks','context','field_names']}
        validation=rec.get('detection_validation',rec.get('validation',{}))
        negative_schema=sorted(rec['null_trials'][0]) if rec.get('null_trials') else []
        group=dict(method=r['method'],function=r['function'],bits=r['information_bits'],parameters=native,
                   negative_count=len(rec.get('null_trials',[])),negative_schema=negative_schema,
                   validation_schema=sorted(validation))
        param_id=hashlib.sha256(json.dumps(group,sort_keys=True).encode()).hexdigest()[:12]
        losses=u.parse(r['loss_values']) or []
        out.append(dict(r,**{k:features[r['dataset']][k] for k in ['precision_group','budget_group','quantum_sd_median','nonmodifiable_field_fraction','duplicate_fraction_median','abs_skew_median','adjacent_diff_training_sd_rmse']},
            same_reference_input=cache[source][0],candidate_shape=cache[source][1],native_parameter_group=param_id,
            native_parameters=native,negative_family_count=len(rec.get('null_trials',[])),
            complete_detection_fraction=float(r['watermark_credentials'])/3,
            task_worst_loss=max(losses) if losses else None,
            caution='fixed three credentials on one input; task units kept separate; source negative protocols retained'))
    u.csvwrite(u.REPORT/'grouped_comparisons.csv',out)
    agg=[]
    for field in ['precision_group','budget_group']:
        for value in sorted({r[field] for r in out}):
            sub=[r for r in out if r[field]==value]
            agg.append(dict(grouping=field,value=value,datasets=len({r['dataset'] for r in sub}),configurations=len(sub),
                same_input_configurations=sum(r['same_reference_input'] for r in sub),
                **dict(Counter(r['joint_category'] for r in sub)),scope='coverage-weighted descriptive counts, not causal comparison or population rate'))
    u.csvwrite(u.REPORT/'group_summary.csv',agg)
    groups=defaultdict(list)
    for r in out:
        if r['same_reference_input']:groups[r['native_parameter_group']].append(r)
    associations=[]
    for group,rs in groups.items():
        for f in ['quantum_sd_median','nonmodifiable_field_fraction','duplicate_fraction_median','abs_skew_median','adjacent_diff_training_sd_rmse']:
            for outcome in ['complete_detection_fraction','task_worst_loss']:
                metrics=sorted({r['metric'] for r in rs}) if outcome=='task_worst_loss' else ['detection']
                for metric in metrics:
                    sub=[r for r in rs if r[f] is not None and (outcome!='task_worst_loss' or r['metric']==metric and r['configuration_status']=='passed')]
                    if len(sub)<6:continue
                    x=np.array([r[f] for r in sub],float);y=np.array([r[outcome] for r in sub],float)
                    if len(np.unique(x))<2 or len(np.unique(y))<2:continue
                    rho=float(spearmanr(x,y).statistic)
                    associations.append(dict(parameter_group=group,method=sub[0]['method'],metric=metric,feature=f,outcome=outcome,datasets=len(sub),dataset_ids=[r['dataset'] for r in sub],spearman_rho=rho,
                        interpretation='exploratory association; no p-value selection; historical negative/representation conditions can still confound'))
    u.csvwrite(u.REPORT/'within_method_associations.csv',associations)
    u.csvwrite(u.REPORT/'zero_watermark_separate.csv',u.rows(u.PRIOR/'zero_watermark_separate.csv'))
    return out

def representatives(primary):
    details=u.rows(u.PRIOR/'primary_credential_details.csv');lookup={(r['dataset'],r['method'],int(r['repeat'])):r for r in details}
    selected=[r for r in primary if r['dataset'] in ('D04','D15','D20') and r['method'] in ('HGW','NSHGW','SCPW','QIM')]
    out=[];science=[]
    for r in selected:
        did=r['dataset'];ref=next(x for x in primary if x['dataset']==did and x['method']=='QIM')
        cp=u.control_dir(did,u.parse(ref['source_records'])[0]);cr=u.read(cp/'record.json')
        with np.load(cp/'controls.npz') as f:idx=f['indices'];represented=f['represented']
        scale=np.asarray(cr['representation']['training_std']);record_rows=[]
        for j,source in enumerate(u.parse(r['source_records'])):
            p=ROOT/source;d=u.read(p);det=lookup[(did,r['method'],j)]
            with np.load(p.parent/'candidate.npz') as f:
                np.testing.assert_array_equal(f['indices'],idx);v=f['values'];assert v.shape==represented.shape
            diff=v-represented;flat=diff.reshape(-1,diff.shape[-1]);params=d.get('method_parameters',{})
            # Explicit full support, identical across four methods, never each method's changed-only support.
            record_rows.append(dict(dataset=did,method=r['method'],credential=j,source_record=source,
                common_indices_sha256=u.fingerprint(idx),common_shape=list(v.shape),common_input_cells=v.size,
                common_nrmse=float(np.sqrt(np.mean((diff/np.where(scale>0,scale,1))**2))),
                common_rmse=float(np.sqrt(np.mean(diff**2))),actual_modified_fraction=float(np.mean(diff!=0)),
                source_nrmse=d.get('watermark_normalized_rmse'),
                side_bytes=d.get('side_bytes'),payload_sha256=digest_payload(did,source,j),
                payload_matches_qim=digest_payload(did,source,j)==digest_payload(did,u.parse(ref['source_records'])[j],j),
                information_bits=d['information_bits'],coded_bits=u.parse(det['coded_bits']),
                native_processing_cap=params.get('support_scalars'),detection_pass=u.parse(det['detection_checks_pass']),
                field_pass=u.parse(det['field_pass']),budget_pass=u.parse(det['budget_pass']),
                full_primary_before=u.parse(det['represented_primary']),full_primary_after=u.parse(det['watermarked_primary']),
                negative_n=len(d.get('null_trials',[])),negative_rule=d.get('detection_validation',d.get('validation',{})),
                total_seconds=d.get('seconds'),timing_scope='historical total runtime, not isolated embed time; excluded from cost ranking'))
            if did=='D20':
                science.append(dict(dataset=did,method=r['method'],credential=j,metric='full_support_waveform_rmse_mV',value=float(np.sqrt(np.mean(diff**2))),scoring_cells=v.size))
                science.append(dict(dataset=did,method=r['method'],credential=j,metric='full_support_time_difference_rmse_mV_per_sample',value=float(np.sqrt(np.mean(np.diff(diff,axis=1)**2))),scoring_cells=np.diff(diff,axis=1).size))
            if did=='D15':science.append(dict(dataset=did,method=r['method'],credential=j,metric='full_support_time_difference_nrmse',value=float(np.sqrt(np.mean((np.diff(diff,axis=1)/scale)**2))),scoring_cells=np.diff(diff,axis=1).size))
        out.extend(record_rows)
    u.csvwrite(u.REPORT/'representative_condition_audit.csv',out)
    u.csvwrite(u.REPORT/'representative_common_science.csv',science)
    oldscience=u.rows(u.PRIOR/'scientific_metric_details.csv')
    u.csvwrite(u.REPORT/'representative_science_saved.csv',[r for r in oldscience if r['dataset'] in ('D04','D15','D20') and r['method'] in ('HGW','NSHGW','SCPW','QIM')])
    return out

def main():
    u.REPORT.mkdir(parents=True,exist_ok=True)
    p=u.rows(u.PRIOR/'primary_comparison.csv');assert len(p)==639
    ds,refs=features(p);out=annotate(p,ds,refs);rep=representatives(p)
    u.write(u.OUT/'analysis_verification.json',dict(datasets=len(ds),configurations=len(out),representative_records=len(rep),
        reference_input_matched=sum(r['same_reference_input'] for r in out),
        representative_same_payload=sum(r['payload_matches_qim'] for r in rep),
        existing_representative_files_checked=True,new_embeddings=0,
        sources={u.rel(q):u.sha(q) for q in [Path(__file__),u.PRIOR/'primary_comparison.csv',u.PRIOR/'primary_credential_details.csv']},
        limitation='Comparisons with different message patterns remain descriptive; Hydraulic gets one separately aligned HGW validation configuration.'))

if __name__=='__main__':main()
