#!/usr/bin/env python3
"""Read-only RQ2 long-support analysis: independent fits, frozen metrics.

No embedding or detector implementation is imported. Artifacts/manifests are
read-only. Full-support spatial/energy estimates and split-contained 52-week
spectral estimates are distinct analysis units; no synthetic replication of a
single support, and no composite score, is performed.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import netCDF4
import numpy as np
import scipy
import scipy.linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'SciWaterBench'), str(ROOT/'downstream/sdeim_python/src')]
from scripts import run_rq2_representation_v1_40 as frozen
from SciWaterBench.owb.metrics import pod_fit, subspace
from sdeim.sensors import cpqr_sensors

OUT = ROOT/'results/rq2_v1.43'
ART = ROOT/'results/rq2_artifact_v1.42'
SUPPORT = ROOT/'manifests/rq2_representation_support_v1.41.json'
METHODS = ['AK','SRP-WM','ST-Mark','HGW-OISST-adapted']
RANK=300
CPQR_RANK=100
SEED=frozen.SEED
RESAMPLES=frozen.RESAMPLES
LAGS=frozen.LAGS
sha=frozen.sha
dump=frozen.dump
value=frozen.value
na=frozen.na


def temporal_schedule(manifest, dates):
    windows=[]
    remainders=[]
    for split, component in manifest['temporal_support']['included_split_components'].items():
        start,end=component['start_index'],component['end_index']
        count=component['weeks']//52
        for i in range(count):
            a=start+52*i; b=a+51
            windows.append({'block_id':f'{split}_W{i+1:02d}', 'split':split,'start_index':a,'end_index':b,
                            'weeks':52, 'start_date':str(dates[a]),'end_date':str(dates[b])})
        r=start+52*count
        if r<=end:
            remainders.append({'block_id':split+'_remainder','split':split,'start_index':r,'end_index':end,
                               'weeks':end-r+1,'status':'N/A','reason':'INSUFFICIENT_52_WEEK_SPECTRUM_SUPPORT'})
    windows.sort(key=lambda w:w['start_index'])
    return windows, remainders


def full_metrics(x,y,ref,fit,months,sensors_o):
    primary={}
    reason=frozen.rank_status(ref,x.shape,RANK) or frozen.rank_status(fit,y.shape,RANK)
    geometry=None
    if reason:
        for label in ['projection_distance_300','principal_angle_median_deg','principal_angle_max_deg','singular_value_deviation_300']:
            primary[label]=na(reason,RANK)
    else:
        geometry=subspace(ref['u'],fit['u'])
        angles=np.asarray(geometry['principal_angles_degrees'])
        primary['projection_distance_300']=value(geometry['projection_distance'])
        primary['principal_angle_median_deg']=value(np.median(angles))
        primary['principal_angle_max_deg']=value(angles.max())
        so,sw=ref['s'][:RANK],fit['s'][:RANK]
        primary['singular_value_deviation_300']=value(.5*np.abs(sw/sw.sum()-so/so.sum()).sum())
    secondary={}
    for r in [20,100,300]:
        reason_r=frozen.rank_status(ref,x.shape,r) or frozen.rank_status(fit,y.shape,r)
        if reason_r:
            secondary[f'cev_delta_{r}']=na(reason_r,r)
            secondary[f'singular_value_deviation_{r}']=na(reason_r,r)
        else:
            secondary[f'cev_delta_{r}']=value(fit['cev'][r-1]-ref['cev'][r-1])
            so,sw=ref['s'][:r],fit['s'][:r]
            secondary[f'singular_value_deviation_{r}']=value(.5*np.abs(sw/sw.sum()-so/so.sum()).sum())
    reason100=frozen.rank_status(ref,x.shape,CPQR_RANK) or frozen.rank_status(fit,y.shape,CPQR_RANK)
    sensors=None
    if reason100:
        secondary['cpqr_overlap_100']=na(reason100,100)
        secondary['cpqr_jaccard_100']=na(reason100,100)
    else:
        sensors=cpqr_sensors(fit['u'],CPQR_RANK)
        overlap=len(np.intersect1d(sensors_o,sensors))
        secondary['cpqr_overlap_100']=value(overlap)
        secondary['cpqr_jaccard_100']=value(overlap/len(np.union1d(sensors_o,sensors)))
    secondary['histogram_tv']=value(.5*np.abs(frozen.histogram(y)-frozen.histogram(x)).sum())
    secondary['temporal_mean_field_rmse']=value(np.sqrt(np.mean((fit['mean']-ref['mean'])**2)))
    secondary['variance_field_rmse']=value(np.sqrt(np.mean((y.var(axis=1)-x.var(axis=1))**2)))
    climatology={};monthly_deltas=[]
    for m in range(1,13):
        selected=months==m
        a=x[:,selected].mean(axis=1);b=y[:,selected].mean(axis=1);d=b-a
        monthly_deltas.append(d)
        climatology[str(m)]={'weeks':int(selected.sum()),'bias':float(d.mean()),'rmse':float(np.sqrt(np.mean(d*d))),
                             'mae':float(np.abs(d).mean()),'max_abs':float(np.abs(d).max()),
                             'original_spatial_mean':float(a.mean()),'candidate_spatial_mean':float(b.mean())}
    secondary['monthly_climatology_rmse']=value(np.sqrt(np.mean(np.asarray(monthly_deltas)**2)))
    acfs={}
    for lag in LAGS:
        a=frozen.acf(x,lag);b=frozen.acf(y,lag);valid=np.isfinite(a)&np.isfinite(b)
        if valid.any():
            d=b[valid]-a[valid]
            secondary[f'acf_{lag}_delta_rmse']=value(np.sqrt(np.mean(d*d)))
            secondary[f'acf_{lag}_delta_mean']=value(d.mean())
            acfs[str(lag)]={'valid_points':int(valid.sum()),'excluded_points':int((~valid).sum()),
                            'original_mean':float(a[valid].mean()),'candidate_mean':float(b[valid].mean())}
        else:
            secondary[f'acf_{lag}_delta_rmse']=na('NO_NONZERO_VARIANCE_POINTS')
            secondary[f'acf_{lag}_delta_mean']=na('NO_NONZERO_VARIANCE_POINTS')
    d=y-x
    level1={'rmse':float(np.sqrt(np.mean(d*d))), 'mae':float(np.abs(d).mean()),'bias':float(d.mean()),'max_delta':float(np.abs(d).max())}
    return {'status':'VALID','unit':'full_non_test_support','shape':list(y.shape),
            'numerical_rank_original':frozen.numerical_rank(ref,x.shape),'numerical_rank_candidate':frozen.numerical_rank(fit,y.shape),
            'primary':primary,'secondary':secondary,'level1':level1,
            'principal_angles_degrees':geometry['principal_angles_degrees'] if geometry else None,
            'curves':{'original_singular_values':ref['s'].tolist(),'candidate_singular_values':fit['s'].tolist(),
                      'original_cev':ref['cev'].tolist(),'candidate_cev':fit['cev'].tolist()},
            'monthly_climatology':climatology,'acf':acfs,
            'cpqr_local_ocean_indices':sensors.tolist() if sensors is not None else None}


def window_metrics(x,y,window,original_spectrum):
    a,b=window['start_index'],window['end_index']+1
    xx=x[:,a:b];yy=y[:,a:b]
    ps=frozen.spectrum(yy);po=original_spectrum
    d=yy-xx
    bands={name:float((ps[np.asarray(bins)-1]-po[np.asarray(bins)-1]).sum()) for name,bins in frozen.BANDS.items()}
    diagnostics={f'spectrum_band_{name}_delta':value(v) for name,v in bands.items()}
    diagnostics['histogram_tv']=value(.5*np.abs(frozen.histogram(yy)-frozen.histogram(xx)).sum())
    for lag in LAGS:
        ao,aw=frozen.acf(xx,lag),frozen.acf(yy,lag);valid=np.isfinite(ao)&np.isfinite(aw)
        diagnostics[f'acf_{lag}_delta_rmse']=value(np.sqrt(np.mean((aw[valid]-ao[valid])**2))) if valid.any() else na('NO_NONZERO_VARIANCE_POINTS')
    return {**window,'status':'VALID','primary':{'spectrum_distance':value(.5*np.abs(ps-po).sum())},
            'secondary':diagnostics,'normalized_spectrum_original':po.tolist(),'normalized_spectrum_candidate':ps.tolist(),
            'level1':{'rmse':float(np.sqrt(np.mean(d*d))),'mae':float(np.abs(d).mean()),'bias':float(d.mean()),'max_delta':float(np.abs(d).max())}}


def validate_container(row,packed,coords,ocean,mask):
    path=ROOT/row['artifact']
    if sha(path)!=row['validation']['artifact_sha256']:
        raise ValueError('ARTIFACT_HASH_MISMATCH')
    grid=frozen.extract_grid(path)
    for field,expected in {**coords,'mask':mask,'ocean_pk_indices':ocean}.items():
        if field not in grid or not np.array_equal(grid[field],expected):
            raise ValueError('IMMUTABLE_MAPPING_MISMATCH:'+field)
    raw=grid['sst'];pd=row['method'] in ('AK','HGW-OISST-adapted')
    original=packed if pd else packed.astype(np.float64)*.01
    valid=np.broadcast_to(mask[None]==1,packed.shape)&(packed!=32767)
    if raw.shape!=packed.shape or not np.array_equal(raw[~valid],original[~valid]):
        raise ValueError('LAND_OR_INVALID_SST_MODIFIED')
    if int(np.count_nonzero((raw!=original)&valid))!=row['validation']['changed_sst_count']:
        raise ValueError('CHANGED_SST_COUNT_MISMATCH')
    folder=ART/'artifacts'/row['method']/row['key_id']
    for filename,field in [('native_side_information.json','native_side_information_sha256'),('benchmark_wrapper_metadata.json','benchmark_wrapper_sha256')]:
        if sha(folder/filename)!=row['validation'][field]:raise ValueError('SIDE_INFORMATION_HASH_MISMATCH')
    y=raw.reshape(1670,-1)[:,ocean].T.astype(np.float64)*(.01 if pd else 1.)
    if not np.isfinite(y).all() or np.any((y<-5)|(y>40)):
        raise ValueError('INVALID_PHYSICAL_OCEAN_SST')
    return y


def bootstrap_full(rows,group,metric,keys):
    mapping={r['key_id']:r['full'][group][metric] for r in rows if 'full' in r}
    vals=[mapping[k]['value'] for k in keys if k in mapping and mapping[k]['status']=='VALID']
    result={'scheduled_n':len(keys),'valid_n':len(vals),'na_n':len(keys)-len(vals),'mean':float(np.mean(vals)) if vals else None,'ci95':None,
            'support_block_count':1,'ci_scope':'conditional on the single locked long-support domain; key clusters only',
            'independent_value_artifacts':len({r['artifact'] for r in rows}),
            'na_reasons':sorted({mapping[k]['reason'] for k in keys if k in mapping and mapping[k]['status']!='VALID'})}
    if len(vals)==len(keys):
        v=np.asarray(vals);rng=np.random.default_rng(SEED)
        samples=v[rng.integers(len(v),size=(RESAMPLES,len(v)))].mean(axis=1)
        result['ci95']=np.quantile(samples,[.025,.975]).tolist()
        result['bootstrap_status']='KEY_CLUSTER_SINGLE_SUPPORT'
    else:result['bootstrap_status']='N/A_INCOMPLETE_PANEL'
    if rows and rows[0]['method']=='ST-Mark':
        result['ci_scope']='single native artifact; keys are aliases; interval conveys no independent-key evidence'
    return result


def bootstrap_temporal(rows,group,metric,keys,windows):
    validrows={r['key_id']:r for r in rows if 'windows' in r}
    result={'scheduled_n':len(keys)*len(windows),'valid_n':0,'na_n':len(keys)*len(windows),'mean':None,'ci95':None,
            'ci_scope':'paired key clusters and split-stratified 52-week temporal-block clusters', 'block_heterogeneity':{},'split_means':{}}
    if len(validrows)!=len(keys):result['bootstrap_status']='N/A_INCOMPLETE_KEY_PANEL';return result
    matrix=np.asarray([[validrows[k]['windows'][i][group][metric]['value'] for i in range(len(windows))] for k in keys],dtype=float)
    if not np.isfinite(matrix).all():result['bootstrap_status']='N/A_INCOMPLETE_WINDOW_PANEL';return result
    result.update(valid_n=matrix.size,na_n=0,mean=float(matrix.mean()))
    rng=np.random.default_rng(SEED)
    kd=rng.integers(len(keys),size=(RESAMPLES,len(keys)))
    split_groups={split:[i for i,w in enumerate(windows) if w['split']==split] for split in dict.fromkeys(w['split'] for w in windows)}
    total=np.zeros(RESAMPLES)
    for split,positions in split_groups.items():
        pos=np.asarray(positions);draw=pos[rng.integers(len(pos),size=(RESAMPLES,len(pos)))]
        total+=matrix[kd[:,:,None],draw[:,None,:]].sum(axis=(1,2))
        result['split_means'][split]=float(matrix[:,pos].mean())
    result['ci95']=np.quantile(total/matrix.size,[.025,.975]).tolist()
    result['bootstrap_status']='PAIRED_KEY_SPLIT_STRATIFIED_BLOCK'
    for i,w in enumerate(windows):
        v=matrix[:,i]; samples=v[kd].mean(axis=1)
        result['block_heterogeneity'][w['block_id']]={**w,'mean':float(v.mean()),'min':float(v.min()),'max':float(v.max()),
            'key_bootstrap_ci95':np.quantile(samples,[.025,.975]).tolist(),'n':len(v)}
    means=matrix.mean(axis=0);result['block_mean_range']=float(np.ptp(means))
    result['block_mean_min']=float(means.min());result['block_mean_max']=float(means.max())
    if rows[0]['method']=='ST-Mark':result['ci_scope']+='; key aliases, uncertainty from temporal blocks only'
    return result


def setup():
    if OUT.exists():raise RuntimeError('Refusing to overwrite existing v1.43 outputs')
    support=json.loads(SUPPORT.read_text());summary=json.loads((ART/'summary.json').read_text())
    if summary['status']!='LONG_SUPPORT_ARTIFACT_PASS' or not summary['rq2_execution_allowed']:raise RuntimeError('v1.42 artifact gate not PASS')
    if sha(SUPPORT)!=summary['support_manifest_sha256']:raise RuntimeError('SUPPORT_MANIFEST_HASH_MISMATCH')
    index=json.loads((ART/'artifact_index.json').read_text())['cells']
    keys=json.loads((ROOT/'manifests/key_null_manifest.json').read_text())['key_panel']['embedding_key_ids']
    if len(index)!=80 or {(r['method'],r['key_id']) for r in index}!={(m,k) for m in METHODS for k in keys} or not all(r['eligible_for_rq2'] for r in index):
        raise RuntimeError('INCOMPLETE_ARTIFACT_PANEL')
    source=ROOT/support['source']['path'];maskpath=ROOT/support['mask']['path']
    if sha(source)!=support['source']['sha256'] or sha(maskpath)!=support['mask']['sha256']:raise RuntimeError('SOURCE_OR_MASK_HASH_MISMATCH')
    with netCDF4.Dataset(source) as ds:
        ds.set_auto_maskandscale(False);packed=np.asarray(ds.variables['sst'][:],dtype=np.int16)
        coords={'time':np.asarray(ds.variables['time'][:]),'lat':np.asarray(ds.variables['lat'][:]),'lon':np.asarray(ds.variables['lon'][:]),
                'time_index':np.arange(1670,dtype=np.int64),'lat_index':np.arange(180,dtype=np.int64),'lon_index':np.arange(360,dtype=np.int64)}
        dates=netCDF4.num2date(coords['time'],ds.variables['time'].units,getattr(ds.variables['time'],'calendar','standard'))
    with netCDF4.Dataset(maskpath) as ds:mask=np.asarray(ds.variables['mask'][0])
    ocean=np.flatnonzero(mask.ravel()==1)
    if packed.shape!=(1670,180,360) or ocean.size!=44219 or not np.all(np.diff(coords['time'])==7):raise RuntimeError('SOURCE_SUPPORT_MISMATCH')
    months=np.asarray([d.month for d in dates]);dates=np.asarray([d.strftime('%Y-%m-%d') for d in dates])
    windows,remainders=temporal_schedule(support,dates)
    x=packed.reshape(1670,-1)[:,ocean].T.astype(np.float64)*.01
    if not np.isfinite(x).all() or np.any((x<-5)|(x>40)):raise RuntimeError('ORIGINAL_OCEAN_SST_INVALID')
    tracked={str(p.relative_to(ROOT)):sha(p) for p in ART.rglob('*') if p.is_file()}
    protected=json.loads((ART/'rq1_protected_input_verification.json').read_text())['after']
    for p,h in protected.items():
        if sha(ROOT/p)!=h:raise RuntimeError('PROTECTED_RQ1_INPUT_CHANGED:'+p)
    tracked.update(protected)
    for p in [SUPPORT,ROOT/'manifests/dataset_manifest_v1.24.1.json',Path(__file__),Path(frozen.__file__),ROOT/'downstream/sdeim_python/src/sdeim/sensors.py']:
        tracked[str(p.relative_to(ROOT))]=sha(p)
    OUT.mkdir(parents=True)
    dump(OUT/'execution_lock.json',{'stage':'READ_ONLY_RQ2_LONG_SUPPORT','methods':METHODS,'key_ids':keys,
        'support_manifest':str(SUPPORT.relative_to(ROOT)),'support_manifest_sha256':sha(SUPPORT),'full_support_shape':list(x.shape),
        'spatial_energy_analysis_units':['full_non_test_support'],'spatial_rank':300,'principal_angle_rank':300,'cpqr_rank':100,
        'spectrum_windows':windows,'spectrum_remainders':remainders,'spectrum_definition':{'weeks':52,'window':'symmetric Hann','demean':'per-point per-block',
            'positive_bins':list(range(1,27)),'pooling':'sum one-sided power then normalize','distance':'TV'},
        'singular_value_distance':'0.5 * sum(abs(sW/sum(sW)-sO/sum(sO))) at rank300',
        'projection_distance':'norm(UW-UO@(UO.T@UW),fro)/sqrt(300)',
        'principal_angle_summaries':['median','max'],'secondary_ranks':[20,100,300],'acf_lags':LAGS,
        'bootstrap':{'resamples':RESAMPLES,'seed':SEED,'full_support':'key clusters conditional on one locked support',
            'temporal':'key clusters x split-stratified 52-week windows; whole blocks, shared draws','ST-Mark':'native aliases; no independent key replication'},
        'fit_implementation':'SciWaterBench.owb.metrics:pod_fit; independent centered dense gesdd fits',
        'cpqr_implementation':'sdeim.sensors:cpqr_sensors; first100 modes; pivoted QR, 100 spatial sensors',
        'climatology':'multi-year calendar-month ocean spatial fields on all1670 weeks',
        'histogram':'locked 0.01degC physical bins; TV','input_hashes':tracked,
        'matched_RMSE_contrasts':'N/A: no pre-registered development strata assignments or matched-noise artifacts supplied',
        'multiplicity':'descriptive CI only; no confirmatory contrasts/p-values; Holm/BH not applied to unsupported comparisons',
        'composite_score':False,'forbidden_stages':['embedding','detection','RQ3','RQ4','LSTM'],
        'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
        'blas_thread_env':{k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}})
    return index,keys,x,packed,coords,ocean,mask,months,windows,remainders,tracked


def main():
    t0=time.time()
    index,keys,x,packed,coords,ocean,mask,months,windows,remainders,tracked=setup()
    sys.setprofile(frozen.guard)
    print('Independent Original fit: starting',flush=True)
    ref=pod_fit(x,RANK);sensors_o=cpqr_sensors(ref['u'],CPQR_RANK)
    spectra=[frozen.spectrum(x[:,w['start_index']:w['end_index']+1]) for w in windows]
    np.save(OUT/'original_basis_300.npy',ref['u']);np.save(OUT/'original_cpqr_100.npy',sensors_o)
    dump(OUT/'original_fit.json',{'shape':list(x.shape),'numerical_rank':frozen.numerical_rank(ref,x.shape),
        'singular_values':ref['s'].tolist(),'cev':ref['cev'].tolist(),'cpqr_ocean_pk_indices':ocean[sensors_o].tolist()})
    print('Independent Original fit: completed',flush=True)
    rows=[];cache={}
    for i,row in enumerate(index):
        base={'method':row['method'],'key_id':row['key_id'],'artifact':row['artifact'],'native_key_alias':row['method']=='ST-Mark'}
        try:
            folder=ART/'artifacts'/row['method']/row['key_id']
            for filename,field in [('native_side_information.json','native_side_information_sha256'),('benchmark_wrapper_metadata.json','benchmark_wrapper_sha256')]:
                if sha(folder/filename)!=row['validation'][field]:raise ValueError('SIDE_INFORMATION_HASH_MISMATCH')
            if row['artifact'] not in cache:
                stage=time.time();print(f'{i+1}/80 {row["method"]} {row["key_id"]}: readback and independent fit',flush=True)
                y=validate_container(row,packed,coords,ocean,mask)
                fit=pod_fit(y,RANK)
                full=full_metrics(x,y,ref,fit,months,sensors_o)
                win=[window_metrics(x,y,w,spectra[j]) for j,w in enumerate(windows)]
                branch=OUT/'branches'/row['method']/row['key_id'];branch.mkdir(parents=True)
                np.save(branch/'basis_300.npy',fit['u'])
                detail={**base,'status':'ANALYSIS_COMPLETE','full':full,'windows':win,'spectrum_remainders':remainders,
                    'cpqr_global_ocean_pk_indices':ocean[np.asarray(full['cpqr_local_ocean_indices'],dtype=int)].tolist() if full['cpqr_local_ocean_indices'] is not None else None,
                    'basis_path':str((branch/'basis_300.npy').relative_to(ROOT)),'runtime_seconds':time.time()-stage}
                dump(branch/'analysis.json',detail)
                cache[row['artifact']]={'detail_path':str((branch/'analysis.json').relative_to(ROOT)),'full':full,'windows':win}
                del y,fit
            record={**base,'status':'ANALYSIS_COMPLETE',**cache[row['artifact']]}
            print(f'{i+1}/80 {row["method"]} {row["key_id"]}: Dproj={record["full"]["primary"]["projection_distance_300"]["value"]} Dsv={record["full"]["primary"]["singular_value_deviation_300"]["value"]}',flush=True)
        except Exception as exc:
            record={**base,'status':'INVALID','reason':type(exc).__name__+': '+str(exc)}
            print(f'{i+1}/80 INVALID: {record["reason"]}',flush=True)
        rows.append(record)
        dump(OUT/'cell_index.json',{'scheduled_cells':80,'recorded_cells':len(rows),'cells':rows})
    sys.setprofile(None)
    stats={}
    for method in METHODS:
        methodrows=[r for r in rows if r['method']==method];good=[r for r in methodrows if 'full' in r]
        st={'scheduled_artifacts':20,'analyzed_artifacts':len(good),'independent_value_artifacts':len({r['artifact'] for r in good}),
            'invalid_cells':[{'key_id':r['key_id'],'reason':r['reason']} for r in methodrows if 'full' not in r],
            'full_support_primary':{},'full_support_secondary':{},'temporal_primary':{},'temporal_secondary':{},'level1':{}}
        if good:
            for group,target in [('primary','full_support_primary'),('secondary','full_support_secondary')]:
                for metric in good[0]['full'][group]:st[target][metric]=bootstrap_full(methodrows,group,metric,keys)
            for group,target in [('primary','temporal_primary'),('secondary','temporal_secondary')]:
                for metric in good[0]['windows'][0][group]:st[target][metric]=bootstrap_temporal(methodrows,group,metric,keys,windows)
            st['level1']={metric:bootstrap_full([{**r,'full':{**r['full'],'level1_metrics':{k:value(v) for k,v in r['full']['level1'].items()}}} for r in good],
                                                'level1_metrics',metric,keys) for metric in good[0]['full']['level1']}
        stats[method]=st
    after={p:sha(ROOT/p) for p in tracked};changed=[p for p,h in tracked.items() if after[p]!=h]
    dump(OUT/'input_integrity.json',{'status':'PASS' if not changed else 'FAIL','tracked_file_count':len(tracked),
        'before':tracked,'after':after,'changed_paths':changed})
    invalid=[r for r in rows if r['status']=='INVALID']
    na_primary=sum(d['status']!='VALID' for r in rows if 'full'in r for d in r['full']['primary'].values())
    primary_complete=len(rows)==80 and not invalid and not na_primary and not changed
    dump(OUT/'summary.json',{'status':'REQUESTED_ENDPOINTS_COMPLETE_MATCHED_CONTRASTS_NOT_AVAILABLE' if primary_complete else 'EXECUTION_INCOMPLETE',
        'execution_complete':len(rows)==80,'requested_endpoint_execution_complete':primary_complete,
        'rq2_complete':False,'completion_boundary':'All requested endpoint/diagnostic execution may complete; full pre-registered RMSE-matched/MatchedNoise comparison is absent',
        'methods':stats,'original_fits':1,'unique_candidate_fits':len(cache),'scheduled_artifacts':80,'invalid_artifacts':len(invalid),
        'primary_full_support_na_count':na_primary,'spectrum_valid_blocks':len(windows),'spectrum_remainder_na_per_key':remainders,
        'inputs_unchanged':not changed,'runtime_seconds':time.time()-t0,'embedding_executed':False,'detection_executed':False,
        'rq3':False,'rq4':False,'lstm':False,'test_read':False,'composite_score':False})
    with (OUT/'endpoint_cells.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['method','key','analysis_unit','split','group','metric','status','value','reason'])
        for r in rows:
            if 'full' not in r:writer.writerow([r['method'],r['key_id'],'all','','all','all','INVALID','',r['reason']]);continue
            for group in ['primary','secondary']:
                for metric,d in r['full'][group].items():writer.writerow([r['method'],r['key_id'],'full_non_test_support','non_test_union',group,metric,d['status'],d['value'],d['reason']])
            for w in r['windows']:
                for group in ['primary','secondary']:
                    for metric,d in w[group].items():writer.writerow([r['method'],r['key_id'],w['block_id'],w['split'],group,metric,d['status'],d['value'],d['reason']])
            for w in remainders:writer.writerow([r['method'],r['key_id'],w['block_id'],w['split'],'primary','spectrum_distance','N/A','',w['reason']])
    print('Requested endpoint execution complete:',primary_complete,'inputs unchanged:',not changed,flush=True)

if __name__=='__main__':main()
