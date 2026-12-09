"""Real daily OISST event and PDE velocity POD tasks for legacy uniform v4.

No historical sealed files are mutated. Final axes are genuine time and fields.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/rp1')]
from watermark.benchmark.common import dump, sha256
import daily_mhw_dhw_v1 as daily
from watermark.benchmark.scientific_grid import fit_pod
DATA = ROOT/'data/derived/legacy_uniform_v4'
OUT = ROOT/'results/rp1_legacy_uniform_v4/preparation'
PHASES = {'train':0, 'development':1, 'calibration':2, 'validation':3}


def load_npz(p):
    with np.load(p, allow_pickle=False) as z: return {k:z[k] for k in z.files}


@lru_cache(maxsize=2)
def load(folder):
    folder = Path(folder)
    return load_npz(folder/'prepared.npz'), load_npz(folder/'model.npz')


def hashes(paths):
    return {str(p.relative_to(ROOT)):sha256(p) for p in paths}


def scientific_output(x, dates, seasonal, threshold, mmm):
    membership, category, events = daily.mhw_events(dates, x.T, seasonal, threshold)
    _, dhw, level, level7 = daily.dhw_metrics(x.T, mmm)
    score = slice(90,455)
    prediction = np.stack([membership[score].T, category[score].T, dhw[score].T,
                           level[score].T, level7[score].T], axis=-1).astype(float)
    assert prediction.shape == (len(x),365,5) and np.isfinite(prediction).all()
    first,last=str(dates[90]),str(dates[454])
    relevant = [e for e in events if e['start']<=last and e['end']>=first]
    return prediction, relevant


def event_metrics(target, pred):
    d=pred-target
    return dict(mhw_membership_changed_fraction=float(np.mean(d[...,0]!=0)),
                mhw_category_changed_fraction=float(np.mean(d[...,1]!=0)),
                dhw_change_rmse_C_weeks=float(np.sqrt(np.mean(d[...,2]**2))),
                dhw_change_mae_C_weeks=float(np.mean(abs(d[...,2]))),
                heat_stress_level_changed_fraction=float(np.mean(d[...,3]!=0)),
                trailing7_level_changed_fraction=float(np.mean(d[...,4]!=0)),
                original_mhw_cell_days=int(target[...,0].sum()), candidate_mhw_cell_days=int(pred[...,0].sum()),
                original_mean_dhw_C_weeks=float(target[...,2].mean()), candidate_mean_dhw_C_weeks=float(pred[...,2].mean()),
                original_max_dhw_C_weeks=float(target[...,2].max()), candidate_max_dhw_C_weeks=float(pred[...,2].max()))


def evaluate(folder, values=None, phase='validation', candidate_values=None):
    """Return fixed-task outputs against immutable, private original references."""
    folder=Path(folder);a,model=load(str(folder))
    if candidate_values is not None:
        if values is not None: raise ValueError('Provide only one candidate array')
        values=candidate_values
    values=a['values'] if values is None else np.asarray(values)
    if values.shape!=a['values'].shape: raise ValueError('Full prepared shape must be preserved')
    mask=(a['split']==PHASES[phase]) & a['eligible']
    raw=a['values'][mask]; marked=values[mask]
    if folder.name=='D04':
        cells=a['cell_index'][mask];dates=a['dates'][PHASES[phase]]
        prediction,events=scientific_output(marked[...,0],dates,model['seasonal'][:,cells],
                                          model['threshold'][:,cells],model['mmm'][cells])
        # Full catalog comparison retains boundary censoring and gap merges.
        _,original_events=scientific_output(raw[...,0],dates,model['seasonal'][:,cells],
                                           model['threshold'][:,cells],model['mmm'][cells])
        catalog=daily.compare_catalog(original_events,events,str(dates[90]),str(dates[454]))[0]
        metrics=event_metrics(a['target'][mask],prediction)
        metrics.update(original_events_overlapping_score=len(original_events),candidate_events_overlapping_score=len(events),
                       catalog_disappeared=catalog['disappeared'],catalog_new=catalog['new'],
                       catalog_split=catalog['original_split'],catalog_merged=catalog['candidate_merged'],
                       catalog_one_to_one_boundary_changed=catalog['one_to_one_boundary_changed'],
                       catalog_one_to_one_category_changed=catalog['one_to_one_category_changed'])
        constraints=dict(finite=bool(np.isfinite(marked).all()),
                         daily_increment_change_rmse_C=float(np.sqrt(np.mean((np.diff(marked,axis=-2)-np.diff(raw,axis=-2))**2))),
                         event_catalog=catalog,
                         interpretation='Label changes and continuous differences are descriptive; no application tolerance is invented.')
    elif folder.name=='D07':
        # Restore [trajectory,time,space_x,space_y,component] before fixed spatial reconstruction.
        x=marked.transpose(0,2,1,3).reshape(-1,64*64*2).astype(float)
        coeff=(x[:,model['observed']]-model['mean'][model['observed']])@model['inverse'].T
        predicted=model['mean']+coeff@model['basis'].T
        prediction=predicted[:,model['score']].reshape(len(marked),8,-1)
        target=a['target'][mask]
        error=prediction-target
        denom=np.mean(target.astype(float)**2)
        metrics=dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
                     nrmse=float(np.sqrt(np.mean(error**2)/denom)),
                     mean_predictor_rmse=float(np.sqrt(np.mean((target-model['mean'][model['score']])**2))),
                     observed_fraction=float(len(model['observed'])/len(model['mean'])),
                     scoring_values_per_frame=int(len(model['score'])))
        delta=(marked-raw).reshape(len(raw),64,64,8,2)
        def div(v):
            v=v.reshape(len(v),64,64,8,2)
            return (v[:,2:,1:-1,:,0]-v[:,:-2,1:-1,:,0]+v[:,1:-1,2:,:,1]-v[:,1:-1,:-2,:,1])/2
        constraints=dict(finite=bool(np.isfinite(marked).all()),
                         temporal_increment_change_rmse=float(np.sqrt(np.mean(np.diff(marked-raw,axis=-2)**2))),
                         spatial_adjacent_difference_change_rmse=float(np.sqrt((np.mean(np.diff(delta,axis=1)**2)+np.mean(np.diff(delta,axis=2)**2))/2)),
                         grid_index_divergence_change_rmse=float(np.sqrt(np.mean((div(marked)-div(raw))**2))),
                         interpretation='Derivatives are coarse-grid-index diagnostics; not a physical PDE residual or tolerance.')
    else: raise ValueError(folder.name)
    return dict(prediction=prediction, metrics=metrics, task_constraints=constraints, constraints=constraints, indices=np.flatnonzero(mask))


def finish(did,meta):
    folder=DATA/did
    meta['files']=hashes([folder/'prepared.npz',folder/'model.npz'])
    dump(folder/'metadata.json',meta)
    output=OUT/did;output.mkdir(parents=True,exist_ok=True)
    baseline={}
    for phase in PHASES:
        result=evaluate(folder,phase=phase)
        baseline[phase]={'metrics':result['metrics'],'task_constraints':result['task_constraints'],'samples':len(result['indices'])}
        np.savez_compressed(output/f'{phase}_baseline.npz',prediction=result['prediction'],indices=result['indices'])
    dump(output/'baseline.json',baseline)
    dump(output/'source_manifest.json',{'source_files':meta['source_files'],'files':meta['files'],'prepared_code_sha256':sha256(Path(__file__))})
    return meta,baseline


def prepare_d04():
    folder=DATA/'D04';folder.mkdir(parents=True,exist_ok=False)
    old=ROOT/'results/rp1_daily_mhw_dhw_v1'
    source_paths=[old/p for p in ['original_packed.npy','dates.npy','coordinates.npz','mhw_climatology.npz','dhw_climatology.npz','extraction.json','raw_sources.jsonl']]
    receipt=json.loads((old/'extraction.json').read_text());scale=receipt['scale_factor']
    packed=np.load(old/'original_packed.npy');dates=np.load(old/'dates.npy');coordinates=load_npz(old/'coordinates.npz')
    assert sha256(old/'original_packed.npy')==receipt['packed_sha256']
    assert packed.dtype==np.int16 and packed.shape==(14610,932)
    mhw=load_npz(old/'mhw_climatology.npz');dhw=load_npz(old/'dhw_climatology.npz')
    years=[2011,2014,2017,2019];windows=[];targets=[];window_dates=[];clim={**mhw,**dhw}
    for year in years:
        first=np.datetime64(f'{year}-01-01')-np.timedelta64(90,'D')
        last=np.datetime64(f'{year+1}-01-01')+np.timedelta64(8,'D')
        indices=np.flatnonzero((dates>=first)&(dates<=last));assert len(indices)==464
        actual=dates[indices];assert np.all(np.diff(actual)==np.timedelta64(1,'D'))
        x=packed[indices].T.astype(float)*scale
        y,_=scientific_output(x,actual,clim['seasonal'],clim['threshold'],clim['mmm'])
        windows.append(x[...,None]);targets.append(y);window_dates.append(actual)
    assert len(np.unique(np.stack(window_dates)))==4*464
    values=np.concatenate(windows);target=np.concatenate(targets);split=np.repeat(np.arange(4,dtype=np.int8),932)
    np.savez_compressed(folder/'prepared.npz',values=values,target=target,split=split,eligible=np.ones(len(values),bool),
                        row_ids=np.asarray([f'cell{j}/year{year}' for year in years for j in range(932)]),
                        field_names=np.asarray(['sst']),cell_index=np.tile(np.arange(932),4),dates=np.stack(window_dates),
                        latitude=coordinates['lat'],longitude=coordinates['lon'],region_id=coordinates['region_id'])
    np.savez_compressed(folder/'model.npz',seasonal=mhw['seasonal'],threshold=mhw['threshold'],mmm=dhw['mmm'])
    meta=dict(id='D04',name='OISST v2.1 regional daily numerical SST',values_shape=list(values.shape),
        layout=['cell_year_window','daily_time','physical_variable'],field_names=['sst'],units=['degC'],integer_fields=[],
        native_quantum=[scale],native_quantum_evidence='Original packed int16 and extraction receipt scale_factor; exact published float32 scale retained, not an assumed tolerance.',
        constraints={'bounds':{},'integer_columns':[]},nonnegative_fields=[],
        rcv_reference_field=None,rcv_target_field=None,rcv_incompatible='Only one measured SST channel; no duplicated or fabricated second channel.',
        task_kind='scientific_event_preservation',target_units='mixed channels; use per-channel metrics only',
        target_channels=['MHW_membership','MHW_category','DHW_C_weeks','heat_stress_level','trailing7_level'],
        task='Fixed historical climatology MHW detection and OISST-adapted DHW on 365 scoring days per cell; no forecast model.',
        sample_interval_seconds=86400,split={k:years[v] for k,v in PHASES.items()},split_blocks={k:932 for k in PHASES},
        model_training='Fixed MHW climatology1982–2011 and DHW climatology1985–2012; both entirely before development2014; train window2011 used only for method representation fitting.',
        window='90 days prehistory+365 scored days+9 days postcontext; 464 genuine consecutive daily observations per independent cell.',
        source='https://www.ncei.noaa.gov/products/optimum-interpolation-sst',source_files=hashes(source_paths),
        old_extraction_receipt=str((old/'extraction.json').relative_to(ROOT)),source_original_files=14610,
        boundaries=['Four pre-existing fixed regional boxes, all932 originally valid cells; not global SST.',
                    'Annual scoring windows and finite postcontext do not establish full40-year event-catalog equivalence; boundary censoring is retained.',
                    'DHW is the published prior OISST adaptation, not official CoralTemp or an observed coral bleaching prediction.',
                    'Membership/category equality is a descriptive reference-preservation measure; no scientific usability tolerance is asserted.'])
    return finish('D04',meta)


def prepare_d07():
    folder=DATA/'D07';folder.mkdir(parents=True,exist_ok=False)
    old=ROOT/'data/processed/benchmark/scientific_grid_v1';source=[];arrays=[];times=[];row_ids=[]
    for phase in PHASES:
        p=old/f'D07_{phase}.npz';source.append(p);a=load_npz(p)
        # Fixed index sampling, no interpolation and no outcome-driven support choice.
        coarse=a['values'][:,:,::8,::8,:];assert coarse.shape==(4,8,64,64,2)
        arrays.append(coarse.transpose(0,2,3,1,4).reshape(4,4096,8,2))
        times.append(a['time']);row_ids.extend(a['ids'].tolist())
        receipt=ROOT/f'results/rp1_scientific_grid_v1/D07_{phase}_data.json';source.append(receipt)
        assert sha256(p)==json.loads(receipt.read_text())['dataset_sha256']
    values=np.concatenate(arrays);split=np.repeat(np.arange(4,dtype=np.int8),4);t=np.concatenate(times)
    assert len(set(row_ids))==16 and np.all(np.diff(t,axis=-1)>0)
    train=values[split==0].transpose(0,2,1,3).reshape(-1,64,64,2)
    model=fit_pod(train,8);score=np.setdiff1d(np.arange(8192),model['observed']);model['score']=score
    full=values.transpose(0,2,1,3).reshape(16,8,8192)
    target=full[:,:,score].copy()
    np.savez_compressed(folder/'prepared.npz',values=values,target=target,split=split,eligible=np.ones(16,bool),
                        row_ids=np.asarray(row_ids),field_names=np.asarray(['velocity_x','velocity_y']),
                        time=t,grid_x=np.arange(0,512,8),grid_y=np.arange(0,512,8))
    np.savez_compressed(folder/'model.npz',**model)
    meta=dict(id='D07',name='PDEBench incompressible inhomogeneous 2D numerical velocity',values_shape=list(values.shape),
        layout=['independent_simulation_trajectory','coarse_grid_point','genuine_frame_time','velocity_component'],
        grid_shape=[64,64],field_names=['velocity_x','velocity_y'],units=['source velocity unit']*2,integer_fields=[],
        constraints={'bounds':{},'integer_columns':[]},nonnegative_fields=[],
        rcv_reference_field='velocity_x',rcv_target_field='velocity_y',task_kind='multioutput_regression',
        target_units='source velocity unit',task='Fixed train-only rank8 POD spatial reconstruction from25%regular observed positions; score only common75%unobserved spatial-component positions.',
        sample_interval_seconds=float(np.median(np.diff(t,axis=1))),
        sampling_time_units='Source simulation t units; sample_interval_seconds is nominal interface spacing, no SI-second claim.',
        split={k:'original independent simulation file;4trajectories' for k in PHASES},split_blocks={k:4 for k in PHASES},
        frozen_model='Rank8 POD from32 snapshots of train4trajectories only; fixed regular observation mask and ridge1e-10 inverse; no tuning.',
        source='https://doi.org/10.18419/darus-2986',source_files=hashes(source),
        boundaries=['Existing16trajectories,8frames each; no new trajectories or independent dataset source.',
                    'Deterministic every8th source grid index gives64×64coarse numerical grid; not full512×512resolution.',
                    '8genuine frame times per point; spatial grid points are never concatenated into a time sequence.',
                    'Targets are immutable original velocities at common unobserved locations; marked unobserved input values have no causal role in POD prediction.',
                    'Divergence and gradients are grid-index diagnostics, not physical PDE residual or operational simulation validity.',
                    'Raw HDF5 accessed through original range cache; full9.9GBsource MD5 was not verified; original receipts preserve that limitation.'])
    return finish('D07',meta)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',choices=['D04','D07','all']);arg=p.parse_args()
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    for did,func in [('D04',prepare_d04),('D07',prepare_d07)]:
        if arg.dataset in [did,'all']:
            meta,base=func();print(json.dumps({'dataset':did,'shape':meta['values_shape'],'baseline':base},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
