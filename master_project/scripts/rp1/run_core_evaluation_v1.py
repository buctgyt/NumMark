#!/usr/bin/env python3
"""Source-bound core RP1 replay; read-only legacy assets, fresh output directory.

Recomputes daily MHW/DHW and fixed weekly reconstruction, imports (does not
rerun) historical detection. Neural inference requires CUDA. No embedding,
training, private-key access, scientific tolerance, or independent validation
claim is introduced here.
"""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import traceback
from datetime import datetime, timezone
import numpy as np
import netCDF4
import daily_mhw_dhw_v1 as science
import comparable_best_v8 as old

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/rp1/core_evaluation_v1'
V9 = ROOT/'results/rp1_native_precision_v9'
REF = ROOT/'results/rp1_daily_mhw_dhw_v1'
POD = ROOT/'results/rp1_original_weekly_baselines_v4'
LSTM = ROOT/'results/rp1_confirmation_v2/sdeim'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError(f'No records: {path}')
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def require_equal(actual, expected, context):
    if actual != expected:
        raise ValueError(f'{context}: expected {expected!r}, got {actual!r}')


def verdict(required):
    """Known required failures dominate; unknown or empty evidence never passes."""
    if any(v == 'not_met' for v in required):
        return 'not_met'
    if not required or any(v != 'met' for v in required):
        return 'insufficient'
    return 'met'


def compare_numeric(actual, expected, atol, context):
    if not (np.isfinite(actual) and np.isfinite(expected)) or abs(actual-expected) > atol:
        raise ValueError(f'{context}: {actual} vs {expected}, replay atol={atol}')


def read_host(path, expected_dates=None, expected_indices=None):
    with netCDF4.Dataset(path) as nc:
        v = nc['sst']
        v.set_auto_maskandscale(False)
        if v.dtype != np.dtype('int16'):
            raise ValueError(f'Non-native SST encoding: {path}')
        q = np.asarray(v[:]).copy()
        if hasattr(v, '_FillValue') and np.any(q == v._FillValue):
            raise ValueError(f'Missing host SST: {path}')
        if float(v.add_offset) != 0:
            raise ValueError('Unexpected SST offset')
        t = nc['time']
        if expected_dates is not None:
            dates = np.array([str(d)[:10] for d in netCDF4.num2date(
                t[:], t.units, getattr(t, 'calendar', 'standard'),
                only_use_cftime_datetimes=False)], dtype='datetime64[D]')
            np.testing.assert_array_equal(dates, np.asarray(expected_dates, dtype='datetime64[D]'))
        if expected_indices is not None:
            np.testing.assert_array_equal(nc['indices'][:], expected_indices)
        scale = float(v.scale_factor)
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite host')
    return q, scale


class Run:
    def __init__(self, out, device):
        self.out, self.device = Path(out).resolve(), device
        self.sources = {}
        self.created_output = False
        self.protocol = read(CONFIG/'protocol.json')
        self.methods = read(CONFIG/'methods.json')['methods']
        self.checks = []

    def source(self, path, expected=None):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT/path
        key = str(path.resolve().relative_to(ROOT))
        if key not in self.sources:
            self.sources[key] = sha(path)
        if expected is not None:
            require_equal(self.sources[key], expected, f'hash {key}')
        return path

    def audit(self):
        if not self.out.is_relative_to(ROOT/'results') or self.out.exists():
            raise ValueError('Output must be a NEW directory under results/')
        self.out.mkdir(parents=True)
        self.created_output = True
        dump(self.out/'status.json', dict(status='RUNNING', device=self.device))
        self.source(__file__)
        for name in ('protocol.json', 'methods.json', 'tasks.json'):
            path = self.source(CONFIG/name)
            shutil.copy2(path, self.out/name)
        for path, h in self.protocol['source_sha256'].items():
            self.source(path, h)
        registry = read(CONFIG/'methods.json')
        scope = read(self.source(registry['scope_source'], registry['scope_sha256']))
        require_equal(sorted(m['method_id'] for m in self.methods),
                      sorted(m['method'] for m in scope['active_methods']), 'method scope')
        for m in self.methods:
            for path, h in m['source_sha256'].items():
                self.source(path, h)
        self.daily_detection = rows(self.source(V9/'detection_summary.csv'))
        self.weekly_detection = rows(self.source(V9/'weekly/results.csv'))
        self.daily_ids = [r for r in self.daily_detection if r['eligible'] == 'True']
        self.weekly_ids = [r for r in self.weekly_detection if r['eligible'] == 'True']
        require_equal(len(self.daily_ids), self.protocol['daily']['expected_configurations'], 'daily scope')
        require_equal(len(self.weekly_ids), self.protocol['weekly']['expected_configurations'], 'weekly scope')
        self.daily_meta = {}
        for r in self.daily_detection:
            metadata = []
            for year in range(2013, 2022):
                rec = read(self.source(V9/'candidates'/r['point']/f'{year}.json'))
                self.source(rec['path'], rec['sha256'])
                aux = self.source(rec['aux_path'], rec['aux_sha256'])
                metadata.append((rec, aux.stat().st_size))
                self.daily_meta[r['point'], year] = rec
            r['side_json_plus_aux_bytes_min'] = min(len(json.dumps(rec['side'],sort_keys=True,separators=(',',':')).encode())+size for rec,size in metadata)
            r['side_json_plus_aux_bytes_max'] = max(len(json.dumps(rec['side'],sort_keys=True,separators=(',',':')).encode())+size for rec,size in metadata)
            r['detection_evidence'] = 'IMPORTED; candidate/side hashes checked; no new detection or null trials'
            r['scientific_tolerance'] = 'not established'
        for r in self.weekly_detection:
            self.source(r['path'], r['sha256'])
            r['detection_evidence'] = 'IMPORTED; saved host hash checked; historical null scope retained'
            r['registered_cohort'] = 'presence_without_Original' if r['method'] == 'PKF-adapted' else r['cohort']
        write_csv(self.out/'detection/daily_imported.csv', self.daily_detection)
        write_csv(self.out/'detection/weekly_imported.csv', self.weekly_detection)
        summary=[]
        for m in self.methods:
            dr=[r for r in self.daily_detection if r['method']==m['method_id']]
            wr=[r for r in self.weekly_detection if r['method']==m['method_id']]
            summary.append(dict(method=m['method_id'],function=m['detection_function'],original_required=m['original_required'],secret_key=m['secret_key'],daily_configs=len(dr),daily_eligible=sum(r['eligible']=='True' for r in dr),weekly_configs=len(wr),weekly_eligible=sum(r['eligible']=='True' for r in wr),unverified_operations=','.join(m['unverified_operations'])))
        write_csv(self.out/'method_coverage.csv',summary)
        print('Audit: 13 methods, 84 daily and 79 weekly saved configurations bound',flush=True)

    def daily(self):
        dates_all=np.load(self.source(REF/'dates.npy'))
        packed_all=np.load(self.source(REF/'original_packed.npy'))
        ex=read(self.source(REF/'extraction.json')); scale=ex['scale_factor']
        coords=dict(np.load(self.source(REF/'coordinates.npz')))
        self.source('configs/rp1/rp1_daily_mhw_dhw_v1.json',ex['config_sha256'])
        full=packed_all.astype(float)*scale
        seasonal,threshold=science.mhw_climatology(dates_all,full)
        mmm,monthly,slopes=science.crw_mmm(dates_all,full)
        cl=dict(np.load(self.source(REF/'mhw_climatology.npz')))
        dc=dict(np.load(self.source(REF/'dhw_climatology.npz')))
        tol=self.protocol['replay_checks']['climate_atol']
        np.testing.assert_allclose(seasonal,cl['seasonal'],rtol=0,atol=tol)
        np.testing.assert_allclose(threshold,cl['threshold'],rtol=0,atol=tol)
        np.testing.assert_allclose(mmm,dc['mmm'],rtol=0,atol=tol)
        keep=(dates_all>=np.datetime64('2013-01-01'))&(dates_all<=np.datetime64('2021-12-31'))
        dates=dates_all[keep]; packed=packed_all[keep]; x=full[keep]
        del full,packed_all
        err=np.load(self.source(V9/'err_packed.npy'))
        np.testing.assert_equal(err.shape,packed.shape)
        # Use frozen numeric references after verifying their independent reconstruction.
        seasonal,threshold,mmm=cl['seasonal'],cl['threshold'],dc['mmm']
        om,oc,oe=science.mhw_events(dates,x,seasonal,threshold)
        oh,od,ol,ol7=science.dhw_metrics(x,mmm)
        cached=dict(np.load(self.source(REF/'original_mhw_arrays.npz')))
        np.testing.assert_array_equal(om,cached['membership']);np.testing.assert_array_equal(oc,cached['category'])
        cached_d=dict(np.load(self.source(REF/'original_dhw_arrays.npz')))
        for a,b in [(od,cached_d['dhw']),(ol,cached_d['level']),(ol7,cached_d['level7'])]:
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-10,equal_nan=True)
        trop=np.isin(coords['region_id'],[2,3]); legacy={(r['point'],r['period']):r for r in rows(V9/'scientific_results.csv')}
        results=[]; regions=[]; cases=[]
        cfg=read(ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json')
        _,_,doy=science.calendar(dates)
        for item in self.daily_ids:
            pid=item['point']; chunks=[]
            for yr in range(2013,2022):
                rec=self.daily_meta[pid,yr]; annual=dates.astype('datetime64[Y]').astype(int)+1970==yr
                q,s=read_host(ROOT/rec['path'],dates[annual],coords['indices'])
                require_equal(s,scale,'daily scale');chunks.append(q)
            q=np.concatenate(chunks); y=q.astype(float)*scale; dt=q.astype(np.int64)-packed.astype(np.int64)
            modified=dt!=0
            if np.any(modified & ((err<=0)|(abs(dt)>=err))):
                raise ValueError(f'Eligible daily host violates pointwise error constraint: {pid}')
            nm,nc,ne=science.mhw_events(dates,y,seasonal,threshold)
            nh,nd,nl,nl7=science.dhw_metrics(y,mmm)
            for period in self.protocol['daily']['periods']:
                first,last=period['first'],period['last']; ev=(dates>=np.datetime64(first))&(dates<=np.datetime64(last))
                require_equal(bool(np.isfinite(nd[ev][:,trop]).all()),True,'complete DHW windows')
                if np.any(ol7[ev][:,trop]<0) or np.any(nl7[ev][:,trop]<0):raise ValueError('Incomplete seven-day levels')
                delta=y[ev]-x[ev]
                row=dict(point=pid,method=item['method'],cohort=item['cohort'],period=period['id'],start=first,end=last,
                    input_RMS_C=float(np.sqrt(np.mean(delta**2))),input_max_C=float(abs(delta).max()),
                    MHW_changes=int(np.sum(nm[ev]!=om[ev])),MHW_denominator=int(nm[ev].size),
                    MHW_category_changes=int(np.sum(nc[ev]!=oc[ev])),DHW_changes=int(np.sum(nl[ev][:,trop]!=ol[ev][:,trop])),
                    DHW_denominator=int(nl[ev][:,trop].size),DHW7_changes=int(np.sum(nl7[ev][:,trop]!=ol7[ev][:,trop])),
                    DHW_MAE_C_weeks=float(np.mean(abs(nd[ev][:,trop]-od[ev][:,trop]))),
                    DHW_ge4_changes=int(np.sum((nd[ev][:,trop]>=4)!=(od[ev][:,trop]>=4))),
                    DHW_ge8_changes=int(np.sum((nd[ev][:,trop]>=8)!=(od[ev][:,trop]>=8))))
                for k in ['MHW_changes','MHW_denominator','MHW_category_changes','DHW_changes','DHW_denominator','DHW7_changes','DHW_ge4_changes','DHW_ge8_changes']:
                    require_equal(row[k],int(legacy[pid,period['id']][k]),f'{pid}/{period["id"]}/{k}')
                compare_numeric(row['DHW_MAE_C_weeks'],float(legacy[pid,period['id']]['DHW_MAE_C_weeks']),1e-10,'DHW replay')
                totals={k:0 for k in ['new','disappeared','original_split','candidate_merged','one_to_one_boundary_changed','one_to_one_category_changed','excluded_original','excluded_candidate']}
                for ri,reg in enumerate(cfg['regions']):
                    ci=coords['region_id']==ri
                    a=[e for e in oe if ci[e['cell']] and e['start']<=last and e['end']>=first]
                    b=[e for e in ne if ci[e['cell']] and e['start']<=last and e['end']>=first]
                    a,b,no,nn=old.complete_catalogs(a,b)
                    stats,pairs,lost,new=science.compare_catalog(a,b,first,last)
                    stats.update(excluded_original=no,excluded_candidate=nn)
                    for k in totals:totals[k]+=stats[k]
                    regions.append(dict(point=pid,period=period['id'],region=reg['id'],MHW_changes=int(np.sum(nm[ev][:,ci]!=om[ev][:,ci])),MHW_denominator=int(ev.sum()*ci.sum()),**stats))
                for k,v in totals.items():require_equal(v,int(legacy[pid,period['id']][k]),f'catalog {pid}/{k}')
                row.update(totals,strict_MHW_membership=verdict(['met' if row['MHW_changes']==0 else 'not_met']),strict_DHW_levels=verdict(['met' if row['DHW_changes']==row['DHW7_changes']==0 else 'not_met']),scientific_suitability='insufficient',reason='no established scientific-use tolerance',evidence='RECOMPUTED_FROM_SAVED_HOSTS; detection imported; not independent validation')
                results.append(row)
            # Prespecified known-case extraction. Every case keeps the full host.
            specs=[]; pc=self.protocol['cases']
            if pid==pc['MHW_point']:
                mask=(nm!=om)&(dates[:,None]>=np.datetime64('2021-01-01'))&(dates[:,None]<=np.datetime64('2021-12-24'))
                inds=np.argwhere(mask)
                if len(inds):specs.append(('MHW_temporal_change',*map(int,inds[0])))
            if pid==pc['DHW_point']:
                ev=(dates>=np.datetime64('2014-01-01'))&(dates<=np.datetime64('2020-12-31'))
                inds=np.argwhere((nl!=ol)&trop[None,:]&ev[:,None])
                if len(inds):specs.append(('DHW_level_change',*map(int,inds[0])))
            if pid==pc['preservation_point']:
                ev=(dates>=np.datetime64('2014-01-01'))&(dates<=np.datetime64('2020-12-31'))
                inds=np.argwhere(modified&(nm==om)&ev[:,None])
                if len(inds):
                    margins=abs(x[inds[:,0],inds[:,1]]-threshold[doy[inds[:,0]],inds[:,1]])
                    ti,j=map(int,inds[int(np.argmin(margins))]);specs.append(('MHW_preservation',ti,j))
            for kind,ti,j in specs:
                case_id=f'{pid}_{kind}'; series=[]
                for t,d in enumerate(dates):
                    series.append(dict(date=str(d),original_C=float(x[t,j]),marked_C=float(y[t,j]),delta_C=float(y[t,j]-x[t,j]),MHW_threshold_C=float(threshold[doy[t],j]),MMM_C=float(mmm[j]),original_MHW=int(om[t,j]),marked_MHW=int(nm[t,j]),original_category=int(oc[t,j]),marked_category=int(nc[t,j]),original_HotSpot_C=float(oh[t,j]),marked_HotSpot_C=float(nh[t,j]),original_DHW_C_weeks='' if not np.isfinite(od[t,j]) else float(od[t,j]),marked_DHW_C_weeks='' if not np.isfinite(nd[t,j]) else float(nd[t,j]),original_level=int(ol[t,j]),marked_level=int(nl[t,j]),original_level7=int(ol7[t,j]),marked_level7=int(nl7[t,j])))
                write_csv(self.out/'cases'/f'{case_id}.csv',series)
                original_events=[e for e in oe if e['cell']==j]; marked_events=[e for e in ne if e['cell']==j]
                relevant=[e for e in original_events+marked_events if e['start']<=str(dates[ti])<=e['end']]
                interventions=[]
                if kind=='MHW_temporal_change':
                    for t in np.flatnonzero(modified[:,j]):
                        z=y[:,j:j+1].copy();z[t,0]=x[t,j]
                        member,_,_=science.mhw_events(dates,z,seasonal[:,j:j+1],threshold[:,j:j+1])
                        interventions.append(dict(restored_date=str(dates[t]),original_C=float(x[t,j]),marked_C=float(y[t,j]),target_membership=int(member[ti,0]),target_matches_Original=bool(member[ti,0]==om[ti,j])))
                record=dict(case_id=case_id,point=pid,kind=kind,date=str(dates[ti]),cell=j,lat=float(coords['lat'][j]),lon=float(coords['lon'][j]),target=series[ti],original_events=original_events,marked_events=marked_events,target_touches_censored_event=any(e['censored'] for e in relevant),counterfactual_single_date_restorations=interventions,full_host_context=True,selection_status='exploratory known-case illustration; not prevalence sampling or independent validation',strict_preservation_is_not_general_usability=True)
                dump(self.out/'cases'/f'{case_id}.json',record);cases.append(record)
            print('Daily replay',pid,'MHW/DHW',[(r['MHW_changes'],r['DHW_changes']) for r in results[-2:]],flush=True)
        write_csv(self.out/'science/daily.csv',results);write_csv(self.out/'science/regions.csv',regions)
        dump(self.out/'cases/index.json',cases)
        self.checks.append(dict(check='daily_replay',configurations=len(self.daily_ids),period_rows=len(results),climatologies_rebuilt=True,Original_rebuilt=True,integer_counts_match=True,continuous_atol=1e-10,cases=len(cases)))

    def weekly_data(self):
        ref=dict(np.load(self.source(POD/'evaluation_reference.npz')))
        x=ref['original_SST_C']; idx=ref['ocean_flat_indices']; dates=ref['dates']
        data={}
        for r in self.weekly_ids:
            q,s=read_host(ROOT/r['path'],dates,idx);require_equal(s,.01,'weekly scale')
            data[r['point']]=q.astype(float)*s
        return ref,data

    def reconstruction(self):
        import torch
        if not self.device.startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; no CPU neural inference fallback')
        torch.cuda.set_device(torch.device(self.device));torch.cuda.set_per_process_memory_fraction(.20)
        torch.set_num_threads(2);torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        # Import only the frozen model definition; never call its legacy runner.
        import evaluate_independent_sdeim_v1 as legacy
        manifest=read(self.source(LSTM/'manifest.json'))
        require_equal(manifest['split']['fit_indices'],[0,1253],'LSTM fit split')
        require_equal(manifest['split']['evaluation_indices'],[1253,1617],'LSTM evaluation split')
        for path,h in manifest['artifacts'].items():self.source(path,h)
        ref,data=self.weekly_data(); x=ref['original_SST_C']; idx=ref['ocean_flat_indices']
        ar={n:np.load(self.source(LSTM/'original'/f'{n}.npy'),mmap_mode='r') for n in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z','eval_anomalies']}
        np.testing.assert_array_equal(idx,ar['ocean_indices']);np.testing.assert_array_equal(x.T-ar['train_mean'][:,None],ar['eval_anomalies'])
        tensor=lambda a:torch.as_tensor(np.array(a),dtype=torch.float64,device=self.device)
        phi,bplus,z=[tensor(ar[n]) for n in ['Phi_300','B_pseudoinverse','Z']]
        mean=tensor(ar['train_mean'])[:,None]; truth=tensor(x.T)-mean;sensors=np.array(ar['cpqr_sensor_indices'],dtype=int,copy=True)
        require_equal(len(sensors),100,'sensor count');burn=tensor(ar['train_anomalies'][sensors,-50:])
        historical={(r['point'],int(r['seed'])):r for r in rows(self.source(ROOT/'results/rp1_gpu_completion_v7/lstm/metrics.csv'))}
        scores=[]; observations=[]; per_week=[]; local=[]
        for item in self.weekly_ids:
            diff=data[item['point']]-x; obs=diff[:,sensors]
            observations.append(dict(point=item['point'],method=item['method'],full_input_RMS_C=float(np.sqrt(np.mean(diff**2))),observed_input_RMS_C=float(np.sqrt(np.mean(obs**2))),full_modified_values=int(np.count_nonzero(diff)),observed_modified_values=int(np.count_nonzero(obs)),observed_values=int(obs.size),observation_policy='100 fixed sensors; common across seeds'))
        for seed in self.protocol['weekly']['seeds']:
            folder=LSTM/'paired_original'/f'seed_{seed}'
            state=torch.load(self.source(folder/'trained_lstm.pt'),map_location=self.device,weights_only=True)
            with torch.device(self.device):model=legacy.KernelLSTM(int(state['input_size']),int(state['hidden_size']),int(state['output_size']))
            model.load_state_dict(state['model_state_dict']);model.eval()
            im,ist,tm,tst=[tensor(np.load(self.source(folder/f'{n}.npy')))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
            def infer(inputs):
                sequence=torch.cat([(burn-im)/ist,(inputs-im)/ist],1).T[None].float()
                if not sequence.is_cuda or not next(model.parameters()).is_cuda:raise RuntimeError('CPU inference forbidden')
                predicted,_=model(sequence);xi=predicted[0,50:].T.double()*tst+tm
                return phi@(bplus@inputs+z@xi)
            original=infer(truth[sensors]); identity=infer(truth[sensors].clone())
            torch.testing.assert_close(original,identity,rtol=0,atol=0);del identity
            oe=original-truth; ormse=float(torch.sqrt((oe*oe).mean()));norm=torch.linalg.vector_norm(truth,dim=0)
            orel=torch.linalg.vector_norm(oe,dim=0)/norm
            for item in self.weekly_ids:
                pid=item['point']; inputs=tensor(data[pid].T[sensors])-mean[sensors];output=infer(inputs)
                error=output-truth;difference=output-original
                cand=float(torch.sqrt((error*error).mean()));rms=float(torch.sqrt((difference*difference).mean()))
                rel=torch.linalg.vector_norm(error,dim=0)/norm
                oldrow=historical[pid,seed]; diffs={}
                for k,v in [('original_RMSE_C',ormse),('candidate_RMSE_C',cand),('output_RMS_C',rms),('relative_error_change',float((rel-orel).mean()))]:
                    compare_numeric(v,float(oldrow[k]),self.protocol['replay_checks']['LSTM_metric_atol'],f'LSTM {pid}/{seed}/{k}')
                    diffs[k]=abs(v-float(oldrow[k]))
                scores.append(dict(point=pid,method=item['method'],seed=seed,original_RMSE_C=ormse,candidate_RMSE_C=cand,task_RMSE_change_C=cand-ormse,output_RMS_C=rms,relative_error_change=float((rel-orel).mean()),replay_max_metric_difference=max(diffs.values()),scientific_suitability='insufficient',reason='no established reconstruction-use tolerance',device=self.device))
                if seed==0:
                    er=torch.sqrt((error*error).mean(dim=0)).cpu().numpy();ob=torch.sqrt((oe*oe).mean(dim=0)).cpu().numpy();dr=torch.sqrt((difference*difference).mean(dim=0)).cpu().numpy()
                    for i,date in enumerate(ref['dates']):per_week.append(dict(point=pid,seed=0,date=str(date),original_RMSE_C=float(ob[i]),candidate_RMSE_C=float(er[i]),task_RMSE_change_C=float(er[i]-ob[i]),output_RMS_C=float(dr[i])))
                    val,loc=torch.max(abs(difference).flatten(),dim=0);cell,t=divmod(int(loc),len(ref['dates']))
                    local.append(dict(point=pid,seed=0,date=str(ref['dates'][t]),cell=cell,lat=float(ref['coordinates'][cell,0]),lon=float(ref['coordinates'][cell,1]),output_abs_change_C=float(val),target_C=float(x[t,cell]),original_output_C=float(original[cell,t]+mean[cell,0]),marked_output_C=float(output[cell,t]+mean[cell,0]),local_input_change_C=float(data[pid][t,cell]-x[t,cell]),cell_is_sensor=bool(cell in sensors),selection='largest output change, descriptive only'))
                del output,error,difference,inputs,rel
            print('LSTM CUDA replay seed',seed,'configurations',len(self.weekly_ids),flush=True)
            del model,state,original,oe;torch.cuda.empty_cache()
        write_csv(self.out/'downstream/lstm.csv',scores);write_csv(self.out/'downstream/observed_inputs.csv',observations)
        write_csv(self.out/'downstream/lstm_seed0_per_week.csv',per_week);write_csv(self.out/'downstream/lstm_seed0_local_cases.csv',local)
        self.checks.append(dict(check='LSTM',rows=len(scores),models_fixed=True,training=False,CUDA=True,CPU_fallback=False,identity_exact=True,maximum_replay_difference=max(r['replay_max_metric_difference'] for r in scores),GPU=torch.cuda.get_device_name(),peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        del truth,phi,bplus,z,mean,burn;torch.cuda.empty_cache()
        self.pod(ref,data)

    def pod(self,ref,data):
        import build_original_weekly_baselines_v4 as task
        x=ref['original_SST_C']; weeks=ref['iso_weeks']; weights=np.cos(np.deg2rad(ref['coordinates'][:,0]))
        rep=dict(np.load(self.source(POD/'representation.npz')));model=dict(np.load(self.source(POD/'reconstruction_model.npz')));masks=dict(np.load(self.source(POD/'missing_masks.npz')))
        prior={(r['point'],r['condition'],r['model']):r for r in rows(self.source(ROOT/'results/rp1_common_completion_v6/cpu_downstream/metrics.csv')) if r['task']=='reconstruction' and r['region']=='global'}
        result=[]
        for name,hidden in masks.items():
            observed=np.flatnonzero(~hidden)
            original=task.reconstruct(x[:,observed],observed,weeks,rep,model)
            saved=np.load(self.source(POD/f'reconstruction_{name}_predictions.npz'))['hidden_predicted_SST_C']
            np.testing.assert_allclose(original[:,hidden],saved,rtol=0,atol=1e-9)
            w=weights[hidden]/weights[hidden].sum();rms=lambda a:float(np.sqrt(np.mean(a*a@w)))
            ormse=rms(original[:,hidden]-x[:,hidden])
            for item in self.weekly_ids:
                pid=item['point'];y=data[pid]
                out=task.reconstruct(y[:,observed],observed,weeks,rep,model)
                cand=rms(out[:,hidden]-x[:,hidden]);delta=rms(out[:,hidden]-original[:,hidden]);obs=y[:,observed]-x[:,observed]
                oldrow=prior[pid,name,'regularized_gappy_POD']
                errs=[]
                for k,v in [('original_RMSE_C',ormse),('candidate_RMSE_C',cand),('output_RMS_C',delta)]:
                    compare_numeric(v,float(oldrow[k]),1e-9,f'POD {pid}/{name}/{k}');errs.append(abs(v-float(oldrow[k])))
                result.append(dict(point=pid,method=item['method'],mask=name,hidden_cells=int(hidden.sum()),observed_modified_values=int(np.count_nonzero(obs)),observed_input_RMS_C=float(np.sqrt(np.mean(obs**2))),original_RMSE_C=ormse,candidate_RMSE_C=cand,task_RMSE_change_C=cand-ormse,output_RMS_C=delta,replay_max_metric_difference=max(errs),scientific_suitability='insufficient',reason='no established reconstruction-use tolerance',computation='native NumPy linear model; not neural CPU fallback'))
                del out
            print('POD replay',name,'16 configurations',flush=True)
        write_csv(self.out/'downstream/pod.csv',result)
        self.checks.append(dict(check='POD',rows=len(result),masks=len(masks),maximum_replay_difference=max(r['replay_max_metric_difference'] for r in result)))

    def report(self):
        daily=rows(self.out/'science/daily.csv');lstm=rows(self.out/'downstream/lstm.csv');pod=rows(self.out/'downstream/pod.csv')
        obs={r['point']:r for r in rows(self.out/'downstream/observed_inputs.csv')}
        selected={r['point'] for r in read(self.source(V9/'selection.json'))['selected']}
        cases=read(self.out/'cases/index.json');summary=[]
        for r in daily:
            summary.append(dict(branch='daily',point=r['point'],method=r['method'],period=r['period'],task='MHW',strict_requirement=r['strict_MHW_membership'],scientific_suitability='insufficient',detection='imported historical complete-host evidence',reason='strict member equality is a research requirement, not general scientific usability'))
            summary.append(dict(branch='daily',point=r['point'],method=r['method'],period=r['period'],task='DHW',strict_requirement=r['strict_DHW_levels'],scientific_suitability='insufficient',detection='imported historical complete-host evidence',reason='strict daily and seven-day level equality; no scientific-use tolerance'))
        agg=[]
        for item in self.weekly_ids:
            pid=item['point'];ls=[r for r in lstm if r['point']==pid];ps=[r for r in pod if r['point']==pid]
            agg.append(dict(point=pid,method=item['method'],cohort=item['cohort'],LSTM_seeds=len(ls),LSTM_mean_output_RMS_C=float(np.mean([float(r['output_RMS_C']) for r in ls])),LSTM_mean_task_RMSE_change_C=float(np.mean([float(r['task_RMSE_change_C']) for r in ls])),LSTM_mean_Original_RMSE_C=float(np.mean([float(r['original_RMSE_C']) for r in ls])),POD_masks=len(ps),POD_max_output_RMS_C=max(float(r['output_RMS_C']) for r in ps),POD_min_task_RMSE_change_C=min(float(r['task_RMSE_change_C']) for r in ps),POD_max_task_RMSE_change_C=max(float(r['task_RMSE_change_C']) for r in ps),observed_modified_values=int(obs[pid]['observed_modified_values']),scientific_suitability='insufficient'))
            summary.append(dict(branch='weekly',point=pid,method=item['method'],period='2014-2020',task='fixed_reconstruction',strict_requirement='not specified',scientific_suitability='insufficient',detection='imported; retain historical pilot/full-host negative scope',reason='model error or small output change is not a scientific-use tolerance'))
        write_csv(self.out/'suitability.csv',summary);write_csv(self.out/'downstream/summary.csv',agg)
        lines=['# RP1首份核心用途可复算报告','',
            '本报告对已有成品重算核心科学与重建结果，并保留检测的历史证据身份。结论限定于所列海温产品、配置和任务；本轮没有重新嵌入、训练模型或开展独立密钥／消息验证。',
            '', '## 完成范围与结论', '',
            f'- 方法能力登记13种；84个日配置、79个周配置保留输入／检测条件及失败记录。',
            f'- 日尺度29个合格配置、58个时段记录重新计算MHW/DHW，并重建Original气候参考核对；周尺度16配置重算10个固定LSTM种子和9种固定POD缺测条件。',
            '- 检测结果为导入历史记录并核对成品／辅助文件哈希，未重新运行检测器或新增误报测试；误报范围、比较组和不支持的操作明确保留。',
            '- 有些配置在指定支持集保持标签，有些改变；重建输出变化和任务误差变化分别报告。缺乏科学用途容差，统一科学适用性保留“证据不足”；这不是判定所有方法不可用。',
            '', '## 方法与覆盖', '',
            '| 方法 | 功能 | 日合格/已测 | 周合格/已测 |', '|---|---|---:|---:|']
        for r in rows(self.out/'method_coverage.csv'):
            lines.append(f"| {r['method']} | {r['function']} | {r['daily_eligible']}/{r['daily_configs']} | {r['weekly_eligible']}/{r['weekly_configs']} |")
        lines += ['', '这里“合格”只指该分支既有输入／检测筛选，不能读成科学适用性通过。PKF登记为存在性检测，旧周表的message_64身份不沿用；ST-Mark使用公开参考点，不声称秘密密钥检测。完整13方法条件见[方法能力登记](../../docs/RP1_Method_Capabilities_v1.0.md)。',
            '', '## 日尺度：既有代表配置，两个时段分别报告', '',
            '代表沿用既有探索性选择，不再根据本轮结果挑选。MHW列是成员改变格点日，DHW列是日等级改变格点日，均非独立事件数；全29配置及分母见[完整科学表](science/daily.csv)。严格成员／等级保持与连续指标、完整事件保持是不同要求。', '',
            '| 配置 | 时段 | MHW改变/分母 | DHW日改变/分母 | DHW七日改变 | DHW MAE (°C·周) |', '|---|---|---:|---:|---:|---:|']
        for r in daily:
            if r['point'] in selected:
                lines.append(f"| {r['point']} | {r['period']} | {r['MHW_changes']}/{r['MHW_denominator']} | {r['DHW_changes']}/{r['DHW_denominator']} | {r['DHW7_changes']} | {float(r['DHW_MAE_C_weeks']):.6g} |")
        lines += ['', '2014—2020为既有选择期，2021为曾被使用的后续检查，均不称新独立验证。日分支覆盖932个固定研究格点；DHW只覆盖两热带框422格点，不能外推到全部珊瑚礁或全球。',
            '', '## 固定模型重建', '',
            '同一未修改目标、冻结模型及观测设置；LSTM列为10个模型种子的算术均值，POD列为9种掩膜中的最大输出变化。两种模型采用各自已登记的空间权重，不跨模型直接排名。模型种子不是独立水印嵌入重复。', '',
            '| 配置 | LSTM观测修改数 | LSTM输出RMS (°C) | LSTM任务RMSE变化 (°C) | POD最大输出RMS (°C) |', '|---|---:|---:|---:|---:|---:|']
        for r in agg:
            lines.append(f"| {r['point']} | {r['observed_modified_values']} | {r['LSTM_mean_output_RMS_C']:.6g} | {r['LSTM_mean_task_RMSE_change_C']:.6g} | {r['POD_max_output_RMS_C']:.6g} |")
        lines += ['', '任务误差变化可正可负，负值只说明对固定验证参照的该指标降低，不自动证明科学适用。观测修改数用于区分全场扰动与模型实际读取的扰动；[逐周结果](downstream/lstm_seed0_per_week.csv)和[局部变化示例](downstream/lstm_seed0_local_cases.csv)另列种子0的时间和空间细节，避免总体均值掩盖局部变化。',
            '', '## 典型案例与结果保持对照', '']
        for c in cases:
            t=c['target'];cid=c['case_id'];restored=[r['restored_date'] for r in c['counterfactual_single_date_restorations'] if r['target_matches_Original']]
            lines += [f"### {cid}", '',f"日期{c['date']}，位置({c['lat']}, {c['lon']})。SST {t['original_C']:.9g}→{t['marked_C']:.9g}°C；MHW成员 {t['original_MHW']}→{t['marked_MHW']}；热应激日等级 {t['original_level']}→{t['marked_level']}；DHW {t['original_DHW_C_weeks']}→{t['marked_DHW_C_weeks']}。", '',f"[完整单格点时间序列](cases/{cid}.csv)；[事件及逐日回退对照](cases/{cid}.json)。涉及宿主边界截断事件：{c['target_touches_censored_event']}。"]
            if restored:lines += ['', '逐个恢复被修改日期后，能使目标日成员回到Original的日期：'+', '.join(restored)+'。这只解释该固定案例，不代表总体发生率。']
            if c['kind']=='DHW_level_change':lines += ['', '此处需同时查看HotSpot分支及DHW，不能把日等级改变改写为DHW跨越4/8°C·周或实际白化。']
            lines += ['',f'![案例曲线](cases/{cid}.png)','']
        lines += ['这些案例按事先写入本轮协议的已知案例规则提取，属于探索性解释；保持示例不是严格匹配对照或通用安全证据。时间序列保留完整宿主，但宿主外信息仍不可见，截断事件不能声称完整消失。',
            '', '## 复算与证据边界', '',
            '[核心协议](../../docs/RP1_Core_Evaluation_Protocol_v1.0.md)定义数据、任务、评分、用途依据和失败语义。[逐项核验](verification.json)、[输入来源哈希](provenance.json)、[运行命令](reproduce.sh)、[条件适用性表](suitability.csv)随报告保存。',
            '', '- 日科学规则与既有实现一致，本轮是重新计算与核对，不是独立算法复现；小型人工构造测试另检验关键边界。',
            '- LSTM神经推理使用GPU；POD是线性数值任务。回放允许的数值差异与科学用途容差分别定义。',
            '- 无裁剪、重采样或压缩后的检测能力证明；无跨领域实证；无真实珊瑚白化或专门ENSO/MHW预报结论。',
            '- 后续需要用途要求证据、独立嵌入密钥／消息与必要时期／观测验证，以及围绕机制的匹配对照。', '']
        (self.out/'report.md').write_text('\n'.join(lines))
        self.plot_cases(cases)

    def plot_cases(self,cases):
        import subprocess
        script=self.source(ROOT/'scripts/rp1/plot_core_evaluation_v1.py')
        interpreter=ROOT/'downstream/sdeim_python/.venv/bin/python'
        subprocess.run([str(interpreter),str(script),str(self.out)],check=True)

    def recover_finalization(self, previous):
        """Recover ONLY a completed numerical/plot run failing in finish().

        Frozen inputs, config snapshots, output coverage and legacy numerical
        comparisons are checked again. Preserve the actual execution script and
        all prior files as provenance; do not claim a new inference execution.
        """
        previous=Path(previous).resolve()
        if not previous.is_relative_to(ROOT/'results') or previous==self.out:
            raise ValueError('Invalid recovery source')
        status=read(self.source(previous/'status.json'))
        if status.get('status')!='FAILED' or 'run.finish()' not in status.get('traceback',''):
            raise ValueError('Only a finalization failure may be recovered')
        self.source(previous/'failed_runner.py')
        for name in ['protocol.json','methods.json','tasks.json']:
            require_equal(sha(self.source(previous/name)),sha(CONFIG/name),'recovery frozen '+name)
        required=['science/daily.csv','science/regions.csv','downstream/lstm.csv','downstream/pod.csv',
                  'downstream/observed_inputs.csv','downstream/lstm_seed0_per_week.csv',
                  'downstream/lstm_seed0_local_cases.csv','cases/index.json','suitability.csv',
                  'downstream/summary.csv','report.md','plot_environment.json']
        for name in required:self.source(previous/name)
        daily=rows(previous/'science/daily.csv');lstm=rows(previous/'downstream/lstm.csv');pod=rows(previous/'downstream/pod.csv')
        dkeys={(r['point'],r['period']) for r in daily}
        expected={(r['point'],p['id']) for r in self.daily_ids for p in self.protocol['daily']['periods']}
        require_equal(dkeys,expected,'daily recovery coverage');require_equal(len(daily),len(expected),'daily unique rows')
        historical={(r['point'],r['period']):r for r in rows(V9/'scientific_results.csv')}
        for r in daily:
            prior=historical[r['point'],r['period']]
            for k in ['MHW_changes','MHW_denominator','MHW_category_changes','DHW_changes','DHW_denominator','DHW7_changes','DHW_ge4_changes','DHW_ge8_changes','new','disappeared','original_split','candidate_merged','one_to_one_boundary_changed','one_to_one_category_changed','excluded_original','excluded_candidate']:
                require_equal(int(r[k]),int(prior[k]),'recovery daily '+k)
            compare_numeric(float(r['DHW_MAE_C_weeks']),float(prior['DHW_MAE_C_weeks']),1e-10,'recovery DHW')
        expected={(r['point'],s) for r in self.weekly_ids for s in self.protocol['weekly']['seeds']}
        require_equal({(r['point'],int(r['seed'])) for r in lstm},expected,'LSTM recovery coverage');require_equal(len(lstm),len(expected),'LSTM unique rows')
        historical={(r['point'],int(r['seed'])):r for r in rows(ROOT/'results/rp1_gpu_completion_v7/lstm/metrics.csv')}
        ld=[]
        for r in lstm:
            if not r['device'].startswith('cuda'):raise ValueError('Non-CUDA inference record')
            for k in ['original_RMSE_C','candidate_RMSE_C','output_RMS_C','relative_error_change']:
                a,b=float(r[k]),float(historical[r['point'],int(r['seed'])][k]);compare_numeric(a,b,1e-5,'recovery LSTM');ld.append(abs(a-b))
        masks=np.load(POD/'missing_masks.npz').files
        expected={(r['point'],s) for r in self.weekly_ids for s in masks}
        require_equal({(r['point'],r['mask']) for r in pod},expected,'POD recovery coverage');require_equal(len(pod),len(expected),'POD unique rows')
        historical={(r['point'],r['condition']):r for r in rows(ROOT/'results/rp1_common_completion_v6/cpu_downstream/metrics.csv') if r['task']=='reconstruction' and r['model']=='regularized_gappy_POD' and r['region']=='global'}
        pd=[]
        for r in pod:
            for k in ['original_RMSE_C','candidate_RMSE_C','output_RMS_C']:
                a,b=float(r[k]),float(historical[r['point'],r['mask']][k]);compare_numeric(a,b,1e-9,'recovery POD');pd.append(abs(a-b))
        for name in ['dates.npy','original_packed.npy','coordinates.npz','original_mhw_arrays.npz','original_dhw_arrays.npz']:
            self.source(REF/name)
        self.source(V9/'err_packed.npy');self.source(V9/'selection.json')
        manifest=read(self.source(LSTM/'manifest.json'))
        for path,h in manifest['artifacts'].items():self.source(path,h)
        for mask in masks:self.source(POD/f'reconstruction_{mask}_predictions.npz')
        import evaluate_independent_sdeim_v1
        import build_original_weekly_baselines_v4
        self.source(ROOT/'scripts/rp1/plot_core_evaluation_v1.py')
        cases=read(previous/'cases/index.json')
        require_equal(len(cases),3,'case count')
        for c in cases:
            for ext in ['csv','json','png']:self.source(previous/'cases'/f"{c['case_id']}.{ext}")
        for directory in ['science','downstream','cases']:
            for path in (previous/directory).rglob('*'):
                if path.is_file():self.source(path)
            shutil.copytree(previous/directory,self.out/directory)
        for name in ['report.md','suitability.csv','plot_environment.json']:shutil.copy2(previous/name,self.out/name)
        dump(self.out/'recovery.json',dict(reason='virtual module path was incorrectly treated as a physical source file during finalization',previous=str(previous.relative_to(ROOT)),execution_script=str((previous/'failed_runner.py').relative_to(ROOT)),numerical_outputs_copied_unchanged=True,numerical_comparisons_rechecked=True,new_inference_during_finalization=False,climatology_and_Original_checks='completed inside prior numerical run before its finish failure; see preserved execution script',limitation='input provenance rebuilt from frozen assets, preserved run snapshots and original model manifests'))
        self.checks.extend([dict(check='daily_replay_revalidated',configurations=29,period_rows=len(daily),integer_counts_match=True),
            dict(check='LSTM_replay_revalidated',rows=len(lstm),CUDA=True,CPU_fallback=False,maximum_replay_difference=max(ld)),
            dict(check='POD_replay_revalidated',rows=len(pod),masks=len(masks),maximum_replay_difference=max(pd)),
            dict(check='finalization_recovery',previous_run_completed_numerical_and_plot_stages=True,inference_repeated=False)])
        print('Recovered completed numerical/plot stages; legacy comparisons rechecked',flush=True)

    def finish(self):
        # Record imported local implementation dependencies without credentials.
        for module in list(sys.modules.values()):
            path=getattr(module,'__file__',None)
            if path and Path(path).resolve().is_relative_to(ROOT):
                p=Path(path).resolve()
                if p.suffix=='.py' and '.venv' not in p.parts and p.is_file():self.source(p)
        self.source(__file__)
        for path,h in self.sources.items():require_equal(sha(ROOT/path),h,f'input unchanged {path}')
        import torch, scipy
        dump(self.out/'provenance.json',dict(protocol='rp1_core_evaluation_v1',source_sha256=self.sources,environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,netCDF4=netCDF4.__version__,torch=torch.__version__,torch_CUDA_build=torch.version.cuda,device=self.device),detection_rerun=False,model_training=False,independent_embedding_trials=False,finalization_recovery=(self.out/'recovery.json').exists()))
        dump(self.out/'verification.json',dict(status='PASS',checks=self.checks,sources_unchanged=len(self.sources),scope='registered legacy assets; numerical replay, not scientific usability certification'))
        # Human-readable command stays separate from numeric reproducibility outputs.
        command=f'#!/usr/bin/env bash\nset -euo pipefail\ncd "{ROOT}"\n.venv/bin/python scripts/rp1/run_core_evaluation_v1.py --output results/rp1_core_evaluation_v1_replay --device {self.device}\n'
        (self.out/'reproduce.sh').write_text(command)
        outputs={str(p.relative_to(self.out)):sha(p) for p in sorted(self.out.rglob('*')) if p.is_file() and p.name!='status.json'}
        dump(self.out/'status.json',dict(status='COMPLETE',completed_utc=datetime.now(timezone.utc).isoformat(),output_sha256=outputs,CUDA_required=True,detection_recomputed=False,new_embedding=False))
        print('COMPLETE',self.out/'report.md',flush=True)


def verify(out):
    out=Path(out).resolve();status=read(out/'status.json')
    require_equal(status['status'],'COMPLETE','run status')
    provenance=read(out/'provenance.json')
    for p,h in provenance['source_sha256'].items():require_equal(sha(ROOT/p),h,f'source {p}')
    for p,h in status['output_sha256'].items():require_equal(sha(out/p),h,f'output {p}')
    print('PASS source/output hash verification; no numerical recomputation',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:1')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--finalize-from',type=Path,help='Recover a completed numerical/plot run that failed during finalization')
    args=parser.parse_args()
    if args.verify:return verify(args.output)
    run=Run(args.output,args.device)
    try:
        run.audit()
        if args.finalize_from:
            run.recover_finalization(args.finalize_from)
        else:
            run.daily();run.reconstruction();run.report()
        run.finish()
    except Exception as exc:
        if run.created_output:
            dump(run.out/'status.json',dict(status='FAILED',error=str(exc),traceback=traceback.format_exc()))
        raise

if __name__=='__main__':main()
