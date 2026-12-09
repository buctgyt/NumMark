#!/usr/bin/env python3
"""Frozen, additive RP1 controls and new-key validation; no legacy mutations."""
from __future__ import annotations
import os
for _var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_var] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import hmac
import json
import platform
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import netCDF4
from scipy.stats import beta
import daily_mhw_dhw_v1 as science
import run_core_evaluation_v1 as core
import run_daily_watermarks_v1 as water
import daily_remaining_v2 as remaining

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/rp1/targeted_validation_v2/protocol.json'
REF = ROOT/'results/rp1_daily_mhw_dhw_v1'
V9 = ROOT/'results/rp1_native_precision_v9'
POD = ROOT/'results/rp1_original_weekly_baselines_v4'
LSTM = ROOT/'results/rp1_confirmation_v2/sdeim'
dump, read, rows, sha, write_csv = core.dump, core.read, core.rows, core.sha, core.write_csv


def utc():
    return datetime.now(timezone.utc).isoformat()


def derive(root, label):
    return hmac.new(root, ('RP1-targeted-validation-v2/'+label).encode(), hashlib.sha256).digest()


def upper95(k, n):
    if not (0 <= k <= n and n > 0):
        raise ValueError('Invalid binomial counts')
    return 1. if k == n else float(beta.ppf(.95, k+1, n-k))


def signed_multiset(ticks):
    return sorted(np.asarray(ticks)[np.asarray(ticks) != 0].astype(int).tolist())


def sparse_placement(template, allowed, rng):
    """Preserve each week's signed nonzero ticks; choose unique allowed cells."""
    ti, ci, values = [], [], []
    for t in range(len(template)):
        vals = np.asarray(template[t])[np.asarray(template[t]) != 0].astype(np.int16)
        if len(vals) > len(allowed):
            raise ValueError('Insufficient destination capacity; no downsampling')
        if len(vals):
            loc = rng.choice(allowed, len(vals), replace=False)
            ti.extend([t]*len(vals));ci.extend(loc.tolist());values.extend(vals.tolist())
    return dict(time=np.array(ti,dtype=np.int32),cell=np.array(ci,dtype=np.int32),ticks=np.array(values,dtype=np.int16))


def validate_pair(a, b):
    for t in np.union1d(a['time'],b['time']):
        if sorted(a['ticks'][a['time']==t].tolist()) != sorted(b['ticks'][b['time']==t].tolist()):
            raise ValueError('Per-time signed perturbation multisets differ')
    for r in (a,b):
        if len(set(zip(r['time'].tolist(),r['cell'].tolist()))) != len(r['time']):
            raise ValueError('Duplicate perturbation coordinates')


def load_daily():
    _, ex, dates, pack, x, coords = water.load()
    cl = dict(np.load(REF/'mhw_climatology.npz'))
    dc = dict(np.load(REF/'dhw_climatology.npz'))
    err = np.load(V9/'err_packed.npy')
    return dates, pack, x, coords, ex['scale_factor'], cl['seasonal'], cl['threshold'], dc['mmm'], err


def save_host(path, packed, dates, coords, scale):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with netCDF4.Dataset(path,'w') as nc:
        nc.createDimension('time',len(dates));nc.createDimension('cell',packed.shape[1])
        v=nc.createVariable('sst','i2',('time','cell'),fill_value=np.int16(-999),zlib=True,complevel=1)
        v.scale_factor=np.float32(scale);v.add_offset=np.float32(0);v.units='degC'
        v.set_auto_maskandscale(False);v[:]=packed
        t=nc.createVariable('time','i4',('time',));t.units='days since 1970-01-01';t.calendar='proleptic_gregorian';t[:]=dates.astype(int)
        for name in ['lat','lon','indices','region_id']:
            nc.createVariable(name,coords[name].dtype,('cell',))[:]=coords[name]
    actual,s=core.read_host(path,dates,coords['indices'])
    np.testing.assert_array_equal(actual,packed);core.require_equal(s,scale,'saved scale')
    return actual


class Detector:
    """No Original or expected message input; scoring occurs outside decoder."""
    def __init__(self, p, key, dates, coords, shape):
        self.p,self.key,self.shape=p,key,shape
        self.kind=p['method']
        if self.kind=='AK':
            start=int((dates[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'))
            self.cfg=water.akcfg(p,coords,start)
        elif self.kind=='HGW-OISST-adapted':
            self.pk=remaining.pk_for(coords,dates)
            self.groups=remaining.hgw.group_ids(self.pk,key,p['payload_bits'])
        elif self.kind=='QIM':
            self.qim=water.ScalarMethod('QIM').prepare(int(np.prod(shape)),key)
            self.bits,self.aux=self.qim._maps
            self.counts=np.bincount(self.bits,minlength=240)
        else:raise ValueError(self.kind)

    def decode(self, packed, scale, side):
        q=np.ascontiguousarray(packed.T)
        if self.kind=='AK':
            r=water.AK().detect(q,self.key,self.cfg)
            return dict(score=-1. if r['score_z'] is None else r['score_z'],samples=r['n'],matched=r['m'])
        if self.kind=='HGW-OISST-adapted':
            values=q.ravel().astype(np.int64);bits=[None]*self.p['payload_bits']
            for gs,par in side['params'].items():
                g=int(gs);h=abs(values[self.groups==g]-side['predictor']);step=1 if par['direction']=='right' else -1
                n0,n1=int(np.sum(h==par['peak'])),int(np.sum(h==par['peak']+step))
                if n0!=n1:bits[g]=int(n1>n0)
            return dict(bits=bits,complete=all(v is not None for v in bits))
        vals=q.astype(float).ravel()*scale
        scores=np.bincount(self.bits,weights=water.lattice_scores(vals,self.p['strength'],2*self.p['strength']*self.aux),minlength=240)/self.counts
        return water.result(scores)


def score_decoded(method, decoded, payload, threshold):
    if method=='AK':
        return dict(**decoded,accepted=bool(decoded['score']>=threshold))
    if method=='HGW-OISST-adapted':
        expected=np.unpackbits(np.frombuffer(payload*2,dtype=np.uint8))
        bits=np.array([-1 if v is None else v for v in decoded['bits']])
        ber=float(np.mean(bits!=expected));complete=bool(np.array_equal(bits,expected))
        return dict(score=1-ber,coded_BER=ber,message_exact=complete,decoded_complete=decoded['complete'],accepted=bool(complete and 1-ber>=threshold))
    ev=water.evaluate(decoded,payload)
    return dict(score=1-ev['coded_BER'],coded_BER=ev['coded_BER'],payload_BER=ev['payload_BER'],message_exact=ev['payload_recovered'],crc_pass=decoded['crc_pass'],accepted=bool(decoded['crc_pass'] and ev['payload_recovered'] and 1-ev['coded_BER']>=threshold))


class Run:
    def __init__(self, out, device):
        self.out=Path(out).resolve();self.device=device;self.cfg=read(CONFIG)
        if not self.out.is_relative_to(ROOT/'results'):raise ValueError('Output must be under results')

    def check_sources(self):
        for rel,h in self.cfg['source_sha256'].items():
            core.require_equal(sha(ROOT/rel),h,'source '+rel)

    def initialize(self):
        if self.out.exists():raise FileExistsError('Fresh output directory required')
        self.check_sources();self.out.mkdir(parents=True)
        shutil.copy2(CONFIG,self.out/'protocol.json')
        dump(self.out/'status.json',dict(status='INITIALIZED',created_utc=utc(),protocol_sha256=sha(CONFIG)))
        dump(self.out/'provenance.json',dict(source_sha256=self.cfg['source_sha256'],protocol_sha256=sha(CONFIG),environment=dict(python=platform.python_version(),numpy=np.__version__,netCDF4=netCDF4.__version__),created_utc=utc()))
        print('Initialized frozen protocol',self.out,flush=True)

    def execute(self, stage):
        if stage=='initialize':return self.initialize()
        if stage=='verify':return self.verify()
        core.require_equal(sha(CONFIG),sha(self.out/'protocol.json'),'frozen protocol')
        self.check_sources()
        record=self.out/'execution'/f'{stage}.json'
        if record.exists():raise FileExistsError('Stage already recorded; preserve completed/failed attempt')
        start=utc();script_hash=sha(__file__)
        dump(record,dict(status='RUNNING',started_utc=start,script_sha256=script_hash))
        try:
            getattr(self,stage)()
            self.check_sources()
            root=self.out/stage
            hashes={str(p.relative_to(self.out)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()} if root.exists() else {}
            dump(record,dict(status='COMPLETE',started_utc=start,finished_utc=utc(),script_sha256=script_hash,output_sha256=hashes))
            print('COMPLETE',stage,flush=True)
        except Exception:
            dump(record,dict(status='FAILED',started_utc=start,failed_utc=utc(),script_sha256=script_hash,traceback=traceback.format_exc()))
            raise

    def daily_controls(self):
        folder=self.out/'daily_controls';folder.mkdir()
        dates,pack,x,c,q,mean,threshold,mmm,err=load_daily()
        years,months,doy=science.calendar(dates);quarters=(months-1)//3
        rng=np.random.default_rng(self.cfg['controls_seed']);plans=[]
        # Original-only sampling, frozen to disk before any candidate scoring.
        margin=x-threshold[doy]
        specifications=[('MHW_q90',-1,(years==2021)[:,None]&(margin>0)&(margin<=q),abs(margin)>q),
            ('DHW_MMM',1,((years>=2014)&(years<=2020))[:,None]&(x<=mmm)&(x+q>mmm), (abs(x-mmm)>q)&(abs(x-mmm-1)>q)),
            ('DHW_entry',1,((years>=2014)&(years<=2020))[:,None]&(x<mmm+1)&(x+q>=mmm+1),(abs(x-mmm)>q)&(abs(x-mmm-1)>q))]
        pools=[]
        for label,sign,near,far in specifications:
            valid=(err>1)&(pack+sign>=-300)&(pack+sign<=4500)
            if label.startswith('DHW'):valid &= np.isin(c['region_id'],[2,3])[None,:]
            candidates=np.argwhere(near&valid);order=rng.permutation(len(candidates));count=0;seen=set()
            for index in order:
                t,j=map(int,candidates[index]);same=(years==years[t])&((quarters==quarters[t]) if label.startswith('MHW') else (months==months[t]))
                choices=np.flatnonzero(same&far[:,j]&valid[:,j]);choices=np.array([v for v in choices if (int(v),j) not in seen],dtype=int)
                if not len(choices):continue
                control=int(rng.choice(choices));pair=f'{label}_{count:02d}'
                for arm,tt in [('near',t),('far',control)]:
                    plans.append(dict(pair=pair,mechanism=label,arm=arm,time=tt,cell=j,date=str(dates[tt]),tick=sign,lat=float(c['lat'][j]),lon=float(c['lon'][j]),q90_margin_C=float(margin[tt,j]),MMM_margin_C=float(x[tt,j]-mmm[j]),original_MMM_C=float(mmm[j])))
                seen.add((control,j));count+=1
                if count==self.cfg['control_pairs']:break
            pools.append(dict(mechanism=label,eligible_near_locations=len(candidates),sampled_pairs=count))
        dump(folder/'selection_before_scoring.json',dict(created_utc=utc(),rule='Original only; same-cell same-quarter/month; no candidate outcome selection',pools=pools,plans=plans))
        results=[]
        for plan in plans:
            j,t=plan['cell'],plan['time'];xx=x[:,j:j+1];yy=xx.copy();yy[t,0]=(int(pack[t,j])+plan['tick'])*q
            om,oc,oe=science.mhw_events(dates,xx,mean[:,j:j+1],threshold[:,j:j+1]);nm,nc,ne=science.mhw_events(dates,yy,mean[:,j:j+1],threshold[:,j:j+1])
            oh,od,ol,ol7=science.dhw_metrics(xx,mmm[j:j+1]);nh,nd,nl,nl7=science.dhw_metrics(yy,mmm[j:j+1])
            first,last=str(dates[0]),str(dates[-1]);aa,bb,no,nn=core.old.complete_catalogs(oe,ne);stats,_,_,_=science.compare_catalog(aa,bb,first,last)
            affected=np.flatnonzero((om!=nm)[:,0]);dmax=float(np.nanmax(abs(nd-od)))
            rr=dict(**plan,delta_C=float(yy[t,0]-xx[t,0]),MHW_changes=len(affected),MHW_changes_on_unmodified_dates=int(np.sum(affected!=t)),MHW_target_changed=bool(om[t,0]!=nm[t,0]),MHW_excluded_original=no,MHW_excluded_candidate=nn,DHW_max_abs_C_weeks=dmax,DHW_daily_changes=int(np.sum(nl!=ol)),DHW7_changes=int(np.sum(nl7!=ol7)),DHW_ge4_changes=int(np.sum((nd>=4)!=(od>=4))),DHW_ge8_changes=int(np.sum((nd>=8)!=(od>=8))),**{'event_'+k:v for k,v in stats.items()})
            results.append(rr)
            np.savez_compressed(folder/f"{plan['pair']}_{plan['arm']}.npz",dates=dates,original_C=xx[:,0],candidate_C=yy[:,0],q90_C=threshold[doy,j],original_MHW=om[:,0],candidate_MHW=nm[:,0],original_DHW=od[:,0],candidate_DHW=nd[:,0],original_level=ol[:,0],candidate_level=nl[:,0],original_level7=ol7[:,0],candidate_level7=nl7[:,0])
        write_csv(folder/'metrics.csv',results)
        # Existing causal illustration remains separate from sampled pairs.
        known=[]
        for name in ['ak_gamma10001_MHW_temporal_change','hgw_128_DHW_level_change']:
            r=read(ROOT/f'results/rp1_core_evaluation_v1/cases/{name}.json')
            known.append(dict(case_id=name,evidence_identity='known v1 case; not a new sampled pair',counterfactual=r.get('counterfactual_single_date_restorations',[]),target=r['target'],censored=r['target_touches_censored_event']))
        dump(folder/'known_case_references.json',known)
        print('Daily control pairs',pools,flush=True)

    def repetitions(self):
        folder=self.out/'repetitions';folder.mkdir()
        dates,pack,x,c,q,mean,threshold,mmm,err=load_daily();sel=dates.astype('datetime64[Y]').astype(int)+1970==2021
        dd=dates[sel];orig=pack[sel];ev=(dates>=np.datetime64('2021-01-01'))&(dates<=np.datetime64('2021-12-24'));trop=np.isin(c['region_id'],[2,3])
        root=water.read_hex_root(ROOT/'keys/watermark_v1.key')
        plans=[dict(repeat=i,key_id=f'v2_embed_{i:03d}',key_sha256=hashlib.sha256(derive(root,f'embed/{i:03d}')).hexdigest(),payload_hex=derive(root,f'message/{i:03d}')[:8].hex()) for i in range(self.cfg['embedding_repeats'])]
        if len({r['key_sha256'] for r in plans})!=len(plans) or len({r['payload_hex'] for r in plans})!=len(plans):raise ValueError('Repeated key/message')
        dump(folder/'plan_before_scoring.json',dict(created_utc=utc(),replicates=plans))
        om,oc,oe=science.mhw_events(dates,x,mean,threshold);oh,od,ol,ol7=science.dhw_metrics(x,mmm)
        metrics=[];detrows=[];catalog=[]
        for p in self.cfg['representatives']:
            pid=p['id'];method=p['method'];threshold_score=p['detection_threshold']
            for plan in plans:
                i=plan['repeat'];payload=bytes.fromhex(plan['payload_hex']);base=derive(root,f'embed/{i:03d}')
                key=self.hostkey(base,p);side={};diag={};sub=folder/pid/f'r{i:03d}';sub.mkdir(parents=True)
                original_matrix=np.ascontiguousarray(orig.T)
                if method=='AK':
                    det=Detector(p,key,dd,c,orig.shape);marked,diag=water.AK().embed_prepared(original_matrix,water.AK().prepare(original_matrix,key,det.cfg),det.cfg)
                    marked=marked.T
                elif method=='HGW-OISST-adapted':
                    marked,side,diag=remaining.hgw.embed(original_matrix.ravel(),remaining.pk_for(c,dd),payload*2,key,profile='A');marked=marked.reshape(original_matrix.shape).T
                else:
                    y=water.ScalarMethod('QIM').prepare(orig.size,key).embed(original_matrix.astype(float)*q,payload,key,p)
                    marked=np.rint(y.T/q).astype(np.int64)
                if marked.min() < -32768 or marked.max()>32766:raise ValueError('Integer overflow')
                saved=save_host(sub/'host.nc',marked.astype(np.int16),dd,c,q)
                delta=saved.astype(np.int64)-orig.astype(np.int64);changed=delta!=0;e=err[sel]
                constraints=bool(not np.any(changed&((e<=0)|(abs(delta)>=e))) and saved.min()>=-300 and saved.max()<=4500)
                restore=None
                if method=='HGW-OISST-adapted':
                    restored=remaining.hgw.restore(np.ascontiguousarray(saved.T).ravel(),remaining.pk_for(c,dd),side,key)
                    restore=bool(np.array_equal(restored,original_matrix.ravel()))
                    if not restore:raise ValueError('Saved HGW restoration mismatch')
                dump(sub/'metadata.json',dict(**plan,method=method,parameters=p,side=side,diagnostics=diag,host_sha256=sha(sub/'host.nc'),input_constraints_met=constraints,restoration_exact=restore))
                det=Detector(p,key,dd,c,orig.shape)
                decoded=det.decode(saved,q,side);positive=score_decoded(method,decoded,payload,threshold_score)
                original_score=score_decoded(method,det.decode(orig,q,side),payload,threshold_score)
                checks=[dict(repeat=i,point=pid,stage='correct_key',host='marked',**positive),dict(repeat=i,point=pid,stage='correct_key',host='Original',**original_score)]
                if method!='AK':
                    other=bytes([payload[0]^1])+payload[1:]
                    checks.append(dict(repeat=i,point=pid,stage='wrong_claim_single_bit',host='marked',**score_decoded(method,decoded,other,threshold_score)))
                wrong=self.hostkey(derive(root,f'paired_wrong/{i:03d}'),p);wd=Detector(p,wrong,dd,c,orig.shape)
                for label,a in [('Original',orig),('marked',saved)]:
                    checks.append(dict(repeat=i,point=pid,stage='paired_wrong_key',host=label,**score_decoded(method,wd.decode(a,q,side),payload,threshold_score)))
                detrows+=checks;dump(sub/'detection.json',checks)
                y=x.copy();y[sel]=saved.astype(float)*q
                nm,nc,ne=science.mhw_events(dates,y,mean,threshold);nh,nd,nl,nl7=science.dhw_metrics(y,mmm)
                aa=[r for r in oe if r['end']>='2021-01-01'];bb=[r for r in ne if r['end']>='2021-01-01'];aa,bb,no,nn=core.old.complete_catalogs(aa,bb)
                stats,pairs,lost,new=science.compare_catalog(aa,bb,'2021-01-01','2021-12-24')
                dump(sub/'events.json',dict(summary=stats,excluded_original=no,excluded_candidate=nn,one_to_one_pairs=pairs,lost=lost,new=new))
                additions=int(np.sum(nm[ev]&~om[ev]));losses=int(np.sum(om[ev]&~nm[ev]))
                dlevels=int(np.sum(nl[ev][:,trop]!=ol[ev][:,trop]));d7=int(np.sum(nl7[ev][:,trop]!=ol7[ev][:,trop]))
                rr=dict(repeat=i,point=pid,method=method,input_constraints_met=constraints,detected=positive['accepted'],original_accepts=original_score['accepted'],correct_key_separation=bool(positive['accepted'] and not original_score['accepted']),input_RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*q),changed_values=int(changed.sum()),max_abs_C=float(abs(delta).max()*q),err_violations=int(np.sum(changed&((e<=0)|(abs(delta)>=e)))),MHW_additions=additions,MHW_losses=losses,MHW_changes=additions+losses,MHW_denominator=int(nm[ev].size),MHW_category_changes=int(np.sum(nc[ev]!=oc[ev])),MHW_excluded_original=no,MHW_excluded_candidate=nn,DHW_changes=dlevels,DHW7_changes=d7,DHW_denominator=int(nl[ev][:,trop].size),DHW_MAE_C_weeks=float(np.mean(abs(nd[ev][:,trop]-od[ev][:,trop]))),DHW_max_abs_C_weeks=float(np.max(abs(nd[ev][:,trop]-od[ev][:,trop]))),DHW_ge4_changes=int(np.sum((nd[ev][:,trop]>=4)!=(od[ev][:,trop]>=4))),DHW_ge8_changes=int(np.sum((nd[ev][:,trop]>=8)!=(od[ev][:,trop]>=8))),strict_MHW=additions+losses==0,strict_DHW=dlevels==d7==0,scientific_suitability='insufficient',**{'event_'+k:v for k,v in stats.items()})
                metrics.append(rr);dump(sub/'metrics.json',rr)
                print('New embedding',pid,i+1,'/30',f'detect={rr["detected"]}, input={constraints}, MHW={rr["MHW_changes"]}, DHW={dlevels}',flush=True)
        write_csv(folder/'metrics.csv',metrics);write_csv(folder/'detection.csv',detrows)
        # New wrong-key families on explicitly fixed new hosts, not pooled with repeats.
        nulls=[]
        for p in self.cfg['representatives']:
            sub=folder/p['id']/'r000';meta=read(sub/'metadata.json');payload=bytes.fromhex(plans[0]['payload_hex']);saved,_=core.read_host(sub/'host.nc',dd,c['indices'])
            for i in range(self.cfg['fixed_host_null_families']):
                base=derive(root,f'fixed_null/{i:03d}');det=Detector(p,self.hostkey(base,p),dd,c,orig.shape)
                for label,a in [('Original',orig),('marked',saved)]:
                    nulls.append(dict(family=i,point=p['id'],host=label,**score_decoded(p['method'],det.decode(a,q,meta['side']),payload,p['detection_threshold'])))
                if (i+1)%20==0:print('Fixed-host fresh nulls',p['id'],i+1,flush=True)
        write_csv(folder/'fixed_host_nulls.csv',nulls)
        summary=[]
        for p in self.cfg['representatives']:
            rr=[r for r in metrics if r['point']==p['id']];ddr=[r for r in detrows if r['point']==p['id']]
            nn=[r for r in nulls if r['point']==p['id']];nf=self.cfg['fixed_host_null_families'];k=sum(any(r['accepted'] for r in nn if r['family']==i) for i in range(nf))
            failed=sum(not(r['detected'] and not r['original_accepts']) for r in rr)
            summary.append(dict(point=p['id'],method=p['method'],repeats=len(rr),detected=sum(r['detected'] for r in rr),correct_key_Original_accepts=sum(r['original_accepts'] for r in rr),input_met=sum(r['input_constraints_met'] for r in rr),failure_upper95=upper95(failed,len(rr)),strict_MHW_preserved=sum(r['strict_MHW'] for r in rr),strict_DHW_preserved=sum(r['strict_DHW'] for r in rr),MHW_changes_min=min(r['MHW_changes'] for r in rr),MHW_changes_median=float(np.median([r['MHW_changes'] for r in rr])),MHW_changes_max=max(r['MHW_changes'] for r in rr),DHW_changes_min=min(r['DHW_changes'] for r in rr),DHW_changes_max=max(r['DHW_changes'] for r in rr),paired_wrong_key_false_families=sum(any(r['accepted'] for r in ddr if r['repeat']==i and r['stage']=='paired_wrong_key') for i in range(len(rr))),fixed_null_false_families=k,fixed_null_families=nf,fixed_null_upper95=upper95(k,nf)))
        write_csv(folder/'summary.csv',summary)
        joint=sum(any(r['accepted'] for r in nulls if r['family']==i) for i in range(self.cfg['fixed_host_null_families']))
        dump(folder/'joint_null_summary.json',dict(false_families=joint,families=self.cfg['fixed_host_null_families'],upper95=upper95(joint,self.cfg['fixed_host_null_families']),scope='fixed r000 hosts; union across three configurations and Original/marked; unchanged historical thresholds'))

    @staticmethod
    def hostkey(key,p):
        return remaining.yearkey(key,2021) if p['method']=='HGW-OISST-adapted' else water.derived_key(key,'RP1-daily-v1/year/2021')

    def reconstruction(self):
        import torch
        import evaluate_independent_sdeim_v1 as legacy
        import build_original_weekly_baselines_v4 as pod
        if not self.device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU neural fallback')
        folder=self.out/'reconstruction';folder.mkdir()
        torch.cuda.set_device(torch.device(self.device));torch.cuda.set_per_process_memory_fraction(.20)
        torch.set_num_threads(2);torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        ref=dict(np.load(POD/'evaluation_reference.npz'));x=ref['original_SST_C'];xp=np.rint(x/.01).astype(np.int16)
        np.testing.assert_array_equal(xp.astype(float)*.01,x)
        sensors=np.load(LSTM/'original/cpqr_sensor_indices.npy').astype(int)
        saved={r['point']:r for r in rows(V9/'weekly/results.csv')}
        patterns={};templates={}
        for pid in self.cfg['reconstruction']['patterns']:
            q,_=core.read_host(ROOT/saved[pid]['path'],ref['dates'],ref['ocean_flat_indices'])
            patterns[pid]=q.astype(np.int32)-xp.astype(np.int32);templates[pid]=patterns[pid][:,sensors]
        masks=dict(np.load(POD/'missing_masks.npz'))
        contexts={'LSTM_seed0':sensors}
        for name in self.cfg['reconstruction']['POD_masks']:contexts['POD_'+name]=np.flatnonzero(~masks[name])
        rng=np.random.default_rng(self.cfg['reconstruction']['seed']);plan=[];sparse={}
        for context,observed in contexts.items():
            hidden=np.setdiff1d(np.arange(x.shape[1]),observed)
            for pid,template in templates.items():
                for i in range(self.cfg['reconstruction']['pairs']):
                    a=sparse_placement(template,observed,rng);b=sparse_placement(template,hidden,rng);validate_pair(a,b)
                    pair=f'{context}_{pid}_{i:02d}';sparse[pair]=(a,b)
                    np.savez_compressed(folder/f'{pair}.npz',observed_time=a['time'],observed_cell=a['cell'],observed_ticks=a['ticks'],hidden_time=b['time'],hidden_cell=b['cell'],hidden_ticks=b['ticks'])
                    plan.append(dict(pair=pair,context=context,point=pid,repeat=i,modified_values=len(a['ticks']),integer_squared_sum=int(np.sum(a['ticks'].astype(np.int64)**2)),input_RMS_C=float(np.sqrt(np.sum(a['ticks'].astype(float)**2)/x.size)*.01),signed_tick_histogram=sorted(set(zip(*np.unique(a['ticks'],return_counts=True))))))
        # Convert NumPy integer histogram values before writing the frozen selection.
        for p in plan:p['signed_tick_histogram']=[[int(v),int(n)] for v,n in p['signed_tick_histogram']]
        dump(folder/'selection_before_scoring.json',dict(created_utc=utc(),plans=plan,scope='existing observed watermark perturbation multisets; synthetic placement controls, not new weekly watermarks'))
        ar={n:np.load(LSTM/'original'/f'{n}.npy',mmap_mode='r') for n in ['train_mean','train_anomalies','ocean_indices','Phi_300','B_pseudoinverse','Z','eval_anomalies']}
        np.testing.assert_array_equal(ref['ocean_flat_indices'],ar['ocean_indices']);np.testing.assert_array_equal(x.T-ar['train_mean'][:,None],ar['eval_anomalies'])
        tensor=lambda a:torch.as_tensor(np.array(a),dtype=torch.float64,device=self.device)
        phi,bplus,z=[tensor(ar[n]) for n in ['Phi_300','B_pseudoinverse','Z']]
        mean=tensor(ar['train_mean'])[:,None];truth=tensor(x.T)-mean
        burn=tensor(ar['train_anomalies'][sensors,-50:])
        modeldir=LSTM/'paired_original/seed_0'
        state=torch.load(modeldir/'trained_lstm.pt',map_location=self.device,weights_only=True)
        with torch.device(self.device):model=legacy.KernelLSTM(int(state['input_size']),int(state['hidden_size']),int(state['output_size']))
        model.load_state_dict(state['model_state_dict']);model.eval()
        im,ist,tm,tst=[tensor(np.load(modeldir/f'{n}.npy'))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
        def infer(observed_C):
            inputs=tensor(observed_C.T)-mean[sensors]
            sequence=torch.cat([(burn-im)/ist,(inputs-im)/ist],1).T[None].float()
            if not sequence.is_cuda or not next(model.parameters()).is_cuda:raise RuntimeError('CPU inference forbidden')
            prediction,_=model(sequence);xi=prediction[0,50:].T.double()*tst+tm
            return phi@(bplus@inputs+z@xi)
        original=infer(x[:,sensors]);torch.testing.assert_close(original,infer(x[:,sensors].copy()),rtol=0,atol=0)
        original_error=original-truth;ormse=float(torch.sqrt((original_error**2).mean()))
        prior=next(r for r in rows(ROOT/'results/rp1_core_evaluation_v1/downstream/lstm.csv') if r['point']=='p016' and r['seed']=='0')
        core.compare_numeric(ormse,float(prior['original_RMSE_C']),1e-5,'Original LSTM replay')
        result=[];identity_checks=[]
        def lstm_measure(observed_C):
            out=infer(observed_C);delta=out-original;err=out-truth
            rr=dict(original_RMSE_C=ormse,candidate_RMSE_C=float(torch.sqrt((err**2).mean())),output_RMS_C=float(torch.sqrt((delta**2).mean())),output_max_abs_C=float(abs(delta).max()))
            rr['task_RMSE_change_C']=rr['candidate_RMSE_C']-ormse
            return rr,out
        for pid,delta in patterns.items():
            # Full and observed-only hosts provide exactly the same observed input.
            observed_C=(xp[:,sensors].astype(np.int32)+delta[:,sensors])*.01
            full_metrics,full_output=lstm_measure(observed_C)
            observed_only_metrics,observed_output=lstm_measure(observed_C.copy())
            torch.testing.assert_close(full_output,observed_output,rtol=0,atol=0)
            hidden_metrics,hidden_output=lstm_measure(x[:,sensors].copy())
            torch.testing.assert_close(original,hidden_output,rtol=0,atol=0)
            identity_checks.append(dict(context='LSTM_seed0',point=pid,full_equals_observed_only=True,hidden_only_equals_Original=True))
            for arm,met in [('full_watermark',full_metrics),('observed_only',observed_only_metrics),('hidden_only',hidden_metrics)]:
                result.append(dict(context='LSTM_seed0',point=pid,kind='ablation',arm=arm,repeat=-1,**met,computation='CUDA inference'))
            del full_output,observed_output,hidden_output
            for p in [r for r in plan if r['context']=='LSTM_seed0' and r['point']==pid]:
                a,b=sparse[p['pair']];candidate=xp[:,sensors].astype(np.int32).copy();lookup=np.full(x.shape[1],-1,dtype=int);lookup[sensors]=np.arange(len(sensors))
                candidate[a['time'],lookup[a['cell']]]+=a['ticks'];ob=candidate*.01
                met,out=lstm_measure(ob);del out
                result.append(dict(context='LSTM_seed0',point=pid,kind='paired_placement',arm='observed',repeat=p['repeat'],pair=p['pair'],modified_values=p['modified_values'],input_RMS_C=p['input_RMS_C'],observed_input_RMS_C=float(np.sqrt(np.mean((ob-x[:,sensors])**2))),**met,computation='CUDA inference'))
                if np.any(np.isin(b['cell'],sensors)):raise ValueError('Hidden placement reached sensors')
                result.append(dict(context='LSTM_seed0',point=pid,kind='paired_placement',arm='hidden',repeat=p['repeat'],pair=p['pair'],modified_values=p['modified_values'],input_RMS_C=p['input_RMS_C'],observed_input_RMS_C=0.,**hidden_metrics,computation='Original output reused after exact observed-input identity'))
            print('LSTM controlled placement',pid,'30 pairs',flush=True)
        dump(folder/'GPU.json',dict(device=self.device,name=torch.cuda.get_device_name(),torch=torch.__version__,CUDA_build=torch.version.cuda,CPU_fallback=False,trained=False,seed=0,identity_exact=True,peak_bytes=torch.cuda.max_memory_allocated()))
        del original,original_error,truth,model,state,phi,bplus,z,mean,burn;torch.cuda.empty_cache()
        rep=dict(np.load(POD/'representation.npz'));pmodel=dict(np.load(POD/'reconstruction_model.npz'));weeks=ref['iso_weeks']
        for name in self.cfg['reconstruction']['POD_masks']:
            context='POD_'+name;hidden=masks[name];observed=np.flatnonzero(~hidden);lookup=np.full(x.shape[1],-1,dtype=int);lookup[observed]=np.arange(len(observed))
            original=pod.reconstruct(x[:,observed],observed,weeks,rep,pmodel)[:,hidden]
            saved_original=np.load(POD/f'reconstruction_{name}_predictions.npz')['hidden_predicted_SST_C']
            np.testing.assert_allclose(original,saved_original,rtol=0,atol=1e-9)
            weights=rep['weights'][hidden];weights=weights/weights.sum();rms=lambda a:float(np.sqrt(np.mean(a*a@weights)))
            ormse=rms(original-x[:,hidden])
            def pod_measure(observed_C):
                out=pod.reconstruct(observed_C,observed,weeks,rep,pmodel)[:,hidden]
                cand=rms(out-x[:,hidden]);difference=out-original
                return dict(original_RMSE_C=ormse,candidate_RMSE_C=cand,task_RMSE_change_C=cand-ormse,output_RMS_C=rms(difference),output_max_abs_C=float(abs(difference).max())),out
            for pid,delta in patterns.items():
                ob=(xp[:,observed].astype(np.int32)+delta[:,observed])*.01
                full_metrics,full_out=pod_measure(ob);only_metrics,only_out=pod_measure(ob.copy());np.testing.assert_array_equal(full_out,only_out)
                hidden_metrics,hid_out=pod_measure(x[:,observed].copy());np.testing.assert_array_equal(original,hid_out)
                identity_checks.append(dict(context=context,point=pid,full_equals_observed_only=True,hidden_only_equals_Original=True))
                for arm,met in [('full_watermark',full_metrics),('observed_only',only_metrics),('hidden_only',hidden_metrics)]:
                    result.append(dict(context=context,point=pid,kind='ablation',arm=arm,repeat=-1,**met,computation='fixed POD public inference'))
                del full_out,only_out,hid_out
                for p in [r for r in plan if r['context']==context and r['point']==pid]:
                    a,b=sparse[p['pair']];candidate=xp[:,observed].astype(np.int32).copy();candidate[a['time'],lookup[a['cell']]]+=a['ticks'];ob=candidate*.01
                    met,out=pod_measure(ob);del out
                    result.append(dict(context=context,point=pid,kind='paired_placement',arm='observed',repeat=p['repeat'],pair=p['pair'],modified_values=p['modified_values'],input_RMS_C=p['input_RMS_C'],observed_input_RMS_C=float(np.sqrt(np.mean((ob-x[:,observed])**2))),**met,computation='fixed POD public inference'))
                    if np.any(~hidden[b['cell']]):raise ValueError('Hidden placement reached POD observations')
                    result.append(dict(context=context,point=pid,kind='paired_placement',arm='hidden',repeat=p['repeat'],pair=p['pair'],modified_values=p['modified_values'],input_RMS_C=p['input_RMS_C'],observed_input_RMS_C=0.,**hidden_metrics,computation='Original output reused after exact observed-input identity'))
                print('POD controlled placement',name,pid,'30 pairs',flush=True)
        write_csv(folder/'metrics.csv',result);dump(folder/'identity_checks.json',identity_checks)

    def report(self):
        folder=self.out/'report';folder.mkdir()
        for stage in ['daily_controls','repetitions','reconstruction']:
            rec=read(self.out/'execution'/f'{stage}.json');core.require_equal(rec['status'],'COMPLETE',stage)
            for rel,h in rec['output_sha256'].items():core.require_equal(sha(self.out/rel),h,rel)
        rep=rows(self.out/'repetitions/summary.csv');daily=rows(self.out/'daily_controls/metrics.csv');recon=rows(self.out/'reconstruction/metrics.csv')
        lines=['# RP1第二份适用性报告：针对性对照与新嵌入验证','',
            '本轮完成定向文献核查、日尺度机制对照、固定模型观测位置对照，以及三个代表配置的新密钥／消息嵌入与检测。原宿主和代表参数已在历史研究中使用；新随机性来自密钥、消息和对照位置，不是独立年份／地区验证。',
            '', '[文献核查](../../../docs/RP1_Targeted_Literature_Audit_v2.0.md) · [冻结协议](../../../docs/RP1_Targeted_Validation_Protocol_v2.0.md) · [机器配置](../protocol.json)',
            '', '## 新嵌入与检测','',
            '日尺度2021年度宿主重新嵌入，2013—2020为未修改上下文；每方法30组新密钥，消息方法配对30条新64bit消息。检测阈值沿用冻结历史值，保存回读后检测。所有配置包括失败均保留。',
            '', '| 配置 | 检出/30 | Original误接受/30 | 输入约束通过/30 | 严格MHW保持/30 | 严格DHW保持/30 | MHW改变范围 | 60族错误密钥误接受 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rep:lines.append(f"| {r['point']} | {r['detected']} | {r['correct_key_Original_accepts']} | {r['input_met']} | {r['strict_MHW_preserved']} | {r['strict_DHW_preserved']} | {r['MHW_changes_min']}—{r['MHW_changes_max']} | {r['fixed_null_false_families']}/60 |")
        joint=read(self.out/'repetitions/joint_null_summary.json')
        lines+=['',f"固定第0组宿主的三方法联合误接受为{joint['false_families']}/{joint['families']}，条件单侧95%上界为{joint['upper95']:.4%}。新嵌入正确密钥检测失败率的逐方法上界见[重复汇总](../repetitions/summary.csv)；即使30次全通过，上界仍约9.5%，不能称总体零失败。",
            '', '新密钥配对的单次错误密钥检查与60族固定宿主检查分开。存在性与消息功能、公开辅助信息及编码长度不同，表格不提供统一排名。完整BER、CRC及错误声明记录见[检测表](../repetitions/detection.csv)；[科学表](../repetitions/metrics.csv)包含成员新增／漏失、完整事件和连续差异。',
            '', '## 日尺度匹配幅度与数量的对照','',
            '每项只改一个整数步距；按Original选择阈值附近日期，与同格点同季度／同月远离阈值的日期配对。保留相同幅度、符号、数量，但天气和事件背景并非全部相同，因此是针对规则的机制实验。',
            '', '| 机制 | 臂 | 样本 | MHW有变化 | 日热应激等级有变化 | DHW最大绝对变化范围(°C·周) |', '|---|---|---:|---:|---:|---:|']
        control_summary=[]
        for mechanism in sorted({r['mechanism'] for r in daily}):
            for arm in ['near','far']:
                rr=[r for r in daily if r['mechanism']==mechanism and r['arm']==arm];values=[float(r['DHW_max_abs_C_weeks']) for r in rr]
                s=dict(mechanism=mechanism,arm=arm,n=len(rr),MHW_any=sum(int(r['MHW_changes'])>0 for r in rr),DHW_level_any=sum(int(r['DHW_daily_changes'])>0 for r in rr),DHW_max_min=min(values),DHW_max_max=max(values));control_summary.append(s)
                lines.append(f"| {mechanism} | {arm} | {s['n']} | {s['MHW_any']} | {s['DHW_level_any']} | {min(values):.6g}—{max(values):.6g} |")
        write_csv(folder/'daily_controls_summary.csv',control_summary)
        lines+=['', 'near／far分组只用于本协议，不能当作普遍科学安全分类。完整位置、阈值余量、传播到未修改日期的变化及截断排除记录见[逐例指标](../daily_controls/metrics.csv)，对应NPZ保留整段单格点序列。已知AK／HGW案例独立留档，不混入新抽取样本。',
            '', '## 固定模型重建','',
            'LSTM只用固定种子0、CUDA推理；POD固定两种掩膜。每种形态每个观测条件有30组位置配对，两臂保留每周非零整数扰动的数量、符号与大小。观测臂实际计算；隐藏臂核对观测输入完全相同后显式复用Original输出。',
            '', '| 模型／观测条件 | 扰动形态来源 | 观测臂输出RMS范围(°C) | 隐藏臂输出RMS最大值 | 观测臂任务RMSE变化范围(°C) |', '|---|---|---:|---:|---:|']
        reconstruction_summary=[]
        for context in sorted({r['context'] for r in recon}):
            for pid in self.cfg['reconstruction']['patterns']:
                rr=[r for r in recon if r['context']==context and r['point']==pid and r['kind']=='paired_placement' and r['arm']=='observed']
                hh=[r for r in recon if r['context']==context and r['point']==pid and r['kind']=='paired_placement' and r['arm']=='hidden']
                a=[float(r['output_RMS_C']) for r in rr];b=[float(r['task_RMSE_change_C']) for r in rr];h=max(float(r['output_RMS_C']) for r in hh)
                s=dict(context=context,point=pid,pairs=len(rr),observed_output_RMS_min=min(a),observed_output_RMS_max=max(a),hidden_output_RMS_max=h,task_RMSE_change_min=min(b),task_RMSE_change_max=max(b));reconstruction_summary.append(s)
                lines.append(f"| {context} | {pid} | {min(a):.6g}—{max(a):.6g} | {h:.6g} | {min(b):.6g}—{max(b):.6g} |")
        write_csv(folder/'reconstruction_summary.csv',reconstruction_summary)
        lines+=['', '原成品与仅观测点修改的输出相等，仅非观测点修改与Original输出相等，详见[身份检查](../reconstruction/identity_checks.json)。这是固定观测算子的限制性结论，不表示这些扰动对其他用途无影响；空间权重与背景未完全匹配，不跨模型排名。完整局部最大误差与任务误差见[逐项结果](../reconstruction/metrics.csv)。',
            '', '## 适用性与研究边界','',
            '科学用途容差仍未建立。可判断指定支持集上是否严格保持标签，并量化条件下的差异和重复分布；不能自动将检测通过、误差小或标签改变升级为科学可用／不可用。完整事件统计排除宿主边界截断关联分量；实际生态后果未评价。',
            '', '本轮没有新增周水印嵌入、训练模型、攻击／裁剪实验、跨领域数据或ENSO／MHW预报。三种代表之外的方法保留首份报告的身份；诊断扰动不计新baseline。相同宿主、冻结消息生成分布和既有参数的验证，不支持跨宿主总体可靠性。',
            '', '文献核查表明，下游效用评价和科学事件敏感性已有相关研究。本轮证据用于细化水印的具体使用条件，不以案例数量宣称新颖性。后续应依据用途要求和本轮失败／区间，选择需要扩展的配置、宿主及检测试验。',
            '', '## 复算','',
            '运行命令见[冻结协议](../../../docs/RP1_Targeted_Validation_Protocol_v2.0.md)。新目录依次运行initialize、daily_controls、repetitions、reconstruction、report；神经推理要求CUDA。verify只检查哈希。',
            '', '每阶段执行状态、脚本摘要和产物哈希在[execution目录](../execution)，输入来源在[provenance.json](../provenance.json)。关键规则的测试独立于正式宿主；数值结果和旧资产不覆盖。','']
        (folder/'report.md').write_text('\n'.join(lines))
        dump(folder/'coverage.json',dict(new_daily_embeddings=sum(int(r['repeats']) for r in rep),methods=len(rep),daily_control_arms=len(daily),reconstruction_rows=len(recon),reconstruction_pairs=sum(s['pairs'] for s in reconstruction_summary),new_weekly_embeddings=0,new_training=False,scientific_tolerance=None))
        dump(self.out/'status.json',dict(status='COMPLETE',completed_utc=utc(),protocol_sha256=sha(CONFIG),report='report/report.md',new_daily_embeddings=90,neural_CPU_fallback=False))

    def verify(self):
        self.check_sources();core.require_equal(sha(CONFIG),sha(self.out/'protocol.json'),'protocol')
        checked=0
        for stage in ['daily_controls','repetitions','reconstruction','report']:
            rec=read(self.out/'execution'/f'{stage}.json');core.require_equal(rec['status'],'COMPLETE',stage)
            for rel,h in rec['output_sha256'].items():core.require_equal(sha(self.out/rel),h,rel);checked+=1
        core.require_equal(read(self.out/'status.json')['status'],'COMPLETE','run status')
        print('PASS frozen sources and',checked,'output hashes; no numerical recomputation',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--stage',required=True,choices=['initialize','daily_controls','repetitions','reconstruction','report','verify'])
    parser.add_argument('--device',default='cuda:1')
    args=parser.parse_args();Run(args.output,args.device).execute(args.stage)


if __name__=='__main__':main()
