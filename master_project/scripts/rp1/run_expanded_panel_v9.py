#!/usr/bin/env python3
"""Fresh, common-condition pilot panel. Existing data/results are read-only.

Stages: initialize, embed-daily, embed-weekly, reconstruct, report, verify.
Three embedding/message repetitions are a pilot, not a stability certificate.
"""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from scipy.stats import beta
import panel_adapters_v9 as adapter
import run_core_evaluation_v1 as core
import daily_mhw_dhw_v1 as science
import run_reconstruction_validation_v5 as recon
from watermark.benchmark_contract.keys import read_hex_root

ROOT = core.ROOT
OUT = ROOT/'results/rp1_expanded_panel_v9'
CFG = ROOT/'configs/rp1/expanded_panel_v9/protocol.json'
read,dump,sha,write_csv = core.read,core.dump,core.sha,core.write_csv


def now(): return datetime.now(timezone.utc).isoformat()
def arrhash(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def derive(root,branch,domain,i):
    return hmac.new(root,f'RP1-expanded-panel-v9/{branch}/{domain}/{i}'.encode(),hashlib.sha256).digest()


def points():
    return [
      dict(id='ak',method='AK',gamma=10001,information_bits=0),
      dict(id='hgw',method='HGW-OISST-adapted',profile='A',information_bits=64),
      dict(id='st16',method='ST-Mark',delta=.04,information_bits=16),
      dict(id='st216',method='ST-Mark',delta=.04,information_bits=216,role='native message length capacity check'),
      dict(id='qim',method='QIM',strength=.012,information_bits=64),
      dict(id='tabular',method='TabularMark',p=.02,nw=300,k=2,information_bits=0),
      dict(id='rcv',method='RCV-adapted',group_days=13,n_pairs=400,information_bits=64),
      dict(id='wgtd',method='WGTD-float-adapted',m=20,information_bits=0),
      dict(id='shehab',method='Shehab-sparse-adapted',bound_C=.1,n_selected=8192,information_bits=16),
      dict(id='b2',method='B2Mark-numeric-presence-adapted',k=10000,g=10,bounds=[-3.,45.],information_bits=0),
      dict(id='pkf',method='PKF-adapted',amplitude=.03,width=.05,information_bits=0),
      dict(id='scpw',method='SCPW-OISST-adapted',residual_fraction=.03,information_bits=48),
      dict(id='gahsw',method='GAHSW-OISST-adapted',information_bits=64),
      dict(id='farfoura',method='Farfoura-PEE-OISST-adapted',gamma=101,information_bits=48),
      dict(id='tabdrw_low',method='TAB-DRW-numeric-adapted',fraction=.1,attenuation=.1,information_bits=0),
      dict(id='tabdrw_high',method='TAB-DRW-numeric-adapted',fraction=.3,attenuation=.1,information_bits=0),
      dict(id='sdhsw16',method='SDHSW-OISST-adapted',groups=16,frequency=2,information_bits=64),
      dict(id='sdhsw48',method='SDHSW-OISST-adapted',groups=48,frequency=2,information_bits=64),
    ]


def initialize():
    if OUT.exists() or CFG.exists(): raise FileExistsError('Fresh batch required')
    sources = [Path(__file__),Path(adapter.__file__),ROOT/'src/watermark/literature_v9.py',
       core.REF/'dates.npy',core.REF/'original_packed.npy',core.REF/'coordinates.npz',
       core.REF/'extraction.json',core.REF/'mhw_climatology.npz',core.REF/'dhw_climatology.npz',
       core.V9/'err_packed.npy',core.V9/'weekly/sigma_C.npy',
       core.POD/'evaluation_reference.npz',core.POD/'representation.npz',
       core.POD/'reconstruction_model.npz',core.POD/'missing_masks.npz',
       ROOT/'keys/watermark_v1.key',ROOT/'configs/rp1/core_evaluation_v1/methods.json']
    sources += list((core.LSTM/'original').glob('*.npy'))
    sources += list((core.LSTM/'paired_original/seed_0').glob('*'))
    sources += [ROOT/'results/rp1_reconstruction_validation_v5/runtime/hgw_hash.so',
                ROOT/'results/rp1_three_adapted_v4/adapted_hash_v4.so',
                ROOT/'SciWaterBench/baselines_v07/native.so']
    sources += list((ROOT/'SciWaterBench/results/baseline_phase1/source').glob('*.py'))
    for mod in list(sys.modules.values()):
        path = getattr(mod,'__file__',None)
        if path and Path(path).is_file() and Path(path).resolve().is_relative_to(ROOT) and '.venv' not in str(path): sources.append(Path(path).resolve())
    cfg = dict(id='rp1_expanded_panel_v9',created_utc=now(),points=points(),methods=15,
        repeats=3,calibration_original_keys=20,null_families_r0=20,
        design='Exploratory fixed-host pilot; all 15 methods; no scientific-result-based exclusion or parameter selection in this batch',
        daily=dict(embedding_year=2020,context=['2019-01-01','2021-12-31'],score_year=2020,
                   resolution=.25,source='OISST v2.1 daily, four native-grid boxes, 932 cells'),
        weekly=dict(block_indices=[1565,1617],context_indices=[1253,1617],
                    source='OI.v2 weekly 1 degree, 44219 ocean cells; dates 2019-12-29 to 2020-12-20',
                    reconstruction=['LSTM fixed seed0 CUDA','POD random_20pct_seed11','POD random_20pct_seed23','POD block_nino34']),
        comparison='Within product/host/model/support. Presence vs message, payload lengths, Original access, side bytes and realized perturbation remain separate. No global score or forced equal payload.',
        parameters='One source-derived historical representative per old method; ST 16/216 lengths; two fixed settings for each new method; not claimed optimal or matched-distortion.',
        calibration='Presence threshold nextafter(max score on 20 separate Original-key draws,+inf), with AK z>=3.719016, TabularMark z>=4; fixed before fresh embeddings. Exact-message verification for message methods.',
        validation='All repeats have correct-key Original and marked, independent paired wrong key/reference, wrong single-bit claim for message. r0 additionally 20 disjoint wrong-key/reference families on Original and marked. Within-family any acceptance. Side information fixed to that candidate.',
        uncertainty='3 repeats: report counts and ranges, zero failures gives one-sided 95% upper 0.6316. 20 r0 null families: upper 0.1391 if zero. Conditional on fixed host and implementation; no population/FPR certification.',
        messages='HMAC domain-separated per branch/repeat, shared prefix across methods; 64-bit base, 16/48/216 where registered; repeat != new host. ST has public anchors, no secret-key ownership claim.',
        requirements='MHW membership/event timing/category and DHW >=4/8 preservation are strict RESULT scenarios, not baseline paper reproduction or universal operational safety. Reconstruction output RMS and error delta reported with hypothetical tolerance curves. Actual operational tolerance unprovided.',
        serialization='Native int16 after nearest ties-to-even; no evaluator clipping. Saved delta+immutable Original with full array hashes and unchanged coordinate/time identity.',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources)) if p.is_file()},
        RP2=False,baseline_exact_paper_replication_required=False)
    dump(CFG,cfg);dump(OUT/'protocol.json',cfg)
    dump(OUT/'status.json',dict(status='INITIALIZED',created_utc=now()))
    print('Initialized 15 methods, 18 configurations, 3 repeats, 2 hosts',flush=True)


def check_sources():
    cfg=read(CFG)
    if sha(CFG)!=sha(OUT/'protocol.json'): raise ValueError('Protocol differs')
    for path,h in cfg['source_sha256'].items():
        if sha(ROOT/path)!=h: raise ValueError('Changed frozen source: '+path)
    return cfg


def load_state(branch):
    cfg=read(CFG); root=read_hex_root(ROOT/'keys/watermark_v1.key')
    if branch=='daily':
        dates=np.load(core.REF/'dates.npy'); allq=np.load(core.REF/'original_packed.npy')
        keep=(dates>=np.datetime64('2019-01-01')) & (dates<=np.datetime64('2021-12-31'))
        d=dates[keep]; q=allq[keep]; ev=(d>=np.datetime64('2020-01-01'))&(d<=np.datetime64('2020-12-31'))
        coords=dict(np.load(core.REF/'coordinates.npz'));scale=read(core.REF/'extraction.json')['scale_factor']
        err=np.load(core.V9/'err_packed.npy'); oldd=dates[dates>=np.datetime64('2013-01-01')]
        err=err[(oldd>=np.datetime64('2020-01-01')) & (oldd<=np.datetime64('2020-12-31'))].T
        c=dict(coords,nlon=1440,nlat=720,resolution=.25,time_ids=(d[ev]-np.datetime64('1982-01-01')).astype(int),context='expanded-panel-v9/daily/2020')
        cl=dict(np.load(core.REF/'mhw_climatology.npz'));mmm=np.load(core.REF/'dhw_climatology.npz')['mmm']
        x=q.astype(float)*scale; om,oc,oe=science.mhw_events(d,x,cl['seasonal'],cl['threshold']);_,od,ol,ol7=science.dhw_metrics(x,mmm)
        return dict(cfg=cfg,root=root,branch=branch,q=np.ascontiguousarray(q[ev].T),scale=scale,c=c,
                    dates=d,ev=ev,full=x,cl=cl,mmm=mmm,err=err,original_science=(om,oc,oe,od,ol,ol7))
    ref=dict(np.load(core.POD/'evaluation_reference.npz'));q=np.rint(ref['original_SST_C'][-52:].T/.01).astype(np.int16)
    lat,lon=ref['coordinates'].T
    c=dict(indices=ref['ocean_flat_indices'],lat=lat,lon=lon,region_id=np.zeros(len(lat),np.int8),
           nlon=360,nlat=180,resolution=1.,time_ids=ref['target_indices'][-52:],context='expanded-panel-v9/weekly/1565-1617')
    sigma=np.load(core.V9/'weekly/sigma_C.npy',mmap_mode='r')[-52:].T
    return dict(cfg=cfg,root=root,branch=branch,q=np.ascontiguousarray(q),scale=.01,c=c,ref=ref,sigma=sigma)


def init_worker(branch):
    global STATE
    STATE=load_state(branch)


def save_candidate(folder,q,z):
    ix=np.flatnonzero(z.ravel()!=q.ravel()).astype(np.uint32)
    delta=z.ravel()[ix].astype(np.int32)-q.ravel()[ix].astype(np.int32)
    np.savez_compressed(folder/'candidate.npz',indices=ix,delta=delta,shape=q.shape,
                        original_sha256=arrhash(q),marked_sha256=arrhash(z))
    return load_candidate(folder,q)


def load_candidate(folder,q):
    with np.load(folder/'candidate.npz') as a:
        assert tuple(a['shape'])==q.shape and str(a['original_sha256'])==arrhash(q)
        ix=a['indices'];assert np.all(np.diff(ix.astype(np.int64))>0)
        z=q.astype(np.int64).ravel();z[ix]+=a['delta'];z=z.reshape(q.shape)
        assert z.min()>-32768 and z.max()<32767
        z=z.astype(np.int16);assert arrhash(z)==str(a['marked_sha256'])
    return z


def evaluate(decoded,claim,p,threshold):
    if p['method'] in adapter.PRESENCE:
        return dict(score=float(decoded['score']),accepted=bool(decoded.get('native',True) and decoded['score']>=threshold),BER=None)
    a=np.array([-1 if v is None else v for v in decoded['bits']],int)
    b=np.unpackbits(np.frombuffer(claim,np.uint8))[:p['information_bits']]
    ber=float(np.mean(a!=b)) if len(a)==len(b) else 1.
    return dict(score=1-ber,BER=ber,erasures=int(np.sum(a<0)),accepted=bool(ber==0 and decoded.get('crc',True)))


def calibrate(p,s):
    path=OUT/s['branch']/p['id']/'calibration.json'
    if path.exists(): return read(path)
    if p['method'] not in adapter.PRESENCE:
        out=dict(threshold=1.,kind='exact known message; no score calibration',rows=[])
    else:
        x=s['q'].astype(float)*s['scale']
        det=adapter.Detector(p,s['c'],s['scale'],{}, {},x if p['method']=='TabularMark' else None)
        rr=[]
        for i in range(s['cfg']['calibration_original_keys']):
            k=derive(s['root'],s['branch'],'calibration',i)
            d=det.decode(x,k,label='Original');rr.append(dict(family=i,score=float(d['score']),key_sha256=hashlib.sha256(k).hexdigest()))
        floor={'AK':3.719016,'TabularMark':4.}.get(p['method'],-1e100)
        out=dict(threshold=float(max(floor,np.nextafter(max(r['score'] for r in rr),np.inf))),kind='separate Original-key calibration',rows=rr)
    dump(path,out);return out


def science_score(s,z,folder):
    x=s['full'];y=x.copy();y[s['ev']]=z.T*s['scale']
    om,oc,oe,od,ol,ol7=s['original_science'];d=s['dates'];ev=s['ev'];trop=abs(s['c']['lat'])<=30
    nm,nc,ne=science.mhw_events(d,y,s['cl']['seasonal'],s['cl']['threshold']);_,nd,nl,nl7=science.dhw_metrics(y,s['mmm'])
    aa,bb,_,_=core.old.complete_catalogs(oe,ne)
    cat,pairs,lost,new=science.compare_catalog(aa,bb,'2020-01-01','2020-12-31')
    excluded_o=sum(e['start']<='2020-12-31' and e['end']>='2020-01-01' for e in oe)-sum(e['start']<='2020-12-31' and e['end']>='2020-01-01' for e in aa)
    excluded_n=sum(e['start']<='2020-12-31' and e['end']>='2020-01-01' for e in ne)-sum(e['start']<='2020-12-31' and e['end']>='2020-01-01' for e in bb)
    dh=nd[ev][:,trop]-od[ev][:,trop]
    r=dict(MHW_changes=int(np.count_nonzero(nm[ev]!=om[ev])),MHW_values=int(nm[ev].size),
       MHW_category_changes=int(np.count_nonzero(nc[ev]!=oc[ev])),MHW_context_changes=int(np.count_nonzero(nm[~ev]!=om[~ev])),
       MHW_excluded_original=excluded_o,MHW_excluded_candidate=excluded_n,
       DHW_level_changes=int(np.count_nonzero(nl[ev][:,trop]!=ol[ev][:,trop])),
       DHW_max_C_weeks=float(abs(dh).max()),DHW_MAE_C_weeks=float(abs(dh).mean()),
       DHW_values=int(dh.size),**{'MHW_'+k:v for k,v in cat.items()})
    arrays={}
    for threshold in (4,8):
        a,b=od[ev][:,trop]>=threshold,nd[ev][:,trop]>=threshold
        r[f'DHW_ge{threshold}_changes']=int(np.count_nonzero(a!=b))
        r[f'DHW_ge{threshold}_context_changes']=int(np.count_nonzero((od[~ev][:,trop]>=threshold)!=(nd[~ev][:,trop]>=threshold)))
    for name,a,b,valid in [('MHW',om,nm,ev[:,None]),('DHW4',od>=4,nd>=4,ev[:,None]&trop),('DHW8',od>=8,nd>=8,ev[:,None]&trop)]:
        ti,ci=np.where((a!=b)&valid);arrays.update({name+'_time':ti,name+'_cell':ci,name+'_original':a[ti,ci],name+'_candidate':b[ti,ci]})
    np.savez_compressed(folder/'scientific_changes.npz',**arrays)
    dump(folder/'events.json',dict(summary=cat,excluded_original=excluded_o,excluded_candidate=excluded_n,pairs=pairs,lost=lost,new=new))
    return r


def one_configuration(p):
    s=STATE; x=s['q'].astype(float)*s['scale'];base=OUT/s['branch']/p['id'];base.mkdir(parents=True,exist_ok=True)
    calibration=calibrate(p,s); threshold=calibration['threshold'];results=[]
    for i in range(s['cfg']['repeats']):
        folder=base/f'r{i:03d}'
        if (folder/'metrics.json').exists():
            results.append(read(folder/'metrics.json'));continue
        folder.mkdir(exist_ok=True);started=time.monotonic()
        k=derive(s['root'],s['branch'],'embedding',i)
        payload=derive(s['root'],s['branch'],'message',i)[:max(8,(p['information_bits']+7)//8)]
        try:
            floating,side,aux,diag=adapter.embed(x,k,payload,p,s['c'],s['scale'])
            if not np.isfinite(floating).all(): raise ValueError('Nonfinite candidate')
            q=np.rint(floating/s['scale']).astype(np.int64)
            if q.min()<=-32768 or q.max()>=32767: raise ValueError('Native int16 overflow; no clipping')
            z=save_candidate(folder,s['q'],q.astype(np.int16));y=z.astype(float)*s['scale']
            dump(folder/'side.json',side);np.savez_compressed(folder/'aux.npz',**aux)
            # Verify using side information read back from disk, including integer keys.
            side=read(folder/'side.json');aux=dict(np.load(folder/'aux.npz'))
            det=adapter.Detector(p,s['c'],s['scale'],side,aux,x if p['method']=='TabularMark' else None)
            draws=[]
            decoded=det.decode(y,k,label='marked')
            draws.append(dict(stage='positive',host='marked',**evaluate(decoded,payload,p,threshold)))
            draws.append(dict(stage='correct',host='Original',**evaluate(det.decode(x,k,label='Original'),payload,p,threshold)))
            if p['information_bits']:
                wrong=bytes([payload[0]^128])+payload[1:]
                draws.append(dict(stage='wrong_claim_single_bit',host='marked',**evaluate(decoded,wrong,p,threshold)))
            count=s['cfg']['null_families_r0'] if i==0 else 1
            null=[]
            for j in range(count):
                nk=derive(s['root'],s['branch'],f'null/{i}',j)
                family=[]
                for label,a in [('Original',x),('marked',y)]:
                    v=evaluate(det.decode(a,nk,label=label,wrong_reference=True),payload,p,threshold)
                    family.append(v['accepted']);draws.append(dict(stage='wrong_reference' if p['method']=='ST-Mark' else 'wrong_key',host=label,family=j,**v))
                null.append(any(family))
            restored=adapter.restoration(y,k,p,s['c'],s['scale'],side,aux)
            restoration=None if restored is None else bool(np.array_equal(restored,s['q']))
            delta=(z.astype(np.int64)-s['q'].astype(np.int64))*s['scale'];changed=z!=s['q']
            invalid=int(np.count_nonzero((z < (-300 if s['branch']=='daily' else -500)) | (z > (4500 if s['branch']=='daily' else 4000))))
            if s['branch']=='daily':
                tick=z.astype(np.int64)-s['q'].astype(np.int64)
                missing=int(np.count_nonzero(changed&(s['err']<0)))
                violations=int(np.count_nonzero(changed&(s['err']>=0)&(abs(tick)>=s['err'])))
            else:
                missing=int(np.count_nonzero(changed&~np.isfinite(s['sigma'])))
                violations=int(np.count_nonzero(changed&np.isfinite(s['sigma'])&(abs(delta)>=s['sigma'])))
            constraints=not(invalid or missing or violations)
            row=dict(point=p['id'],method=p['method'],branch=s['branch'],repeat=i,status='computed',
                information_bits=p['information_bits'],coded_bits=240 if p['method']=='QIM' else p['information_bits'],
                Original_required=p['method']=='TabularMark',secret_key=p['method']!='ST-Mark',
                side_bytes=(folder/'side.json').stat().st_size+(folder/'aux.npz').stat().st_size,
                detected=draws[0]['accepted'],BER=draws[0]['BER'],correct_Original_accept=draws[1]['accepted'],
                null_accepted=sum(null),null_families=len(null),null_upper95=1. if all(null) else float(beta.ppf(.95,sum(null)+1,len(null)-sum(null))),
                input_constraints_met=constraints,invalid_range=invalid,missing_uncertainty_modified=missing,uncertainty_violations=violations,
                input_RMS_C=float(np.sqrt(np.mean(delta*delta))),input_max_C=float(abs(delta).max()),modified_values=int(changed.sum()),
                modified_fraction=float(changed.mean()),restoration_exact=restoration,
                observed_gate=bool(constraints and draws[0]['accepted'] and not draws[1]['accepted'] and not any(null)),
                actual_use_status='not_evaluated_no_sourced_operational_requirement')
            if s['branch']=='daily':row.update(science_score(s,z,folder))
            dump(folder/'detection.json',draws)
            dump(folder/'metadata.json',dict(parameters=p,context=s['c']['context'],key_sha256=hashlib.sha256(k).hexdigest(),
                message_hex=payload.hex() if p['information_bits'] else None,diagnostics=diag,
                packed_sha256=arrhash(z),candidate_file_sha256=sha(folder/'candidate.npz'),side_sha256=sha(folder/'side.json'),aux_sha256=sha(folder/'aux.npz'),
                coordinates_sha256=arrhash(s['c']['indices']),time_sha256=arrhash(s['c']['time_ids']),runtime_s=time.monotonic()-started))
        except Exception as exc:
            row=dict(point=p['id'],method=p['method'],branch=s['branch'],repeat=i,status='runtime_failed',reason=str(exc),traceback=traceback.format_exc())
        dump(folder/'metrics.json',row);results.append(row)
        print(s['branch'],p['id'],i,row['status'],row.get('detected'),round(time.monotonic()-started,2),flush=True)
    return results


def run_embeddings(branch,workers):
    cfg=check_sources();out=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(branch,)) as pool:
        futures=[pool.submit(one_configuration,p) for p in cfg['points']]
        for f in as_completed(futures):out.extend(f.result())
    write_csv(OUT/branch/'metrics.csv',sorted(out,key=lambda r:(r['point'],r['repeat'])))
    check_sources()


def metrics(pred,original,truth,support,weights,coords):
    ix=np.flatnonzero(support);w=weights[ix]/weights[ix].sum()
    d=pred[:,ix]-original[:,ix];e=pred[:,ix]-truth[:,ix];o=original[:,ix]-truth[:,ix]
    rms=lambda a:float(np.sqrt(np.mean(a*a@w)))
    r=dict(original_RMSE_C=rms(o),candidate_RMSE_C=rms(e),task_RMSE_change_C=rms(e)-rms(o),output_RMS_C=rms(d),output_max_C=float(abs(d).max()),scored_cells=len(ix))
    for quant in (.5,.9,.99):r[f'output_abs_q{int(quant*100)}_C']=float(np.quantile(abs(d),quant))
    regions={};lat,lon=coords.T
    for name,mask in dict(nino34=(abs(lat)<=5)&(lon>=190)&(lon<=240),tna=(lat>=5)&(lat<=25)&(lon>=305)&(lon<=345),wtio=(abs(lat)<=10)&(lon>=50)&(lon<=70)).items():
        jj=np.flatnonzero(mask&support)
        if not len(jj):continue
        ww=weights[jj]/weights[jj].sum();diff=pred[:,jj]-original[:,jj]
        a=pred[:,jj]-truth[:,jj];b=original[:,jj]-truth[:,jj]
        regions[name]=dict(output_RMS_C=float(np.sqrt(np.mean(diff*diff@ww))),output_max_C=float(abs(diff).max()),task_RMSE_change_C=float(np.sqrt(np.mean(a*a@ww))-np.sqrt(np.mean(b*b@ww))))
    return r,regions


def reconstruct(device):
    check_sources();s=load_state('weekly');ref=s['ref'];full=ref['original_SST_C'];truth=full[-52:]
    records=[read(p) for p in sorted((OUT/'weekly').glob('*/r*/metrics.json'))]
    records=[r for r in records if r['status']=='computed']
    def marked(r):return load_candidate(OUT/'weekly'/r['point']/f'r{r["repeat"]:03d}',s['q']).T*.01
    rep=dict(np.load(core.POD/'representation.npz'));model=dict(np.load(core.POD/'reconstruction_model.npz'));masks=dict(np.load(core.POD/'missing_masks.npz'))
    rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank];weights=rep['weights'];basis=(u/np.sqrt(weights)[:,None]).T
    clim=rep['climatology_C'][ref['iso_weeks'][-52:]-1]
    allrows=[];audits=[]
    def persist(r,condition,pred,original,support,weights,coefficients,observed):
        folder=OUT/'reconstruction'/condition;folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{r["point"]}_r{r["repeat"]:03d}'
        met,regions=metrics(pred,original,truth,support,weights,ref['coordinates'])
        row=dict(point=r['point'],method=r['method'],repeat=r['repeat'],condition=condition,detected=r['detected'],observed_gate=r['observed_gate'],observed_modified_values=int(np.count_nonzero(observed)),**met)
        np.savez_compressed(path.with_suffix('.npz'),**coefficients)
        dump(path.with_suffix('.json'),dict(metrics=row,regions=regions,coefficients_sha256=sha(path.with_suffix('.npz'))));allrows.append(row)
    for maskname in ('random_20pct_seed11','random_20pct_seed23','block_nino34'):
        hidden=masks[maskname];obs=np.flatnonzero(~hidden);uo=u[obs];g=uo.T@uo
        matrix=g+float(model['relative_penalty'])*np.trace(g)/rank*np.eye(rank)
        def infer(v):
            coef=np.linalg.solve(matrix,((v-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
            return coef@basis+clim,coef
        original,oc=infer(truth[:,obs]);identity,_=infer(truth[:,obs].copy());np.testing.assert_array_equal(original,identity)
        old=np.load(core.POD/f'reconstruction_{maskname}_predictions.npz')['hidden_predicted_SST_C'][-52:]
        np.testing.assert_allclose(original[:,hidden],old,atol=1e-9,rtol=0)
        audits.append(dict(condition='pod_'+maskname,identity_exact=True,legacy_max_abs=float(abs(original[:,hidden]-old).max())))
        for r in records:
            y=marked(r);pred,coef=infer(y[:,obs]);persist(r,'pod_'+maskname,pred,original,hidden,weights,dict(coefficients=coef),y[:,obs]-truth[:,obs])
        print('POD complete',maskname,len(records),flush=True)
    import torch
    import evaluate_independent_sdeim_v1 as legacy
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory; no CPU neural fallback')
    torch.cuda.set_device(torch.device(device));torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ar={n:np.load(core.LSTM/'original'/f'{n}.npy',mmap_mode='r') for n in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z','eval_anomalies']}
    np.testing.assert_array_equal(ref['ocean_flat_indices'],ar['ocean_indices']);np.testing.assert_array_equal(full.T-ar['train_mean'][:,None],ar['eval_anomalies'])
    tensor=lambda a:torch.as_tensor(np.array(a),dtype=torch.float64,device=device)
    phi,bplus,z=[tensor(ar[n]) for n in ['Phi_300','B_pseudoinverse','Z']];mean=tensor(ar['train_mean'])[:,None]
    sensors=np.array(ar['cpqr_sensor_indices'],int);burn=tensor(ar['train_anomalies'][sensors,-50:]);inputs0=tensor(full[:,sensors].T)-mean[sensors]
    statepath=core.LSTM/'paired_original/seed_0';state=torch.load(statepath/'trained_lstm.pt',map_location=device,weights_only=True)
    with torch.device(device):net=legacy.KernelLSTM(int(state['input_size']),int(state['hidden_size']),int(state['output_size']))
    net.load_state_dict(state['model_state_dict']);net.eval()
    im,ist,tm,tst=[tensor(np.load(statepath/f'{n}.npy'))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
    def infer_lstm(inputs):
        seq=torch.cat([(burn-im)/ist,(inputs-im)/ist],1).T[None].float();assert seq.is_cuda
        pred,_=net(seq);xi=pred[0,50:].T.double()*tst+tm;coef=bplus@inputs+z@xi
        return (phi@coef+mean).T.cpu().numpy(),coef.cpu().numpy()
    original_full,oc=infer_lstm(inputs0);identity,_=infer_lstm(inputs0.clone());np.testing.assert_array_equal(original_full,identity)
    old=float(next(r['original_RMSE_C'] for r in core.rows(ROOT/'results/rp1_gpu_completion_v7/lstm/metrics.csv') if int(r['seed'])==0))
    current=float(np.sqrt(np.mean((original_full-full)**2)));assert abs(current-old)<1e-5
    audits.append(dict(condition='lstm_seed0',identity_exact=True,CUDA=True,legacy_RMSE_difference=abs(current-old),device=torch.cuda.get_device_name()))
    for r in records:
        y=marked(r);inputs=inputs0.clone();inputs[:,-52:]=tensor(y[:,sensors].T)-mean[sensors]
        pred,coef=infer_lstm(inputs)
        persist(r,'lstm_seed0',pred[-52:],original_full[-52:],np.ones(truth.shape[1],bool),np.ones(truth.shape[1]),dict(coefficients=coef[:,-52:]),y[:,sensors]-truth[:,sensors])
    write_csv(OUT/'reconstruction/metrics.csv',allrows);dump(OUT/'reconstruction/audit.json',audits)
    check_sources();print('Reconstruction complete',len(allrows),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','embed-daily','embed-weekly','reconstruct']);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    if a.stage=='initialize':return initialize()
    rec=OUT/'execution'/f'{a.stage}.json';dump(rec,dict(status='RUNNING',started_utc=now(),pid=os.getpid()))
    try:
        if a.stage.startswith('embed-'):run_embeddings(a.stage.split('-')[1],a.workers)
        else:reconstruct(a.device)
        dump(rec,dict(status='COMPLETE',finished_utc=now()))
    except Exception:
        dump(rec,dict(status='FAILED',failed_utc=now(),traceback=traceback.format_exc()));raise


if __name__=='__main__': main()
