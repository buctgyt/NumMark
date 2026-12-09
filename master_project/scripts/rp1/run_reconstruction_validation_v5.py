#!/usr/bin/env python3
"""Fresh source-bound weekly embeddings and frozen reconstruction validation.

No legacy outputs are modified. CUDA is mandatory for the neural branch.
Stages have resumable per-embedding/per-condition records; failures are retained.
"""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,hmac,json,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'SciWaterBench'),str(ROOT/'scripts/rp1')]
import numpy as np
from scipy.stats import beta
import run_core_evaluation_v1 as core
from baselines_v07.methods import AK
import reconstruction_adapters_v5 as adapter
import three_adapted_methods_v4 as ga
import calibrate_detection_v3 as cal
from watermark.benchmark_contract.keys import read_hex_root
OUT=ROOT/'results/rp1_reconstruction_validation_v5'
CFG=ROOT/'configs/rp1/reconstruction_validation_v5/protocol.json'
POD=core.POD;LSTM=core.LSTM
sha,read,dump,rows,write_csv=core.sha,core.read,core.dump,core.rows,core.write_csv

def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def derive(tag):return hmac.new(read_hex_root(ROOT/'keys/watermark_v1.key'),('RP1/reconstruction-validation-v5/'+tag).encode(),hashlib.sha256).digest()
def stamp():return datetime.now(timezone.utc).isoformat()
def interval(k,n):return dict(failures=k,trials=n,lower95=0. if k==0 else float(beta.ppf(.05,k,n-k+1)),upper95=1. if k==n else float(beta.ppf(.95,k+1,n-k)))
def reference():return dict(np.load(POD/'evaluation_reference.npz'))
def point(pid):return next(p for p in read(CFG)['points'] if p['id']==pid)
def prefix(pid,i):return OUT/'embeddings'/pid/f'r{i:03d}'

def constraints(q,y,sigma):
    delta=(y.astype(np.int64)-q.astype(np.int64))*.01;changed=y!=q
    unknown=int(np.sum(changed&~np.isfinite(sigma)))
    violated=int(np.sum(changed&np.isfinite(sigma)&(abs(delta)>=sigma)))
    invalid=int(np.sum((y < -500)|(y > 4000)))
    return dict(input_constraints_met=not(unknown or violated or invalid),unknown_sigma_modified=unknown,sigma_violations=violated,invalid_range=invalid,input_RMS_C=float(np.sqrt(np.mean(delta**2))),input_max_C=float(abs(delta).max()),changed_values=int(changed.sum()))

def save_delta(path,q,y):
    idx=np.flatnonzero(y.ravel()!=q.ravel()).astype(np.uint32)
    delta=(y.ravel()[idx].astype(np.int32)-q.ravel()[idx].astype(np.int32)).astype(np.int16)
    np.savez_compressed(path,indices=idx,delta=delta,shape=np.array(q.shape),original_sha256=array_sha(q),marked_sha256=array_sha(y))
    np.testing.assert_array_equal(load_delta(path,q),y)

def load_delta(path,q):
    with np.load(path) as z:
        assert tuple(z['shape'])==q.shape and str(z['original_sha256'])==array_sha(q)
        ix=z['indices'];assert np.all(np.diff(ix.astype(np.int64))>0)
        result=q.astype(np.int32).ravel();result[ix]+=z['delta'];assert result.min()>=-32768 and result.max()<=32767
        result=result.reshape(q.shape).astype(np.int16)
        assert array_sha(result)==str(z['marked_sha256'])
    return result

def akcfg(idx,start):return dict(lat_index=idx//360,lon_index=idx%360,time_start=start,gamma=10001,xi=1,alpha=.0001)
def pk_for(idx,start):return (idx[:,None]+np.arange(start,start+52)[None,:]*64800).ravel()

def decode(pid,q,key,idx,start,side,aux,payload):
    if pid=='p016':
        r=AK().detect(np.ascontiguousarray(q),key,akcfg(idx,start))
        return dict(accepted=r['native_accept'],score=r.get('match_fraction'),p=r.get('native_p'),carriers=r['n'],message_exact=None)
    if pid=='p031':
        g=adapter.groups(pk_for(idx,start),key,64);r=cal.hgw_decode(q.ravel(),side,g)
        bits=np.array([-1 if x is None else x for x in r['bits']]);votes=sum(sum(v) for v in r['votes'].values())
    else:
        r=ga.gahsw_detect(q.astype(float)*.01,key,side,aux);bits=np.array(r['bits']);votes=r['minimum_votes']
    truth=np.unpackbits(np.frombuffer(payload,np.uint8));score=float(np.mean(bits==truth));exact=bool(np.array_equal(bits,truth))
    return dict(accepted=bool(exact and score>=point(pid)['threshold']),score=score,BER=1-score,message_exact=exact,missing_bits=int(np.sum(bits<0)),votes=votes)

def make_block(pid,q,key,payload,idx,start):
    if pid=='p016':
        y,diag=AK().embed_prepared(q,AK().prepare(q,key,akcfg(idx,start)),akcfg(idx,start));return y,{}, {},diag
    if pid=='p031':
        y,side,diag=adapter.hgw.embed(q.ravel(),pk_for(idx,start),payload,key,profile='B')
        restored=adapter.hgw.restore(y,pk_for(idx,start),side,key)
        np.testing.assert_array_equal(restored,q.ravel())
        return y.reshape(q.shape).astype(np.int16),side,{},dict(diag,restore_exact=True)
    y,side,aux,diag=adapter.gahsw_embed(q.astype(float)*.01,key,payload,.01,f'weekly/{start}/{q.shape}')
    np.testing.assert_array_equal(ga.gahsw_restore(y,key,side,aux),q.astype(float)*.01)
    return np.rint(y/.01).astype(np.int16),side,aux,dict(diag,restore_exact=True)

def embed_one(arg,replay=False):
    pid,i=arg;p=prefix(pid,i);record=p.with_suffix('.json')
    if record.exists() and not replay:
        r=read(record)
        for f,h in r['files'].items():assert sha(ROOT/f)==h
        return r
    ref=reference();q=np.rint(ref['original_SST_C']/.01).astype(np.int16);idx=ref['ocean_flat_indices']
    sigma=np.load(core.V9/'weekly/sigma_C.npy');y=q.copy();checks=[];blocks=[];files={}
    payload=derive(f'message/{i:03d}')[:8];p.parent.mkdir(parents=True,exist_ok=True)
    for j,start in enumerate(range(1253,1617,52)):
        key=derive(f'embedding/{pid}/{i:03d}/{start}');wrong=derive(f'paired_wrong/{pid}/{i:03d}/{start}')
        x=np.ascontiguousarray(q[j*52:(j+1)*52].T)
        marked,side,aux,diag=make_block(pid,x,key,payload,idx,start)
        ap=p.parent/f'{p.name}_b{j}_aux.npz'
        if replay:
            old=read(record)['blocks'][j];assert side==old['side'] and diag==old['diagnostics']
            with np.load(ap) as a:
                for name in aux:np.testing.assert_array_equal(a[name],aux[name])
        else:np.savez_compressed(ap,**aux)
        aux=dict(np.load(ap));files[str(ap.relative_to(ROOT))]=sha(ap)
        # Canonical packed-array roundtrip, then detector on saved representation below.
        y[j*52:(j+1)*52]=marked.T
        for stage,arr,k in [('positive',marked,key),('Original',x,key),('wrong_marked',marked,wrong),('wrong_Original',x,wrong)]:
            checks.append(dict(block=start,stage=stage,**decode(pid,arr,k,idx,start,side,aux,payload)))
        blocks.append(dict(start=start,side=side,diagnostics=diag,key_sha256=hashlib.sha256(key).hexdigest(),wrong_key_sha256=hashlib.sha256(wrong).hexdigest(),aux_path=str(ap.relative_to(ROOT)),aux_bytes=ap.stat().st_size,side_bytes=len(json.dumps(side,sort_keys=True,separators=(',',':')).encode())))
    dp=p.with_suffix('.npz')
    if replay:
        old=read(record);np.testing.assert_array_equal(load_delta(dp,q),y);assert old['checks']==checks
        assert old['constraints']==constraints(q,y,sigma)
        return dict(point=pid,repeat=i,full_packed_host_exact=True,all_block_detection_exact=True)
    save_delta(dp,q,y);saved=load_delta(dp,q);files[str(dp.relative_to(ROOT))]=sha(dp)
    # npz roundtrip gives exactly the same detector inputs, not a lossy repacking.
    np.testing.assert_array_equal(saved,y)
    con=constraints(q,saved,sigma)
    pos=all(z['accepted'] for z in checks if z['stage']=='positive')
    false=any(z['accepted'] for z in checks if z['stage']!='positive')
    r=dict(point=pid,method=point(pid)['method'],repeat=i,payload_hex=payload.hex() if pid!='p016' else None,information_bits=point(pid)['information_bits'],coded_bits=point(pid)['information_bits'],same_message_repeated_blocks=7 if pid!='p016' else 0,blocks=blocks,checks=checks,constraints=con,positive_full_host=pos,false_family=false,observed_joint_gate=bool(con['input_constraints_met'] and pos and not false),files=files,full_marked_sha256=array_sha(saved),source_sha256=array_sha(q),roundtrip_exact=True,finished_at=stamp())
    dump(record,r);print('embedding',pid,i,'positive',pos,'input',con['input_constraints_met'],'false',false,flush=True)
    return r

def verify_sources():
    rec=read(OUT/'source_manifest.json');assert sha(CFG)==rec['protocol_sha256']
    for name,h in rec['files'].items():assert sha(ROOT/name)==h,name
    return rec

def prepare():
    if (OUT/'source_manifest.json').exists():verify_sources();return
    cfg=read(CFG);ref=reference();x=ref['original_SST_C'];assert x.shape==(364,44219)
    np.testing.assert_array_equal(np.rint(x/.01)*.01,x)
    assert read(LSTM/'manifest.json')['split']['fit_indices']==[0,1253]
    assert read(LSTM/'manifest.json')['split']['evaluation_indices']==[1253,1617]
    files=[CFG,Path(__file__),ROOT/'scripts/rp1/reconstruction_adapters_v5.py',ROOT/'scripts/rp1/reconstruction_hash_v5.c',OUT/'runtime/hgw_hash.so',ROOT/'docs/RP1_Reconstruction_Validation_Protocol_v5.0.md',ROOT/'keys/watermark_v1.key',ROOT/'configs/rp1/use_case_evaluation_v3/requirements.json',ROOT/'results/rp1_use_case_evaluation_v3/validation_plan.json',LSTM/'manifest.json',ROOT/'results/rp1_detection_science_v3/thresholds.json',ROOT/'results/rp1_three_adapted_v4/weekly/detection/thresholds.json',core.V9/'weekly/sigma_C.npy',core.V9/'weekly/uncertainty.json',ROOT/'results/rp1_gpu_completion_v7/lstm/metrics.csv',OUT/'adapter_tests.json']
    files+=list((ROOT/'scripts/rp1').glob('*.py'))+list((ROOT/'src/watermark/hgw_adapter').glob('*.py'))+list((ROOT/'SciWaterBench/baselines_v07').glob('*.py'))+list((ROOT/'SciWaterBench/owb').glob('*.py'))
    files += [ROOT/'SciWaterBench/baselines_v07/native.so',ROOT/'results/rp1_three_adapted_v4/adapted_hash_v4.so',ROOT/'scripts/rp1/adapted_hash_v4.c']
    files += [POD/n for n in ['evaluation_reference.npz','representation.npz','reconstruction_model.npz','missing_masks.npz','reconstruction_metrics.csv','complete.json']]
    files += list(POD.glob('reconstruction_*_predictions.npz'))
    files += [LSTM/'original'/f'{n}.npy' for n in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z','eval_anomalies']]
    for seed in range(10):files += [LSTM/'paired_original'/f'seed_{seed}'/n for n in ['trained_lstm.pt','input_mean.npy','input_std.npy','target_mean.npy','target_std.npy']]
    assert read(OUT/'adapter_tests.json')['status']=='PASS'
    # Record old frozen batch files now; checking them is deferred to final verify.
    oldfiles={str(p.relative_to(ROOT)):sha(p) for name in ['rp1_core_evaluation_v1','rp1_targeted_validation_v2','rp1_use_case_evaluation_v3','rp1_presence_validation_v4'] for p in (ROOT/'results'/name).rglob('*') if p.is_file()}
    dump(OUT/'prior_preservation.json',oldfiles)
    dump(OUT/'source_manifest.json',dict(created_before_new_embeddings_at=stamp(),protocol_sha256=sha(CFG),files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))},prior_manifest_sha256=sha(OUT/'prior_preservation.json')))
    print('frozen',len(set(files)),'sources',len(oldfiles),'prior outputs',flush=True)

def embeddings(workers):
    verify_sources();cfg=read(CFG)
    assert (OUT/'downstream/lstm_audit.json').exists() and (OUT/'downstream/pod_audit.json').exists(), 'Original audits must precede fresh embeddings'
    jobs=[(p['id'],i) for p in cfg['points'] for i in range(cfg['repeats'])]
    with ProcessPoolExecutor(max_workers=workers) as pool:rs=list(pool.map(embed_one,jobs))
    dump(OUT/'embeddings/index.json',[dict(point=r['point'],repeat=r['repeat'],record=str(prefix(r['point'],r['repeat']).with_suffix('.json').relative_to(ROOT))) for r in rs])

def records():return [read(ROOT/r['record']) for r in read(OUT/'embeddings/index.json')]
def load_marked(r,q):return load_delta(prefix(r['point'],r['repeat']).with_suffix('.npz'),q).astype(float)*.01

def regional_masks(ref):
    lat,lon=ref['coordinates'].T
    return dict(nino34=(abs(lat)<=5)&(lon>=190)&(lon<=240),tna=(lat>=5)&(lat<=25)&(lon>=305)&(lon<=345),wtio=(lat>=-10)&(lat<=10)&(lon>=50)&(lon<=70))

def score(pred,original,x,ref,support,weights,observed_delta):
    ix=np.flatnonzero(support);w=weights[ix]/weights[ix].sum()
    e=pred[:,ix]-x[:,ix];oe=original[:,ix]-x[:,ix];d=pred[:,ix]-original[:,ix]
    rms=lambda a:float(np.sqrt(np.mean(a*a@w)))
    er=rms(e);orr=rms(oe);dr=rms(d)
    out=dict(original_RMSE_C=orr,candidate_RMSE_C=er,task_RMSE_change_C=er-orr,output_RMS_C=dr,output_max_C=float(abs(d).max()),observed_modified_values=int(np.count_nonzero(observed_delta)),observed_input_RMS_C=float(np.sqrt(np.mean(observed_delta**2))),scored_cells=len(ix),RECON_OUTPUT=dr==0,RECON_NO_INCREASE=er<=orr)
    week=dict(original_RMSE_C=np.sqrt(oe*oe@w),candidate_RMSE_C=np.sqrt(e*e@w),output_RMS_C=np.sqrt(d*d@w),observed_modified_values=np.count_nonzero(observed_delta,axis=1))
    out['weeks_without_current_observed_changes']=int(np.sum(week['observed_modified_values']==0))
    out['changed_output_weeks_without_current_observed_changes']=int(np.sum((week['observed_modified_values']==0)&(week['output_RMS_C']>0)))
    ti,ci=np.unravel_index(abs(d).argmax(),d.shape);cell=int(ix[ci])
    case=dict(date=str(ref['dates'][ti]),cell=cell,lat=float(ref['coordinates'][cell,0]),lon=float(ref['coordinates'][cell,1]),original_output_C=float(original[ti,cell]),marked_output_C=float(pred[ti,cell]),target_C=float(x[ti,cell]),output_abs_change_C=float(abs(d[ti,ci])),original_abs_error_C=float(abs(oe[ti,ci])),marked_abs_error_C=float(abs(e[ti,ci])),selection='maximum primary-support output difference, descriptive')
    regs=[]
    for name,mask in regional_masks(ref).items():
        ix=np.flatnonzero(mask&support)
        if not len(ix):continue
        w=weights[ix]/weights[ix].sum();a=pred[:,ix]-x[:,ix];b=original[:,ix]-x[:,ix];diff=pred[:,ix]-original[:,ix]
        regs.append(dict(region=name,cells=len(ix),original_RMSE_C=rms(b),candidate_RMSE_C=rms(a),task_RMSE_change_C=rms(a)-rms(b),output_RMS_C=rms(diff),output_max_C=float(abs(diff).max())))
    return out,week,case,regs

def persist_score(folder,r,condition,pred,original,x,ref,support,weights,obs,coeffs,extra=None):
    key=f"{r['point']}_r{r['repeat']:03d}";f=folder/key
    metrics,weekly,case,regions=score(pred,original,x,ref,support,weights,obs)
    np.savez_compressed(f.with_suffix('.npz'),**coeffs,**{'weekly_'+k:v for k,v in weekly.items()})
    dump(f.with_suffix('.json'),dict(point=r['point'],repeat=r['repeat'],condition=condition,observed_joint_gate=r['observed_joint_gate'],metrics=metrics,case=case,regions=regions,mechanism=extra or {},coefficients_sha256=sha(f.with_suffix('.npz')),actual_use='insufficient: no sourced operational tolerance'))

def lstm(original_only=False):
    verify_sources();import torch
    import evaluate_independent_sdeim_v1 as legacy
    device=read(CFG)['task']['LSTM']['device']
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory; CPU neural fallback forbidden')
    torch.cuda.set_device(torch.device(device));torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ref=reference();x=ref['original_SST_C'];q=np.rint(x/.01).astype(np.int16);rs=[] if original_only else records()
    ar={n:np.load(LSTM/'original'/f'{n}.npy',mmap_mode='r') for n in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z','eval_anomalies']}
    np.testing.assert_array_equal(ref['ocean_flat_indices'],ar['ocean_indices']);np.testing.assert_array_equal(x.T-ar['train_mean'][:,None],ar['eval_anomalies'])
    tensor=lambda a:torch.as_tensor(np.array(a),dtype=torch.float64,device=device)
    phi,bplus,z=[tensor(ar[n]) for n in ['Phi_300','B_pseudoinverse','Z']]
    mean=tensor(ar['train_mean'])[:,None];truth=tensor(x.T)-mean;sensors=np.array(ar['cpqr_sensor_indices'],int)
    burn=tensor(ar['train_anomalies'][sensors,-50:]);inputs0=truth[sensors]
    historical=rows(ROOT/'results/rp1_gpu_completion_v7/lstm/metrics.csv')
    support=np.ones(x.shape[1],bool);weights=np.ones(x.shape[1]);audits=[]
    for seed in range(10):
        condition=f'lstm_seed{seed}';folder=OUT/'downstream'/condition;folder.mkdir(parents=True,exist_ok=True)
        statepath=LSTM/'paired_original'/f'seed_{seed}';state=torch.load(statepath/'trained_lstm.pt',map_location=device,weights_only=True)
        with torch.device(device):model=legacy.KernelLSTM(int(state['input_size']),int(state['hidden_size']),int(state['output_size']))
        model.load_state_dict(state['model_state_dict']);model.eval()
        im,ist,tm,tst=[tensor(np.load(statepath/f'{n}.npy'))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
        def infer(inputs):
            seq=torch.cat([(burn-im)/ist,(inputs-im)/ist],1).T[None].float()
            assert seq.is_cuda and next(model.parameters()).is_cuda
            pred,_=model(seq);xi=pred[0,50:].T.double()*tst+tm;coef=bplus@inputs+z@xi
            return phi@coef,coef,xi
        orig,oc,oxi=infer(inputs0);ident,_,_=infer(inputs0.clone());torch.testing.assert_close(orig,ident,atol=0,rtol=0);del ident
        original=(orig+mean).T.cpu().numpy();orr=float(torch.sqrt(((orig-truth)**2).mean()))
        old=float(next(r['original_RMSE_C'] for r in historical if int(r['seed'])==seed));assert abs(orr-old)<1e-5
        # Current-observation-only reference, same basis and support (no new fitted model).
        instant0=phi@(bplus@inputs0);instant_rmse=float(torch.sqrt(((instant0-truth)**2).mean()));del instant0
        np.savez_compressed(folder/'Original.npz',coefficients=oc.cpu().numpy(),xi=oxi.cpu().numpy())
        audits.append(dict(condition=condition,original_RMSE_C=orr,historical_difference=abs(orr-old),instantaneous_only_RMSE_C=instant_rmse,identity_exact=True,CUDA=True,training=False))
        for r in rs:
            target=folder/f"{r['point']}_r{r['repeat']:03d}.json"
            if target.exists():continue
            y=load_marked(r,q);obs=y[:,sensors]-x[:,sensors];inputs=tensor(y[:,sensors].T)-mean[sensors]
            output,coef,xi=infer(inputs);pred=(output+mean).T.cpu().numpy()
            instantaneous=phi@(bplus@(inputs-inputs0));history=phi@(z@(xi-oxi));diff=output-orig
            residual=float(abs(diff-instantaneous-history).max());assert residual<1e-10
            mechanism=dict(instantaneous_output_RMS_C=float(torch.sqrt((instantaneous**2).mean())),history_output_RMS_C=float(torch.sqrt((history**2).mean())),decomposition_max_residual_C=residual)
            if seed==0 and r['repeat']==0:
                observed_only=x.copy();observed_only[:,sensors]=y[:,sensors]
                hidden_only=y.copy();hidden_only[:,sensors]=x[:,sensors]
                oa,_,_=infer(tensor(observed_only[:,sensors].T)-mean[sensors]);ha,_,_=infer(tensor(hidden_only[:,sensors].T)-mean[sensors])
                torch.testing.assert_close(oa,output,atol=0,rtol=0);torch.testing.assert_close(ha,orig,atol=0,rtol=0)
                mechanism['observed_only_equals_full_exact']=True;mechanism['hidden_only_equals_Original_exact']=True
                del observed_only,hidden_only,oa,ha
            persist_score(folder,r,condition,pred,original,x,ref,support,weights,obs,dict(coefficients=coef.cpu().numpy(),xi=xi.cpu().numpy()),mechanism)
            del output,coef,xi,pred,instantaneous,history,diff,y,inputs
        print('CUDA reconstruction',condition,len(rs),'embeddings',flush=True)
        del model,state,orig,oc,oxi,original;torch.cuda.empty_cache()
    dump(OUT/'downstream/lstm_audit.json',dict(models=audits,GPU=torch.cuda.get_device_name(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=device,torch=torch.__version__))

def pod(original_only=False):
    verify_sources();import build_original_weekly_baselines_v4 as task
    ref=reference();x=ref['original_SST_C'];q=np.rint(x/.01).astype(np.int16);rs=[] if original_only else records()
    rep=dict(np.load(POD/'representation.npz'));model=dict(np.load(POD/'reconstruction_model.npz'));masks=dict(np.load(POD/'missing_masks.npz'))
    rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank];w=rep['weights'];basis=(u/np.sqrt(w)[:,None]).T;clim=rep['climatology_C'][ref['iso_weeks']-1];audits=[]
    for name,hidden in masks.items():
        condition='pod_'+name;folder=OUT/'downstream'/condition;folder.mkdir(parents=True,exist_ok=True)
        observed=np.flatnonzero(~hidden);uo=u[observed];g=uo.T@uo;matrix=g+float(model['relative_penalty'])*np.trace(g)/rank*np.eye(rank)
        def infer(v):
            a=(v-clim[:,observed])*np.sqrt(w[observed]);coef=np.linalg.solve(matrix,(a@uo).T).T
            return coef@basis+clim,coef
        original,oc=infer(x[:,observed]);legacy=task.reconstruct(x[:,observed],observed,ref['iso_weeks'],rep,model)
        np.testing.assert_array_equal(original,legacy);del legacy
        saved=np.load(POD/f'reconstruction_{name}_predictions.npz')['hidden_predicted_SST_C'];np.testing.assert_allclose(original[:,hidden],saved,atol=1e-9,rtol=0);del saved
        identity,_=infer(x[:,observed].copy());np.testing.assert_array_equal(original,identity);del identity
        np.savez_compressed(folder/'Original.npz',coefficients=oc)
        wh=w[hidden]/w[hidden].sum();clim_rmse=float(np.sqrt(np.mean((clim[:,hidden]-x[:,hidden])**2@wh)));orr=float(np.sqrt(np.mean((original[:,hidden]-x[:,hidden])**2@wh)))
        audits.append(dict(condition=condition,original_RMSE_C=orr,seasonal_climatology_RMSE_C=clim_rmse,identity_exact=True,legacy_output_exact=True,scored_cells=int(hidden.sum()),computation='native linear NumPy'))
        for r in rs:
            if (folder/f"{r['point']}_r{r['repeat']:03d}.json").exists():continue
            y=load_marked(r,q);obs=y[:,observed]-x[:,observed];pred,coef=infer(y[:,observed]);extra={}
            if r['repeat']==0:
                observed_only=x.copy();observed_only[:,observed]=y[:,observed];hidden_only=y.copy();hidden_only[:,observed]=x[:,observed]
                oa,_=infer(observed_only[:,observed]);ha,_=infer(hidden_only[:,observed]);np.testing.assert_array_equal(oa,pred);np.testing.assert_array_equal(ha,original)
                extra=dict(observed_only_equals_full_exact=True,hidden_only_equals_Original_exact=True)
                del observed_only,hidden_only,oa,ha
            persist_score(folder,r,condition,pred,original,x,ref,hidden,w,obs,dict(coefficients=coef),extra)
        print('POD reconstruction',name,len(rs),'embeddings',flush=True)
    dump(OUT/'downstream/pod_audit.json',dict(conditions=audits))

def verify():
    source=verify_sources();assert sha(OUT/'prior_preservation.json')==source['prior_manifest_sha256']
    old=read(OUT/'prior_preservation.json')
    for name,h in old.items():assert sha(ROOT/name)==h,name
    ref=reference();q=np.rint(ref['original_SST_C']/.01).astype(np.int16);sigma=np.load(core.V9/'weekly/sigma_C.npy');rs=records()
    for r in rs:
        for name,h in r['files'].items():assert sha(ROOT/name)==h,name
        y=load_delta(prefix(r['point'],r['repeat']).with_suffix('.npz'),q)
        assert r['constraints']==constraints(q,y,sigma)
    replay=[embed_one((p['id'],i),replay=True) for p in read(CFG)['points'] for i in [0,29]]
    result=list((OUT/'downstream').glob('*/*_r*.json'));assert len(result)==1710
    for path in result:
        r=read(path);assert sha(path.with_suffix('.npz'))==r['coefficients_sha256']
    # Independent CPU linear coefficient reconstruction, no neural execution here.
    x=ref['original_SST_C'];rep=dict(np.load(POD/'representation.npz'));mod=dict(np.load(POD/'reconstruction_model.npz'));masks=dict(np.load(POD/'missing_masks.npz'))
    rank=int(mod['rank']);pbasis=(rep['U_area_weighted'][:,:rank]/np.sqrt(rep['weights'])[:,None]).T;clim=rep['climatology_C'][ref['iso_weeks']-1]
    phi=np.load(LSTM/'original/Phi_300.npy');mean=np.load(LSTM/'original/train_mean.npy');sensors=np.load(LSTM/'original/cpqr_sensor_indices.npy');checks=[]
    for path in result:
        r=read(path)
        if r['repeat'] not in (0,29):continue
        folder=path.parent;coef=np.load(path.with_suffix('.npz'))['coefficients'];oc=np.load(folder/'Original.npz')['coefficients']
        if r['condition'].startswith('lstm'):
            pred=(phi@coef).T+mean;orig=(phi@oc).T+mean;support=np.ones(x.shape[1],bool);w=np.ones(x.shape[1]);observed=sensors
        else:
            pred=coef@pbasis+clim;orig=oc@pbasis+clim;support=masks[r['condition'][4:]];w=rep['weights'];observed=np.flatnonzero(~support)
        y=load_marked(next(e for e in rs if e['point']==r['point'] and e['repeat']==r['repeat']),q)
        metrics,_,_,_=score(pred,orig,x,ref,support,w,y[:,observed]-x[:,observed])
        diff=max(abs(metrics[k]-r['metrics'][k]) for k in ['original_RMSE_C','candidate_RMSE_C','task_RMSE_change_C','output_RMS_C','output_max_C'])
        assert diff<1e-9,(path,diff)
        assert metrics['RECON_OUTPUT']==r['metrics']['RECON_OUTPUT'] and metrics['RECON_NO_INCREASE']==r['metrics']['RECON_NO_INCREASE'],path
        checks.append(dict(condition=r['condition'],point=r['point'],repeat=r['repeat'],max_metric_difference=diff))
    dump(OUT/'verification.json',dict(status='PASS',verified_at=stamp(),source_files=len(source['files']),prior_outputs_unchanged=len(old),saved_embeddings=90,model_condition_rows=len(result),embedding_replays=replay,coefficient_replays=checks))
    print('verification PASS',len(checks),'coefficient replays',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['prepare','audit','embed','lstm','pod','verify']);ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    try:
        if a.stage=='prepare':prepare()
        elif a.stage=='audit':lstm(original_only=True);pod(original_only=True)
        elif a.stage=='embed':embeddings(a.workers)
        elif a.stage=='lstm':lstm()
        elif a.stage=='pod':pod()
        elif a.stage=='verify':verify()
    except Exception:
        path=OUT/'failures'/f'{a.stage}_{time.time_ns()}.txt';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(traceback.format_exc());raise

if __name__=='__main__':main()
