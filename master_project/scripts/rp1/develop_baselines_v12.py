#!/usr/bin/env python3
"""Bounded development and training, without access to 2020 science outcomes."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import run_core_evaluation_v1 as core
import train_energy_watermark_v11 as previous_training
from watermark import literature_v12 as classical
from watermark import literature_v11 as previous_classical

OUT=ROOT/'results/rp1_expanded_panel_v12'
SION_CANDIDATES=[dict(tag=f'g{g}_b{int(b*100)}',group_length=g,bound_C=b,
    max_groups=2048,information_bits=16,confidence=.9,vfalse=.2,vtrue=.3,
    valid_min_C=-3.,valid_max_C=40.,search_iterations=32)
    for g in (8,16) for b in (.05,.1)]


def design():
    path=OUT/'design.json'
    if path.exists(): raise FileExistsError(path)
    core.dump(path,dict(created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        authorization='User requested four adaptations and Sion/Energy development validation',
        new_methods=['NSHGW-OISST-adapted','Ontology-CHQIM-OISST-adapted','Medical-CP-preserving-OISST-adapted','Physics-aware-fixed-message-OISST-adapted'],
        configurations=dict(nshgw_bits=[16,64],ontology_bound_C=[.05,.1],medical_beta_scale=[.5,1.],physics_residual_scale=[.5,1.],energy_bound_C=[.05,.1],sion='one development-selected variant per product'),
        fixed_evaluation='v9/v11 daily 2020 and weekly 52-step host, three embedding/sampling repetitions, unchanged science and product constraints; explored hosts, not a blind holdout claim',
        sion=dict(candidates=SION_CANDIDATES,selection='mean exact-message BER then RMS on three development key/message draws; no 2020 outcomes',validation='three disjoint key/message draws on later development period; no reselection',
            old_controls='original v11 low/high local-search settings, one draw per split/product',search_budget='four variants/product, 2048 groups each, up to32 coordinate iterations; stop after registered grid'),
        medical=dict(windows_source='v11 training_windows.npz',features=30,weak_features=10,IG_bins=16,
            labels='daily Original last-step SST > fixed MHW p90 threshold; weekly last-step SST > training mean; point classification, not a forecast or full event label',
            pso_particles=16,pso_iterations=24,CP_max_absolute_difference_percentage_points=.5,
            physical_bound_C=.1,distribution_mean_tolerance_C=.02,distribution_std_tolerance_C=.02,
            scope='CP ranking on training windows; PSO on fixed training subset; independent development windows audit; no evaluation-label selection'),
        neural=dict(device='CUDA mandatory',seeds_per_product=1,physics_steps=2500,energy_steps=3000,
            physics='native 8x8 masked SST patches; deep-message UNet; fixed100bit; inverse message on Original; MSE+BCE then ACC after step2000; declared .1C tanh bound',
            energy='same v11 frequency architecture; two physical bounds .05/.1C; tanh time residual plus native round-trip trained jointly; 500-step budget warmup; frequency-noise .01',
            selection='development decoding errors first, native Celsius RMS second; physics prefers marked+Original bit accuracy >=.98 before image-error selection; no evaluation science selection',
            statistical_limits='one learned seed/product/config; embedding repeats do not substitute for training seeds or new hosts'),
        comparison='label-informed, Original-equivalent side-info, fixed-message public-model and arbitrary-message groups separate; no universal ranking; no universal operational usability threshold'))
    print('v12 development and evaluation design registered',flush=True)


def previous_windows(branch):
    path=ROOT/'results/rp1_expanded_panel_v11/training'/branch/'training_windows.npz'
    return dict(np.load(path)),path


def labels_for_windows(branch,data,split):
    rr,tt=data[split+'_rows'],data[split+'_starts']
    if branch=='daily':
        dates=np.load(core.REF/'dates.npy')
        cl=np.load(core.REF/'mhw_climatology.npz')
        _,_,doy=core.science.calendar(dates)
        return (data[split][:,-1]>cl['threshold'][doy[tt+29],rr]).astype(int)
    mean=np.load(core.LSTM/'original/train_mean.npy',mmap_mode='r')
    return (data[split][:,-1]>mean[rr]).astype(int)


def fit_medical(branch):
    folder=OUT/'development/medical_cp'/branch
    if (folder/'fit.json').exists():raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    data,path=previous_windows(branch);x=data['train'].astype(float)
    labels=labels_for_windows(branch,data,'train');dev_labels=labels_for_windows(branch,data,'dev')
    edges=[np.unique(np.quantile(x[:,j],np.arange(1,16)/16)) for j in range(30)]
    cp=classical.classification_potential(x,labels,edges)
    features=np.argsort(cp,kind='stable')[:10]
    gen=np.random.default_rng(1791);ix=gen.choice(len(x),1024,replace=False)
    sample=x[ix];target=labels[ix];reference=classical.classification_potential(sample,target,edges)
    signs=gen.choice([-1,1],(len(sample),1))
    bound=np.minimum(1/(1+cp[features]), .1/np.max(abs(sample[:,features]+5),axis=0))
    low=sample.min(0);high=sample.max(0)
    def score(beta,return_detail=False):
        candidate=sample.copy();eta=(sample[:,features]+5)*beta
        eligible=(sample[:,features]-eta>=low[features])&(sample[:,features]+eta<=high[features])
        modified=np.rint((sample[:,features]+signs*eta)/.01)*.01
        candidate[:,features]=np.where(eligible,modified,sample[:,features])
        changed_cp=classical.classification_potential(candidate,target,edges)
        cp_error=float(abs(changed_cp-reference).max())
        mean_error=float(abs(candidate.mean(0)-sample.mean(0)).max())
        std_error=float(abs(candidate.std(0)-sample.std(0)).max())
        excess=max(0,cp_error-.5)+100*max(0,mean_error-.02)+100*max(0,std_error-.02)
        value=float(np.mean(beta/bound))-1000*excess
        details=dict(CP_max_difference_pp=cp_error,mean_max_difference_C=mean_error,std_max_difference_C=std_error,
            constraints_met=bool(excess==0),objective=value)
        return (value,details) if return_detail else value
    positions=gen.uniform(0,1,(16,10))*bound;positions[0]=0
    velocities=np.zeros_like(positions);personal=positions.copy()
    scores=np.array([score(v) for v in personal]);global_best=personal[np.argmax(scores)].copy();logs=[]
    for iteration in range(24):
        velocities=velocities+1.2*gen.random(positions.shape)*(personal-positions)+1.2*gen.random(positions.shape)*(global_best-positions)
        velocities=np.clip(velocities,-bound/4,bound/4)
        positions=np.clip(positions+velocities,0,bound)
        current=np.array([score(v) for v in positions]);better=current>scores
        personal[better]=positions[better];scores[better]=current[better];global_best=personal[np.argmax(scores)].copy()
        _,detail=score(global_best,True);logs.append(dict(iteration=iteration+1,**detail))
    beta=np.zeros(30);beta[features]=global_best
    fit=dict(branch=branch,CP_percent=cp.tolist(),selected_features=features.tolist(),beta=beta.tolist(),
        edges=[e.tolist() for e in edges],fit_constraints=score(global_best,True)[1],
        original_equivalent_side_information=True,source_windows_sha256=core.sha(path),
        PSO_particles=16,PSO_iterations=24,PSO_score_rows=1024,
        adaptation='f=SST+5; 30 temporal attributes; 16-bin IG; weakest10; beta_max=min(source CP bound,.1C/max f); independent bit per row; discrete native storage',
        unchanged_extrema='per-column extrema on PSO sample; per-host bounds at embedding, not a promise of test distribution equality')
    core.dump(folder/'fit.json',fit);core.write_csv(folder/'pso_history.csv',logs)
    np.savez_compressed(folder/'fit_evidence.npz',sample_indices=ix,train_labels=labels,dev_labels=dev_labels,
        original_CP=cp,sample_reference_CP=reference,beta=beta)
    # Report held-development CP changes under two predeclared strengths.
    validation=[]
    for strength in (.5,1.):
        dev=data['dev'].astype(float);new=dev.copy();eta=(dev[:,features]+5)*beta[features]*strength
        signs_dev=np.random.default_rng(7928).choice([-1,1],(len(dev),1))
        eligible=(dev[:,features]-eta>=dev.min())&(dev[:,features]+eta<=dev.max())
        new[:,features]=np.where(eligible,np.rint((dev[:,features]+signs_dev*eta)/.01)*.01,dev[:,features])
        original_cp=classical.classification_potential(dev,dev_labels,edges)
        marked_cp=classical.classification_potential(new,dev_labels,edges)
        validation.append(dict(beta_scale=strength,CP_max_difference_pp=float(abs(marked_cp-original_cp).max()),
            input_RMS_C=float(np.sqrt(np.mean((new-dev)**2))),not_used_for_reselection=True))
    core.dump(folder/'validation.json',validation)
    print('Medical CP',branch,'PSO done',fit['fit_constraints'],flush=True)


def sion_hosts(branch):
    if branch=='daily':
        dates=np.load(core.REF/'dates.npy');q=np.load(core.REF/'original_packed.npy',mmap_mode='r')
        periods=[('2007-01-01','2009-01-01'),('2009-01-01','2011-01-01')]
        matrices=[q[(dates>=np.datetime64(a))&(dates<np.datetime64(b))].T.astype(float)*.01 for a,b in periods]
        sources=[core.REF/'original_packed.npy',core.REF/'dates.npy']
    else:
        q=np.load(core.LSTM/'original/train_anomalies.npy',mmap_mode='r');mean=np.load(core.LSTM/'original/train_mean.npy')
        selected=np.sort(np.random.default_rng(819).choice(len(mean),2048,replace=False))
        periods=[(1000,1126),(1126,1253)]
        matrices=[np.rint((q[selected,a:b]+mean[selected,None])/.01)*.01 for a,b in periods]
        sources=[core.LSTM/'original/train_anomalies.npy',core.LSTM/'original/train_mean.npy']
    return matrices,dict(periods=periods,source_sha256={str(p.relative_to(ROOT)):core.sha(p) for p in sources},
        scope='disjoint temporal development selection/check; same source domain, not independent evaluation host')


def develop_sion(branch):
    folder=OUT/'development/sion'/branch
    if (folder/'selection.json').exists():raise FileExistsError(folder)
    matrices,provenance=sion_hosts(branch);core.dump(folder/'provenance.json',provenance)
    rows=[]
    def trial(x,p,split,index,old=False):
        key=hashlib.sha256(f'v12/Sion/{branch}/{split}/key/{index}'.encode()).digest()
        bits=np.unpackbits(np.frombuffer(hashlib.sha256(f'v12/Sion/{branch}/{split}/message/{index}'.encode()).digest(),np.uint8))[:16]
        if old:
            y,_,_,diag=previous_classical.sion_embed(x,key,bits,p,.01);decoded=previous_classical.sion_decode(y,key,p)
        else:
            y,_,_,diag=classical.sion_developed_embed(x,key,bits,p,.01);decoded=classical.sion_developed_decode(y,key,p)
        y=np.rint(y/.01)*.01
        d=previous_classical.sion_decode if old else classical.sion_developed_decode
        decoded=d(y,key,p);original=d(x,key,p)
        wrong=d(y,hashlib.sha256(key+b'wrong').digest(),p)
        return dict(branch=branch,split=split,tag=p['tag'],repeat=index,legacy=old,
            BER=float(np.mean(np.asarray(decoded['bits'])!=bits)),original_accept=bool(np.array_equal(original['bits'],bits)),
            wrong_key_accept=bool(np.array_equal(wrong['bits'],bits)),RMS_C=float(np.sqrt(np.mean((y-x)**2))),max_C=float(abs(y-x).max()),**diag)
    for p in SION_CANDIDATES:
        start=time.monotonic()
        for i in range(3):rows.append(trial(matrices[0],p,'selection',i))
        core.write_csv(folder/'trials.csv',rows)
        print('Sion',branch,p['tag'],'BER',[r['BER'] for r in rows if r['tag']==p['tag']],round(time.monotonic()-start,2),flush=True)
    def ranking(p):
        rr=[r for r in rows if r['tag']==p['tag']]
        return (sum(r['original_accept'] or r['wrong_key_accept'] for r in rr),np.mean([r['BER'] for r in rr]),np.mean([r['RMS_C'] for r in rr]),p['tag'])
    winner=min(SION_CANDIDATES,key=ranking)
    core.dump(folder/'selection.json',dict(selected=winner,selection_rank=list(ranking(winner)),selected_before_validation=True))
    for i in range(3):rows.append(trial(matrices[1],winner,'validation',i))
    for split,x in zip(('selection','validation'),matrices):
        for bound in (.05,.1):
            p=dict(SION_CANDIDATES[0],tag=f'v11_original_{bound}',bound_C=bound,group_length=16,max_groups=512)
            rows.append(trial(x,p,split,0,True))
    core.write_csv(folder/'trials.csv',rows)
    core.dump(folder/'summary.json',dict(selected=winner,selection_trials=12,validation_trials=3,legacy_controls=4,
        validation_BER=[r['BER'] for r in rows if r['split']=='validation' and not r['legacy']],
        limitations='single pair of development temporal blocks; grid and adaptations exploratory; no claimed global optimum'))


def physics_data(branch):
    from watermark.neural_v12 import patch_layout
    gen=np.random.default_rng(7201 if branch=='daily' else 7202)
    if branch=='daily':
        q=np.load(core.REF/'original_packed.npy',mmap_mode='r');dates=np.load(core.REF/'dates.npy')
        stop=int(np.searchsorted(dates,np.datetime64('2007-01-01')));end=int(np.searchsorted(dates,np.datetime64('2011-01-01')))
        coords=dict(np.load(core.REF/'coordinates.npz'));periods=[(0,stop),(stop,end)]
        def gather(rows,times):return q[times[:,None,None],np.maximum(rows,0)].astype(np.float32)*.01
        climate=np.asarray(q[:stop].mean(0),np.float32)*.01
        nlon=1440;sources=[core.REF/'original_packed.npy',core.REF/'dates.npy',core.REF/'coordinates.npz']
        indices=coords['indices'];lat=coords['lat']
    else:
        q=np.load(core.LSTM/'original/train_anomalies.npy',mmap_mode='r');mean=np.load(core.LSTM/'original/train_mean.npy')
        periods=[(0,1000),(1000,q.shape[1])]
        def gather(rows,times):return (q[np.maximum(rows,0),times[:,None,None]]+mean[np.maximum(rows,0)]).astype(np.float32)
        climate=(q[:,:1000].mean(1)+mean).astype(np.float32)
        indices=np.load(core.LSTM/'original/ocean_indices.npy');lat=-89.5+indices//360;nlon=360
        sources=[core.LSTM/'original'/n for n in ['train_anomalies.npy','train_mean.npy','ocean_indices.npy']]
    grids=patch_layout(indices,nlon);data={}
    for split,(start,end),count in zip(('train','dev'),periods,(8192,1024)):
        ids=gen.choice(len(grids)*(end-start),min(count,len(grids)*(end-start)),replace=False)
        g=grids[ids//(end-start)];tt=start+ids%(end-start);mask=g>=0
        values=gather(g,tt);climate_patch=climate[np.maximum(g,0)]
        data[split]=np.where(mask,values,0)[:,None]
        data[split+'_mask']=mask[:,None]
        data[split+'_climate']=np.where(mask,climate_patch,0)[:,None]
        data[split+'_weights']=(np.cos(np.deg2rad(lat[np.maximum(g,0)]))*mask)[:,None]
        data[split+'_grid']=g;data[split+'_times']=tt
    data['climate_per_cell']=climate
    return data,dict(periods=periods,spatial_holdout=False,patches=len(grids),
        source_sha256={str(p.relative_to(ROOT)):core.sha(p) for p in sources},
        climate='per-cell mean fit only on training time range; not a 30-year seasonal climatology or PDE',
        sampling='nonoverlapping spatial 8x8 tiles at selected times; temporal split; 8192/1024 sampled patches')


def train_neural(branch,kind,device,bound=.1):
    import torch
    from torch.nn import functional as F
    from watermark.neural_v12 import PhysicsNet,EnergyNet,spectrum,native,energy_bounded,anomaly_correlation_loss,FIXED_BITS
    tag='physics' if kind=='physics' else f'energy_b{int(round(bound*100))}'
    folder=OUT/'training'/tag/branch
    if (folder/'checkpoint.pt').exists():raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory')
    torch.cuda.set_device(device);torch.cuda.set_per_process_memory_fraction(.2);torch.set_num_threads(2)
    seed=3191 if branch=='daily' else 3192
    torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    physics=kind=='physics';steps=2500 if physics else 3000
    if physics:
        data,provenance=physics_data(branch);np.savez_compressed(folder/'training_data.npz',**data)
        mean=float(data['train'][data['train_mask']].mean());std=max(.1,float(data['train'][data['train_mask']].std()))
        data={k:torch.tensor(v,dtype=torch.float32,device=device) for k,v in data.items() if k in ['train','dev','train_mask','dev_mask','train_climate','dev_climate','train_weights','dev_weights']}
        mean=torch.tensor(mean,device=device);std=torch.tensor(std,device=device)
        net=PhysicsNet().to(device)
        fixed=torch.tensor(FIXED_BITS,dtype=torch.float32,device=device)
    else:
        loaded,path=previous_windows(branch)
        data={k:torch.tensor(loaded[k],device=device) for k in ('train','dev')}
        spec=spectrum(data['train']);mean=spec.mean(0,keepdim=True);std=spec.std(0,keepdim=True).clamp_min(.01)
        net=EnergyNet().to(device)
        provenance=dict(windows_source=str(path.relative_to(ROOT)),windows_sha256=core.sha(path),
            periods=core.read(path.parent/'plan.json')['time_periods'],spatial_holdout=False)
    core.dump(folder/'plan.json',dict(kind=kind,branch=branch,seed=seed,steps=steps,bound_C=bound,batch_size=128,learning_rate=.001,
        source_model='physics UNet fixed-message or v11 Energy FFT Conv',native_quantization_STE=True,
        physics_loss_schedule='0 through step2000, then ACC weight1' if physics else None,
        selection='Physics >=.98 correct AND inverse Original bit accuracy first, then native MSE; otherwise BER then MSE. Energy BER then native MSE. Selection after final bound reached.',**provenance))
    optim=torch.optim.Adam(net.parameters(),lr=.001);gen=torch.Generator(device=device).manual_seed(7126)
    dev_bits=fixed.expand(len(data['dev']),-1) if physics else torch.randint(0,2,(len(data['dev']),16),device=device,generator=gen).float()
    def terms(split,ix,bits,training,step):
        x=data[split][ix]
        if physics:
            mask=data[split+'_mask'][ix];z=((x-mean)/std)*mask
            raw=net.encode(z,mask,bits,std,bound)
            y=native(raw*std+mean,training)*mask
            marked_logits=net.decode(((y-mean)/std)*mask,mask)
            original_logits=net.decode(z,mask)
            bce=F.binary_cross_entropy_with_logits(marked_logits,bits)+F.binary_cross_entropy_with_logits(original_logits,1-bits)
            mse=((y-x)**2*mask).sum()/mask.sum()
            acc_loss=anomaly_correlation_loss(x,y,data[split+'_climate'][ix],data[split+'_weights'][ix])
            loss=bce+mse+(acc_loss if step>2000 else 0)
            original_accuracy=((original_logits>0)==(1-bits).bool()).float().mean()
            maxdelta=((y-x)*mask).abs().max()
        else:
            z=(spectrum(x)-mean)/std
            current_bound=bound+(max(.5,bound)-bound)*max(0.,1-step/500) if training else bound
            marked,y,latent=energy_bounded(net,z,x,bits,mean,std,current_bound,training)
            logits_in=marked+(torch.randn_like(marked)*.01 if training else 0)
            marked_logits=net.decode(logits_in)
            bce=F.binary_cross_entropy_with_logits(marked_logits,bits)
            latent_marked=net.encoder_features(torch.cat([marked,bits.reshape(-1,1,4,4)*2-1],1))
            mse=F.mse_loss(y,x)
            loss=bce+.01*mse/(bound*bound)+.01*F.mse_loss(marked,z)+.01*F.mse_loss(latent_marked,latent)
            original_accuracy=((net.decode(z)>0)==bits.bool()).float().mean()
            acc_loss=mse*0;maxdelta=(y-x).abs().max()
        accuracy=((marked_logits>0)==bits.bool()).float().mean()
        full=((marked_logits>0)==bits.bool()).all(1).float().mean()
        return loss,dict(accuracy=accuracy,full_message_rate=full,original_accuracy=original_accuracy,
                        mse=mse,ACC_loss=acc_loss,maxdelta=maxdelta)
    logs=[];best=None;selected=0;start=time.monotonic()
    for step in range(1,steps+1):
        net.train();ix=torch.randint(len(data['train']),(128,),device=device)
        bits=fixed.expand(128,-1) if physics else torch.randint(0,2,(128,16),device=device).float()
        loss,_=terms('train',ix,bits,True,step)
        optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optim.step()
        if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
        if step%250==0:
            net.eval();stats=[]
            with torch.no_grad():
                for begin in range(0,len(data['dev']),128):
                    index=torch.arange(begin,min(begin+128,len(data['dev'])),device=device)
                    _,v=terms('dev',index,dev_bits[index],False,step);stats.append({k:float(x) for k,x in v.items()})
            r={k:(max(s[k] for s in stats) if k=='maxdelta' else float(np.mean([s[k] for s in stats]))) for k in stats[0]}
            row=dict(step=step,elapsed_s=time.monotonic()-start,**r);logs.append(row);core.write_csv(folder/'learning_curve.csv',logs)
            if physics:
                qualified=r['accuracy']>=.98 and r['original_accuracy']>=.98
                score=(0 if qualified else 1, r['mse'] if qualified else 2-r['accuracy']-r['original_accuracy'], r['mse'])
                selectable=step>2000  # use a checkpoint actually trained with domain loss
            else:
                score=(1-r['accuracy'],r['mse']);selectable=step>=500
            if selectable and (best is None or score<best):
                best=score;selected=step
                torch.save(dict(kind=kind,model_state_dict=net.state_dict(),mean=mean,std=std,bound_C=bound,
                    training_steps=step,branch=branch,seed=seed),folder/'checkpoint.pt')
            print(tag,branch,step,'accuracy',round(r['accuracy'],4),'original',round(r['original_accuracy'],4),'RMS',round(r['mse']**.5,5),flush=True)
    core.dump(folder/'summary.json',dict(status='TRAINED_CUDA',kind=kind,branch=branch,steps_completed=steps,selected_step=selected,
        selection_score=list(best),selected_metrics=next(r for r in logs if r['step']==selected),seed=seed,elapsed_s=time.monotonic()-start,
        GPU=torch.cuda.get_device_name(),checkpoint_sha256=core.sha(folder/'checkpoint.pt'),
        model_code_sha256=core.sha(ROOT/'src/watermark/neural_v12.py'),training_code_sha256=core.sha(Path(__file__)),
        limits='one initialization seed/product; existing explored temporal domain; no population stability/FPR claim'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['design','medical','sion','physics','energy']);ap.add_argument('--branch',choices=['daily','weekly','both'],default='both');ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    if a.stage=='design':return design()
    if not (OUT/'design.json').exists():raise RuntimeError('Design required before development')
    for branch in (['daily','weekly'] if a.branch=='both' else [a.branch]):
        if a.stage=='medical':fit_medical(branch)
        elif a.stage=='sion':develop_sion(branch)
        elif a.stage=='physics':train_neural(branch,'physics',a.device)
        else:
            for bound in (.05,.1):train_neural(branch,'energy',a.device,bound)


if __name__=='__main__':main()
