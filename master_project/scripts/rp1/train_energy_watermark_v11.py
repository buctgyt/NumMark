#!/usr/bin/env python3
"""Prepare time-disjoint SST windows and actually train two CUDA watermarkers."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import torch
from torch.nn import functional as F
import run_core_evaluation_v1 as core
from watermark.energy_frequency_v11 import EnergyNet,spectrum,native_round_trip

OUT=ROOT/'results/rp1_expanded_panel_v11/training'


def windows(branch,seed):
    gen=np.random.default_rng(seed)
    if branch=='daily':
        path=core.REF/'original_packed.npy';q=np.load(path,mmap_mode='r');dates=np.load(core.REF/'dates.npy')
        stop=int(np.searchsorted(dates,np.datetime64('2007-01-01')))
        end=int(np.searchsorted(dates,np.datetime64('2011-01-01')))
        periods=[(0,stop),(stop,end)]
        nr=q.shape[1]
        def gather(rr,tt):return q[tt[:,None]+np.arange(30),rr[:,None]].astype(np.float32)*.01
        source=[path,core.REF/'dates.npy']
        desc='daily train 1982–2006; development 2007–2010; evaluation 2020. Same spatial cells; temporal generalization only.'
    else:
        path=core.LSTM/'original/train_anomalies.npy';q=np.load(path,mmap_mode='r')
        mean=np.load(core.LSTM/'original/train_mean.npy');nr=q.shape[0]
        periods=[(0,1000),(1000,q.shape[1])]
        def gather(rr,tt):return (q[rr[:,None],tt[:,None]+np.arange(30)]+mean[rr,None]).astype(np.float32)
        source=[path,core.LSTM/'original/train_mean.npy']
        desc='weekly training source indices [0,1000); development [1000,1253); evaluation [1565,1617). Raw Celsius restored from anomalies + source mean; frequency normalization fit only on training windows.'
    data={};identity={}
    for name,(start,end),n in zip(('train','dev'),periods,(8192,1024)):
        nb=(end-start)//30
        ix=gen.choice(nr*nb,min(n,nr*nb),replace=False);rr=ix//nb;tt=start+(ix%nb)*30
        data[name]=gather(rr,tt)
        identity[name+'_rows']=rr;identity[name+'_starts']=tt
        assert tt.min()>=start and tt.max()+30<=end
    return data,identity,dict(description=desc,source_sha256={str(p.relative_to(ROOT)):core.sha(p) for p in source},
        time_periods=periods,nonoverlapping_window_length=30,spatial_holdout=False,train_count=len(data['train']),dev_count=len(data['dev']))


def train(branch,device,steps):
    folder=OUT/branch
    if (folder/'checkpoint.pt').exists():raise FileExistsError('Training checkpoint exists; use a new version')
    folder.mkdir(parents=True,exist_ok=True)
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory')
    torch.cuda.set_device(torch.device(device));torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_num_threads(2);torch.manual_seed(27183 if branch=='daily' else 27184)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data,identity,provenance=windows(branch,1961 if branch=='daily' else 1962)
    np.savez_compressed(folder/'training_windows.npz',**data,**identity)
    plan=dict(branch=branch,device=device,steps=steps,batch_size=128,seed=27183 if branch=='daily' else 27184,
        optimizer='Adam',learning_rate=.001,lambda_start=0.,lambda_max=10.,ramp_steps=1500,
        trigger_training_accuracy=.95,frequency_noise_std=.1,information_bits=16,
        selection='lowest development BCE + 10*(content MSE + embedding MSE), checked every 250 steps; no evaluation/science access',
        architecture='2x4x4 rFFT channels; Conv(3,32)-stride2 Conv(32,32)-transposed Conv-Conv(32,2); residual; Conv/stride2Conv/linear decoder16',
        adaptation='30-step SST windows; invalid imaginary endpoint projection; native .01 C straight-through training; negative sign in BCE corrected from printed equation',
        source='https://arxiv.org/pdf/2511.07802v2',source_sections='3, 3.1, 3.2, 3.3; Figure4',**provenance)
    core.dump(folder/'plan.json',plan)
    train_x=torch.tensor(data['train'],device=device);dev_x=torch.tensor(data['dev'],device=device)
    freq=spectrum(train_x);mean=freq.mean(0,keepdim=True);std=freq.std(0,keepdim=True).clamp_min(.01)
    train_z=(freq-mean)/std;dev_z=(spectrum(dev_x)-mean)/std
    net=EnergyNet().to(device);optim=torch.optim.Adam(net.parameters(),lr=.001)
    validation_gen=torch.Generator(device=device).manual_seed(81928)
    dev_bits=torch.randint(0,2,(len(dev_x),16),device=device,generator=validation_gen).float()
    best=float('inf');best_step=0;start=time.monotonic();trigger=None;ema=.5;logs=[]
    def losses(z,bits,noise):
        raw,e=net.encode(z,bits);marked,_=native_round_trip(raw,mean,std,straight_through=noise)
        logits=net.decode(marked+(torch.randn_like(marked)*.1 if noise else 0))
        # The same encoder trunk is used for latent matching at both data versions.
        ew=net.encoder_features(torch.cat([marked,bits.reshape(-1,1,4,4)*2-1],1))
        return F.binary_cross_entropy_with_logits(logits,bits),F.mse_loss(marked,z),F.mse_loss(ew,e),((logits>0)==bits.bool()).float().mean()
    for step in range(1,steps+1):
        net.train();ix=torch.randint(len(train_z),(128,),device=device);z=train_z[ix]
        bits=torch.randint(0,2,(128,16),device=device).float()
        bce,content,latent,accuracy=losses(z,bits,True)
        ema=.98*ema+.02*float(accuracy.detach())
        if trigger is None and ema>=.95:trigger=step
        lam=0. if trigger is None else min(10.,10.*(step-trigger)/1500)
        loss=bce+lam*(content+latent)
        optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10.);optim.step()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        if step%250==0 or step==steps:
            net.eval()
            with torch.no_grad():
                db,dc,de,da=losses(dev_z,dev_bits,False);score=float(db+10*(dc+de))
                original_logits=net.decode(dev_z)
                original_acc=float(((original_logits>0)==dev_bits.bool()).float().mean())
            row=dict(step=step,lambda_weight=lam,train_accuracy=ema,dev_BCE=float(db),dev_content=float(dc),dev_latent=float(de),
                dev_accuracy=float(da),dev_original_random_claim_accuracy=original_acc,selection_score=score,elapsed_s=time.monotonic()-start)
            logs.append(row);core.write_csv(folder/'learning_curve.csv',logs)
            if score<best:
                best=score;best_step=step
                torch.save(dict(model_state_dict=net.state_dict(),mean=mean,std=std,training_steps=step,
                    branch=branch,information_bits=16,window=30,selection_score=score),folder/'checkpoint.pt')
            print(branch,step,'dev_accuracy',round(float(da),4),'lambda',round(lam,3),'loss',round(score,5),flush=True)
    core.dump(folder/'summary.json',dict(status='TRAINED_CUDA',steps_completed=steps,selected_step=best_step,
        selected_score=best,lambda_trigger=trigger,elapsed_s=time.monotonic()-start,GPU=torch.cuda.get_device_name(),
        checkpoint_sha256=core.sha(folder/'checkpoint.pt'),windows_sha256=core.sha(folder/'training_windows.npz'),
        training_code_sha256=core.sha(Path(__file__)),model_code_sha256=core.sha(ROOT/'src/watermark/energy_frequency_v11.py'),
        limitation='one training seed per product, exploration-only development selection; no cross-host stability certificate'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--branch',choices=['daily','weekly','both'],default='both');ap.add_argument('--steps',type=int,default=4000);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    for branch in (['daily','weekly'] if a.branch=='both' else [a.branch]):train(branch,a.device,a.steps)
