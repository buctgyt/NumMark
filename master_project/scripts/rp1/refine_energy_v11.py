#!/usr/bin/env python3
"""Source-bound development-only Energy refinement, preserving the first trial.

The initial lambda=10 schedule collapsed decoding on the DEVELOPMENT split.
This separate registered experiment uses lambda<=.01 and selects by development
BER then content. Initial training, code, protocol and evaluated artifacts remain
immutable. This is exploratory tuning, not new independent scientific validation.
"""
import argparse
import os
from pathlib import Path
import time
import numpy as np
import run_expanded_panel_v11 as first
import train_energy_watermark_v11 as trainer
import torch
from torch.nn import functional as F
from watermark.energy_frequency_v11 import EnergyNet,spectrum,native_round_trip
from watermark import energy_frequency_v11 as energy

base=first.base;ROOT=first.ROOT
OUT=first.OUT/'energy_refinement'
CFG=ROOT/'configs/rp1/expanded_panel_v11/energy_refinement.json'


def train(branch,device):
    folder=OUT/'training'/branch;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'checkpoint.pt').exists():raise FileExistsError('Refinement checkpoint exists')
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory')
    torch.cuda.set_device(device);torch.cuda.set_per_process_memory_fraction(.12);torch.set_num_threads(2)
    torch.manual_seed(27183 if branch=='daily' else 27184);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    path=first.OUT/'training'/branch/'training_windows.npz'
    with np.load(path) as a:train_x=torch.tensor(a['train'],device=device);dev_x=torch.tensor(a['dev'],device=device)
    base.dump(folder/'plan.json',dict(created_utc=base.now(),reason='development decoding collapse under first lambda schedule',
        windows_source=str(path.relative_to(ROOT)),windows_sha256=base.sha(path),steps=4000,
        lambda_max=.01,ramp_steps=1500,noise_std=.1,selection='lowest development BER; ties by normalized content MSE',
        initial_results_preserved=True,evaluation_role='exploratory; refinement prompted by training/development log; no scientific label optimization'))
    freq=spectrum(train_x);mean=freq.mean(0,keepdim=True);std=freq.std(0,keepdim=True).clamp_min(.01)
    train_z=(freq-mean)/std;dev_z=(spectrum(dev_x)-mean)/std
    net=EnergyNet().to(device);optim=torch.optim.Adam(net.parameters(),lr=.001)
    gen=torch.Generator(device=device).manual_seed(81928);dev_bits=torch.randint(0,2,(len(dev_x),16),device=device,generator=gen).float()
    start=time.monotonic();trigger=None;ema=.5;best=(float('inf'),float('inf'));selected=0;logs=[]
    def loss_terms(z,bits,noise):
        raw,e=net.encode(z,bits);marked,_=native_round_trip(raw,mean,std,straight_through=noise)
        logits=net.decode(marked+(torch.randn_like(marked)*.1 if noise else 0))
        ew=net.encoder_features(torch.cat([marked,bits.reshape(-1,1,4,4)*2-1],1))
        return F.binary_cross_entropy_with_logits(logits,bits),F.mse_loss(marked,z),F.mse_loss(ew,e),((logits>0)==bits.bool()).float().mean()
    for step in range(1,4001):
        net.train();ix=torch.randint(len(train_z),(128,),device=device);bits=torch.randint(0,2,(128,16),device=device).float()
        b,c,e,acc=loss_terms(train_z[ix],bits,True);ema=.98*ema+.02*float(acc.detach())
        if trigger is None and ema>=.95:trigger=step
        lam=0 if trigger is None else min(.01,.01*(step-trigger)/1500)
        loss=b+lam*(c+e);optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10.);optim.step()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        if step%250==0:
            net.eval()
            with torch.no_grad():
                db,dc,de,da=loss_terms(dev_z,dev_bits,False)
                oa=float(((net.decode(dev_z)>0)==dev_bits.bool()).float().mean())
            score=(1-float(da),float(dc));logs.append(dict(step=step,dev_accuracy=float(da),dev_content=float(dc),dev_latent=float(de),dev_BCE=float(db),lambda_weight=lam,original_random_claim_accuracy=oa,elapsed_s=time.monotonic()-start))
            base.write_csv(folder/'learning_curve.csv',logs)
            if score<best:
                best=score;selected=step
                torch.save(dict(model_state_dict=net.state_dict(),mean=mean,std=std,training_steps=step,branch=branch,information_bits=16,window=30),folder/'checkpoint.pt')
            print(branch,step,'dev_accuracy',round(float(da),4),'content',round(float(dc),4),flush=True)
    base.dump(folder/'summary.json',dict(status='TRAINED_CUDA',selected_step=selected,steps_completed=4000,
        dev_BER=best[0],dev_content=best[1],GPU=torch.cuda.get_device_name(),elapsed_s=time.monotonic()-start,
        checkpoint_sha256=base.sha(folder/'checkpoint.pt'),code_sha256=base.sha(Path(__file__))))


def checkpoint(c):
    return OUT/'training'/('daily' if c['resolution']==.25 else 'weekly')/'checkpoint.pt'


class Adapter:
    PRESENCE=first.adapter.PRESENCE
    @staticmethod
    def embed(x,key,payload,p,c,scale):
        bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:16]
        return energy.embed(x,key,bits,p,checkpoint(c),os.environ.get('RP1_WM_DEVICE','cuda:0'))
    @staticmethod
    def restoration(*args,**kwargs):return None
    class Detector:
        def __init__(self,p,c,scale,side,aux,original=None):
            if original is not None:raise ValueError('Original forbidden')
            self.p,self.c=p,c
        def decode(self,x,key,**kwargs):
            return energy.decode(x,key,self.p,checkpoint(self.c),os.environ.get('RP1_WM_DEVICE','cuda:0'))


def configure():
    base.OUT=OUT;base.CFG=CFG;base.adapter=Adapter


def initialize():
    if CFG.exists():raise FileExistsError('Refinement protocol exists')
    first.check_reuse();cfg=base.read(first.CFG)
    pts=[dict(p,id=p['id']+'_refined',role='development-only lower penalty refinement; initial setting retained') for p in first.points() if p['method'].startswith('Energy-')]
    files=[Path(__file__)]+[p for p in (OUT/'training').rglob('*') if p.is_file()]
    cfg.update(id='rp1_expanded_panel_v11_energy_refinement',created_utc=base.now(),points=pts,methods=1,
        parameters='Same registered residual scales (.25,1); lower penalty model chosen solely on time-disjoint development decoding/content.',
        source_sha256={**cfg['source_sha256'],**{str(p.relative_to(ROOT)):base.sha(p) for p in files}})
    base.dump(CFG,cfg);base.dump(OUT/'protocol.json',cfg);configure()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['train','initialize','embed-daily','embed-weekly','reconstruct']);ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    os.environ['RP1_WM_DEVICE']=a.device
    if a.stage=='train':
        for b in ['daily','weekly']:train(b,a.device)
    elif a.stage=='initialize':initialize()
    else:
        configure()
        if a.stage.startswith('embed-'):base.run_embeddings(a.stage.split('-')[1],1)
        else:base.reconstruct(a.device)
