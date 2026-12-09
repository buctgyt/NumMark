"""Trainable frequency-domain encoder/decoder adapted from arXiv:2511.07802v2.

Architectural sizes, 30-step univariate windows, key whitening and native-value
round-trip are explicitly local choices. Random untrained weights are never a
benchmark artifact. Neural training and inference require CUDA.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .literature_v11 import rng, selected_frames


class EnergyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_features=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,stride=2,padding=1),nn.ReLU())
        self.up=nn.Sequential(nn.ConvTranspose2d(32,32,4,stride=2,padding=1),nn.ReLU(),nn.Conv2d(32,2,3,padding=1))
        self.decoder_features=nn.Sequential(nn.Conv2d(2,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,32,3,stride=2,padding=1),nn.ReLU())
        self.decoder=nn.Linear(128,16)

    def encode(self,x,bits):
        e=self.encoder_features(torch.cat([x,bits.reshape(-1,1,4,4)*2-1],1))
        return x+self.up(e),e

    def decode(self,x):
        return self.decoder(self.decoder_features(x).flatten(1))


def spectrum(x):
    f=torch.fft.rfft(x,norm='ortho')
    return torch.stack([f.real,f.imag],1).reshape(-1,2,4,4)


def time_domain(z,mean,std):
    f=(z*std+mean).reshape(-1,2,16)
    # irfft discards imaginary DC/Nyquist; recompute spectrum before decoding.
    return torch.fft.irfft(torch.complex(f[:,0],f[:,1]),n=30,norm='ortho')


def native_round_trip(z,mean,std,straight_through=False):
    time=time_domain(z,mean,std)
    q=torch.round(time/.01)*.01
    if straight_through:q=time+(q-time).detach()
    return (spectrum(q)-mean)/std,q


_CACHE={}


def load_model(path,device='cuda:0'):
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for Energy neural inference; no CPU fallback')
    key=(str(Path(path).resolve()),device)
    if key not in _CACHE:
        data=torch.load(path,map_location=device,weights_only=True)
        if data.get('training_steps',0)<=0:raise ValueError('Untrained checkpoint is not a baseline')
        net=EnergyNet().to(device);net.load_state_dict(data['model_state_dict']);net.eval()
        _CACHE[key]=(net,data['mean'].to(device),data['std'].to(device))
    return _CACHE[key]


def maps(shape,key,p):
    rr,tt=selected_frames(shape,key,30,p['max_frames'],'Energy/frames')
    masks=rng(key,'Energy/message-whitening').integers(0,2,(len(rr),16)).astype(np.float32)
    return rr,tt,masks


def embed(x,key,bits,p,model_path,device='cuda:0'):
    net,mean,std=load_model(model_path,device);rr,tt,masks=maps(x.shape,key,p)
    y=x.copy()
    with torch.no_grad():
        for start in range(0,len(rr),256):
            stop=start+256;r,t=rr[start:stop],tt[start:stop]
            values=x[r[:,None],t[:,None]+np.arange(30)]
            tensor=torch.as_tensor(values,dtype=torch.float32,device=device)
            z=(spectrum(tensor)-mean)/std
            b=torch.as_tensor(np.logical_xor(bits[None],masks[start:stop]),dtype=torch.float32,device=device)
            marked,_=net.encode(z,b);marked=z+p['residual_scale']*(marked-z)
            output=time_domain(marked,mean,std).cpu().numpy().astype(float)
            y[r[:,None],t[:,None]+np.arange(30)]=output
    return y,dict(model_path=str(model_path),window=30,model_shared_not_per_candidate=True),{},dict(
        frames=len(rr),window=30,information_bits=16,CUDA=True,
        untouched_tail_steps=x.shape[1]%30,residual_scale=p['residual_scale'],
        model_bytes=Path(model_path).stat().st_size,training='source-bound CUDA checkpoint; dynamic loss and native round-trip',
        adaptation='16-bit random messages, key-whitened per nonoverlapping real temporal window; no expected-message detector input')


def decode(x,key,p,model_path,device='cuda:0'):
    net,mean,std=load_model(model_path,device);rr,tt,masks=maps(x.shape,key,p)
    total=np.zeros(16);n=0
    with torch.no_grad():
        for start in range(0,len(rr),256):
            stop=start+256;r,t=rr[start:stop],tt[start:stop]
            v=torch.as_tensor(x[r[:,None],t[:,None]+np.arange(30)],dtype=torch.float32,device=device)
            logits=net.decode((spectrum(v)-mean)/std).cpu().numpy()
            total+=(logits*(1-2*masks[start:stop])).sum(0);n+=len(r)
    bits=np.where(total==0,-1,(total>0).astype(int)).tolist()
    return dict(bits=bits,frames=n,mean_signed_logits=(total/max(n,1)).tolist())
