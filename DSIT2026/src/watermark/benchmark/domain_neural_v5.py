"""CUDA-trained numerical spatial/temporal adapters, with explicit mappings."""
from pathlib import Path
import numpy as np
import torch
from .common import Incompatible
from .coverage4_methods import contiguous_windows
from .domain_methods_v5 import spatial_layout,bits
from ..literature_v11 import rng
from ..neural_v12 import PhysicsNet,FIXED_BITS
from ..energy_frequency_v11 import EnergyNet,spectrum,time_domain

def temporal_layout(a,m,idx,length=30,limit=512):
    shape=a['values'][idx].shape;p=shape[-1];all_maps=[]
    if len(shape)>=3:
        nt=shape[-2]
        if nt<length:raise Incompatible('Energy-frequency-NN needs at least30 genuine consecutive times within one entity/window')
        nseries=int(np.prod(shape[:-2]));blocks=nt//length
        for series in range(nseries):
            for field in range(p):
                for start in range(0,blocks*length,length):all_maps.append((series*nt+np.arange(start,start+length))*p+field)
    else:
        times=a.get('sample_index',a.get('time_hours'))
        if times is None and 'timestamp' in a:
            interval=m.get('sample_interval_seconds',600 if m.get('id')=='D16' else None)
            if interval is not None:
                seconds=np.asarray(a['timestamp']).astype('datetime64[s]').astype(np.int64);delta=seconds-seconds[0]
                if np.any(delta%int(interval)):raise ValueError('Timestamp not aligned with declared physical sample interval')
                times=delta//int(interval)
        if times is None:raise Incompatible('Energy-frequency-NN requires genuine ordered observations; unordered tables are incompatible')
        times=np.asarray(times)[idx];entity=np.asarray(a.get('entity',np.zeros(len(a['split']),int)))[idx]
        for e in np.unique(entity):
            windows=contiguous_windows(np.flatnonzero(entity==e),times,length)
            for field in range(p):all_maps.extend(windows*p+field)
    if not all_maps:raise Incompatible('No complete same-entity30step physical window')
    arr=np.asarray(all_maps,np.int64)
    if len(arr)>limit:arr=arr[np.linspace(0,len(arr)-1,limit,dtype=int)]
    return arr

def layout(name,a,m,did,idx,limit=512):
    if name=='Physics-aware':return spatial_layout(a,m,did,idx,max_patches=limit,allow_mask=True)
    return temporal_layout(a,m,idx,limit=limit)

class Neural:
    def __init__(self,name,x,a,m,did,idx,path,device='cuda:1'):
        self.name=name;self.shape=x.shape;self.maps=layout(name,a,m,did,idx,limit=128);self.path=Path(path);self.device=device
        if not self.path.exists():raise FileNotFoundError(f'Required trained CUDA checkpoint missing: {self.path}')
        if not torch.cuda.is_available():raise RuntimeError('CUDA required for neural watermark inference')
        torch.set_num_threads(1)
        data=torch.load(self.path,map_location=device,weights_only=True)
        if data['training_steps']<=0:raise ValueError('Untrained weights cannot be evaluated as a baseline')
        self.net=(PhysicsNet() if name=='Physics-aware' else EnergyNet()).to(device);self.net.load_state_dict(data['model_state_dict']);self.net.eval();self.data=data
        self.information_bits=100 if name=='Physics-aware' else 16
        self.p=dict(checkpoint=str(self.path),training_steps=data['training_steps'],scalar_bound_ticks=10,frame_limit=128,native_axes_preserved=True)
        self.capability=dict(literature_id='S03' if name=='Physics-aware' else 'S02',function='message',original_access=False,identity=name+'-CUDA-native-numeric-v5',secret_key=name!='Physics-aware',message_mode='fixed100bits-one-choice' if name=='Physics-aware' else 'arbitrary16bits',shared_model=True)
    def values(self,x,maps):
        valid=maps>=0;v=np.where(valid,x.ravel()[np.maximum(maps,0)],float(self.data['mean'].mean().cpu()))
        return torch.as_tensor(v,dtype=torch.float32,device=self.device),torch.as_tensor(valid,dtype=torch.float32,device=self.device)
    def mapping(self,key):
        # Public deterministic candidate support; key only selects a subset and message whitening.
        ids=np.sort(rng(key,'v5/neural/windows').choice(len(self.maps),min(64,len(self.maps)),replace=False))
        return self.maps[ids]
    def embed(self,x,key,payload):
        maps=self.mapping(key);v,mask=self.values(x,maps);mean,std=self.data['mean'],self.data['std'];out=x.copy()
        with torch.no_grad():
            if self.name=='Physics-aware':
                z=((v[:,None]-mean)/std)*mask[:,None];bb=torch.as_tensor(FIXED_BITS,dtype=torch.float32,device=self.device).expand(len(v),-1)
                y=self.net.encode(z,mask[:,None],bb,std,10)*std+mean;y=y[:,0]
            else:
                bb=np.logical_xor(bits(payload,16)[None],rng(key,'v5/Energy/whitening').integers(0,2,(len(v),16)))
                z=(spectrum(v)-mean)/std;encoded,_=self.net.encode(z,torch.as_tensor(bb,dtype=torch.float32,device=self.device));raw=time_domain(encoded,mean,std);y=v+10*torch.tanh((raw-v)/10)
            y=torch.round(y).cpu().numpy()
        valid=maps>=0;out.ravel()[maps[valid]]=y[valid]
        return out,dict(public_sampling_seed=key.hex(),checkpoint=str(self.path)),dict(CUDA=True,frames=len(maps),training_steps=self.data['training_steps'],fixed_message_independent_choices=1 if self.name=='Physics-aware' else 2**16,adaptation='Original convolution/UNet or FFT encoder/decoder architecture, native coordinate/time windows, train-only normalization, integer STE and10tick residual bound')
    def detect(self,x,key,side,original=None):
        if self.name=='Physics-aware':key=bytes.fromhex(side['public_sampling_seed'])
        maps=self.mapping(key);v,mask=self.values(x,maps);mean,std=self.data['mean'],self.data['std']
        with torch.no_grad():
            if self.name=='Physics-aware':logits=self.net.decode(((v[:,None]-mean)/std)*mask[:,None],mask[:,None])
            else:
                logits=self.net.decode((spectrum(v)-mean)/std)
                whitening=rng(key,'v5/Energy/whitening').integers(0,2,(len(v),16));logits*=torch.as_tensor(1-2*whitening,device=self.device)
            score=logits.sum(0).cpu().numpy()
        return dict(bits=np.where(score==0,-1,score>0).astype(int).tolist(),valid=True)
