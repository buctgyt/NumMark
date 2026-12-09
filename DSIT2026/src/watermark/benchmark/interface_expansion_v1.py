"""Versioned parameter/interface adaptations; frozen historical code is untouched."""
import hashlib
import numpy as np
from scipy.fft import dctn,idctn
from . import literature_adapters_v8 as lit
from .common import legacy,Incompatible
from .domain_methods_v5 import spatial_layout
from .domain_neural_v5 import temporal_layout
from .legacy_adapters_v4 import make_method
from ..literature_v20 import dem_carrier

def payload_bits(payload,n):return lit.bits(payload)[:n]
def windows(segments,length):
    return np.asarray([np.arange(i,i+length) for start,end in segments
                       for i in range(start,end-length+1,length)],int).reshape(-1,length)

class ECG:
    name="ECGMetadata";null_kind="wrong_key_fixed_original_statistics"
    def __init__(self,segments,length,information_bits,power=.5):
        self.length=length;self.information_bits=information_bits;self.coded=information_bits//4*7
        self.block=3*self.coded;self.power=power;self.maps=windows(segments,length)
        if not len(self.maps) or self.block>length:raise Incompatible("No complete ECG FFT/Hamming block")
        self.p=dict(length=length,information_bits=information_bits,coded_bits=self.coded,block=self.block,power=power,records=len(self.maps),profile="robust-layer-only-parameter-interface-v1")
        self.original_required=True
    def transform(self,x,key):
        shift=int(lit.generator(key,"ecg-start").integers(self.length))
        v=np.roll(x[self.maps],-shift,axis=1);n=self.length//self.block
        f=np.fft.rfft(v[:,:n*self.block].reshape(len(v),n,self.block,x.shape[-1]),axis=2,norm="ortho")
        return v.copy(),f,np.abs(f[:,:,1:self.coded+1]).mean(axis=1),shift
    def mask(self,key):return lit.generator(key,"ecg-test-id-mask").integers(0,2,self.information_bits)
    def embed(self,x,key,payload):
        rolled,f,beta,shift=self.transform(x,key);w=2*lit.hamming_encode(payload_bits(payload,self.information_bits)^self.mask(key))-1
        old=f[:,:,1:self.coded+1].copy()
        f[:,:,1:self.coded+1]=np.maximum(0,np.abs(old)+self.power*w[None,None,:,None])*np.exp(1j*np.angle(old))
        chunks=np.fft.irfft(f,n=self.block,axis=2,norm="ortho");n=chunks.shape[1]
        rolled[:,:n*self.block]=chunks.reshape(len(rolled),n*self.block,x.shape[-1])
        y=x.copy();y[self.maps]=np.roll(rolled,shift,axis=1)
        return y,dict(beta=beta.tolist(),**self.p),dict(segments_per_record=n,beta_values=beta.size)
    def detect(self,x,key,payload,side):
        _,_,now,_=self.transform(x,key);delta=(now-np.asarray(side["beta"])).mean(axis=(0,2))
        coded=(delta>0).astype(int);out=lit.hamming_decode(coded)^self.mask(key)
        w=2*lit.hamming_encode(payload_bits(payload,self.information_bits)^self.mask(key))-1
        return lit.recovery(out,payload_bits(payload,self.information_bits),score=float(delta@w/(self.coded*self.power)))

class Shehab:
    name="Shehab";null_kind="wrong_key";original_required=False
    def __init__(self,ids,partitions,information_bits):
        self.pk=np.array([np.frombuffer(hashlib.sha256(str(i).encode()).digest()[:12],dtype=">u4") for i in ids],np.uint32)
        self.m=partitions;self.information_bits=information_bits
        self.p=dict(partitions=partitions,minimum=10,information_bits=information_bits,max_sweeps=2,field_index=0,normalize=True,
                    profile="single-attribute-parameter-interface-v1")
    def embed(self,x,key,payload):
        v=x[:,0].astype(float);center=float(np.median(v));scale=max(float(v.std()),1.)
        profile=dict(mesh_initial=1.,mesh_cap=1.,mesh_expand=2.,mesh_contract=.5,mesh_tolerance=.01,
                     improvement_tolerance=1e-12,alpha_f=1.,max_sweeps=2)
        out,side,diag=legacy("shehab_v083.method").embed(self.pk,(v-center)/scale,payload_bits(payload,self.information_bits),
                      key,np.full(len(v),-10/scale),np.full(len(v),10/scale),profile,m=self.m,minimum=10)
        y=x.copy();y[:,0]=out*scale+center
        return y,side,dict(diag,normalization_center=center,normalization_scale=scale)
    def detect(self,x,key,payload,side):
        r=legacy("shehab_v083.method").detect(self.pk,x[:,0],key,side)
        return lit.recovery([-1 if b is None else b for b in r["bits"]],payload_bits(payload,self.information_bits))

class DEM:
    name="DEM-DCT";information_bits=8;null_kind="wrong_key";original_required=True
    def __init__(self,a,m,idx,original):
        self.maps=spatial_layout(a,m,"D18",idx,size=4,allow_mask=False,max_patches=128)
        self.original=original;self.iy=np.array(sorted(np.ndindex(4,4),key=lambda ij:(sum(ij),ij[0] if sum(ij)%2 else -ij[0]))[7:15])
        self.p=dict(size=4,information_bits=8,coefficients=self.iy.tolist(),blocks=len(self.maps),
                    terrain_HVS_replaced=True,profile="native-4x4-residual-DCT-parameter-interface-v1")
    def embed(self,x,key,payload):
        bb=payload_bits(payload,8);order,sign=dem_carrier(key,len(self.maps),8)
        co=np.zeros(self.maps.shape);co[:,self.iy[:,0],self.iy[:,1]]=20*sign*(2*bb[order]-1)
        delta=idctn(co,axes=(-2,-1),norm="ortho")
        delta*=np.minimum(1,10/np.maximum(np.max(abs(delta),axis=(1,2)),1e-15))[:,None,None]
        y=x.copy();y.ravel()[self.maps]=x.ravel()[self.maps]+delta
        return y,{},dict(native_blocks=len(self.maps))
    def detect(self,x,key,payload,side):
        co=dctn((x-self.original).ravel()[self.maps],axes=(-2,-1),norm="ortho")
        order,sign=dem_carrier(key,len(self.maps),8);v=(co[:,self.iy[:,0],self.iy[:,1]]*sign).mean(0)
        bb=np.full(8,-1,int);bb[order]=np.where(abs(v)>1e-10,v>0,-1)
        return lit.recovery(bb,payload_bits(payload,8))

class Legacy:
    def __init__(self,name,x,ids,names,did,fit,metadata,times,original):
        self.inner=make_method(name,x,ids,names,did+"/interface-v1",fit,metadata,sample_index=times)
        self.name=name;self.information_bits=self.inner.information_bits;self.original=original
        self.original_required=self.inner.capability.get("original_access",False);self.null_kind="wrong_key"
        self.p=dict(profile="original-method-real-time-interface-v1")
    def embed(self,x,key,payload):return self.inner.embed(x,key,payload)
    def detect(self,x,key,payload,side):
        r=self.inner.detect(x,key,side,None)
        return lit.recovery(r["bits"],payload_bits(payload,self.information_bits))

class Energy:
    name="Energy-frequency-NN";information_bits=16;null_kind="wrong_key";original_required=False
    def __init__(self,a,m,idx,length,path,device="cuda:1"):
        import torch
        from ..energy_frequency_v11 import EnergyNet
        self.torch=torch;self.device=device;self.length=length;self.maps=temporal_layout(a,m,idx,length=length,limit=128)
        self.data=torch.load(path,map_location=device,weights_only=True)
        assert self.data["length"]==length and self.data["training_steps"]>0
        self.net=EnergyNet().to(device);self.net.load_state_dict(self.data["model_state_dict"]);self.net.eval()
        self.p=dict(length=length,checkpoint=str(path),training_steps=self.data["training_steps"],information_bits=16,
                    fft_bins=length//2+1,padding_role="zero frequency slots, no invented temporal samples",profile="frequency-grid-short-window-v1")
    @staticmethod
    def spectrum(x):
        import torch
        from torch.nn import functional as F
        f=torch.fft.rfft(x,norm="ortho");z=torch.stack([f.real,f.imag],1)
        return F.pad(z,(0,16-z.shape[-1])).reshape(-1,2,4,4)
    @staticmethod
    def inverse(z,mean,std,length):
        import torch
        f=(z*std+mean).reshape(-1,2,16)[:,:,:length//2+1]
        return torch.fft.irfft(torch.complex(f[:,0],f[:,1]),n=length,norm="ortho")
    def mapping(self,key):
        rr=lit.generator(key,"energy-interface-windows")
        return self.maps[np.sort(rr.choice(len(self.maps),min(64,len(self.maps)),replace=False))]
    def embed(self,x,key,payload):
        t=self.torch;maps=self.mapping(key);v=t.as_tensor(x.ravel()[maps],dtype=t.float32,device=self.device)
        mean,std=self.data["mean"],self.data["std"]
        bb=np.logical_xor(payload_bits(payload,16)[None],lit.generator(key,"energy-interface-whitening").integers(0,2,(len(v),16)))
        with t.no_grad():
            z=(self.spectrum(v)-mean)/std
            enc,_=self.net.encode(z,t.as_tensor(bb,dtype=t.float32,device=self.device))
            raw=self.inverse(enc,mean,std,self.length);y=t.round(v+10*t.tanh((raw-v)/10)).cpu().numpy()
        out=x.copy();out.ravel()[maps]=y
        return out,{},dict(frames=len(maps),checkpoint=self.p["checkpoint"],training_steps=self.p["training_steps"])
    def detect(self,x,key,payload,side):
        t=self.torch;maps=self.mapping(key);v=t.as_tensor(x.ravel()[maps],dtype=t.float32,device=self.device)
        with t.no_grad():
            logits=self.net.decode((self.spectrum(v)-self.data["mean"])/self.data["std"])
            masks=lit.generator(key,"energy-interface-whitening").integers(0,2,(len(v),16))
            out=(logits*t.as_tensor(1-2*masks,device=self.device)).sum(0).cpu().numpy()
        return lit.recovery(np.where(out==0,-1,out>0).astype(int),payload_bits(payload,16))

def train_energy(x,maps,length,path,write,device="cuda:1",steps=1200):
    import torch,time
    from torch.nn import functional as F
    from ..energy_frequency_v11 import EnergyNet
    torch.set_num_threads(2);torch.cuda.set_device(device);torch.manual_seed(5617)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    values=torch.as_tensor(x.ravel()[maps],dtype=torch.float32,device=device)
    net=EnergyNet().to(device);spec=Energy.spectrum(values)
    mean=spec.mean(0,keepdim=True);std=spec.std(0,keepdim=True).clamp_min(1)
    optim=torch.optim.Adam(net.parameters(),lr=.001);logs=[];start=time.monotonic()
    path.parent.mkdir(parents=True,exist_ok=True)
    for step in range(1,steps+1):
        ix=torch.randint(len(values),(min(64,len(values)),),device=device);v=values[ix]
        bb=torch.randint(0,2,(len(v),16),device=device).float()
        z=(Energy.spectrum(v)-mean)/std;enc,latent=net.encode(z,bb);raw=Energy.inverse(enc,mean,std,length)
        bounded=v+10*torch.tanh((raw-v)/10);rounded=bounded+(torch.round(bounded)-bounded).detach()
        spectral=(Energy.spectrum(rounded)-mean)/std;pred=net.decode(spectral+torch.randn_like(spectral)*.01)
        latent2=net.encoder_features(torch.cat([spectral,bb.reshape(-1,1,4,4)*2-1],1))
        loss=F.binary_cross_entropy_with_logits(pred,bb)+.01*F.mse_loss(rounded,v)/100+.01*F.mse_loss(latent2,latent)
        if not torch.isfinite(loss):raise ValueError("Nonfinite Energy loss")
        optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optim.step()
        if step%200==0:
            logs.append(dict(step=step,loss=float(loss.detach()),bit_accuracy=float(((pred>0)==bb.bool()).float().mean()),seconds=time.monotonic()-start))
            write(path.parent/"learning_curve.json",logs)
            print("ENERGY_TRAIN",path.parent.name,length,step,flush=True)
    torch.save(dict(model_state_dict=net.state_dict(),mean=mean,std=std,training_steps=steps,length=length,seed=5617),path)
    write(path.parent/"training_summary.json",dict(steps=steps,length=length,windows=len(maps),seconds=time.monotonic()-start,device=device,selection="final checkpoint only; training split normalization; no validation tuning"))
