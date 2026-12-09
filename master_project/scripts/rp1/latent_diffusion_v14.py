"""Small CUDA latent diffusion with source-derived TabWak seed construction.

The decoder is a fitted linear PCA map, hence inversion is its explicit linear
projection; no saved true latent is supplied to the detector. This is a disclosed
numeric-sequence adaptation, not the authors' neural AE/TabSyn implementation.
"""
import hashlib,time
import numpy as np
import torch
from scipy.special import ndtr,ndtri
import generation_adapters_v14 as a
g=a.g


class Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__();self.site=torch.nn.Embedding(4,8)
        self.net=torch.nn.Sequential(torch.nn.Linear(16+32+8,128),torch.nn.SiLU(),torch.nn.Linear(128,128),torch.nn.SiLU(),torch.nn.Linear(128,16))
    def forward(self,x,t,site):
        f=torch.exp(torch.linspace(0,-np.log(10000),16,device=x.device));theta=t[:,None]*f[None,:]
        return self.net(torch.cat([x,torch.sin(theta),torch.cos(theta),self.site(site)],1))


def cuda(device):
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(2);torch.cuda.set_device(torch.device(device));torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch.device(device)


def schedule(device):
    #100 steps with terminal cumulative alpha near .006, fixed before fitting.
    betas=torch.linspace(.0001,.1,100,device=device);return torch.cat([torch.ones(1,device=device),torch.cumprod(1-betas,0)])


def train(device='cuda:1'):
    device=cuda(device);folder=a.OUT/'diffusion';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'checkpoint.pt').exists():raise FileExistsError(folder/'checkpoint.pt')
    torch.manual_seed(14021);torch.cuda.manual_seed_all(14021);net=Denoiser().to(device);opt=torch.optim.Adam(net.parameters(),lr=.001)
    lat=[];site=[];vl=[];vs=[]
    for j in range(4):
        data=np.load(a.OUT/'models'/f'site{j}'/'training.npz');lat.append(data['latent']);site.extend([j]*len(data['latent']));vl.append(data['validation_latent']);vs.extend([j]*len(data['validation_latent']))
    x=torch.tensor(np.concatenate(lat),dtype=torch.float32,device=device);ss=torch.tensor(site,device=device)
    val=torch.tensor(np.concatenate(vl),dtype=torch.float32,device=device);vss=torch.tensor(vs,device=device);alphas=schedule(device);logs=[];started=time.monotonic()
    for step in range(1,3001):
        ix=torch.randint(len(x),(256,),device=device);t=torch.randint(1,101,(256,),device=device);noise=torch.randn_like(x[ix]);at=alphas[t,None]
        noisy=at.sqrt()*x[ix]+(1-at).sqrt()*noise;pred=net(noisy,t.float(),ss[ix]);loss=(pred-noise).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        if step%300==0:
            with torch.no_grad():
                gen=torch.Generator(device=device).manual_seed(14991);tt=torch.randint(1,101,(len(val),),generator=gen,device=device);nn=torch.randn(val.shape,generator=gen,device=device);at=alphas[tt,None]
                vv=(net(at.sqrt()*val+(1-at).sqrt()*nn,tt.float(),vss)-nn).square().mean()
            log=dict(step=step,train_noise_MSE=float(loss.detach()),validation_noise_MSE=float(vv),seconds=time.monotonic()-started);logs.append(log);print('diffusion',log,flush=True)
    torch.save(dict(model=net.state_dict(),training_seed=14021,steps=3000,latent_dim=16,sites=4),folder/'checkpoint.pt')
    g.write_csv(folder/'training.csv',logs);g.dump(folder/'training.json',dict(CUDA=True,device=torch.cuda.get_device_name(device),steps=3000,seed=14021,selection='fixed last step; validation diagnostic only',
        parameters=sum(p.numel() for p in net.parameters()),checkpoint_sha256=g.sha(folder/'checkpoint.pt'),source_sha256=g.sha(__file__),seconds=time.monotonic()-started))


def load(device):
    device=cuda(device);net=Denoiser().to(device);checkpoint=torch.load(a.OUT/'diffusion/checkpoint.pt',map_location=device,weights_only=True);net.load_state_dict(checkpoint['model']);net.eval()
    return net,schedule(device),device


def transform(z,site,net,alphas,device,inverse=False):
    x=torch.as_tensor(np.array(z),dtype=torch.float32,device=device);ss=torch.full((len(x),),site,dtype=torch.long,device=device)
    # Same deterministic DDIM grid in both directions; inverse is approximate.
    times=range(0,100) if inverse else range(100,0,-1)
    with torch.no_grad():
        for t in times:
            to=t+1 if inverse else t-1;tt=torch.full((len(x),),float(max(t,1)),device=device)
            noise=net(x,tt,ss);pred=(x-(1-alphas[t]).sqrt()*noise)/alphas[t].sqrt()
            x=alphas[to].sqrt()*pred+(1-alphas[to]).sqrt()*noise
    return x.cpu().numpy().astype(float)


def tabwak_noise(n,key,rng):
    bits=rng.integers(0,2,(n,8));perm=np.random.default_rng(a.seed(key)).permutation(16);cloned=np.concatenate([bits,bits],1)[:,perm]
    u=(rng.random((n,16))+cloned)/2
    return ndtri(np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps))


def tabwak_scores(recovered,key):
    perm=np.random.default_rng(a.seed(key)).permutation(recovered.shape[1]);bits=(recovered[:,np.argsort(perm)]>=0).astype(int)
    return (bits[:,:8]==bits[:,8:]).mean(1)


def generate(site,n,rng,net,alphas,device,key=None):
    noise=rng.standard_normal((n,16)) if key is None else tabwak_noise(n,key,rng)
    z=transform(noise,site,net,alphas,device);q=a.encode_latent(z,a.model(site))
    return q,noise


def recover(q,site,net,alphas,device):
    # Detection accepts saved native data only. Ground-truth noise is never read.
    z=a.decode_latent(q,a.model(site));return transform(z,site,net,alphas,device,inverse=True)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:1');args=ap.parse_args();train(args.device)
