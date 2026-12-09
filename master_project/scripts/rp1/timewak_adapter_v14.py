"""TimeWak adaptation: real temporal chains, four variables, BDIA inversion.

Small convolutional denoiser replaces Diffusion-TS; HMAC-derived permutations
implement the paper's secret-key interface. No auxiliary true noise is detected.
"""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtri
import generation_adapters_v14 as a
from latent_diffusion_v14 import cuda
g=a.g;OUT=a.OUT/'timewak';GAMMA=.99


def permutations(key):
    rng=np.random.default_rng(a.seed(key));return np.array([rng.permutation(4) for _ in range(480)]),np.array([rng.permutation(480) for _ in range(4)])


def marked_noise(n,key,rng,interval):
    feature,temporal=permutations(key);bits=np.empty((n,480,4),np.uint8)
    for t in range(480):
        bits[:,t]=rng.integers(0,2,(n,4)) if t%interval==0 else bits[:,t-1,feature[t]]
    shuffled=np.stack([bits[:,temporal[j],j] for j in range(4)],2)
    return ndtri(np.clip((rng.random(shuffled.shape)+shuffled)/2,1e-12,1-1e-12))


def scores(noise,key,interval):
    feature,temporal=permutations(key);bits=np.stack([(noise[:,np.argsort(temporal[j]),j]>=0) for j in range(4)],2)
    return np.stack([(bits[:,t]==bits[:,t-1,feature[t]]).mean(1) for t in range(1,480) if t%interval],1).mean(1)


class Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__();self.time=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.SiLU(),torch.nn.Linear(32,32));self.input=torch.nn.Conv1d(4,32,3,padding=1)
        self.blocks=torch.nn.ModuleList([torch.nn.Conv1d(32,32,3,padding=d,dilation=d) for d in (1,4,16,32)]);self.output=torch.nn.Conv1d(32,4,1)
    def forward(self,x,t):
        f=torch.exp(torch.linspace(0,-np.log(10000),8,device=x.device));theta=t[:,None]*f;emb=self.time(torch.cat([theta.sin(),theta.cos()],1))[:,:,None]
        h=self.input(x.transpose(1,2))+emb
        for layer in self.blocks:h=h+torch.nn.functional.silu(layer(torch.nn.functional.silu(h)))
        return self.output(h).transpose(1,2)


def schedule(device):return torch.cumprod(1-torch.linspace(.0001,.1,100,device=device),0)


def coefficients(alpha,t):
    at=(alpha[t-1]/alpha[t]).sqrt();bt=(1-alpha[t-1]).sqrt()-at*(1-alpha[t]).sqrt()
    an=(alpha[t]/alpha[t+1]).sqrt();bn=(1-alpha[t]).sqrt()-an*(1-alpha[t+1]).sqrt()
    return at,bt,an,bn


def step(alpha,t,higher,current,eps):
    at,bt,an,bn=coefficients(alpha,t)
    return GAMMA*higher+(at-GAMMA/an)*current+(bt+GAMMA*bn/an)*eps


def reverse_step(alpha,t,lower,current,eps):
    at,bt,an,bn=coefficients(alpha,t)
    return lower/GAMMA-(at*current+bt*eps)/GAMMA+current/an-bn/an*eps


def transform(values,net,alpha,device,inverse=False):
    outputs=[]
    with torch.no_grad():
        for batch in range(0,len(values),64):
            current=torch.as_tensor(values[batch:batch+64],dtype=torch.float32,device=device);other=current.clone()
            for t in (range(1,99) if inverse else range(99,0,-1)):
                eps=net(current,torch.full((len(current),),float(t),device=device))
                if not inverse and t==99:
                    at=(alpha[98]/alpha[99]).sqrt();bt=(1-alpha[98]).sqrt()-at*(1-alpha[99]).sqrt();new=at*current+bt*eps
                elif inverse:new=reverse_step(alpha,t,other,current,eps)
                else:new=step(alpha,t,other,current,eps)
                other,current=current,new
            outputs.append(current.cpu().numpy().astype(float))
    return np.concatenate(outputs)


def initialize():
    if (OUT/'protocol.json').exists():raise FileExistsError(OUT/'protocol.json')
    author=g.OUT/'remaining10/author_code/TimeWak/Models/interpretable_diffusion/gaussian_diffusion.py'
    g.dump(OUT/'protocol.json',dict(created_utc=g.base.now(),source='https://proceedings.neurips.cc/paper_files/paper/2025/file/c95dc519123f890fe146478834809b29-Paper-Conference.pdf',
        author_code_sha256=g.sha(author),code_sha256=g.sha(__file__),generation_protocol_sha256=g.sha(a.OUT/'protocol.json'),
        retained='Temporal chained quantile signs across four real time-series variables;keyed feature/time permutations;BDIA .99 forward and approximate inverse without true boundary auxiliary.',
        adaptations='Four SST locations replace original datasets;small4-block convolutional noise predictor replaces Diffusion-TS;training-only seasonal residual normalization;100linear-beta steps;HMAC-derived secret permutations.',
        training='1982-2006 continuous480day windows,stride14;2007-2010 validation diagnostic;3000steps,seed14031,batch32,Adam .001,fixedlastcheckpoint;CUDA only.',
        evaluation='128 joint480day4-variable sequences;score365days2025;2intervals8/16,3repeats;20unmarked calibration sets per interval;max+nextafter threshold beforetests;no physical clipping.',
        limits='Mechanism adaptation,not author model reproduction;not tested attacks or theoretical inversion bound;four-site generated sequences,not full grid or new main23 member.'))


def train(device):
    device=cuda(device)
    if (OUT/'checkpoint.pt').exists():raise FileExistsError(OUT/'checkpoint.pt')
    dates=np.load(g.core.REF/'dates.npy');raw=np.load(g.core.REF/'original_packed.npy',mmap_mode='r');doy=g.science.calendar(dates)[2];models=[a.model(j) for j in range(4)]
    x=np.stack([np.asarray(raw[:,int(m['cell'])],float)*float(m['scale'])-m['seasonal_C'][doy] for m in models],1)
    tm=dates<np.datetime64('2007-01-01');mean=x[tm].mean(0);std=x[tm].std(0);x=(x-mean)/std
    def windows(mask):
        ix=np.flatnonzero(mask);starts=np.arange(ix[0],ix[-1]-479,14);return np.stack([x[i:i+480] for i in starts]),dates[starts].astype(str)
    xx,starts=windows(tm);vv,vstarts=windows((dates>=np.datetime64('2007-01-01'))&(dates<np.datetime64('2011-01-01')))
    np.savez_compressed(OUT/'normalization.npz',mean=mean,std=std,target_seasonal=np.stack([m['target_mean_C'] for m in models],1),scale=float(models[0]['scale']),train_starts=starts,validation_starts=vstarts)
    torch.manual_seed(14031);torch.cuda.manual_seed_all(14031);net=Denoiser().to(device);opt=torch.optim.Adam(net.parameters(),lr=.001);alpha=schedule(device)
    xx=torch.tensor(xx,dtype=torch.float32,device=device);vv=torch.tensor(vv,dtype=torch.float32,device=device);logs=[];start=time.monotonic()
    for n in range(1,3001):
        ix=torch.randint(len(xx),(32,),device=device);t=torch.randint(0,100,(32,),device=device);eps=torch.randn_like(xx[ix]);at=alpha[t,None,None]
        loss=(net(at.sqrt()*xx[ix]+(1-at).sqrt()*eps,t.float())-eps).square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        if n%300==0:
            with torch.no_grad():
                gen=torch.Generator(device=device).manual_seed(14992);t=torch.randint(0,100,(len(vv),),generator=gen,device=device);eps=torch.randn(vv.shape,generator=gen,device=device);at=alpha[t,None,None]
                vl=(net(at.sqrt()*vv+(1-at).sqrt()*eps,t.float())-eps).square().mean()
            row=dict(step=n,train_loss=float(loss.detach()),validation_loss=float(vl),seconds=time.monotonic()-start);logs.append(row);print(row,flush=True)
    torch.save(net.state_dict(),OUT/'checkpoint.pt');g.write_csv(OUT/'training.csv',logs)
    g.dump(OUT/'training.json',dict(CUDA=True,device=torch.cuda.get_device_name(device),seed=14031,steps=3000,parameters=sum(p.numel() for p in net.parameters()),checkpoint_sha256=g.sha(OUT/'checkpoint.pt'),normalization_sha256=g.sha(OUT/'normalization.npz'),code_sha256=g.sha(__file__)))


def run(device):
    device=cuda(device);net=Denoiser().to(device);net.load_state_dict(torch.load(OUT/'checkpoint.pt',map_location=device,weights_only=True));net.eval();alpha=schedule(device);norm=dict(np.load(OUT/'normalization.npz'))
    def generate(noise):return a.native(transform(noise,net,alpha,device)*norm['std']+norm['mean']+norm['target_seasonal'],float(norm['scale']))
    def recover(q):return transform((q.astype(float)*float(norm['scale'])-norm['target_seasonal']-norm['mean'])/norm['std'],net,alpha,device,True)
    cal={8:[],16:[]}
    for i in range(20):
        q=generate(np.random.default_rng(141000+i).standard_normal((128,480,4)));recovered=recover(q)
        for interval in cal:cal[interval].append(float(scores(recovered,a.secret(f'TimeWak/cal/H{interval}',i),interval).mean()))
    thresholds={h:float(np.nextafter(max(v),np.inf)) for h,v in cal.items()};g.dump(OUT/'calibration.json',dict(scores=cal,thresholds=thresholds))
    for interval in (8,16):
        for i in range(3):
            folder=OUT/'runs'/f'h{interval}'/f'r{i:03d}';folder.mkdir(parents=True,exist_ok=True)
            key=a.secret(f'TimeWak/test/H{interval}',i);wrong=a.secret(f'TimeWak/wrong/H{interval}',i)
            noise=np.random.default_rng(142000+i).standard_normal((128,480,4));marked=marked_noise(128,key,np.random.default_rng(142000+i),interval)
            uq,mq=generate(noise),generate(marked);ur,mr=recover(uq),recover(mq);ss=dict(marked=float(scores(mr,key,interval).mean()),unmarked=float(scores(ur,key,interval).mean()),wrong_key=float(scores(mr,wrong,interval).mean()))
            np.savez_compressed(folder/'data.npz',unmarked=uq,marked=mq,unmarked_noise_audit_only=noise,marked_noise_audit_only=marked,recovered_unmarked=ur,recovered_marked=mr)
            det=dict(scores=ss,threshold=thresholds[interval],accepted={k:v>=thresholds[interval] for k,v in ss.items()},inversion_RMS_unmarked=float(np.sqrt(np.mean((noise-ur)**2))),inversion_RMS_marked=float(np.sqrt(np.mean((marked-mr)**2))))
            g.dump(folder/'detection.json',det);rows=[]
            for site in range(4):
                for kind,q in [('generated_unmarked',uq),('generated_marked',mq)]:
                    m=a.model(site);sci,_,_=a.science(q[:,:,site],m);rows.append(dict(site=site,kind=kind,**sci,**a.quality(q[:,:,site],m)))
            g.dump(folder/'science.json',dict(rows=rows));g.dump(folder/'metadata.json',dict(interval=interval,repeat=i,main23_member=False,rows=128,variables=4,checkpoint_sha256=g.sha(OUT/'checkpoint.pt'),data_sha256=g.sha(folder/'data.npz'),detector_inputs='native data,model,normalization,key;no true boundary/noise auxiliary'))
            print('TimeWak',interval,i,det,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['initialize','train','run']);ap.add_argument('--device',default='cuda:3');args=ap.parse_args()
    if args.stage=='initialize':initialize()
    elif args.stage=='train':train(args.device)
    else:run(args.device)
