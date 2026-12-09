"""One seed per compatible source; numerical axes, genuine CUDA optimization."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import domain_expansion_v5 as run
from watermark.benchmark.domain_neural_v5 import layout
from watermark.benchmark.common import Incompatible

def train(did,name,device):
    import torch
    from torch.nn import functional as F
    from watermark.neural_v12 import PhysicsNet,FIXED_BITS,anomaly_correlation_loss
    from watermark.energy_frequency_v11 import EnergyNet,spectrum,time_domain
    folder=run.OUT/'training'/did/name;path=folder/'checkpoint.pt'
    if path.exists():print('REUSE_TRAINED',did,name,flush=True);return
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context(did,'train')
    try:maps=layout(name,a,m,did,idx,limit=1024)
    except Incompatible as e:run.write(folder/'incompatible.json',dict(reason=str(e)));print('INCOMPATIBLE_TRAIN',did,name,str(e),flush=True);return
    torch.set_num_threads(2);torch.cuda.set_device(device);torch.manual_seed(5617);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    mask=maps>=0;values=np.where(mask,matrix.ravel()[np.maximum(maps,0)],0).astype(np.float32)
    physics=name=='Physics-aware';net=(PhysicsNet() if physics else EnergyNet()).to(device)
    x=torch.as_tensor(values,device=device);valid=torch.as_tensor(mask,dtype=torch.float32,device=device)
    if physics:
        mean=x[valid.bool()].mean();std=x[valid.bool()].std().clamp_min(1.)
        # Training-only spatial climatology, one first-variable mean per physical location.
        alltrain=a['values'][idx]
        if did=='D04':cl=rep.encode(alltrain).mean(axis=1,keepdims=True);cl=np.broadcast_to(cl,alltrain.shape).reshape(-1)
        else:cl=rep.encode(alltrain).mean(axis=(0,2),keepdims=True);cl=np.broadcast_to(cl,alltrain.shape).reshape(-1)
        climate=torch.as_tensor(np.where(mask,cl[np.maximum(maps,0)],0),dtype=torch.float32,device=device)
    else:
        spec=spectrum(x);mean=spec.mean(0,keepdim=True);std=spec.std(0,keepdim=True).clamp_min(1.)
    steps=1500 if physics else 1200;optim=torch.optim.Adam(net.parameters(),lr=.001);start=time.monotonic();logs=[];folder.mkdir(parents=True,exist_ok=True)
    run.write(folder/'plan.json',dict(dataset=did,method=name,steps=steps,seed=5617,batch_size=64,device=device,training_rows=idx.tolist(),prepared_sha256=run.sha(run.directory(did)/'prepared.npz'),normalization='training numerical ticks only',loss='marked/inverse-clean BCE + normalizedMSE + training-climate anomaly correlation after750steps' if physics else 'FFT messageBCE + time residual MSE + latent consistency',selection='final checkpoint only, no calibration or validation outcome selection',scope='one initialization, short declared schedule; failed detection remains a result'))
    fixed=torch.as_tensor(FIXED_BITS,dtype=torch.float32,device=device)
    for step in range(1,steps+1):
        ix=torch.randint(len(x),(min(64,max(1,len(x))),),device=device);v=x[ix]
        if physics:
            mm=valid[ix,None];z=((v[:,None]-mean)/std)*mm;bb=fixed.expand(len(v),-1);rawout=net.encode(z,mm,bb,std,10)*std+mean
            rounded=rawout+(torch.round(rawout)-rawout).detach();marked=net.decode(((rounded-mean)/std)*mm,mm);clean=net.decode(z,mm)
            loss=F.binary_cross_entropy_with_logits(marked,bb)+F.binary_cross_entropy_with_logits(clean,1-bb)+.01*(((rounded[:,0]-v)*valid[ix])**2).mean()/100
            if step>750:loss+=anomaly_correlation_loss(v[:,None],rounded,climate[ix,None],mm)
        else:
            bb=torch.randint(0,2,(len(v),16),device=device).float();z=(spectrum(v)-mean)/std;rawout,latent=net.encode(z,bb);rawtime=time_domain(rawout,mean,std)
            bounded=v+10*torch.tanh((rawtime-v)/10);rounded=bounded+(torch.round(bounded)-bounded).detach();spectral=(spectrum(rounded)-mean)/std;marked=net.decode(spectral+torch.randn_like(spectral)*.01)
            latent2=net.encoder_features(torch.cat([spectral,bb.reshape(-1,1,4,4)*2-1],1));loss=F.binary_cross_entropy_with_logits(marked,bb)+.01*F.mse_loss(rounded,v)/100+.01*F.mse_loss(latent2,latent)
        if not torch.isfinite(loss):raise ValueError('Nonfinite neural loss')
        optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optim.step()
        if step%100==0:
            row=dict(step=step,loss=float(loss.detach()),bit_accuracy=float(((marked>0)==bb.bool()).float().mean()),seconds=time.monotonic()-start);logs.append(row);run.write(folder/'learning_curve.json',logs);print(did,name,row,flush=True)
    torch.save(dict(kind='physics' if physics else 'energy',model_state_dict=net.state_dict(),mean=mean,std=std,training_steps=steps,seed=5617),path)
    run.write(folder/'summary.json',dict(status='trained_CUDA',checkpoint_sha256=run.sha(path),device=device,GPU=torch.cuda.get_device_name(device),elapsed_seconds=time.monotonic()-start,steps=steps,seed=5617,training_windows=len(maps),source_code_sha256=run.sha(Path(__file__))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=list(run.IDS));p.add_argument('--methods',nargs='+',default=['Physics-aware','Energy-frequency-NN']);p.add_argument('--device',default='cuda:1');args=p.parse_args()
    for did in args.datasets:
        for name in args.methods:train(did,name,args.device)
