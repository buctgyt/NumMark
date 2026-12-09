"""Energy recovery training: original network/FFT, wider explicit bounds, train split only."""
from pathlib import Path
import sys,time,json,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_refinement_v2 as base
A=base.audit;OUT=ROOT/'results/rp1_remaining_recovery_v6/energy_training'

def train(item):
 row,n=item
 import torch
 from torch.nn import functional as F
 from watermark.energy_frequency_v11 import EnergyNet
 from watermark.benchmark.interface_expansion_v1 import Energy
 torch.set_num_threads(1);torch.manual_seed(5617);torch.use_deterministic_algorithms(True)
 d=row['dataset'];dest=OUT/(d+'-fullwind-bits'+str(n));path=dest/'checkpoint.pt'
 if path.exists():return dict(dataset=d,status='cached')
 c,o,_=base.refine.cpu_construct(row,'train')
 from watermark.benchmark.domain_neural_v5 import temporal_layout
 c=dict(c);a=c['a'];idx=np.flatnonzero((a['split']==0)&a.get('eligible',True));raw=a['values'][idx]
 c.update(idx=idx,raw=raw,x=c['rep'].encode(raw).reshape(-1,raw.shape[-1]))
 maps=temporal_layout(a,c['m'],idx,length=8,limit=10**7)
 if maps.ndim!=2:raise ValueError('Original temporal mapping required')
 maps=maps[np.all(maps%c['x'].shape[1]==2,axis=1)];maps=maps[np.linspace(0,len(maps)-1,min(len(maps),2048),dtype=int)];vals=c['x'].ravel()[maps];cols=maps % c['x'].shape[1]
 lo=np.ceil(c['lo']/c['rep'].quantum);hi=np.floor(c['hi']/c['rep'].quantum)
 v=torch.tensor(vals,dtype=torch.float32);low=torch.tensor(lo[cols],dtype=torch.float32);high=torch.tensor(hi[cols],dtype=torch.float32)
 length=maps.shape[1];net=EnergyNet();spec=Energy.spectrum(v);mean=spec.mean(0,keepdim=True);std=spec.std(0,keepdim=True).clamp_min(1)
 scale=torch.tensor(c['rep'].std/c['rep'].quantum,dtype=torch.float32)[torch.tensor(cols)].clamp_min(1)
 optim=torch.optim.Adam(net.parameters(),lr=.001);steps=4000;start=time.monotonic();logs=[];dest.mkdir(parents=True,exist_ok=True)
 A.write(dest/'plan.json',dict(dataset=d,selected_column=2,information_bits=n,network_slots=16,padding='remaining input bits fixed zero',steps=steps,seed=5617,input_split='train only',train_indices=c['idx'],input_sha256=A.fingerprint(c['raw']),window_length=length,windows=len(maps),amplitude='tanh residual bound=1*training field SD in ticks',loss='BCE +0.001 normalized residual MSE +0.001 latent consistency',constraint='field bounds inside trained forward path, rounding STE on same tick grid',selection='fixed final checkpoint; no evaluation input used in training'))
 for step in range(1,steps+1):
  ix=torch.randint(len(v),(min(64,len(v)),));x=v[ix];s=scale[ix];bb=torch.zeros((len(x),16));bb[:,:n]=torch.randint(0,2,(len(x),n)).float();z=(Energy.spectrum(x)-mean)/std
  enc,latent=net.encode(z,bb);raw=Energy.inverse(enc,mean,std,length);bounded=x+s*torch.tanh((raw-x)/s)
  bounded=torch.maximum(low[ix],torch.minimum(high[ix],bounded));rounded=bounded+(torch.round(bounded)-bounded).detach()
  spectral=(Energy.spectrum(rounded)-mean)/std;logits=net.decode(spectral)
  latent2=net.encoder_features(torch.cat([spectral,bb.reshape(-1,1,4,4)*2-1],1))
  loss=F.binary_cross_entropy_with_logits(logits,bb)+.001*(((rounded-x)/s)**2).mean()+.001*F.mse_loss(latent2,latent)
  if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
  optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optim.step()
  if step%250==0:
   r=dict(step=step,loss=float(loss.detach()),bit_accuracy=float(((logits>0)==bb.bool()).float().mean()),seconds=time.monotonic()-start);logs.append(r);A.write(dest/'learning_curve.json',logs);print(d,step,r['bit_accuracy'],flush=True)
 torch.save(dict(model_state_dict=net.state_dict(),mean=mean,std=std,length=length,training_steps=steps,seed=5617,information_bits=n,selected_column=2),path)
 A.write(dest/'summary.json',dict(dataset=d,status='trained',checkpoint_sha256=A.sha(path),seconds=time.monotonic()-start,final_training_batch=logs[-1]))
 return dict(dataset=d,status='trained')

if __name__=='__main__':
 rows=[r for r in base.b.rows() if r['dataset'] in ('D18',) and r['method']=='Energy-frequency-NN' and A.read(base.v1.output(r)/'summary.json')['status']=='unresolved']
 with ProcessPoolExecutor(max_workers=5) as pool:
  for f in as_completed([pool.submit(train,(r,n)) for r in rows for n in [8,4]]):
   try:print(json.dumps(f.result()),flush=True)
   except Exception as e:print('ERROR',repr(e),flush=True)
