#!/usr/bin/env python3
"""One development-only curriculum check after fixed-budget UNet collapse."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from pathlib import Path
import time
import numpy as np
import develop_baselines_v12 as dev
import torch
from torch.nn import functional as F
from watermark.neural_v12 import PhysicsNet,FIXED_BITS,native,anomaly_correlation_loss

OUT=dev.OUT;core=dev.core


def score(r):
    qualified=r['accuracy']>=.98 and r['original_accuracy']>=.98
    return (0 if qualified else 1,r['mse'] if qualified else 2-r['accuracy']-r['original_accuracy'],r['mse'])


def train(branch,device):
    folder=OUT/'training/physics_curriculum'/branch
    if (folder/'checkpoint.pt').exists():raise FileExistsError(folder)
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory')
    torch.cuda.set_device(device);torch.cuda.set_per_process_memory_fraction(.2);torch.set_num_threads(2)
    torch.manual_seed(3191 if branch=='daily' else 3192);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    path=OUT/'training/physics'/branch/'training_data.npz'
    loaded=dict(np.load(path))
    mean=torch.tensor(float(loaded['train'][loaded['train_mask']].mean()),device=device)
    std=torch.tensor(float(loaded['train'][loaded['train_mask']].std()),device=device)
    names=['train','dev','train_mask','dev_mask','train_climate','dev_climate','train_weights','dev_weights']
    data={k:torch.tensor(loaded[k],dtype=torch.float32,device=device) for k in names}
    core.dump(folder/'plan.json',dict(reason='both initial development runs have ~0.5 paired positive/inverse accuracy and near-zero residual',
        steps=4000,seed=3191 if branch=='daily' else 3192,selection_start=2500,
        bound_schedule='3C until500; linear to .1C by2000; final .1C through4000',
        loss_schedule='BCE positive+inverse; imageMSE weight .01 before2000 then1; ACC weight1 after2000',
        changes='training curriculum only; same model/patches/fixed-message/native rounding; not arbitrary-message extension',
        training_data_sha256=core.sha(path),initial_run_preserved=True,no_evaluation_science_access=True))
    fixed=torch.tensor(FIXED_BITS,dtype=torch.float32,device=device)
    net=PhysicsNet().to(device);optim=torch.optim.Adam(net.parameters(),lr=.001)
    best=None;selected=0;logs=[];start=time.monotonic()
    def terms(split,ix,bound,step,ste):
        x=data[split][ix];mask=data[split+'_mask'][ix];z=(x-mean)/std*mask;bits=fixed.expand(len(x),-1)
        raw=net.encode(z,mask,bits,std,bound);y=native(raw*std+mean,ste)*mask
        logits=net.decode((y-mean)/std*mask,mask);negative=net.decode(z,mask)
        mse=((y-x)**2*mask).sum()/mask.sum()
        acc=anomaly_correlation_loss(x,y,data[split+'_climate'][ix],data[split+'_weights'][ix])
        loss=F.binary_cross_entropy_with_logits(logits,bits)+F.binary_cross_entropy_with_logits(negative,1-bits)
        loss=loss+(1 if step>=2000 else .01)*mse+(acc if step>=2000 else 0)
        return loss,dict(accuracy=float(((logits>0)==bits.bool()).float().mean().detach()),
            original_accuracy=float(((negative>0)==(1-bits).bool()).float().mean().detach()),
            full_message_rate=float(((logits>0)==bits.bool()).all(1).float().mean().detach()),
            mse=float(mse.detach()),ACC_loss=float(acc.detach()),maxdelta=float(((y-x)*mask).abs().max().detach()))
    for step in range(1,4001):
        net.train();ix=torch.randint(len(data['train']),(128,),device=device)
        bound=3. if step<=500 else max(.1,3.-2.9*(step-500)/1500)
        loss,_=terms('train',ix,bound,step,True)
        optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optim.step()
        if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
        if step%250==0:
            net.eval();stats=[]
            with torch.no_grad():
                for begin in range(0,len(data['dev']),128):
                    _,r=terms('dev',torch.arange(begin,min(begin+128,len(data['dev'])),device=device),.1,step,False);stats.append(r)
            r={k:(max(v[k] for v in stats) if k=='maxdelta' else float(np.mean([v[k] for v in stats]))) for k in stats[0]}
            r.update(step=step,training_bound_C=bound,elapsed_s=time.monotonic()-start);logs.append(r);core.write_csv(folder/'learning_curve.csv',logs)
            rank=score(r)
            if step>=2500 and (best is None or rank<best):
                best=rank;selected=step
                torch.save(dict(kind='physics',model_state_dict=net.state_dict(),mean=mean,std=std,bound_C=.1,
                    training_steps=step,branch=branch,seed=3191 if branch=='daily' else 3192),folder/'checkpoint.pt')
            print(branch,step,'dev',round(r['accuracy'],4),'inverse',round(r['original_accuracy'],4),'RMS',round(r['mse']**.5,5),flush=True)
    summary=dict(status='TRAINED_CUDA',selected_step=selected,steps_completed=4000,selection_score=list(best),
        selected_metrics=next(r for r in logs if r['step']==selected),GPU=torch.cuda.get_device_name(),elapsed_s=time.monotonic()-start,
        checkpoint_sha256=core.sha(folder/'checkpoint.pt'),training_code_sha256=core.sha(Path(__file__)))
    core.dump(folder/'summary.json',summary)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    plan=OUT/'development/physics_curriculum_plan.json'
    if plan.exists():raise FileExistsError(plan)
    core.dump(plan,dict(reason='Initial development collapse, before any v12 evaluation',runs=2,steps_each=4000,
        selection='same paired accuracy/MSE criterion on same temporal development set; best of initial and curriculum per product',
        limitation='adaptive development comparison with one shared initialization seed, not an independent replication'))
    selected={}
    for branch in ('daily','weekly'):
        train(branch,a.device)
        candidates={tag:core.read(OUT/'training'/tag/branch/'summary.json') for tag in ('physics','physics_curriculum')}
        selected[branch]=min(candidates,key=lambda tag:score(candidates[tag]['selected_metrics']))
    core.dump(OUT/'development/physics_selection.json',dict(model_tags=selected,selection='development only; initial artifacts retained'))


if __name__=='__main__':main()
