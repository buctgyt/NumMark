#!/usr/bin/env python3
"""Replay old/new Energy settings on identical development windows/messages."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
from pathlib import Path
import numpy as np
import develop_baselines_v12 as dev
import torch
from watermark import energy_frequency_v11 as old
from watermark import neural_v12 as new


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:1');a=ap.parse_args()
    if not a.device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory')
    torch.cuda.set_device(a.device);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    path=dev.OUT/'development/energy_same_windows.csv'
    if path.exists():raise FileExistsError(path)
    records=[]
    for branch in ('daily','weekly'):
        arrays,source=dev.previous_windows(branch)
        x=torch.tensor(np.rint(arrays['dev']/.01)*.01,device=a.device)
        configurations=[]
        for model_tag,relative in [('v11_initial','training'),('v11_refined','energy_refinement/training')]:
            for scale in (.25,1.):
                configurations.append((model_tag+f'_scale{scale}',dev.ROOT/'results/rp1_expanded_panel_v11'/relative/branch/'checkpoint.pt',scale,False))
        for bound in (5,10):configurations.append((f'v12_bound{bound}',dev.OUT/'training'/f'energy_b{bound}'/branch/'checkpoint.pt',1.,True))
        for name,checkpoint,scale,bounded in configurations:
            if bounded:
                net,info=new.load(checkpoint,a.device);mean,std=info['mean'],info['std']
            else:net,mean,std=old.load_model(checkpoint,a.device)
            for repeat in range(3):
                gen=np.random.default_rng(7718+repeat)
                bits=gen.integers(0,2,16);masks=gen.integers(0,2,(len(x),16))
                wrong_masks=np.random.default_rng(981+repeat).integers(0,2,(len(x),16))
                total=np.zeros(16);negative=np.zeros(16);wrong=np.zeros(16);errors=0;changes=[]
                with torch.no_grad():
                    for start in range(0,len(x),256):
                        xx=x[start:start+256];z=(old.spectrum(xx)-mean)/std
                        b=torch.tensor(bits[None]^masks[start:start+len(xx)],dtype=torch.float32,device=a.device)
                        if bounded:marked,y,_=new.energy_bounded(net,z,xx,b,mean,std,info['bound_C'])
                        else:
                            raw,_=net.encode(z,b);raw=z+scale*(raw-z)
                            marked,y=old.native_round_trip(raw,mean,std)
                        logits=net.decode(marked).cpu().numpy();original=net.decode(z).cpu().numpy()
                        total+=(logits*(1-2*masks[start:start+len(xx)])).sum(0)
                        negative+=(original*(1-2*masks[start:start+len(xx)])).sum(0)
                        wrong+=(logits*(1-2*wrong_masks[start:start+len(xx)])).sum(0)
                        errors+=int(np.count_nonzero((logits>0)!=b.cpu().numpy()))
                        # Metrics use actual serialized native tick differences, not float32 subtraction.
                        tick=np.rint(y.cpu().numpy()/.01).astype(np.int64)-np.rint(xx.cpu().numpy()/.01).astype(np.int64)
                        changes.append(tick*.01)
                delta=np.concatenate(changes)
                records.append(dict(branch=branch,configuration=name,repeat=repeat,model_sha256=dev.core.sha(checkpoint),
                    development_windows_sha256=dev.core.sha(source),windows=len(x),information_bits=16,
                    per_window_BER=errors/(len(x)*16),aggregate_BER=float(np.mean((total>0)!=bits)),
                    original_accept=bool(np.array_equal(negative>0,bits)),wrong_mask_accept=bool(np.array_equal(wrong>0,bits)),
                    RMS_C=float(np.sqrt(np.mean(delta**2))),max_C=float(abs(delta).max()),
                    mean_abs_C=float(abs(delta).mean()),validation_role='development comparison; same windows across settings; not independent final-test claims'))
            print(branch,name,'aggregate BER',[r['aggregate_BER'] for r in records[-3:]],flush=True)
    dev.core.write_csv(path,records)
    dev.core.dump(dev.OUT/'development/energy_validation.json',dict(rows=len(records),settings_per_product=6,
        messages=3,source='same v11 temporal development windows; extra native quantization made explicit',
        training_choice='v12 models selected previously by per-window development BER; comparison does not select again',
        limitations='not a calibrated FPR, training-seed study, attack robustness assessment or scientific usability certificate'))


if __name__=='__main__':main()
