#!/usr/bin/env python3
"""Apply the unchanged fixed POD/LSTM models to each actual weekly test period."""
import argparse
import time
from pathlib import Path
import numpy as np
import grouped_budget_v13 as g
from grouped_budget_v13 import OUT,ROOT,core,dump,read,sha,write_csv


def run(dataset,device):
    s=g.load_state(dataset);idx=s['c']['time_ids'];scale=s['scale'];truth=s['q'].T.astype(float)*scale
    rows=[read(p) for p in sorted((OUT/'runs'/dataset).glob('*/r*/metrics.json'))]
    rows=[r for r in rows if r['status']=='computed'];assert rows
    rep=dict(np.load(core.POD/'representation.npz'));model=dict(np.load(core.POD/'reconstruction_model.npz'));masks=dict(np.load(core.POD/'missing_masks.npz'))
    rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank];weights=rep['weights'];basis=(u/np.sqrt(weights)[:,None]).T
    clim=rep['climatology_C'][s['iso_weeks']-1];allrows=[];audits=[]
    folder=OUT/'reconstruction'/dataset
    def marked(r):return g.base.load_candidate(OUT/'runs'/dataset/r['point']/f'r{r["repeat"]:03d}',s['q']).T.astype(float)*scale
    def persist(r,condition,pred,original,support,weights,coefficients,observed):
        path=folder/condition/f'{r["point"]}_r{r["repeat"]:03d}';path.parent.mkdir(parents=True,exist_ok=True)
        met,regions=g.base.metrics(pred,original,truth,support,weights,s['ref']['coordinates'])
        row=dict(dataset=dataset,point=r['point'],method=r['method'],repeat=r['repeat'],condition=condition,detected=r['detected'],observed_gate=r['observed_gate'],observed_modified_values=int(np.count_nonzero(observed)),**met)
        np.savez_compressed(path.with_suffix('.npz'),**coefficients)
        dump(path.with_suffix('.json'),dict(metrics=row,regions=regions,coefficients_sha256=sha(path.with_suffix('.npz'))));allrows.append(row)
    for maskname in ('random_20pct_seed11','random_20pct_seed23','block_nino34'):
        hidden=masks[maskname];obs=np.flatnonzero(~hidden);uo=u[obs];gram=uo.T@uo
        matrix=gram+float(model['relative_penalty'])*np.trace(gram)/rank*np.eye(rank)
        def infer(values):
            coef=np.linalg.solve(matrix,((values-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
            return coef@basis+clim,coef
        original,oc=infer(truth[:,obs]);identity,_=infer(truth[:,obs].copy());np.testing.assert_array_equal(original,identity)
        audits.append(dict(condition='pod_'+maskname,identity_exact=True))
        for r in rows:
            y=marked(r);pred,coef=infer(y[:,obs]);persist(r,'pod_'+maskname,pred,original,hidden,weights,dict(coefficients=coef),y[:,obs]-truth[:,obs])
        print(dataset,'POD',maskname,len(rows),flush=True)
    import torch
    import evaluate_independent_sdeim_v1 as legacy
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory')
    torch.cuda.set_device(torch.device(device));torch.cuda.set_per_process_memory_fraction(.2)
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ar={n:np.load(core.LSTM/'original'/f'{n}.npy',mmap_mode='r') for n in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z']}
    np.testing.assert_array_equal(ar['ocean_indices'],s['c']['indices'])
    with g.netCDF4.Dataset(ROOT/'data/sst.wkmean.1990-present.nc') as nc:
        v=nc['sst'];v.set_auto_maskandscale(False)
        full=np.asarray(v[1253:int(idx[-1])+1]).reshape(int(idx[-1])+1-1253,-1)[:,s['c']['indices']].astype(float)*scale
    positions=idx-1253;np.testing.assert_array_equal(full[positions],truth)
    tensor=lambda a:torch.as_tensor(np.array(a),dtype=torch.float64,device=device)
    phi,bplus,z=[tensor(ar[n]) for n in ['Phi_300','B_pseudoinverse','Z']];mean=tensor(ar['train_mean'])[:,None]
    sensors=np.array(ar['cpqr_sensor_indices'],int);burn=tensor(ar['train_anomalies'][sensors,-50:]);inputs0=tensor(full[:,sensors].T)-mean[sensors]
    statepath=core.LSTM/'paired_original/seed_0';state=torch.load(statepath/'trained_lstm.pt',map_location=device,weights_only=True)
    with torch.device(device):net=legacy.KernelLSTM(int(state['input_size']),int(state['hidden_size']),int(state['output_size']))
    net.load_state_dict(state['model_state_dict']);net.eval()
    im,ist,tm,tst=[tensor(np.load(statepath/f'{n}.npy'))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
    def infer_lstm(inputs):
        seq=torch.cat([(burn-im)/ist,(inputs-im)/ist],1).T[None].float();assert seq.is_cuda
        pred,_=net(seq);xi=pred[0,50:].T.double()*tst+tm;coef=bplus@inputs+z@xi
        chosen=coef[:,positions]
        return (phi@chosen+mean).T.cpu().numpy(),chosen.cpu().numpy()
    original,oc=infer_lstm(inputs0);identity,_=infer_lstm(inputs0.clone());np.testing.assert_array_equal(original,identity)
    audits.append(dict(condition='lstm_seed0',identity_exact=True,CUDA=True,device=torch.cuda.get_device_name(),continuous_context_indices=[1253,int(idx[-1])+1],score_indices=idx.tolist()))
    for r in rows:
        y=marked(r);inputs=inputs0.clone();inputs[:,positions]=tensor(y[:,sensors].T)-mean[sensors]
        pred,coef=infer_lstm(inputs)
        persist(r,'lstm_seed0',pred,original,np.ones(truth.shape[1],bool),np.ones(truth.shape[1]),dict(coefficients=coef),y[:,sensors]-truth[:,sensors])
    write_csv(folder/'metrics.csv',allrows);dump(folder/'audit.json',audits)
    dump(folder/'protocol.json',dict(dataset=dataset,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/rp1/grouped_budget_v13.py',g.CFG,core.POD/'reconstruction_model.npz',core.POD/'representation.npz',core.POD/'missing_masks.npz',statepath/'trained_lstm.pt',ROOT/'data/sst.wkmean.1990-present.nc']},
        fixed_models=True,new_training=False,native_scale=scale,conditions=[r['condition'] for r in audits],actual_times=s['dates'].astype(str).tolist()))
    print(dataset,'reconstruction complete',len(allrows),flush=True)


if __name__=='__main__':
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--device',default='cuda:2');args=ap.parse_args()
    run(args.dataset,args.device)
