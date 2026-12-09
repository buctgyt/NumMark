#!/usr/bin/env python3
"""Frozen v9 scientific/model evaluator; select final v12 repaired artifacts."""
import argparse
import os
import traceback
from pathlib import Path
import run_expanded_panel_v12 as run
from run_expanded_panel_v9 import *
from repair_panel_runtime_v12 import REPAIRED
ROOT=run.ROOT
OUT=ROOT/'results/rp1_expanded_panel_v12'


def reconstruct(device):
    check_sources();s=load_state('weekly');ref=s['ref'];full=ref['original_SST_C'];truth=full[-52:]
    records=[];folders={}
    for p in read(run.CFG)['points']:
        folder=OUT/'runtime_repair' if p['id'] in REPAIRED else OUT
        folders[p['id']]=folder
        records += [read(f) for f in sorted((folder/'weekly'/p['id']).glob('r*/metrics.json'))]
    assert len(records)==33 and all(r['status']=='computed' for r in records), 'All repaired weekly artifacts must exist'
    def marked(r):return load_candidate(folders[r['point']]/'weekly'/r['point']/f'r{r["repeat"]:03d}',s['q']).T*.01
    rep=dict(np.load(core.POD/'representation.npz'));model=dict(np.load(core.POD/'reconstruction_model.npz'));masks=dict(np.load(core.POD/'missing_masks.npz'))
    rank=int(model['rank']);u=rep['U_area_weighted'][:,:rank];weights=rep['weights'];basis=(u/np.sqrt(weights)[:,None]).T
    clim=rep['climatology_C'][ref['iso_weeks'][-52:]-1]
    allrows=[];audits=[]
    def persist(r,condition,pred,original,support,weights,coefficients,observed):
        folder=OUT/'reconstruction'/condition;folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{r["point"]}_r{r["repeat"]:03d}'
        met,regions=metrics(pred,original,truth,support,weights,ref['coordinates'])
        row=dict(point=r['point'],method=r['method'],repeat=r['repeat'],condition=condition,detected=r['detected'],observed_gate=r['observed_gate'],observed_modified_values=int(np.count_nonzero(observed)),**met)
        np.savez_compressed(path.with_suffix('.npz'),**coefficients)
        dump(path.with_suffix('.json'),dict(metrics=row,regions=regions,coefficients_sha256=sha(path.with_suffix('.npz'))));allrows.append(row)
    for maskname in ('random_20pct_seed11','random_20pct_seed23','block_nino34'):
        hidden=masks[maskname];obs=np.flatnonzero(~hidden);uo=u[obs];g=uo.T@uo
        matrix=g+float(model['relative_penalty'])*np.trace(g)/rank*np.eye(rank)
        def infer(v):
            coef=np.linalg.solve(matrix,((v-clim[:,obs])*np.sqrt(weights[obs])@uo).T).T
            return coef@basis+clim,coef
        original,oc=infer(truth[:,obs]);identity,_=infer(truth[:,obs].copy());np.testing.assert_array_equal(original,identity)
        old=np.load(core.POD/f'reconstruction_{maskname}_predictions.npz')['hidden_predicted_SST_C'][-52:]
        np.testing.assert_allclose(original[:,hidden],old,atol=1e-9,rtol=0)
        audits.append(dict(condition='pod_'+maskname,identity_exact=True,legacy_max_abs=float(abs(original[:,hidden]-old).max())))
        for r in records:
            y=marked(r);pred,coef=infer(y[:,obs]);persist(r,'pod_'+maskname,pred,original,hidden,weights,dict(coefficients=coef),y[:,obs]-truth[:,obs])
        print('POD complete',maskname,len(records),flush=True)
    import torch
    import evaluate_independent_sdeim_v1 as legacy
    if not device.startswith('cuda') or not torch.cuda.is_available():raise RuntimeError('CUDA mandatory; no CPU neural fallback')
    torch.cuda.set_device(torch.device(device));torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ar={n:np.load(core.LSTM/'original'/f'{n}.npy',mmap_mode='r') for n in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z','eval_anomalies']}
    np.testing.assert_array_equal(ref['ocean_flat_indices'],ar['ocean_indices']);np.testing.assert_array_equal(full.T-ar['train_mean'][:,None],ar['eval_anomalies'])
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
        return (phi@coef+mean).T.cpu().numpy(),coef.cpu().numpy()
    original_full,oc=infer_lstm(inputs0);identity,_=infer_lstm(inputs0.clone());np.testing.assert_array_equal(original_full,identity)
    old=float(next(r['original_RMSE_C'] for r in core.rows(ROOT/'results/rp1_gpu_completion_v7/lstm/metrics.csv') if int(r['seed'])==0))
    current=float(np.sqrt(np.mean((original_full-full)**2)));assert abs(current-old)<1e-5
    audits.append(dict(condition='lstm_seed0',identity_exact=True,CUDA=True,legacy_RMSE_difference=abs(current-old),device=torch.cuda.get_device_name()))
    for r in records:
        y=marked(r);inputs=inputs0.clone();inputs[:,-52:]=tensor(y[:,sensors].T)-mean[sensors]
        pred,coef=infer_lstm(inputs)
        persist(r,'lstm_seed0',pred[-52:],original_full[-52:],np.ones(truth.shape[1],bool),np.ones(truth.shape[1]),dict(coefficients=coef[:,-52:]),y[:,sensors]-truth[:,sensors])
    write_csv(OUT/'reconstruction/metrics.csv',allrows);dump(OUT/'reconstruction/audit.json',audits)
    check_sources();print('Reconstruction complete',len(allrows),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    run.configure();run.check_reuse()
    protocol=ROOT/'configs/rp1/expanded_panel_v12/reconstruction.json'
    record=dict(evaluator='run_expanded_panel_v9.reconstruct body unchanged except final candidate loader',
        evaluator_sha256=sha(ROOT/'scripts/rp1/run_expanded_panel_v9.py'),loader_sha256=sha(Path(__file__)),
        primary_protocol_sha256=sha(run.CFG),repair_protocol_sha256=sha(ROOT/'configs/rp1/expanded_panel_v12/runtime_repair.json'),
        conditions=['lstm_seed0','pod_random_20pct_seed11','pod_random_20pct_seed23','pod_block_nino34'])
    if protocol.exists():assert read(protocol)==record
    else:dump(protocol,record)
    dump(OUT/'execution/reconstruct.json',dict(status='RUNNING',started_utc=now(),pid=os.getpid()))
    try:
        reconstruct(a.device);run.check_reuse()
        dump(OUT/'execution/reconstruct.json',dict(status='COMPLETE',finished_utc=now()))
    except Exception:
        dump(OUT/'execution/reconstruct.json',dict(status='FAILED',traceback=traceback.format_exc()));raise
