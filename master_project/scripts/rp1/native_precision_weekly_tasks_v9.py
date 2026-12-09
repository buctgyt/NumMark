"""Frozen-model evaluations for changed weekly native candidates; CUDA mandatory."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import native_precision_weekly_v9 as w
import numpy as np
import netCDF4
b=w.b;a=w.a;OUT=w.OUT

def setup():
    global POINTS
    ids=set(b.read(OUT/'new_eligible_ids.json'));POINTS=[p for p in a.catalog() if p['point_id'] in ids]
    assert len(POINTS)==len(ids)
    a.catalog=lambda:POINTS
    def load(p,ds):
        r=b.read(OUT/'candidates'/f'{p["point_id"]}.json');path=a.ROOT/r['path'];assert b.sha(path)==r['sha256']
        with netCDF4.Dataset(path) as nc:nc['sst'].set_auto_maskandscale(False);return np.asarray(nc['sst'][:]).astype(float)*.01
    a.c.load_candidate=load

def cpu():
    setup();import evaluate_cpu_downstream_v6 as m
    m.OUT=OUT/'cpu_downstream';m.run()
    for fn in ['verification.json','completion.json']:
        p=m.OUT/fn;r=b.read(p);r.update(points=len(POINTS),methods=len({p['method'] for p in POINTS}));b.dump(p,r)

def science():
    setup();import evaluate_science_complete_v6 as m
    m.OUT=OUT/'science';m.run()

def dsovt():
    setup();import dsovt_cuda_v7_1 as m
    source=m.OUT;m.OUT=OUT/'dsovt';m.OUT.mkdir(exist_ok=True)
    for name in ['CED.pt','LSTM.pt','training_complete.json','geometry.npz','latent_reference.npz']:
        dest=m.OUT/name
        if not dest.exists():dest.symlink_to(source/name)
    m.evaluate();p=m.OUT/'completion.json';r=b.read(p);r.update(points=len(POINTS),methods=len({p['method'] for p in POINTS}));b.dump(p,r)

def lstm():
    setup();import torch
    import evaluate_independent_sdeim_v1 as legacy
    folder=OUT/'lstm';folder.mkdir(exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    a.check_config();manifest=b.read(legacy.BASE/'manifest.json')
    for p,h in manifest['artifacts'].items():assert legacy.sha256(a.ROOT/p)==h,p
    assert manifest['split']['fit_indices']==[0,1253]
    old=b.read(legacy.BASE/'independent_sdeim_summary.json');x,weeks,dates,coords,weights,idx,sels,ds=a.load();base=legacy.BASE/'original'
    ar={s:np.load(base/(s+'.npy'),mmap_mode='r') for s in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z']}
    np.testing.assert_array_equal(idx,ar['ocean_indices']);dev=torch.device('cuda');tensor=lambda x:torch.as_tensor(np.array(x),dtype=torch.float64,device=dev)
    phi,bplus,z=[tensor(ar[s]) for s in ['Phi_300','B_pseudoinverse','Z']];mean=tensor(ar['train_mean'])[:,None];truth=tensor(x[1253:1617].T)-mean;sensors=np.asarray(ar['cpqr_sensor_indices'],int)
    burn=tensor(ar['train_anomalies'][sensors,-50:]);allrows=[];checks=[]
    # One model and one reference output at a time reduces VRAM, without CPU inference.
    for seed in range(10):
        saved=folder/f'seed_{seed}.json'
        if saved.exists():r=b.read(saved);allrows+=r['rows'];checks.append(r['check']);continue
        f=legacy.BASE/'paired_original'/f'seed_{seed}';st=torch.load(f/'trained_lstm.pt',map_location=dev,weights_only=True)
        with torch.device(dev):model=legacy.KernelLSTM(int(st['input_size']),int(st['hidden_size']),int(st['output_size']))
        model.load_state_dict(st['model_state_dict']);model.eval();im,ist,tm,tst=[tensor(np.load(f/(s+'.npy')))[:,None] for s in ['input_mean','input_std','target_mean','target_std']]
        def infer(v):
            seq=torch.cat([(burn-im)/ist,(v-im)/ist],1).T[None].float();assert seq.is_cuda and next(model.parameters()).is_cuda
            pred,_=model(seq);xi=pred[0,50:].T.double()*tst+tm;return phi@(bplus@v+z@xi)
        ori=infer(truth[sensors]);iden=infer(truth[sensors].clone());torch.testing.assert_close(iden,ori,atol=0,rtol=0);del iden
        norm=torch.linalg.vector_norm(truth,dim=0);oe=ori-truth;orel=torch.linalg.vector_norm(oe,dim=0)/norm;ormse=float(torch.sqrt((oe*oe).mean()));prev=old['original_baseline']['seed_rows'][seed]
        assert abs(float(orel.mean())-prev['mean_relative_error'])<1e-5 and abs(ormse-prev['rmse'])<1e-5
        ck=dict(seed=seed,original_RMSE_C=ormse,prior_RMSE_C=prev['rmse'],identity=True);rows=[];del oe
        for p in POINTS:
            y=a.c.load_candidate(p,ds);inputs=tensor(y.T[sensors])-mean[sensors];out=infer(inputs);err=out-truth;rel=torch.linalg.vector_norm(err,dim=0)/norm
            rows.append(dict(point=p['point_id'],method=p['method'],seed=seed,original_relative_error=float(orel.mean()),candidate_relative_error=float(rel.mean()),relative_error_change=float((rel-orel).mean()),original_RMSE_C=ormse,candidate_RMSE_C=float(torch.sqrt((err*err).mean())),output_RMS_C=float(torch.sqrt(((out-ori)**2).mean())),device='cuda'))
            del out,err,inputs,rel
        b.dump(saved,dict(rows=rows,check=ck));allrows+=rows;checks.append(ck);del ori,model,st;torch.cuda.empty_cache();print('native LSTM seed',seed,'complete',flush=True)
    b.savecsv(folder/'metrics.csv',allrows);b.dump(folder/'status.json',dict(status='COMPLETE',points=len(POINTS),seeds=10,CUDA=True,CPU_fallback=False,GPU=torch.cuda.get_device_name(),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),checks=checks,source_sha256=b.sha(__file__)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['cpu','science','dsovt','lstm']);args=p.parse_args();globals()[args.task]()
