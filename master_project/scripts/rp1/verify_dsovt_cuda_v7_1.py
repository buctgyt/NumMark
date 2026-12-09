"""Verify geometry/fit split and independent observation-only CUDA forecasts."""
import dsovt_cuda_v7_1 as m
import common_evaluation_v6 as a
import torch,numpy as np,csv
OUT=m.OUT
@torch.no_grad()
def run():
    dev=m.cuda();g=np.load(OUT/'geometry.npz');ref=np.load(OUT/'latent_reference.npz');x,weeks,dates,coords,w,idx,sels,ds=a.load();prep=a.read(OUT/'preparation.json');mean=float(g['mean']);scale=float(g['sd']);clim=np.load(a.task.OUT/'representation.npz')['climatology_C'];assert mean==0 and (x-clim[weeks])[m.TR].std()==scale
    assert m.TR[-1]<m.VA[0] and m.VA[-1]<m.TE[0]
    inputs=np.load(OUT/'inputs.npy',mmap_mode='r');samples=[0,100,1253,1616];spherical=m.xyz(coords[:,0],coords[:,1]).astype(np.float64);checks=[]
    # Brute-force nearest-sensor comparison at a fixed sample of ocean locations.
    for t in samples:
        cells=np.linspace(0,len(idx)-1,100,dtype=int);ss=g['sensors'][t];distance=((spherical[cells,None,:]-spherical[ss][None,:,:])**2).sum(2);chosen=np.array([int(np.flatnonzero(ss==v)[0]) for v in g['nearest'][t,idx[cells]]]);np.testing.assert_allclose(distance[np.arange(len(cells)),chosen],distance.min(1),atol=1e-14,rtol=1e-10)
        expected=(x[t]-clim[weeks[t]])[g['nearest'][t]].astype(np.float32)/scale;np.testing.assert_array_equal(expected,inputs[t].ravel())
    ced=m.CED().to(dev);ced.load_state_dict(torch.load(OUT/'CED.pt',map_location=dev,weights_only=True)['state']);ced.eval();lstm=m.LatentLSTM().to(dev);lstm.load_state_dict(torch.load(OUT/'LSTM.pt',map_location=dev,weights_only=True)['state']);lstm.eval();mu=torch.tensor(ref['mean'],device=dev);sd=torch.tensor(ref['sd'],device=dev)
    def public_predict(observations,time_ids):
        # observations consists ONLY of 3 x 300 observed values, with their time IDs.
        imgs=[]
        for values,t in zip(observations,time_ids):
            lookup=np.empty(len(idx),np.float64);lookup.fill(np.nan);lookup[g['sensors'][t]]=values-clim[weeks[t],g['sensors'][t]]
            img=lookup[g['nearest'][t]];assert np.isfinite(img).all();imgs.append((img.astype(np.float32)-mean)/scale)
        latent=ced.enc(torch.tensor(np.stack(imgs).reshape(3,1,180,360),device=dev));z=lstm(((latent-mu)/sd)[None])*sd+mu
        return ced.dec(z).flatten(1)[0,idx].double().cpu().numpy()*scale+clim[weeks[time_ids[-1]+1]]
    original=np.load(OUT/'Original_predictions.npy');maxerr=0.
    for j in [0,100,363]:
        times=np.arange(1253+j-3,1253+j);obs=np.stack([x[t,g['sensors'][t]] for t in times]);z=public_predict(obs,times);err=float(abs(z-original[j]).max());assert err<1e-4;maxerr=max(maxerr,err)
    # Explicit data access check: hidden and future modifications leave observations identical.
    t=1400;ss=g['sensors'][t];v=x[t].copy();other=np.ones(len(idx),bool);other[ss]=False;v[other]+=20.;assert np.array_equal(v[g['nearest'][t]],x[t,g['nearest'][t]])
    # For each method, direct observed-history prediction at a fixed evaluation target.
    selected={}
    for p in a.catalog():selected.setdefault(p['method'],p)
    # Use saved model as a fixed function and confirm future values never enter the signature.
    for p in selected.values():
        y=a.c.load_candidate(p,ds);j=100;times=np.arange(1253+j-3,1253+j);obs=np.stack([y[t-1253,g['sensors'][t]] for t in times]);z=public_predict(obs,times);assert np.isfinite(z).all()
        # Independent whole-field encoder route, same three historical states.
        imgs=np.stack([(y[t-1253]-clim[weeks[t]])[g['nearest'][t]].astype(np.float32)/scale for t in times]);latent=ced.enc(torch.tensor(imgs.reshape(3,1,180,360),device=dev));zz=lstm(((latent-mu)/sd)[None])*sd+mu;direct=ced.dec(zz).flatten(1)[0,idx].double().cpu().numpy()*scale+clim[weeks[1253+j]];np.testing.assert_array_equal(z,direct)
        checks.append(dict(method=p['method'],point=p['point_id'],observation_only_interface_equal=True,output_finite=True))
    rows=list(csv.DictReader((OUT/'metrics.csv').open()));assert len(rows)==79*8
    for r in rows:
        delta=float(r['candidate_RMSE_C'])-float(r['original_RMSE_C']);assert abs(delta-float(r['task_RMSE_change_C']))<1e-12 and abs(delta)<=float(r['output_RMS_C'])+1e-10
    a.dump(OUT/'independent_verification.json',dict(status='PASS',spherical_nearest_bruteforce=True,normalization_training_only=True,chronological_split=True,observed_only_interface_checks=checks,Original_public_interface_max_error_C=maxerr,hidden_input_invariance_exact=True,forecast_reads_only_three_past_times=True,all79_results_finite_and_metric_consistent=True,CUDA=True,CPU_inference=False,script_sha256=a.c.b.sha(__file__)))
    print('DSOVT independent observation/geometry/time/metric checks PASS',flush=True)
if __name__=='__main__':run()
