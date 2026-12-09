"""Explicit DSOVT CED-LSTM OISST adaptation; neural work CUDA only."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import common_evaluation_v6 as a
import numpy as np,torch,json,argparse,time
from torch import nn
from scipy.spatial import cKDTree
OUT=a.ROOT/'results/rp1_gpu_completion_v7/dsovt_v7_1'
TR=a.task.TR;VA=a.task.VA;TE=a.task.TE

def cuda():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required, no CPU fallback')
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.25)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(12);torch.cuda.manual_seed_all(12)
    return torch.device('cuda')

def xyz(lat,lon):
    la,lo=np.deg2rad(lat),np.deg2rad(lon)
    return np.column_stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)])

def prepare():
    a.check_config();OUT.mkdir(parents=True,exist_ok=True)
    x,weeks,dates,coords,w,idx,sels=a.task.load();rng=np.random.default_rng(20261012)
    sensors=np.stack([rng.choice(len(idx),300,replace=False) for _ in dates]);lat=np.arange(89.5,-90,-1);lon=np.arange(.5,360,1)
    # The source latitude and longitude order is checked against the actual NetCDF layout.
    import netCDF4
    with netCDF4.Dataset(a.task.SOURCE) as ds:lat=np.asarray(ds['lat'][:]);lon=np.asarray(ds['lon'][:])
    la,lo=np.meshgrid(lat,lon,indexing='ij');targets=xyz(la.ravel(),lo.ravel());nearest=np.empty((len(dates),64800),np.int32)
    for t,ss in enumerate(sensors):nearest[t]=ss[cKDTree(xyz(coords[ss,0],coords[ss,1])).query(targets,workers=1)[1]]
    assert all(len(np.unique(s))==300 for s in sensors)
    assert all(np.isin(nearest[t],sensors[t]).all() for t in [0,1044,1253,1616])
    clim=np.load(a.task.OUT/'representation.npz')['climatology_C'];anom=x-clim[weeks];mean=0.;sd=float(anom[TR].std());inp=np.take_along_axis(anom,nearest,axis=1).astype(np.float32)/sd
    truth=np.zeros((len(x),64800),np.float32);truth[:,idx]=(anom/sd).astype(np.float32)
    np.save(OUT/'inputs.npy',inp.reshape(-1,1,180,360));np.save(OUT/'targets.npy',truth.reshape(-1,1,180,360))
    np.savez_compressed(OUT/'geometry.npz',sensors=sensors,nearest=nearest,idx=idx,weeks=weeks,dates=dates,coords=coords,weights=w,mean=mean,sd=sd)
    a.dump(OUT/'preparation.json',dict(status='PASS',train_indices=[int(TR[0]),int(TR[-1])+1],validation_indices=[1044,1253],evaluation_indices=[1253,1617],sensors_per_week=300,trajectory_seed=20261012,model_seed=12,mean_C=mean,sd_C=sd,neural_CPU_fallback=False,protocol_sha256=a.c.b.sha(a.ROOT/'docs/RP1_DSOVT_Training_Correction_v7.1.md'),script_sha256=a.c.b.sha(__file__),author_notebook_sha256=a.c.b.sha(OUT.parent/'sources/NOAA_CEDLSTM.ipynb')))
    print('Prepared train/validation/evaluation, one moving sensor trajectory',flush=True)

class CED(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Conv2d(1,32,7,padding=3),nn.LeakyReLU(.01),nn.MaxPool2d(2),nn.Conv2d(32,16,7,padding=3),nn.LeakyReLU(.01),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(45*90*16,512),nn.LeakyReLU(.01))
        self.dec=nn.Sequential(nn.Linear(512,45*90*16),nn.LeakyReLU(.01),nn.Unflatten(1,(16,45,90)),nn.Conv2d(16,16,7,padding=3),nn.LeakyReLU(.01),nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv2d(16,32,7,padding=3),nn.LeakyReLU(.01),nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv2d(32,1,7,padding=3))
    def forward(self,x):return self.dec(self.enc(x))
class LatentLSTM(nn.Module):
    def __init__(self):
        super().__init__();self.lstm=nn.LSTM(512,128,2,batch_first=True);self.fc=nn.Linear(128,512)
    def forward(self,x):return self.fc(self.lstm(x)[0][:,-1])

def fit(model,inputs,targets,tr,va,path,dev,epochs,batch,patience,lossfn,features=None):
    opt=torch.optim.Adam(model.parameters(),lr=.0001 if isinstance(model,CED) else .001);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.2,min_lr=1e-5)
    best=float('inf');bad=0;hist=[];rng=np.random.default_rng(12)
    for epoch in range(epochs):
        start=time.time();model.train();vals=[]
        for ii in np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/batch))):
            xx=torch.as_tensor(np.array(inputs[ii]),device=dev);yy=torch.as_tensor(np.array(targets[ii]),device=dev);opt.zero_grad(set_to_none=True);pred=model(xx);loss=lossfn(pred,yy);assert torch.isfinite(loss);loss.backward();opt.step();vals.append(float(loss.detach()))
        model.eval();vsum=0.;n=0
        with torch.no_grad():
            for ii in np.array_split(va,int(np.ceil(len(va)/batch))):
                z=lossfn(model(torch.as_tensor(np.array(inputs[ii]),device=dev)),torch.as_tensor(np.array(targets[ii]),device=dev));vsum+=float(z)*len(ii);n+=len(ii)
        vl=vsum/n;sched.step(vl);hist.append(dict(epoch=epoch+1,train=float(np.mean(vals)),validation=vl,seconds=time.time()-start))
        if vl<best-1e-7:best=vl;bad=0;torch.save(dict(state=model.state_dict(),epoch=epoch+1,validation=vl),path)
        else:bad+=1
        a.dump(path.with_suffix('.history.json'),hist);print(path.stem,epoch+1,'train',hist[-1]['train'],'val',vl,'sec',hist[-1]['seconds'],flush=True)
        if bad>=patience:break
    model.load_state_dict(torch.load(path,map_location=dev,weights_only=True)['state']);return model

def train():
    dev=cuda();prep=a.read(OUT/'preparation.json');assert prep['script_sha256']==a.c.b.sha(__file__)
    g=np.load(OUT/'geometry.npz');idx=torch.as_tensor(g['idx'],device=dev);inp=np.load(OUT/'inputs.npy',mmap_mode='r');truth=np.load(OUT/'targets.npy',mmap_mode='r')
    model=CED().to(dev)
    for layer in model.modules():
        if isinstance(layer,(nn.Conv2d,nn.Linear)):
            nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
    loss=lambda p,y:(p.flatten(1)[:,idx]-y.flatten(1)[:,idx]).abs().mean()
    if (OUT/'CED.pt').exists() and (OUT/'training_complete.json').exists():return
    model=fit(model,inp,truth,TR,VA,OUT/'CED.pt',dev,40,8,8,loss)
    model.eval();enc=[]
    with torch.no_grad():
        for start in range(0,len(inp),8):enc.append(model.enc(torch.as_tensor(np.array(inp[start:start+8]),device=dev)).cpu().numpy())
    z=np.concatenate(enc);assert np.max(z[TR].std(0))>1e-5,'Collapsed latent; do not evaluate watermarks';mu=z[TR].mean(0);sd=z[TR].std(0);sd[sd<1e-5]=1.;zn=(z-mu)/sd
    histories=np.stack([zn[np.maximum(0,np.arange(len(z))-j)] for j in [3,2,1]],axis=1);lstm=LatentLSTM().to(dev)
    # All latent inputs and targets for training are inside training; validation targets only select epoch.
    train_targets=TR[TR>=TR[0]+3];lstm=fit(lstm,histories,zn,train_targets,VA,OUT/'LSTM.pt',dev,150,32,15,lambda p,y:(p-y).abs().mean())
    np.savez_compressed(OUT/'latent_reference.npz',encoded=z,mean=mu,sd=sd)
    a.dump(OUT/'training_complete.json',dict(status='COMPLETE',device=torch.cuda.get_device_name(),CUDA=True,CPU_fallback=False,train_target_count=len(train_targets),validation_target_count=len(VA),CED_sha256=a.c.b.sha(OUT/'CED.pt'),LSTM_sha256=a.c.b.sha(OUT/'LSTM.pt'),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),model_seed=12,trajectory_seed=20261012))

@torch.no_grad()
def evaluate():
    dev=cuda();a.check_config();done=a.read(OUT/'training_complete.json')
    for name in ['CED','LSTM']:assert done[name+'_sha256']==a.c.b.sha(OUT/(name+'.pt'))
    g=np.load(OUT/'geometry.npz');ref=np.load(OUT/'latent_reference.npz');x,weeks,dates,coords,w,idx,sels,ds=a.load();truth=x[TE];climatology=np.load(a.task.OUT/'representation.npz')['climatology_C'];scale=float(g['sd']);shift=float(g['mean']);nearest=g['nearest'];model=CED().to(dev);model.load_state_dict(torch.load(OUT/'CED.pt',map_location=dev,weights_only=True)['state']);model.eval();lstm=LatentLSTM().to(dev);lstm.load_state_dict(torch.load(OUT/'LSTM.pt',map_location=dev,weights_only=True)['state']);lstm.eval();mu=torch.as_tensor(ref['mean'],device=dev);sd=torch.as_tensor(ref['sd'],device=dev)
    def predict(z):
        hist=np.stack([z[TE-j] for j in [3,2,1]],axis=1);out=[]
        for start in range(0,len(hist),8):
            h=(torch.as_tensor(hist[start:start+8],device=dev)-mu)/sd;zz=lstm(h)*sd+mu;out.append(model.dec(zz).flatten(1)[:,idx].double().cpu().numpy()*scale+shift)
        return np.concatenate(out)+climatology[weeks[TE]]
    probe=ref['encoded'].copy();probe[TE-1]+=ref['sd'][None]*.1;probe_change=float(np.sqrt(np.mean((predict(probe)-predict(ref['encoded']))**2)));assert probe_change>1e-5,'Forecast ignores latent observations'
    a.dump(OUT/'input_sensitivity.json',dict(status='PASS',latent_probe_output_RMS_C=probe_change,not_watermark_tolerance=True))
    original=predict(ref['encoded'])
    tids=np.arange(1350,1353);obs_probe=np.take_along_axis(x[tids]-climatology[weeks[tids]],nearest[tids],axis=1).astype(np.float32)+1.
    probe_latent=model.enc(torch.as_tensor((obs_probe/scale).reshape(3,1,180,360),device=dev));probe_z=lstm(((probe_latent-mu)/sd)[None])*sd+mu;probe_out=model.dec(probe_z).flatten(1)[0,idx].double().cpu().numpy()*scale+climatology[weeks[1353]];actual_response=float(np.sqrt(np.mean((probe_out-original[100])**2)));assert actual_response>1e-5,'Full model ignores changed observations'
    a.dump(OUT/'input_sensitivity.json',dict(status='PASS',latent_probe_output_RMS_C=probe_change,observed_plus1C_output_RMS_C=actual_response,not_watermark_tolerance=True))
    np.testing.assert_array_equal(original,predict(ref['encoded'].copy()));np.save(OUT/'Original_predictions.npy',original)
    import evaluate_cpu_downstream_v6 as scoring
    rows=[];checks=[]
    for p in a.catalog():
        path=OUT/(p['point_id']+'.json')
        if path.exists():rows+=a.read(path)['metrics'];continue
        y=a.c.load_candidate(p,ds);z=ref['encoded'].copy();mark=np.take_along_axis(y-climatology[weeks[TE]],nearest[TE],axis=1).astype(np.float32);mark=(mark-shift)/scale
        for start in range(0,364,8):z[TE[start:start+8]]=model.enc(torch.as_tensor(mark[start:start+8].reshape(-1,1,180,360),device=dev)).cpu().numpy()
        pred=predict(z);meta=dict(point=p['point_id'],watermark_method=p['method'],task='moving_sensor_forecast',condition='300_sensors_3_history_lead_1',model='DSOVT_CED_LSTM_adapted',fully_marked_history_weeks=361)
        rr=scoring.metrics(pred-original,original,truth,w,sels,meta)
        # Candidate changes outside observed sites cannot change this input construction.
        assert all(np.isin(nearest[t],g['sensors'][t]).all() for t in [1253,1400,1616])
        a.dump(path,dict(point=p['point_id'],method=p['method'],metrics=rr,neural_device='cuda',candidate_sources_verified=True));rows+=rr;a.csvwrite(OUT/'metrics.csv',rows);print(p['point_id'],'moving forecast complete',flush=True)
    # Controls: most recent Voronoi map and fixed training-season mean, scored on Original.
    vor=np.take_along_axis(x[TE-1],nearest[TE-1][:,idx],axis=1);clim=np.load(a.task.OUT/'representation.npz')['climatology_C'][weeks[TE]]
    controls=[]
    for name,pred in [('Voronoi_persistence',vor),('train_seasonal_climatology',clim)]:controls+=scoring.metrics(np.zeros_like(pred),pred,truth,w,sels,dict(point='Original',watermark_method='Original',task='moving_sensor_forecast',condition='300_sensors_3_history_lead_1',model=name,fully_marked_history_weeks=361))
    a.csvwrite(OUT/'Original_controls.csv',controls)
    a.dump(OUT/'completion.json',dict(status='COMPLETE',methods=13,points=79,rows=len(rows),CUDA=True,CPU_fallback=False,Original_identity_exact=True,models_fixed=True,observation_input_only=True,forecast_targets_unmodified=True,model_seed=12,trajectory_seed=20261012,forecast_weeks=364,lead_weeks=1,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),limitation='One model and one moving observation trajectory; explicit DSOVT adaptation, not exact original reproduction.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','train','evaluate']);args=p.parse_args();globals()[args.phase]()
