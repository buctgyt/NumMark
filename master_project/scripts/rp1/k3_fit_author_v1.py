"""Translate author MATLAB centering, exact SVD, pivoted QR and backslash to Python."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='8'
import time,torch
from k3_reconstruction_v1 import *

def main():
 p=OUT/'baseline';p.mkdir(exist_ok=True)
 with (p/'started.json').open('x') as f:json.dump({'at':now(),'device':'cuda:0','fits':1},f)
 start=time.monotonic();train=np.load(OUT/'inputs/train.npy');truth=np.load(OUT/'inputs/evaluation.npy',mmap_mode='r');meta=load(OUT/'data_quality.json')
 mean=train.mean(axis=0);a=np.ascontiguousarray((train-mean).T)
 torch.manual_seed(C['seed']);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False
 assert torch.cuda.get_device_name(0)==C['model']['gpu'];print('GPU exact float64 SVD',a.shape,flush=True)
 t=torch.tensor(a,dtype=torch.float64,device='cuda:0');u,s,vh=torch.linalg.svd(t,full_matrices=False,driver='gesvd');torch.cuda.synchronize()
 basis=u[:,:100].cpu().numpy();singular=s.cpu().numpy();right=vh[:100].cpu().numpy();del t,u,s,vh;torch.cuda.empty_cache()
 # Canonicalize signs only; the POD subspace and pivoted-QR objective are invariant.
 signs=np.sign(basis[np.argmax(abs(basis),axis=0),np.arange(100)]);basis*=signs;right*=signs[:,None]
 print('CPU column-pivoted QR',basis.T.shape,flush=True)
 q,r,piv=linalg.qr(basis.T,mode='economic',pivoting=True);sensors=piv[:100];hidden=np.ones(len(mean),bool);hidden[sensors]=False
 b=basis[sensors];rank=int(np.linalg.matrix_rank(b));condition=float(np.linalg.cond(b));assert rank==100 and np.isfinite(condition)
 sd=train[:,sensors].std(axis=0,ddof=0);assert (sd>0).all()
 observations=np.array(truth[:,sensors]);limits=meta['valid_range_C'];assert ((observations-.05*sd>=limits[0])&(observations+.05*sd<=limits[1])).all()
 m={'mean':mean,'basis':basis,'sensors':sensors,'hidden':hidden,'training_sd':sd}
 np.savez(p/'model.npz',**m);np.savez(p/'fit_evidence.npz',singular_values=singular,right_vectors=right,qr_Q=q,qr_R=r,qr_pivots=piv)
 coords=np.load(OUT/'inputs/coordinates.npz');np.savez(p/'receiver_metadata.npz',sensor_grid=coords['grid'][sensors],week_indices=coords['evaluation_original_indices'],sd=sd)
 np.save(p/'observations.npy',observations);coef=coefficients(observations,m);np.save(p/'coefficients.npy',coef)
 full=np.lib.format.open_memmap(p/'reconstructed.npy',mode='w+',dtype=np.float64,shape=truth.shape)
 measured=score(coef,m,truth,save_full=full);full.flush()
 # Mean-field reference is a fixed comparison, not an additional fitted candidate.
 mean_sse=sum(float(np.sum((truth[i:i+32,hidden]-mean[hidden])**2)) for i in range(0,len(truth),32));mean_rmse=float(np.sqrt(mean_sse/measured['score_cells']))
 obs_res=float(np.max(abs(full[:,sensors]-observations)));assert obs_res<1e-8
 ortho=float(np.max(abs(basis.T@basis-np.eye(100))));assert ortho<1e-10
 residual=float(np.linalg.norm(a@right.T-basis*singular[:100])/np.linalg.norm(basis*singular[:100]));assert residual<1e-8
 # Independently solve the author's first evaluation snapshot with least squares.
 first=linalg.lstsq(b,observations[0]-mean[sensors],lapack_driver='gelsd')[0];first_delta=float(np.max(abs(first-coef[0])));assert first_delta<1e-8
 result={'status':'completed','implementation':'Python translation of fixed author MATLAB numerical pipeline','training_snapshots':len(train),'evaluation_snapshots':len(truth),'ocean_cells':len(mean),'rank':100,'sensors':100,'observation_matrix_rank':rank,'observation_matrix_condition_number':condition,'basis_orthogonality_max_error':ortho,'svd_equation_relative_residual':residual,'first_snapshot_independent_solve_max_error':first_delta,'observed_reconstruction_max_error_C':obs_res,'retained_training_energy_fraction':float(np.sum(singular[:100]**2)/np.sum(singular**2)),'reconstruction':measured,'training_mean_reference_rmse_C':mean_rmse,'beats_training_mean_reference':measured['rmse_C']<mean_rmse,'fits':1,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'seconds':time.monotonic()-start,'finished_at':now()}
 dump(p/'result.json',result);print('BASELINE COMPLETE RMSE',measured['rmse_C'],'mean',mean_rmse,flush=True)

if __name__=='__main__':main()
