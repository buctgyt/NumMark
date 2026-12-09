"""Independent GPU check: state carried from burn-in and expanded SDEIM formula."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import common_evaluation_v6 as a
import evaluate_independent_sdeim_v1 as old
import torch,numpy as np,csv
OUT=a.ROOT/'results/rp1_gpu_completion_v7/lstm'
@torch.no_grad()
def run():
    assert torch.cuda.is_available();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dev=torch.device('cuda');torch.cuda.set_per_process_memory_fraction(.15)
    x,weeks,dates,coords,w,idx,sels,ds=a.load();base=old.BASE/'original';mean=np.load(base/'train_mean.npy');ss=np.load(base/'cpqr_sensor_indices.npy');z=lambda v:torch.tensor(np.asarray(v),device=dev,dtype=torch.float64)
    phi=z(np.load(base/'Phi_300.npy'));bp=z(np.load(base/'B_pseudoinverse.npy'));Z=z(np.load(base/'Z.npy'));A=phi@bp;C=phi@Z;truth=z(x[1253:1617].T-mean[:,None]);folder=old.BASE/'paired_original/seed_0';state=torch.load(folder/'trained_lstm.pt',weights_only=True,map_location=dev)
    with torch.device(dev):model=old.KernelLSTM(state['input_size'],state['hidden_size'],state['output_size'])
    model.load_state_dict(state['model_state_dict']);model.eval();im,ist,tm,tst=[z(np.load(folder/(n+'.npy')))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
    burn=z(np.load(base/'train_anomalies.npy',mmap_mode='r')[ss,-50:]);_,hidden=model(((burn-im)/ist).T[None].float())
    def infer(field):
        inp=field[ss];pred,_=model(((inp-im)/ist).T[None].float(),tuple(v.clone() for v in hidden));xi=pred[0].T.double()*tst+tm
        return A@inp+C@xi
    orig=infer(truth);rows=list(csv.DictReader((OUT/'metrics.csv').open()));selected={}
    for p in a.catalog():selected.setdefault(p['method'],p)
    checks=[]
    for p in selected.values():
        y=z(a.c.load_candidate(p,ds).T-mean[:,None]);r=infer(y);err=r-truth;re=float((torch.linalg.vector_norm(err,dim=0)/torch.linalg.vector_norm(truth,dim=0)).mean());rmse=float(torch.sqrt((err*err).mean()));out=float(torch.sqrt(((r-orig)**2).mean()));saved=next(q for q in rows if q['point']==p['point_id'] and q['seed']=='0');diff={k:abs(v-float(saved[k])) for k,v in [('candidate_relative_error',re),('candidate_RMSE_C',rmse),('output_RMS_C',out)]};assert max(diff.values())<1e-5
        checks.append(dict(point=p['point_id'],method=p['method'],differences=diff));print(p['point_id'],'separate state/formula PASS',flush=True)
    altered=truth.clone();hidden_ids=np.setdiff1d(np.arange(len(idx)),ss)[:100];altered[hidden_ids]+=1.;torch.testing.assert_close(infer(altered),orig,atol=0,rtol=0)
    a.dump(OUT/'independent_verification.json',dict(status='PASS',methods=13,checks=checks,burn_state_carried_separately=True,reconstruction_matrix_expanded=True,unobserved_input_invariance_exact=True,CPU_inference_used=False,script_sha256=a.c.b.sha(__file__)))
if __name__=='__main__':run()
