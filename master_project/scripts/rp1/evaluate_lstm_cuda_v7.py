"""Prepared 79-candidate frozen-model LSTM-SDEIM evaluator; CUDA is mandatory.

No CPU inference fallback. This entry remains unexecuted beyond its GPU check
Original and candidates share CUDA; frozen prior Original metrics are independently checked.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import common_evaluation_v6 as a
import torch,numpy as np
import evaluate_independent_sdeim_v1 as legacy
OUT=a.ROOT/'results/rp1_gpu_completion_v7/lstm'

def require_cuda():
    if not torch.cuda.is_available() or torch.cuda.device_count()==0:
        OUT.mkdir(parents=True,exist_ok=True)
        a.dump(OUT/'status.json',dict(status='NOT_RUN_GPU_UNAVAILABLE',CUDA_required=True,CPU_fallback_used=False,model_inference_started=False,points_expected=79,methods_expected=13))
        raise SystemExit('GPU unavailable: LSTM-SDEIM not run; CPU fallback forbidden.')
    torch.empty(1,device='cuda').add_(1);torch.cuda.synchronize()

@torch.no_grad()
def run():
    require_cuda();a.check_config();OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.25);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checks=[];old=a.read(legacy.BASE/'independent_sdeim_summary.json')
    # Check all frozen train-only artifacts before opening any candidate.
    manifest=a.read(legacy.BASE/'manifest.json')
    assert manifest['split']['fit_indices']==[0,1253] and manifest['split']['evaluation_indices']==[1253,1617]
    for p,h in manifest['artifacts'].items():assert legacy.sha256(a.ROOT/p)==h,p
    x,weeks,dates,coords,w,idx,selections,ds=a.load();base=legacy.BASE/'original'
    arrays={name:np.load(base/(name+'.npy'),mmap_mode='r') for name in ['train_mean','train_anomalies','ocean_indices','cpqr_sensor_indices','Phi_300','B_pseudoinverse','Z']}
    np.testing.assert_array_equal(idx,arrays['ocean_indices'])
    dev=torch.device('cuda');tensor=lambda v:torch.as_tensor(np.array(v),dtype=torch.float64,device=dev)
    phi,bplus,z=[tensor(arrays[n]) for n in ['Phi_300','B_pseudoinverse','Z']];mean=tensor(arrays['train_mean'])[:,None];truth=tensor(x[1253:1617].T)-mean;sensors=np.asarray(arrays['cpqr_sensor_indices'],int)
    np.testing.assert_array_equal(x[1253:1617].T-np.asarray(arrays['train_mean'])[:,None],np.load(base/'eval_anomalies.npy'))
    burn=np.asarray(arrays['train_anomalies'][sensors,-50:]);models={};orig={};rows=[]
    def infer(inputs,panel):
        model,im,ist,tm,tst=panel
        sequence=torch.cat([(tensor(burn)-im)/ist,(inputs-im)/ist],1).T[None].float()
        assert sequence.is_cuda and next(model.parameters()).is_cuda
        pred,_=model(sequence);xi=pred[0,50:].T.double()*tst+tm
        return phi@(bplus@inputs+z@xi)
    for seed in range(10):
        folder=legacy.BASE/'paired_original'/f'seed_{seed}';state=torch.load(folder/'trained_lstm.pt',map_location=dev,weights_only=True)
        with torch.device(dev):model=legacy.KernelLSTM(int(state['input_size']),int(state['hidden_size']),int(state['output_size']))
        model.load_state_dict(state['model_state_dict']);model.eval()
        stats=[tensor(np.load(folder/(n+'.npy')))[:,None] for n in ['input_mean','input_std','target_mean','target_std']]
        models[seed]=(model,*stats);orig[seed]=infer(truth[sensors],models[seed]);assert torch.isfinite(orig[seed]).all()
        identity=infer(truth[sensors].clone(),models[seed]);torch.testing.assert_close(identity,orig[seed],rtol=0,atol=0)
        prev=old['original_baseline']['seed_rows'][seed];re=float((torch.linalg.vector_norm(orig[seed]-truth,dim=0)/torch.linalg.vector_norm(truth,dim=0)).mean());rmse=float(torch.sqrt(((orig[seed]-truth)**2).mean()))
        assert abs(re-prev['mean_relative_error'])<1e-5 and abs(rmse-prev['rmse'])<1e-5
        checks.append(dict(seed=seed,original_relative_error=re,previous_relative_error=prev['mean_relative_error'],difference=re-prev['mean_relative_error'],identity_equal=True))
    a.dump(OUT/'Original_verification.json',dict(status='PASS',checks=checks,device='cuda',CPU_inference_used=False))
    for p in a.catalog():
        candidate=tensor(a.c.load_candidate(p,ds).T)-mean
        for seed,panel in models.items():
            output=infer(candidate[sensors],panel);o=orig[seed];err=output-truth;oe=o-truth
            relative=torch.linalg.vector_norm(err,dim=0)/torch.linalg.vector_norm(truth,dim=0);orel=torch.linalg.vector_norm(oe,dim=0)/torch.linalg.vector_norm(truth,dim=0)
            rows.append(dict(point=p['point_id'],method=p['method'],seed=seed,original_relative_error=float(orel.mean()),candidate_relative_error=float(relative.mean()),relative_error_change=float((relative-orel).mean()),original_RMSE_C=float(torch.sqrt((oe*oe).mean())),candidate_RMSE_C=float(torch.sqrt((err*err).mean())),output_RMS_C=float(torch.sqrt(((output-o)**2).mean())),device='cuda'))
        a.csvwrite(OUT/'metrics.csv',rows);print(p['point_id'],'CUDA complete',flush=True)
    a.dump(OUT/'status.json',dict(status='COMPLETE',points=79,methods=13,seeds=10,CUDA_required=True,CPU_fallback_used=False,script_sha256=a.c.b.sha(__file__),GPU=torch.cuda.get_device_name(),verification='Original metrics checked against frozen historical reference, identity and data layout verified',peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),CPU_inference_used=False))
if __name__=='__main__':run()
