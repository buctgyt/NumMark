"""Train one gated paired-stream model, or an explicitly synthetic smoke profile."""
from pathlib import Path
import argparse,json,random,time,datetime
import numpy as np
import pandas as pd
import mxnet as mx
from gluonts.dataset.common import ListDataset
from gluonts.mx.trainer import Trainer
from gluonts.core.serde import dump_json
from gluonts.transform import MapTransformation
from k2_dual_stream_v1 import DualStreamDeepAREstimator,training_record
from tourism_training_supp_v1_runtime import R,CONFIG,load,dump,sha,claim,array_hash,validate_request,completed_job

class WindowAudit(MapTransformation):
    def __init__(self,path):super().__init__();self.path=str(path)
    def map_transform(self,d,is_train):
        index=int(pd.Timestamp(d['forecast_start']).to_period('M').ordinal-pd.Timestamp(d['start']).to_period('M').ordinal)
        with open(self.path,'a') as f:f.write(json.dumps({'series':d.get('item_id'),'origin':index,'padding':int(d['past_is_pad'].sum())})+'\n')
        return d

class AuditedEstimator(DualStreamDeepAREstimator):
    def _create_instance_splitter(self,mode):
        base=super()._create_instance_splitter(mode)
        if mode=='training':return base+WindowAudit(self.audit_path)
        return base

def execute(job,device,synthetic=False):
    c=load(CONFIG);job=Path(job).resolve()
    if not synthetic:
        req=validate_request(c,job)
        if completed_job(job):return
        original=np.load(R/c['train_file']);delivered=np.load(R/req['input']);meta=load(R/c['series_file'])
        if device!='gpu':raise ValueError('Real training requires GPU')
        if original.shape!=(366,309) or delivered.shape!=original.shape:raise ValueError('Wrong training dimensions')
        settings=load(R/c['baseline_estimator'])['kwargs']
        starts=[datetime.datetime.strptime(m['start_timestamp'],'%Y-%m-%d %H-%M-%S') for m in meta];horizon=24
        lengths=np.load(R/c['lengths_file'])
    else:
        if job.parent!=R/'reports/rp1_training_supplement_20261116_v1/preflight/tourism':raise ValueError('Synthetic output outside test directory')
        lengths=np.array([67,103]);original=np.stack([10+np.sin(np.arange(103)/3),20+np.cos(np.arange(103)/4)]).astype(np.float64);original[0,67:]=0
        delivered=original.copy()
        for i,n in enumerate(lengths):delivered[i,:n]+=.001
        starts=['2000-01-01 00:00:00']*2;horizon=24
        settings=load(R/c['baseline_estimator'])['kwargs'].copy()
        settings.update(batch_size=2)
    if not np.isfinite(delivered).all():raise ValueError('Nonfinite input')
    if device=='gpu':
        if not mx.runtime.Features().is_enabled('CUDA') or mx.context.num_gpus()!=1:raise RuntimeError('GPU not available')
        mx.nd.ones((1,),ctx=mx.gpu(0)).wait_to_read()
    # Claim before fit; never overwrite a previously started job.
    claim(job/'started.json',{'synthetic':synthetic,'device':device,'seed':c['seed'],'at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    random.seed(c['seed']);np.random.seed(c['seed']);mx.random.seed(c['seed'])
    kw={k:v for k,v in settings.items() if k not in ('trainer','distr_output')}
    assert settings['distr_output']['class'].endswith('StudentTOutput') and settings['distr_output']['kwargs']=={}
    tkw=settings['trainer']['kwargs'].copy();tkw['ctx']=mx.gpu(0) if device=='gpu' else mx.cpu()
    if synthetic:tkw.update(epochs=1,num_batches_per_epoch=1)
    estimator=AuditedEstimator(trainer=Trainer(**tkw),**kw);estimator.audit_path=job/'training_windows.jsonl'
    dataset=[]
    for i,(clean,watermarked,start) in enumerate(zip(original,delivered,starts)):
        row=training_record(clean,watermarked,pd.Timestamp(start,freq='1M'),int(lengths[i]));row['item_id']=str(i);dataset.append(row)
    clean_hash=array_hash(original);input_hash=array_hash(delivered)
    dump(job/'input_contract.json',{'shape':original.shape,'original_target_sha256':clean_hash,'input_float32_sha256':input_hash,'future_evaluation_targets_loaded_before_fit':False,'context_loss':'original targets','real_lengths':lengths.tolist(),'storage_padding_removed':True,'teacher_forcing':'delivered values','window_seed':c['seed']})
    dump(job/'resolved_estimator.json',json.loads(dump_json(estimator)))
    start=time.monotonic();predictor=estimator.train(ListDataset(dataset,freq='1M'));fit_seconds=time.monotonic()-start
    if array_hash(original)!=clean_hash:raise ValueError('Original supervision changed')
    model=job/'model';model.mkdir();predictor.serialize(model)
    dump(job/'fit_completed.json',{'fit_seconds':fit_seconds,'fits':1,'synthetic':synthetic})
    # Evaluate clean prefixes. Held-out targets are first loaded AFTER fitting.
    evaluation=ListDataset([{'target':x[:int(n)],'start':pd.Timestamp(t,freq='1M')} for x,t,n in zip(original,starts,lengths)],freq='1M')
    random.seed(c['seed']);np.random.seed(c['seed']);mx.random.seed(c['seed'])
    forecasts=list(predictor.predict(evaluation,num_samples=100))
    samples=np.stack([f.samples for f in forecasts]);raw=np.stack([f.median for f in forecasts]);pred=raw
    if samples.shape!=(len(original),100,horizon) or not np.isfinite(samples).all():raise ValueError('Invalid prediction output')
    np.save(job/'predictions.npy',pred);np.save(job/'samples.npy',samples)
    if synthetic:truth=np.stack([x[int(n)-horizon:int(n)] for x,n in zip(original,lengths)]);reference=truth.copy()
    else:truth=np.load(R/c['targets_file']);reference=np.load(R/c['clean_prediction'])
    if pred.shape!=truth.shape or reference.shape!=truth.shape:raise ValueError('Evaluation shape mismatch')
    per=np.sqrt(np.mean((pred-truth)**2,axis=1));ref=np.sqrt(np.mean((reference-truth)**2,axis=1)).mean()
    np.save(job/'rmse_per_series.npy',per)
    score={'mean_series_rmse':float(per.mean()),'clean_mean_series_rmse':float(ref),'rmse_relative_increase_percent':float(100*(per.mean()/ref-1)) if ref>0 else None,'prediction_output_rmse':float(np.sqrt(np.mean((pred-reference)**2,axis=1)).mean()),'synthetic':synthetic,'model_fits':1}
    dump(job/'scores.json',score)
    files={str(p.relative_to(R)):sha(p) for p in job.rglob('*') if p.is_file() and p.name!='run.log'}
    dump(job/'completed.json',{'status':'completed','synthetic':synthetic,'files':files,'scores':score})
    print('JOB_COMPLETED',str(job),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job');p.add_argument('--synthetic',action='store_true');p.add_argument('--device',choices=['cpu','gpu'],default='gpu');a=p.parse_args()
    execute(a.job,a.device,a.synthetic)
