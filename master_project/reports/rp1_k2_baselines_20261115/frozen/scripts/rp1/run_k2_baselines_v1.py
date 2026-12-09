"""One fixed, source-aligned electricity baseline run. Default is read-only validate."""
import argparse, csv, importlib.metadata, json, os, platform, resource, shutil, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits
from k2_electricity_adapter_v1 import ROOT, CONFIG, load, dump, sha, now, training_windows, recursive_forecast, reference_forecasts
C=load(CONFIG); OUT=ROOT/C['output_dir']; DATA=ROOT/C['data_dir']
METHODS=['persistence','seasonal_24','seasonal_168','pooled_regression','catboost']

def fit_pooled(train,lag):
    # QR factors retain the full least-squares objective without normal equations.
    factors=[];n=0
    with threadpool_limits(limits=C['models']['pooled_regression']['blas_threads']):
        for i in range(len(train)):
            x,y,_=training_windows(train[i:i+1],lag)
            r=linalg.qr(np.column_stack((x,y)),mode='r',check_finite=False)[0][:lag+1]
            factors.append(r);n+=len(y)
        factor=linalg.qr(np.vstack(factors),mode='r',check_finite=False)[0][:lag+1]
        beta,_,rank,singular=linalg.lstsq(factor[:,:lag],factor[:,lag],cond=C['models']['pooled_regression']['svd_cutoff'],lapack_driver='gelsd')
    if rank!=lag:raise ValueError(f'rank deficient: {rank}/{lag}')
    return beta,factor,{'rank':int(rank),'singular_values':singular.tolist(),'condition_number':float(singular[0]/singular[-1]),'training_windows':n,'fit_intercept':False}

def validate():
    m=load(DATA/'manifest.json');assert m['config_sha256']==sha(CONFIG)
    assert all(sha(DATA/p)==h for p,h in m['files'].items())
    assert importlib.metadata.version('catboost')==C['models']['catboost']['version']
    if (OUT/'run_manifest.json').exists():
        frozen=load(OUT/'run_manifest.json')
        assert all(sha(ROOT/p)==h for p,h in frozen['frozen_inputs'].items()),'frozen inputs changed'
    print('VALIDATE PASS',flush=True)

def freeze():
    validate()
    if (OUT/'run_manifest.json').exists():print('Existing manifest reused');return
    evidence=OUT/'evidence'
    for name in C['source']['files']:
        source=ROOT/'reports/rp1_task_protocol_audit_20261114_v2/evidence'/name
        shutil.copyfile(source,evidence/name)
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    dump(OUT/'environment.json',{'python':sys.version,'platform':platform.platform(),'packages':versions,'cpu_count':os.cpu_count(),'thread_budget':16})
    frozen=[CONFIG,ROOT/'scripts/rp1/k2_electricity_adapter_v1.py',Path(__file__),DATA/'manifest.json',OUT/'environment.json']+list(evidence.iterdir())
    original_manifest=load(ROOT/'reports/rp1_three_tables_20261115_v5/source_manifest.json')['files']
    protected={p:h for p,h in original_manifest.items() if p.startswith('reports/rp1_k1') or p.startswith('configs/rp1/k1_') or p=='configs/rp1/benchmark_registry_v1.json'}
    dump(OUT/'historical_protected.json',protected)
    manifest={'frozen_at':now(),'config':str(CONFIG.relative_to(ROOT)),'frozen_inputs':{str(p.relative_to(ROOT)):sha(p) for p in frozen},'data_manifest_sha256':sha(DATA/'manifest.json'),'models':METHODS,'single_condition_runs':1,'no_test_based_tuning':True,'timeout_seconds':C['resource_limits']['worker_timeout_seconds']}
    with (OUT/'run_manifest.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
    frozen_dir=OUT/'frozen';frozen_dir.mkdir()
    for p in frozen:
        dest=frozen_dir/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    print('FROZEN',flush=True)

def worker(method):
    validate();dest=OUT/method;dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():print('Reuse completed',method);return
    with (dest/'started.json').open('x') as f:json.dump({'started_at':now(),'method':method,'pid':os.getpid(),'manifest_sha256':sha(OUT/'run_manifest.json')},f)
    start=time.monotonic()
    train=np.load(DATA/'train.npy',mmap_mode='r');scales=np.load(DATA/'scales.npy');context=np.load(DATA/'context.npy')
    h=C['protocol']['horizon'];lag=C['protocol']['lag'];fit_count=0;params={};trace=None
    try:
        if method in C['references']:
            pred=reference_forecasts(train,h)[method]
        elif method=='pooled_regression':
            beta,factor,params=fit_pooled(train,lag);fit_count=1
            np.save(dest/'coefficients.npy',beta);np.save(dest/'qr_factor.npy',factor)
            print('Pooled fit complete',params,flush=True)
            pred,trace=recursive_forecast(lambda x:x@beta,context,scales,h)
        else:
            from catboost import CatBoostRegressor,Pool
            shape=(len(train)*(train.shape[1]-lag),lag)
            x=np.lib.format.open_memmap(dest/'training_features.npy',mode='w+',dtype=np.float64,shape=shape)
            y=np.lib.format.open_memmap(dest/'training_labels.npy',mode='w+',dtype=np.float64,shape=(shape[0],))
            n=train.shape[1]-lag
            for i in range(len(train)):
                xx,yy,_=training_windows(train[i:i+1],lag,scales[i:i+1]);x[i*n:(i+1)*n]=xx;y[i*n:(i+1)*n]=yy
            x.flush();y.flush()
            print('All training windows prepared',shape,flush=True)
            pool=Pool(x,label=y,feature_names=[f'Lag{i}' for i in range(1,lag+1)],thread_count=16)
            model=CatBoostRegressor(**C['models']['catboost']['params']);model.fit(pool);fit_count=1
            model.save_model(str(dest/'model.cbm'));params=model.get_all_params();dump(dest/'resolved_parameters.json',params)
            dump(dest/'learning_log.json',model.get_evals_result())
            del pool
            pred,trace=recursive_forecast(lambda x:model.predict(x,thread_count=16),context,scales,h)
        np.save(dest/'predictions.npy',pred)
        if trace is not None:np.save(dest/'recursive_inputs.npy',trace)
        # Evaluation targets first enter only after predictions have been completed and saved.
        targets=np.load(DATA/'targets.npy');assert pred.shape==targets.shape and np.isfinite(pred).all()
        rmse=np.sqrt(np.mean((pred-targets)**2,axis=1));np.save(dest/'rmse_per_series.npy',rmse)
        names=load(DATA/'series.json')['names']
        with (dest/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['series','horizon_step','target','prediction'])
            for i,name in enumerate(names):
                for j in range(h):w.writerow([name,j+1,float(targets[i,j]),float(pred[i,j])])
        result={'status':'completed','method':method,'fit_count':fit_count,'forecast_origins_per_series':1,'series_count':len(names),'horizon':h,'predicted_values':int(pred.size),'primary_mean_series_rmse':float(rmse.mean()),'diagnostic_pooled_rmse':float(np.sqrt(np.mean((pred-targets)**2))),'resolved_parameters':params,'elapsed_seconds':time.monotonic()-start,'peak_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'completed_at':now()}
        dump(dest/'result.json',result)
        dump(dest/'artifacts.json',{str(p.relative_to(dest)):sha(p) for p in dest.iterdir() if p.is_file() and p.name!='artifacts.json'})
        print(json.dumps(result,ensure_ascii=False),flush=True)
    except Exception:
        dump(dest/'failure.json',{'status':'failed','time':now(),'traceback':traceback.format_exc(),'automatic_retry':False});raise

def run():
    validate()
    if (OUT/'run_summary.json').exists():print('Completed batch reused');return
    assert (OUT/'run_manifest.json').exists()
    with (OUT/'batch_started.json').open('x') as f:json.dump({'started_at':now(),'manifest_sha256':sha(OUT/'run_manifest.json')},f)
    (OUT/'logs').mkdir(exist_ok=True)
    states=[]
    for method in METHODS:
        dest=OUT/method
        if (dest/'started.json').exists():raise RuntimeError('Previously started condition; no retry: '+method)
        with (OUT/'logs'/f'{method}.log').open('w') as log:
            cmd=[sys.executable,str(Path(__file__)),'worker','--method',method]
            env=dict(os.environ,OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='16',MKL_NUM_THREADS='8')
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            print('Started',method,'pid',proc.pid,flush=True)
            began=time.monotonic()
            while proc.poll() is None:
                elapsed=time.monotonic()-began
                if elapsed>C['resource_limits']['worker_timeout_seconds']:
                    print('Hard timeout; terminating',method,flush=True);proc.terminate()
                    try:proc.wait(15)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    dump(dest/'timeout.json',{'elapsed_seconds':elapsed,'automatic_retry':False});break
                time.sleep(10)
            states.append({'method':method,'exit_code':proc.returncode})
            print('Finished',method,'exit',proc.returncode,flush=True)
    results=[load(OUT/m/'result.json') for m in METHODS if (OUT/m/'result.json').exists()]
    dump(OUT/'run_summary.json',{'finished_at':now(),'states':states,'completed':len(results),'models_fitted':sum(r['fit_count'] for r in results),'conditions':results,'no_watermark_experiments':True})
    if any(s['exit_code'] for s in states):raise RuntimeError('Condition failure; see logs. No automatic retry.')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['validate','freeze','run','worker'],nargs='?',default='validate');a.add_argument('--method',choices=METHODS);args=a.parse_args()
    if args.action=='worker':
        assert args.method;worker(args.method)
    else:globals()[args.action]()
