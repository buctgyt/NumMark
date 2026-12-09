"""Execute the complete registered remaining K1 batch once per condition.

Derived from the frozen v2 runner. v2 and its completed products remain unchanged.
Default action is read-only validation.
"""
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_name]='1'
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
import warnings
import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from k1_data_adapter import ROOT,sha,write_json,write_carrier,read_carrier,validate_watermark_input
from run_k1_baselines import make_model,scores,now
from k1_utility_gate_v1 import utility_gate
from k1_remaining_adapters_v7 import embed as extension_embed, extract as extension_extract
from concurrent.futures import ThreadPoolExecutor
import fcntl
from benchmark_contract_v1 import (validate_plan, require_admission, existing_condition,
    native_information_bits, score_information_bits, budget_metrics, claim_condition, REGISTRY)

CFG=ROOT/'configs/rp1/k1_remaining_v7.json'
ADMISSION=ROOT/'configs/rp1/k1_remaining_admission_v7.json'


def read(path):
    return json.loads(Path(path).read_text())


def rel(path):
    return str(Path(path).relative_to(ROOT))


def conditions(c):
    return [(d,m,a,s) for d in c['datasets'] for m in c['methods']
            for a in (c['budget_sd_fractions'][:1] if c['numeric_adaptation'][m]['zero_watermark'] else c['budget_sd_fractions']) for s in c['stages']]


def name(d,m,a,s):
    return f'{d}/{m}/a{a:g}/{s}'


def credentials():
    return (hashlib.sha256(b'K1-utility-20261114/key').digest(),
            hashlib.sha256(b'K1-utility-20261114/message').digest()[:8])


def freeze():
    c=validate_plan(read(CFG));out=ROOT/c['output'];out.mkdir(parents=True,exist_ok=True)
    manifest=out/'run_manifest.json'
    if manifest.exists():
        old=read(manifest)
        for p,h in old['input_sha256'].items(): assert sha(ROOT/p)==h,p
        return c,out,old
    snapshot=read(ADMISSION)
    for m in c['methods']: assert require_admission(m,'dry_bean','S1')==snapshot[m]
    paths=[CFG,ADMISSION,Path(__file__),ROOT/'scripts/rp1/k1_remaining_adapters_v7.py',
           ROOT/'scripts/rp1/k1_utility_gate_v1.py',ROOT/'scripts/rp1/benchmark_contract_v1.py',
           ROOT/'scripts/rp1/k1_data_adapter.py',ROOT/'scripts/rp1/run_k1_baselines.py',
           ROOT/'scripts/rp1/k1_message_extensions_v1.py',ROOT/'scripts/rp1/three_adapted_methods_v4.py',
           ROOT/'scripts/rp1/k1_watermark_adapter.py',ROOT/'scripts/rp1/k1_qim_grouped_v2.py',
           ROOT/'scripts/rp1/audit_supplemental_classification_files.py',ROOT/'configs/rp1/k1_requirements.txt',
           ROOT/'results/rp1_three_adapted_v4/adapted_hash_v4.so']
    paths+=list((ROOT/'src/watermark').rglob('*.py'))
    paths+=list((ROOT/'SciWaterBench/shehab_v083').glob('*.py'))
    paths+=[ROOT/p['source'] for p in c['numeric_adaptation'].values()]
    from watermark.benchmark.domain_methods_v5 import medical_fit
    for d,spec in c['datasets'].items():
        task=ROOT/spec['config'];base=ROOT/c['original_results']/d
        prep=read(base/'data/preparation.json')
        assert sha(task)==prep['config_sha256'];assert sha(ROOT/prep['source'])==prep['source_sha256']
        for p,h in prep['artifacts'].items(): assert sha(base/'data'/p)==h
        for v in read(base/'selected_models.json')['selected'].values():
            p=base/'candidates'/v['id']/'model.joblib';assert sha(p)==v['model_sha256'];paths.append(p)
        paths += [task,base/'data/preparation.json',base/'data/train.npz',base/'data/test.npz',
                  base/'data/split_manifest.csv',base/'selected_models.json',base/'raw_predictions.csv',
                  base/'raw_quality.json',ROOT/prep['source']]
        train=dict(np.load(base/'data/train.npz',allow_pickle=False));mutable=spec['mutable_indices']
        sd=train['x'].std(0)[mutable]
        for alpha in c['budget_sd_fractions']:
            fit=out/'medical_training_fit'/d/f'a{alpha:g}.json';fit.parent.mkdir(parents=True,exist_ok=True)
            if not fit.exists():
                with fit.with_suffix('.started').open('x') as h: h.write(now())
                q=alpha*sd/10.5
                with threadpool_limits(limits=1): fitted=medical_fit(np.rint(train['x'][:,mutable]/q),train['y'],budget=10)
                write_json(fit,fitted)
            paths.append(fit)
    # Pin every historical conversion artifact that can be reused.
    for root,method in [('rp1_k1_watermark_utility_20261114','Li-T-lattice64'),
                        ('rp1_k1_extensions_20261115_v5','Gort2017-lattice64-v1'),
                        ('rp1_k1_extensions_20261115_v5','DCT2010-lattice64-v1')]:
        for d in c['datasets']:
            for alpha in c['budget_sd_fractions']:
                for stage in c['stages']:
                    prior=ROOT/'reports'/root/name(d,method,alpha,stage)
                    paths += [prior/'result.json',prior/'representation_control/carrier.csv']
                    for family in ('LR','HGB','SVM'):
                        paths.append(prior/'representation_control'/family/'paired_predictions.csv')
                        if stage=='S2': paths.append(prior/'representation_control'/family/'model.joblib')
    assert platform.python_version()=='3.10.20'
    import importlib.metadata
    required=read(ROOT/c['datasets']['dry_bean']['config'])['runtime']['packages']
    versions={k:importlib.metadata.version(k) for k in required};assert versions==required
    paths=sorted(set(paths));key,payload=credentials()
    result=dict(started_at=now(),status='frozen_before_first_watermark',protocol=rel(CFG),
        input_sha256={rel(p):sha(p) for p in paths},python=platform.python_version(),packages=versions,
        threads_per_worker=1,workers=c['workers'],key_hex=key.hex(),payload_hex=payload.hex(),
        information_bits_by_method={m:p['information_bits'] for m,p in c['numeric_adaptation'].items()},
        conditions=[name(*v) for v in conditions(c)],condition_count=len(conditions(c)),
        baseline_model_fits=0,repeats_per_condition=1,attack='none',medical_native_fits=6)
    for p in paths:
        if p.suffix in ('.py','.json','.txt') and not str(p).startswith(str(out)):
            target=out/'frozen'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_json(manifest,result)
    return c,out,result


def distortion(x,y,sd):
    delta=y-x;varying=sd>0
    nrmse=float(np.sqrt(np.mean((delta[:,varying]/sd[varying])**2))) if varying.any() else None
    return {'nrmse_all_fields_train_sd':nrmse,
            'modified_cells':int(np.count_nonzero(delta)), 'total_cells':int(delta.size),
            'modified_rows':int(np.any(delta!=0,axis=1).sum()),
            'rmse_by_field':np.sqrt(np.mean(delta**2,axis=0)).tolist(),
            'max_abs_change_by_field':np.abs(delta).max(0).tolist()}


def formula_residuals(x):
    calc=[x[:,2]/x[:,3],np.sqrt(1-(x[:,3]/x[:,2])**2),np.sqrt(4*x[:,0]/np.pi),
          x[:,0]/x[:,6],4*np.pi*x[:,0]/x[:,1]**2,x[:,7]/x[:,2]]
    return np.column_stack([x[:,j]-v for j,v in zip([4,5,7,9,10,11],calc)])


def carrier(folder,dataset,x,ids,features,mutable,sd,alpha,integer_indices,original):
    folder.mkdir(parents=True,exist_ok=True)
    # Preserve the unaltered proposal even if a field rule fails.
    np.save(folder/'proposal.npy',x,allow_pickle=False)
    np.save(folder/'row_ids.npy',ids,allow_pickle=False)
    # Integers are immutable in this batch. Check before using integer formatting.
    assert np.array_equal(x[:,integer_indices],original[:,integer_indices])
    write_carrier(folder/'carrier.csv',features,x,integer_indices)
    restored=read_carrier(folder/'carrier.csv',features)
    roundtrip=bool(np.array_equal(restored,x))
    detail=distortion(original,restored,sd)
    detail.update(csv_sha256=sha(folder/'carrier.csv'),row_ids_sha256=sha(folder/'row_ids.npy'),
                  roundtrip_exact=roundtrip,mutable_fields=[features[j] for j in mutable],
                  training_std=sd.tolist(),per_field_budget=(alpha*sd).tolist(),
                  carrier_rows=len(original),all_features=original.shape[1],
                  candidate_features=len(mutable),candidate_cells=len(original)*len(mutable),
                  modified_fraction_all=detail['modified_cells']/original.size,
                  modified_fraction_candidate=detail['modified_cells']/(len(original)*len(mutable)))
    try:
        assert roundtrip,'Float64 CSV round trip changed proposal'
        validate_watermark_input(dataset,folder/'carrier.csv',features,ids,
                                 np.load(folder/'row_ids.npy',allow_pickle=False),original,mutable)
        tolerance=32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(original),abs(restored)))
        assert np.all(abs(restored-original)<=alpha*sd+tolerance),'Distortion budget exceeded'
        contract=budget_metrics(original,restored,sd,mutable,alpha,
                                read(CFG)['nrmse_budget_by_alpha'][str(alpha)])
        detail['budget_contract']=contract
        detail['nrmse_all_fields_train_sd']=contract['nrmse']
        detail['nrmse_definition']='正标准差字段等权；常量字段单列MSE并要求不变'
        if not contract['budget_pass']:
            raise ValueError('逐单元、NRMSE或不可修改字段约束未通过')
        detail.update(status='valid',constraints_pass=True,budget_pass=True)
    except Exception as e:
        detail.update(status='invalid_input',constraints_pass=False,error=str(e))
    if dataset=='dry_bean' and detail['status']=='valid':
        before,after=formula_residuals(original),formula_residuals(restored)
        np.savez(folder/'formula_residuals.npz',row_id=ids,original=before,changed=after,
                 fields=np.array(['AspectRatio','Eccentricity','EquivDiameter','Solidity','roundness','Compactness']))
        detail['formula_residual_change_rmse']=np.sqrt(np.mean((after-before)**2,axis=0)).tolist()
    write_json(folder/'input_checks.json',detail)
    return restored,detail


def evaluate(folder,stage,x,train,test,task,selected,base,rawpred,rawmetrics):
    outcomes=[]
    for family,sel in selected.items():
        dest=folder/family;dest.mkdir()
        started=now();t=time.perf_counter()
        record={'family':family,'stage':stage,'selected_original_candidate':sel['id'],
                'started_at':started,'fit_count':0,'params':sel['params']}
        write_json(dest/'started.json',record)
        try:
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                warnings.simplefilter('always')
                if stage=='S1':
                    path=base/'candidates'/sel['id']/'model.joblib'
                    assert sha(path)==sel['model_sha256']
                    model=joblib.load(path);evaluation=x
                    record['model_sha256']=sel['model_sha256']
                else:
                    model=make_model(sel);record['fit_count']=1
                    model.fit(x,train['y']);evaluation=test['x']
                    joblib.dump(model,dest/'model.joblib')
                    record['model_sha256']=sha(dest/'model.joblib')
                pred=model.predict(evaluation)
            record['warnings']=[str(w.message) for w in caught]
            if any(issubclass(w.category,ConvergenceWarning) for w in caught):
                raise ValueError('ConvergenceWarning; condition not retried')
            metrics=scores(test['y'],pred,task['data']['classes'])
            before=rawmetrics[family]
            with (dest/'paired_predictions.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['row_id','true_code','original_prediction','candidate_prediction'])
                w.writerows(zip(test['row_id'],test['y'],rawpred[family],pred))
            record.update(status='completed',metrics=metrics,original_macro_f1=before['macro_f1'],
                          original_accuracy=before['accuracy'],
                          macro_f1_drop_pp=100*(before['macro_f1']-metrics['macro_f1']),
                          accuracy_drop_pp=100*(before['accuracy']-metrics['accuracy']),
                          prediction_file_sha256=sha(dest/'paired_predictions.csv'))
            if stage=='S1':
                changed=int(np.count_nonzero(pred!=rawpred[family]))
                record.update(prediction_changed_count=changed,prediction_change_percent=100*changed/len(pred))
        except Exception:
            record.update(status='failed',error=traceback.format_exc())
        record.update(seconds=time.perf_counter()-t,finished_at=now())
        write_json(dest/'result.json',record);outcomes.append(record)
    return outcomes


def representation_results(c,out,d,m,a,s,control,ids,features,mutable,sd,integers,x,
                           train,test,task,selected,base,rawpred,rawmetrics):
    spec=c['numeric_adaptation'][m];reuse=spec['representation_reuse']
    if reuse:
        root='rp1_k1_watermark_utility_20261114' if reuse=='Li-T-lattice64' else 'rp1_k1_extensions_20261115_v5'
        prior=ROOT/'reports'/root/name(d,reuse,a,s);previous=read(prior/'result.json')
        assert previous['representation_checks']['status']=='valid'
        assert np.array_equal(control,read_carrier(prior/'representation_control/carrier.csv',features))
        assert sha(prior/'representation_control/carrier.csv')==previous['representation_checks']['csv_sha256']
        for row in previous['representation_results']:
            assert row['status']=='completed'
            folder=prior/'representation_control'/row['family']
            assert sha(folder/'paired_predictions.csv')==row['prediction_file_sha256']
            if s=='S2': assert sha(folder/'model.joblib')==row['model_sha256']
        return dict(representation_results=previous['representation_results'],representation_reused=True,
                    representation_reference=rel(prior/'representation_control'),representation_checks=previous['representation_checks'])
    folder=out/'shared_representation_controls'/d/f'div{spec["quantum_divisor"]:g}'/f'a{a:g}'/s
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'execution.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if (folder/'result.json').exists():
            value=read(folder/'result.json')
            assert np.array_equal(control,read_carrier(folder/'carrier.csv',features))
            return dict(value,representation_reused=True)
        with (folder/'started.json').open('x') as h: json.dump({'time':now()},h)
        restored,checks=carrier(folder,d,control,ids,features,mutable,sd,a,integers,x)
        results=evaluate(folder,s,restored,train,test,task,selected,base,rawpred,rawmetrics) if checks['status']=='valid' else []
        value=dict(representation_results=results,representation_reused=False,
                   representation_reference=rel(folder),representation_checks=checks)
        write_json(folder/'result.json',value)
        return value


def worker(d,m,a,s):
    c=validate_plan(read(CFG))
    require_admission(m,d,s)
    if (d,m,a,s) not in conditions(c):
        raise ValueError('worker条件未登记，拒绝执行')
    previous=existing_condition(d,m,a,s)
    if previous is not None:
        print('Reuse/retain existing condition:',previous,flush=True)
        return
    out=ROOT/c['output'];manifest=read(out/'run_manifest.json')
    for p,h in manifest['input_sha256'].items():
        assert sha(ROOT/p)==h, p
    dest=out/name(d,m,a,s)
    claim_condition(d,m,a,s)
    # Exclusive marker prevents repeats, including accidental concurrent launches.
    with (dest/'started.json').open('x') as f:
        json.dump({'started_at':now(),'condition':name(d,m,a,s)},f)
    record={'dataset':d,'method':m,'alpha':a,'stage':s,'condition':name(d,m,a,s)}
    try:
        spec=c['datasets'][d];task=read(ROOT/spec['config']);base=ROOT/c['original_results']/d
        train=dict(np.load(base/'data/train.npz',allow_pickle=False));test=dict(np.load(base/'data/test.npz',allow_pickle=False))
        selected=read(base/'selected_models.json')['selected'];raw=read(base/'raw_quality.json')
        rawmetrics={v['family']:v['metrics'] for v in raw['results']}
        classes=task['data']['classes'];features=task['data']['features']
        with (base/'raw_predictions.csv').open() as f:
            original_rows=list(csv.DictReader(f))
        assert [r['row_id'] for r in original_rows]==list(test['row_id'])
        codes={str(label):i for i,label in enumerate(classes)}
        assert np.array_equal([codes[r['true']] for r in original_rows],test['y'])
        rawpred={k:np.array([codes[r[k]] for r in original_rows]) for k in selected}
        host=test if s=='S1' else train;x=host['x'];ids=host['row_id']
        mutable=spec['mutable_indices']
        sd=train['x'].std(0,ddof=0)
        assert np.all(sd[mutable]>0)
        q=a*sd[mutable]/c['numeric_adaptation'][m]['quantum_divisor']
        key,payload=credentials();payload=payload[:c['numeric_adaptation'][m]['information_bits']//8];context=f'{d}/{s}';columns=[features[j] for j in mutable]
        public_ids=np.array([f'{d}/{rid}' for rid in ids])
        t=time.perf_counter();represented=None
        fit=read(out/'medical_training_fit'/d/f'a{a:g}.json') if m.startswith('Medical-CP-') else None
        changed,represented,side,diag=extension_embed(m,x[:,mutable],public_ids,key,payload,q,sd[mutable],a,fit)
        write_json(dest/'extraction_side.json',side)
        embed_seconds=time.perf_counter()-t
        proposal=x.copy();proposal[:,mutable]=changed
        integers=[features.index(f) for f in task['data']['integer_features']]
        saved,checks=carrier(dest/'watermarked',d,proposal,ids,features,mutable,sd,a,integers,x)
        t=time.perf_counter()
        native=extension_extract(m,saved[:,mutable],public_ids,key,q,sd[mutable],a,read(dest/'extraction_side.json'))
        decoded=native_information_bits(m,native,len(payload)*8)
        write_json(dest/'native_extraction.json',native)
        extract_seconds=time.perf_counter()-t
        record.update(extraction_side_sha256=sha(dest/'extraction_side.json'),native_extraction_sha256=sha(dest/'native_extraction.json'),quantum=q.tolist(),mutable_columns=columns,embedding=diag,
                      embed_seconds=embed_seconds,extract_seconds=extract_seconds,
                      recovery=score_information_bits(decoded,payload),input_checks=checks)
        record['utility_gate']=utility_gate(record)
        record['formal_comparison_eligible']=record['utility_gate']['eligible']
        write_json(dest/'watermark_condition.json',record)
        if not record['formal_comparison_eligible']:
            record.update(status='utility_skipped',watermark_results=[],representation_results=[],finished_at=now())
            write_json(dest/'result.json',record)
            print(record['condition'],record['status'],record['utility_gate']['reason'],flush=True)
            return
        if c['numeric_adaptation'][m]['zero_watermark']:
            assert np.array_equal(saved,x)
            record.update(status='completed_zero_registration',utility_identity_preserved=True,
                          watermark_results=[],representation_results=[],
                          utility_evidence='Exact equality to original model input; baseline artifacts reused, no fitting or prediction',
                          finished_at=now())
            write_json(dest/'result.json',record)
            print(record['condition'],record['status'],flush=True)
            return
        if represented is not None:
            control=x.copy();control[:,mutable]=represented
            record.update(representation_results(c,out,d,m,a,s,control,ids,features,mutable,sd,integers,x,
                                                  train,test,task,selected,base,rawpred,rawmetrics))
        if checks['status']=='valid':
            record['watermark_results']=evaluate(dest/'watermarked',s,saved,train,test,task,selected,base,rawpred,rawmetrics)
        parts=record.get('watermark_results',[])+record.get('representation_results',[])
        record['status']=('completed' if len(record.get('watermark_results',[]))==3
                          and all(v['status']=='completed' for v in parts) else 'incomplete_or_invalid')
    except Exception:
        record.update(status='failed',error=traceback.format_exc())
    record['finished_at']=now();write_json(dest/'result.json',record)
    print(record['condition'],record['status'],flush=True)


def run():
    c,out,manifest=freeze()
    def launch(values):
        d,m,a,s=values
        previous=existing_condition(d,m,a,s)
        if previous is not None: return
        dest=out/name(d,m,a,s);dest.mkdir(parents=True,exist_ok=True)
        if (dest/'started.json').exists(): return
        with (dest/'process.log').open('w') as log:
            try:
                subprocess.run([sys.executable,__file__,'worker','--dataset',d,'--method',m,'--alpha',str(a),'--stage',s],
                               stdout=log,stderr=subprocess.STDOUT,timeout=c['timeout_seconds'],check=True)
            except Exception as e:
                write_json(dest/'process_failure.json',{'error':str(e),'time':now(),'retry':False})
        path=dest/'result.json';r=read(path) if path.exists() else {'status':'interrupted_or_failed'}
        print(name(d,m,a,s),r['status'],flush=True)
    with ThreadPoolExecutor(max_workers=c['workers']) as pool:
        list(pool.map(launch,conditions(c)))
    records=[]
    for values in conditions(c):
        previous=existing_condition(*values)
        path=(previous if previous is not None else out/name(*values))/'result.json'
        records.append(read(path) if path.exists() else {'condition':name(*values),'status':'interrupted_or_failed'})
    for p,h in manifest['input_sha256'].items():
        assert sha(ROOT/p)==h, p
    summary={'finished_at':now(),'condition_count':len(records),
             'completed':sum(v['status']=='completed' for v in records),
             'utility_skipped':sum(not utility_gate(v)['eligible'] for v in records),
             'conditions':records,'baseline_inputs_unchanged':True}
    write_json(out/'run_summary.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',nargs='?',default='validate',choices=['validate','freeze','run','worker'])
    p.add_argument('--dataset');p.add_argument('--method');p.add_argument('--alpha',type=float);p.add_argument('--stage')
    args=p.parse_args()
    if args.action=='validate':
        config=validate_plan(read(CFG))
        reused=sum(existing_condition(*c) is not None for c in conditions(config))
        print(json.dumps({'status':'passed','conditions':len(conditions(config)),'existing_conditions':reused,'experiments_run':0},ensure_ascii=False))
    elif args.action=='worker':worker(args.dataset,args.method,args.alpha,args.stage)
    elif args.action=='freeze':print(freeze()[1])
    else:run()
