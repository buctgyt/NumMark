"""Run each preregistered original-data candidate once; never run watermark experiments."""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key]='1'

from pathlib import Path
from datetime import datetime, timezone
import argparse
import contextlib
import csv
import importlib.metadata
import io
import itertools
import json
import platform
import subprocess
import sys
import time
import traceback
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_info, threadpool_limits

from k1_data_adapter import ROOT, prepare, sha, write_json

BUNDLE=ROOT/'configs/rp1/k1_execution_v1.json'


def now():
    return datetime.now(timezone.utc).isoformat()


def candidates(c):
    result=[]
    for m in c['models']:
        choices=list(itertools.product(*m['grid'].values()))
        assert len(choices)==m['candidate_count']
        for i,values in enumerate(choices,1):
            params={**m['params'],**dict(zip(m['grid'],values))}
            result.append({'id':f"{m['id']}-{i:02d}",'family':m['id'],'params':params,
                           'scale':m['id'] in ['LR','SVM']})
    return result


def make_model(candidate):
    cls={'LR':LogisticRegression,'HGB':HistGradientBoostingClassifier,'SVM':SVC}[candidate['family']]
    steps=([('scale',StandardScaler())] if candidate['scale'] else [])+[('classifier',cls(**candidate['params']))]
    return Pipeline(steps)


def scores(y,pred,classes):
    labels=np.arange(len(classes));pred=np.asarray(pred)
    if pred.shape!=y.shape or not np.isin(pred,labels).all() or len(y)==0:
        raise ValueError('Missing or invalid predictions')
    cm=confusion_matrix(y,pred,labels=labels)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    return {'n':len(y),'macro_f1':float(f1.mean()),'accuracy':float(accuracy_score(y,pred)),
            'confusion_matrix':cm.tolist(),'class_order':classes,
            'per_class':[{'label':label,'support':int(support[i]),'predicted':int(cm[:,i].sum()),
                          'TP':int(cm[i,i]),'FP':int(cm[:,i].sum()-cm[i,i]),'FN':int(cm[i,:].sum()-cm[i,i]),
                          'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i])}
                         for i,label in enumerate(classes)]}


def quality(result,reference):
    return result['macro_f1']>reference['macro_f1'] and all(x['recall']>0 for x in result['per_class'])


def best_candidate(rows):
    valid=[r for r in rows if r['status']=='completed']
    if not valid:return None
    best=max(r['dev_macro_f1'] for r in valid)
    return min((r for r in valid if best-r['dev_macro_f1']<=1e-12),key=lambda r:r['id'])


def validate_runtime(bundle):
    expected=bundle['runtime']
    assert platform.python_version()==expected['python'],platform.python_version()
    for name,version in expected['packages'].items():
        assert importlib.metadata.version(name)==version,(name,importlib.metadata.version(name))


def worker(dataset,candidate_id):
    bundle=json.loads(BUNDLE.read_text());validate_runtime(bundle)
    cp=ROOT/bundle['datasets'][dataset];c=json.loads(cp.read_text())
    out=ROOT/bundle['output']/dataset;prep=json.loads((out/'data/preparation.json').read_text())
    assert prep['config_sha256']==sha(cp)
    for part in ['train','dev']:
        assert sha(out/'data'/f'{part}.npz')==prep['artifacts'][f'{part}.npz']
    cand=next(x for x in candidates(c) if x['id']==candidate_id)
    folder=out/'candidates'/candidate_id
    assert (folder/'started.json').exists() and not (folder/'result.json').exists()
    result={**cand,'status':'failed','started_at':now(),'fit_count':1}
    start=time.monotonic()
    try:
        train=np.load(out/'data/train.npz');dev=np.load(out/'data/dev.npz')
        model=make_model(cand)
        with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(train['x'],train['y'])
            pred=model.predict(dev['x'])
        result['warnings']=[str(w.message) for w in caught]
        if any(issubclass(w.category,ConvergenceWarning) for w in caught):
            result['status']='invalid_convergence'
        else:
            metric=scores(dev['y'],pred,c['data']['classes'])
            result.update(status='completed',dev_macro_f1=metric['macro_f1'],dev_accuracy=metric['accuracy'])
            joblib.dump(model,folder/'model.joblib',compress=3)
            result['model_sha256']=sha(folder/'model.joblib')
            np.save(folder/'dev_predictions.npy',pred)
            params={k:(v if isinstance(v,(str,int,float,bool,list,dict,type(None))) else repr(v))
                    for k,v in model.get_params(deep=True).items()}
            # Steps contain estimators, so serialize their descriptive representation.
            params['steps']=repr(model.steps)
            write_json(folder/'all_estimator_parameters.json',params)
    except Exception:
        result['error']=traceback.format_exc()
    result.update(seconds=time.monotonic()-start,finished_at=now())
    write_json(folder/'result.json',result)


def run_dataset(dataset,bundle):
    cp=ROOT/bundle['datasets'][dataset];c=json.loads(cp.read_text())
    out=ROOT/bundle['output']/dataset;out.mkdir(parents=True,exist_ok=True)
    prep=prepare(dataset,cp,out/'data')
    rows=[]
    for cand in candidates(c):
        folder=out/'candidates'/cand['id'];folder.mkdir(parents=True,exist_ok=True)
        record=folder/'result.json'
        if record.exists():
            result=json.loads(record.read_text())
            assert result['params']==cand['params']
        elif (folder/'started.json').exists():
            result={**cand,'status':'interrupted_no_retry','fit_count':1}
            write_json(record,result)
        else:
            write_json(folder/'started.json',{'time':now(),'candidate':cand,'config_sha256':sha(cp)})
            print(f"{now()} START {dataset} {cand['id']}",flush=True)
            with (folder/'process.log').open('w') as log:
                try:
                    proc=subprocess.run([sys.executable,__file__,'worker',dataset,cand['id']],
                                        stdout=log,stderr=subprocess.STDOUT,timeout=bundle['candidate_timeout_seconds'])
                    if not record.exists():
                        write_json(record,{**cand,'status':'worker_failed','exit_code':proc.returncode,'fit_count':1})
                except subprocess.TimeoutExpired:
                    write_json(record,{**cand,'status':'timeout_no_retry','fit_count':1,
                                       'timeout_seconds':bundle['candidate_timeout_seconds']})
            result=json.loads(record.read_text())
            print(f"{now()} END {dataset} {cand['id']} {result['status']} dev_F1={result.get('dev_macro_f1','NA')}",flush=True)
        rows.append(result)
    with (out/'candidate_scores.csv').open('w',newline='') as f:
        fields=['id','family','status','dev_macro_f1','dev_accuracy','seconds','params']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(r[k],ensure_ascii=False) if k=='params' else r.get(k,'not_available') for k in fields})
    selected={family:best_candidate([r for r in rows if r['family']==family]) for family in ['LR','HGB','SVM']}
    selection={'dataset':dataset,'rule':bundle['selection'],'selected':selected,'refit':False}
    write_json(out/'selected_models.json',selection)
    # Test labels enter scoring only after all parameter choices are fixed above.
    if (out/'raw_quality.json').exists():
        return json.loads((out/'raw_quality.json').read_text())
    train=np.load(out/'data/train.npz');test=np.load(out/'data/test.npz')
    assert sha(out/'data/test.npz')==prep['artifacts']['test.npz']
    classes=c['data']['classes'];majority=int(np.argmax(np.bincount(train['y'],minlength=len(classes))))
    base_pred=np.full(len(test['y']),majority,dtype=int);reference=scores(test['y'],base_pred,classes)
    predictions={'majority':base_pred};results=[]
    for family,r in selected.items():
        if r is None:
            results.append({'family':family,'status':'no_valid_candidate'});continue
        model_path=out/'candidates'/r['id']/'model.joblib'
        assert sha(model_path)==r['model_sha256']
        model=joblib.load(model_path)
        start=time.monotonic()
        with threadpool_limits(limits=1):pred=model.predict(test['x'])
        elapsed=time.monotonic()-start;predictions[family]=pred
        metric=scores(test['y'],pred,classes)
        item={'family':family,'candidate_id':r['id'],'status':'scored','dev_macro_f1':r['dev_macro_f1'],
              'metrics':metric,'quality_pass':quality(metric,reference),'predict_seconds':elapsed,'batches':[]}
        if dataset=='gas_drift':
            for b in range(7,11):
                mask=test['batch']==b;bm=scores(test['y'][mask],pred[mask],classes);br=scores(test['y'][mask],base_pred[mask],classes)
                item['batches'].append({'batch':b,'metrics':bm,'majority':br,'quality_pass':quality(bm,br)})
        results.append(item)
    with (out/'raw_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['row_id','batch','true']+list(predictions))
        for i,rid in enumerate(test['row_id']):
            w.writerow([rid,int(test['batch'][i]),classes[test['y'][i]]]+[classes[p[i]] for p in predictions.values()])
    svm=next((r['metrics']['macro_f1'] for r in results if r['family']=='SVM' and r['status']=='scored'),None)
    for item in results:
        if item['status']=='scored':item['macro_f1_minus_svm']=item['metrics']['macro_f1']-svm if svm is not None else None
    output={'dataset':dataset,'finished_at':now(),'majority':reference,'majority_class':classes[majority],
            'results':results,'candidate_fits':len(rows),'watermark_experiments_run':False,
            'predictions_sha256':sha(out/'raw_predictions.csv'),'preparation_sha256':sha(out/'data/preparation.json')}
    write_json(out/'raw_quality.json',output)
    print(f'{now()} SCORED {dataset}',flush=True)
    return output


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','worker']);parser.add_argument('dataset',nargs='?',default='all');parser.add_argument('candidate',nargs='?')
    args=parser.parse_args();bundle=json.loads(BUNDLE.read_text());validate_runtime(bundle)
    assert bundle['authorized_scope']=='raw_classification_baselines_only'
    if args.mode=='worker':worker(args.dataset,args.candidate);return
    datasets=list(bundle['datasets']) if args.dataset=='all' else [args.dataset]
    out=ROOT/bundle['output'];out.mkdir(parents=True,exist_ok=True)
    if args.mode=='prepare':
        for d in datasets:
            record=prepare(d,ROOT/bundle['datasets'][d],out/d/'data')
            print(d,json.dumps(record['counts'],ensure_ascii=False),flush=True)
        return
    frozen={str(p.relative_to(ROOT)):sha(p) for p in [BUNDLE,*[ROOT/v for v in bundle['datasets'].values()],
                ROOT/'scripts/rp1/run_k1_baselines.py',ROOT/'scripts/rp1/k1_data_adapter.py',
                ROOT/'scripts/rp1/audit_supplemental_classification_files.py',
                ROOT/'configs/rp1/classification_evaluation_coverage_v1.json']}
    if (out/'run_manifest.json').exists():
        old=json.loads((out/'run_manifest.json').read_text());assert old['frozen_files']==frozen,'Run code/config changed; do not refit'
    else:
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):sklearn.show_versions()
        (out/'environment.txt').write_text(stream.getvalue())
        (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        for path in frozen:
            dest=out/'frozen'/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/path).read_bytes())
        write_json(out/'run_manifest.json',{'started_at':now(),'frozen_files':frozen,'python':sys.version,
                   'platform':platform.platform(),'threadpools':threadpool_info(),'candidate_timeout_seconds':bundle['candidate_timeout_seconds'],
                   'scope':'Original classification baselines, no watermarks, one fit per candidate'})
    result=[run_dataset(d,bundle) for d in datasets]
    write_json(out/'run_summary.json',{'completed_at':now(),'datasets':result,'watermark_experiments_run':False})


if __name__=='__main__':
    main()
