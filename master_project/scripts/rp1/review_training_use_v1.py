"""Replay predictions/detections and independently recompute training-use metrics."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import training_use_v1 as r
from scipy.stats import rankdata
from watermark.benchmark.detection_protocol import freeze_threshold

def independent_metrics(did,ix,p,saved):
    y=r.data(did)['target'][ix]
    if did=='D19':
        err=p-y;rmse=np.linalg.norm(err)/np.sqrt(len(y));mae=abs(err).sum()/len(y)
        np.testing.assert_allclose([rmse,mae],[saved['rmse'],saved['mae_mm_day']],rtol=1e-12,atol=1e-14)
        for basin,m in saved['per_basin'].items():
            mask=r.data(did)['basin_id'][ix]==basin;e=err[mask];v=y[mask];den=((v-v.mean())**2).sum()
            assert m['n']==int(mask.sum())
            np.testing.assert_allclose(np.linalg.norm(e)/np.sqrt(len(e)),m['rmse_mm_day'],rtol=1e-12,atol=1e-14)
            if den:np.testing.assert_allclose(1-np.dot(e,e)/den,m['nse'],rtol=1e-12,atol=1e-12)
        return float(rmse)
    classes=np.asarray(saved['classes']);labels=classes[np.argmax(p,axis=1)]
    cm=np.zeros((len(classes),len(classes)),dtype=np.int64)
    np.add.at(cm,(y,labels),1)
    np.testing.assert_array_equal(cm,saved['confusion_matrix'])
    tp=np.diag(cm);n=cm.sum(1);den=n+cm.sum(0);f1=2*tp/np.maximum(den,1)
    macro=float(f1.mean());accuracy=float(tp.sum()/cm.sum())
    np.testing.assert_allclose([macro,accuracy],[saved['macro_f1'],saved['accuracy']],rtol=0,atol=1e-14)
    np.testing.assert_allclose(tp/np.maximum(n,1),saved['recall'],rtol=0,atol=1e-14)
    np.testing.assert_array_equal(n,saved['class_counts'])
    if did=='D23':
        pos=y==1;n1=int(pos.sum());n0=len(y)-n1
        auc=(rankdata(p[:,1])[pos].sum()-n1*(n1+1)/2)/(n1*n0)
        np.testing.assert_allclose(auc,saved['auroc'],rtol=0,atol=1e-14)
    return macro

def same_detection(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if isinstance(a[key],float):np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-12)
        elif isinstance(a[key],(list,np.ndarray)):np.testing.assert_array_equal(a[key],b[key])
        else:assert a[key]==b[key],key

def main():
    receipt=r.check_inputs();cfg=r.config();counts=Counter();details=[];models={};artifacts={}
    for did in cfg['datasets']:
        a=r.data(did);c=r.context(did);tr=r.indices(did,0)
        saved=np.load(r.DATA/did/'training_control.npz',allow_pickle=False)
        np.testing.assert_array_equal(saved['indices'],tr);np.testing.assert_array_equal(saved['represented'],c['represented'])
        assert r.digest(a['target'][tr])==receipt['datasets'][did]['training_target_sha256']
        if 'protected' in a:assert r.digest(a['protected'])==receipt['datasets'][did]['protected_sha256']
        for phase in range(4):assert r.digest(a['row_ids'][r.indices(did,phase)])==receipt['datasets'][did]['row_id_digests'][str(phase)]
        for seed in r.model_seeds(did):
            for tag,x in [('raw',c['raw']),('represented',c['represented'])]:
                p=r.OUT/'controls'/did/f's{seed}'/tag/'record.json';models[p]=(did,x,seed)
        for name in cfg['methods']:
            hist=receipt['historical'][did+'/'+name];cal=[r.read(ROOT/p) for p in hist['calibration_records']]
            threshold=float(np.nextafter(max(v for q in cal for v in [q['unmarked']['score'],q['other_data']['score']]+[n['score'] for n in q['null_trials']]),np.inf)) if did=='D24' else freeze_threshold(cal)
            assert threshold==hist['threshold'];counts['historical_thresholds_recomputed']+=1
            obj=r.method(did,name)
            for repeat in range(cfg['watermark_repeats']):
                folder=r.OUT/'execution'/did/name/f'r{repeat}';record=r.check_record(folder/'record.json');emb=r.check_record(folder/'embedding.json')
                assert record['status']=='complete_including_failures'
                saved=np.load(folder/'candidate.npz',allow_pickle=False);np.testing.assert_array_equal(saved['indices'],tr)
                values=saved['values'];encoded=c['rep'].encode(values).reshape(c['matrix'].shape)
                bound=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))
                assert emb['constraints']['budget']==bool((abs(encoded-c['matrix'])<=bound).all())
                flat=values.reshape(-1,values.shape[-1]);assert emb['constraints']['field_bounds']==bool((flat>=c['lo']).all() and (flat<=c['hi']).all())
                assert emb['constraints']['integers']==bool(not c['ints'] or np.array_equal(flat[:,c['ints']],np.rint(flat[:,c['ints']])))
                assert emb['support_training_records']==len(tr) and emb['support_scalar_cells']==values.size
                assert emb['changed_scalar_cells']==np.count_nonzero(values-c['represented'])
                assert emb['changed_training_records']==np.any(values!=c['represented'],axis=tuple(range(1,values.ndim))).sum()
                if did=='D19':
                    new=(values[...,3]>values[...,2]) & ~(c['represented'][...,3]>c['represented'][...,2])
                    assert emb['domain_constraints']['new_tmin_above_tmax']==int(new.sum())
                key,payload,root=r.credentials(did,repeat);assert key.hex()==emb['key_hex'] and payload.hex()==emb['payload_hex']
                side=r.read(folder/'side.json')
                same_detection(r.detect_case(obj,c['matrix'],encoded,side,key,payload),emb['positive'])
                same_detection(r.detect_case(obj,c['matrix'],c['matrix'],side,key,payload),emb['unmarked_control']);counts['positive_unmarked_replays']+=2
                # Fixed families; all acceptance arithmetic is verified, without rerunning all59 detectors.
                for family in (0,29,58):
                    bad=r.derive(root,f'{did}/{name}/{repeat}/training/null/{family}')
                    for tag,x in [('unmarked',c['matrix']),('marked',encoded)]:
                        old=next(t for t in emb['null_trials'] if t['family']==family and t['input']==tag)
                        assert hashlib.sha256(bad).hexdigest()==old['key_sha256']
                        same_detection(r.detect_case(obj,c['matrix'],x,side,bad,payload),{k:v for k,v in old.items() if k not in ('family','input','key_sha256')})
                        counts['sampled_wrong_key_replays']+=1
                assert r.summarize_validation(emb['positive'],emb['unmarked_control'],emb['null_trials'],threshold,cfg['detection']['false_rate_target'])==emb['detection']
                for item in record['models']:
                    seed=item['model_seed'];modelpath=ROOT/item['model_record'];models[modelpath]=(did,values,seed)
                    ps={}
                    for tag,p in [('raw',item['raw_model_record']),('represented',item['represented_model_record']),('watermarked',item['model_record'])]:
                        mm=r.check_record(ROOT/p);ps[tag]=np.load(ROOT/mm['prediction'],allow_pickle=False)['test']
                        independent_metrics(did,r.indices(did,3),ps[tag],item['metrics'][tag]);counts['paired_metric_checks']+=1
                    for tag,b,w in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                        expected=independent_metrics(did,r.indices(did,3),ps[w],item['metrics'][w])-independent_metrics(did,r.indices(did,3),ps[b],item['metrics'][b])
                        if did!='D19':expected=-expected
                        np.testing.assert_allclose(expected,item['changes'][tag]['primary_degradation'],rtol=0,atol=1e-12)
                        delta=ps[w]-ps[b]
                        np.testing.assert_allclose(np.linalg.norm(delta.ravel())/np.sqrt(delta.size),item['changes'][tag]['output_rmse'],rtol=1e-12,atol=1e-14)
                        if did!='D19':assert item['changes'][tag]['label_changes']==np.count_nonzero(ps[w].argmax(1)!=ps[b].argmax(1))
                        counts['paired_change_checks']+=1
                    counts['paired_models']+=1
                details.append(dict(**record,embedding=emb));counts['embedding_artifacts']+=1
                print(json.dumps(dict(verified='embedding_and_pairs',dataset=did,method=name,repeat=repeat)),flush=True)
    prediction_cache={}
    for path,(did,values,seed) in models.items():
        rec=r.check_record(path);tr=r.indices(did,0);x=r.features(did,tr,values)
        assert rec['training_features_sha256']==r.digest(x)
        assert rec['training_target_sha256']==r.digest(r.data(did)['target'][tr])
        model=r.joblib.load(ROOT/rec['model'])
        if did!='D19':
            actual=model.get_params()
            for k,v in cfg['classification_model']['parameters'].items():assert actual[k]==v
            assert actual['random_state']==seed
        else:
            mean=x.mean(0);scale=x.std(0);scale[scale<1e-12]=1
            np.testing.assert_array_equal(mean,model['mean']);np.testing.assert_array_equal(scale,model['scale'])
        saved=dict(np.load(ROOT/rec['prediction'],allow_pickle=False))
        for phase,tag in [(1,'development'),(3,'test')]:
            ix=r.indices(did,phase);np.testing.assert_array_equal(saved[tag+'_indices'],ix)
            key=(rec['model'],tag)
            if key not in prediction_cache:
                pred=r.predict(did,model,r.features(did,ix));np.testing.assert_allclose(pred,saved[tag],rtol=0,atol=0)
                prediction_cache[key]=True;counts['unique_prediction_replays']+=1
            independent_metrics(did,ix,saved[tag],rec[tag]);counts['model_metric_checks']+=1
        # One preregistered input/seed per dataset is refitted, not every fitted model.
        if path==r.OUT/'execution'/did/'QIM'/'r0'/f's{r.model_seeds(did)[0]}'/'record.json':
            new=r.fit_model(did,x,r.data(did)['target'][tr],seed)
            pred=r.predict(did,new,r.features(did,r.indices(did,3)))
            np.testing.assert_allclose(pred,saved['test'],rtol=0,atol=0);counts['selected_training_refits']+=1
        counts['model_records']+=1;counts['model_aliases' if rec['fit_reused'] else 'new_task_fits']+=1
    assert counts['embedding_artifacts']==36 and counts['paired_models']==84 and counts['model_records']==98 and counts['selected_training_refits']==3,counts
    r.check_inputs();r.write(r.OUT/'details.json',details)
    for folder in (r.OUT/'execution',r.OUT/'controls'):
        for p in folder.rglob('*'):
            if p.is_file():artifacts[r.rel(p)]=r.sha(p)
    for p in (Path(__file__),r.OUT/'details.json',r.OUT/'input_receipt.json',r.OUT/'baseline_check.json'):
        artifacts[r.rel(p)]=r.sha(p)
    verdict=dict(passed=True,checked=r.stamp(),counts=dict(counts),output_sha256=artifacts,
       scope='All saved models and paired metrics verified; all positive/unmarked and3/59 wrong-key families replayed. All59-family arithmetic recomputed. Exactly3 selected training fits replayed. Historical clean test, no new IID or equivalence claim.')
    r.write(r.OUT/'verification.json',verdict);print(json.dumps({k:v for k,v in verdict.items() if k!='output_sha256'}),flush=True)

if __name__=='__main__':main()
