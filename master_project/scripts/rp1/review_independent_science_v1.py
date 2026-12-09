"""Verify new-input independence, replay task/detection results, and check arithmetic."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'artifacts/task_model_validation_v1_deps')]
from scripts.rp1 import independent_science_v1 as r
from sklearn.metrics import accuracy_score,f1_score


def metrics(did,y,p,m):
    if did=='D23':
        lab=r.model(did)['classes'][p.argmax(1)]
        np.testing.assert_allclose(accuracy_score(y,lab),m['accuracy'],rtol=0,atol=1e-14)
        np.testing.assert_allclose(f1_score(y,lab,labels=[0,1],average='macro',zero_division=0),m['macro_f1'],rtol=0,atol=1e-14)
        assert m['class_counts']==[int(np.sum(y==c)) for c in (0,1)]
    else:
        difference=p-y;residual=difference.astype(np.float64).ravel()
        # Saved persistence controls retain source float32 arithmetic; model outputs are float64.
        tolerance=max(1e-12,4*np.finfo(difference.dtype).eps)
        np.testing.assert_allclose(np.linalg.norm(residual)/np.sqrt(len(residual)),m['rmse'],rtol=tolerance,atol=1e-14)
        np.testing.assert_allclose(np.sum(abs(residual))/len(residual),m['mae'],rtol=tolerance,atol=1e-14)
        units=np.sqrt(np.mean((p-y).reshape(len(y),-1)**2,axis=1))
        np.testing.assert_allclose(units,m['per_record_rmse'],rtol=1e-12,atol=1e-14)


def same_detection(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if isinstance(a[key],float):np.testing.assert_allclose(a[key],b[key],rtol=1e-12,atol=1e-12)
        elif isinstance(a[key],(np.ndarray,list,tuple)):np.testing.assert_array_equal(a[key],b[key])
        else:assert a[key]==b[key],key


def main():
    r.check_runtime();cfg=r.read(r.CFG);counter=Counter();seen={};content_seen=set();details=[];artifacts={};range_hashes={}
    repair=r.read(r.OUT/'serialization_addendum.json')
    assert r.sha(ROOT/repair['code_file'])==repair['code_sha256']
    assert repair['parent_protocol_sha256']==r.sha(r.OUT/'runtime_protocol.json')
    for p,h in repair['preserved_artifact_sha256'].items():assert r.sha(ROOT/p)==h,p
    from watermark.benchmark.detection_protocol import freeze_threshold
    for did,methods in r.read(r.OUT/'freeze.json')['historical'].items():
        for name,history in methods.items():
            assert freeze_threshold([r.read(ROOT/p) for p in history['calibration_records']])==history['threshold']
            counter['historical_thresholds_recomputed']+=1
    for path in r.paths():
        did,name=path.parent.parent.name,path.parent.name;a=r.block(did,name);c=r.context(did,name)
        old=r.prep.parent.load(did)[0]
        source=r.read(path.parent/'receipt.json')['source']
        assert not set(a['row_ids'])&set(old['row_ids'])
        assert not set(a['row_ids'])&seen.setdefault(did,set());seen[did].update(a['row_ids'])
        if did=='D18':
            assert not np.intersect1d(a['source_times'],old['source_time']).size
            assert len(np.unique(a['source_times']))==a['source_times'].size
            manifest=r.read(ROOT/source['source_manifest'])
            assert r.sha(r.prep.RAW/'era5/regional_grid.npz')==manifest['subset_sha256']
        if did=='D23':
            assert not set(a['group_ids'])&set(old['group_ids'])
            actual=[hashlib.sha256(np.r_[v,p].astype('<f8').tobytes()).hexdigest() for v,p in zip(a['values'],a['protected'])]
            np.testing.assert_array_equal(actual,a['group_ids'])
            assert not set(actual)&content_seen and len(set(actual))==len(actual)
            content_seen.update(actual)
            receipt=r.read(ROOT/source['raw_receipt'])
            assert r.sha(r.prep.RAW/'higgs/new_rows.csv')==receipt['new_csv_sha256']
        if did=='D07':
            assert source['frame_indices']==r.read(r.OUT/'preparation_addendum.json')['pde_frame_indices']
            for block_range in source['ranges']:
                cache=r.prep.RAW/'pde'/name/f"{block_range['start']//(1024**2):08d}.bin"
                if str(cache) not in range_hashes:range_hashes[str(cache)]=r.sha(cache)
                assert range_hashes[str(cache)]==block_range['sha256']
        controlpath=r.OUT/'controls'/did/name
        control=r.read(controlpath/'record.json')
        assert r.sha(controlpath/'arrays.npz')==control['arrays_sha256']
        z=dict(np.load(controlpath/'arrays.npz',allow_pickle=False))
        np.testing.assert_array_equal(z['indices'],c['idx'])
        np.testing.assert_array_equal(z['represented_values'],c['rep'].decode(c['rep'].encode(a['values'][c['idx']])).astype(a['values'].dtype))
        np.testing.assert_allclose(r.predict(did,name,a['values']),z['raw_prediction'],rtol=0,atol=0)
        represented=a['values'].copy();represented[c['idx']]=z['represented_values']
        np.testing.assert_allclose(r.predict(did,name,represented),z['represented_prediction'],rtol=0,atol=0)
        metrics(did,a['target'],z['raw_prediction'],control['raw']);metrics(did,a['target'],z['represented_prediction'],control['represented'])
        metrics(did,a['target'],z['simple_prediction'],control['simple'])
        if did=='D07':
            model=r.model(did)
            assert not set(model['observed'])&set(model['score'])
            assert len(model['observed'])==2048 and len(model['score'])==6144
            np.testing.assert_array_equal(a['target'],a['values'].transpose(0,2,1,3).reshape(4,8,8192)[:,:,model['score']])
        for which in cfg['methods']:
            obj=r.method(did,name,which)
            for repeat in range(3):
                folder=r.OUT/'execution'/did/name/which/f'r{repeat}'
                rec=r.read(folder/'record.json');assert rec['status']=='evaluated_including_failures',rec
                if which=='QIM':
                    assert rec['serialization_addendum_sha256']==r.sha(r.OUT/'serialization_addendum.json')
                    assert rec['embedding_action']=='saved_candidate_reused_no_new_embedding'
                    for f,h in rec['preserved_artifact_sha256'].items():assert r.sha(folder/f)==h
                assert rec['protocol_sha256']==r.sha(r.OUT/'runtime_protocol.json')
                for f,h in rec['artifacts'].items():assert r.sha(folder/f)==h,(folder,f)
                saved=dict(np.load(folder/'candidate.npz',allow_pickle=False))
                np.testing.assert_array_equal(saved['indices'],c['idx'])
                values=saved['values'];encoded=c['rep'].encode(values).reshape(c['matrix'].shape)
                bound=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))
                assert rec['budget_pass']==bool((abs(encoded-c['matrix'])<=bound).all())
                flat=values.reshape(-1,values.shape[-1])
                field=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all() and
                    (not c['ints'] or np.array_equal(flat[:,c['ints']],np.rint(flat[:,c['ints']]))))
                assert field==rec['field_constraints_pass']
                key,payload,_=r.credentials(did,which,repeat)
                assert key.hex()==rec['key_hex'] and payload.hex()==rec['payload_hex']
                side=r.read(folder/'side.json')
                same_detection(r.detect_case(obj,c['matrix'],encoded,side,key,payload),rec['positive'])
                same_detection(r.detect_case(obj,c['matrix'],c['matrix'],side,key,payload),rec['unmarked_control'])
                counter['positive_and_unmarked_detection_replays']+=2
                # Recompute all acceptance arithmetic, but replay three prespecified wrong-key families only.
                root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{name}/r{repeat}/{which}/null'
                from watermark.benchmark.runner import derive
                for family in (0,99,198):
                    bad=derive(root,f'{label}/{family}')
                    for tag,data in [('unmarked',c['matrix']),('marked',encoded)]:
                        original=next(q for q in rec['null_trials'] if q['family']==family and q['input']==tag)
                        assert hashlib.sha256(bad).hexdigest()==original['key_sha256']
                        actual=r.detect_case(obj,c['matrix'],data,side,bad,payload)
                        same_detection(actual,{k:v for k,v in original.items() if k not in ('family','input','key_sha256')})
                        counter['sampled_wrong_key_detection_replays']+=1
                threshold=r.read(r.OUT/'freeze.json')['historical'][did][which]['threshold']
                recalculated=r.summarize_validation(rec['positive'],rec['unmarked_control'],rec['null_trials'],threshold)
                assert recalculated==rec['detection']
                full=a['values'].copy();full[c['idx']]=values
                pred=np.load(folder/'prediction.npz',allow_pickle=False)['prediction']
                np.testing.assert_allclose(r.predict(did,name,full),pred,rtol=0,atol=0)
                if did=='D23':
                    other=np.setdiff1d(np.arange(len(full)),c['idx'])
                    np.testing.assert_array_equal(pred[other],z['raw_prediction'][other])
                for scope,idx in [('full',np.arange(len(full))),('affected',c['idx'])]:
                    y=a['target'][idx];ps=dict(raw=z['raw_prediction'][idx],represented=z['represented_prediction'][idx],watermarked=pred[idx]);sc=rec['scopes'][scope]
                    for tag,prediction in ps.items():metrics(did,y,prediction,sc['metrics'][tag]);counter['independent_metric_checks']+=1
                    for tag,b,w in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                        before,after=ps[b],ps[w];delta=after-before;ch=sc['changes'][tag]
                        np.testing.assert_allclose(np.linalg.norm(delta.ravel())/np.sqrt(delta.size),ch['output_rmse'],rtol=1e-12,atol=1e-14)
                        if did=='D23':
                            assert int(np.count_nonzero(before.argmax(1)!=after.argmax(1)))==ch['label_changes']
                            drop=f1_score(y,before.argmax(1),labels=[0,1],average='macro',zero_division=0)-f1_score(y,after.argmax(1),labels=[0,1],average='macro',zero_division=0)
                        else:drop=np.sqrt(np.mean((after-y)**2))-np.sqrt(np.mean((before-y)**2))
                        np.testing.assert_allclose(drop,ch['primary_degradation'],rtol=1e-12,atol=1e-14)
                        assert ch['primary_no_degradation']==(drop<=1e-12)
                        counter['paired_change_checks']+=1
                details.append(rec);counter['artifacts']+=1
        counter['data_blocks']+=1
        print(json.dumps(dict(dataset=did,block=name,verified=12)),flush=True)
    assert len(details)==120 and counter['data_blocks']==10
    r.check_runtime()
    r.write(r.OUT/'details.json',details)
    for folder in [r.OUT/'execution',r.OUT/'controls']:
        for path in folder.rglob('*'):
            if path.is_file():artifacts[r.prep.rel(path)]=r.sha(path)
    for path in [Path(__file__),r.OUT/'details.json',r.OUT/'runtime_protocol.json',r.OUT/'serialization_addendum.json',ROOT/repair['code_file'],r.OUT/'cache_cleanup.json']:
        artifacts[r.prep.rel(path)]=r.sha(path)
    verdict=dict(passed=True,checked=r.prep.stamp(),counts=dict(counter),output_sha256=artifacts,
        unique_new_records={k:len(v) for k,v in seen.items()},new_data_sources=0,
        limitations='All task and positive/unmarked detections replayed. Three of199 wrong-key families per artifact replayed; all199-family acceptance summaries recomputed. No global IID guarantee.',
        new_training=0,new_calibration=0)
    r.write(r.OUT/'verification.json',verdict)
    print(json.dumps({k:v for k,v in verdict.items() if k!='output_sha256'}),flush=True)


if __name__=='__main__':main()
