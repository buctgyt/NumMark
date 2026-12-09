"""Targeted replay of NEW evaluations; historical verification receipts are reused."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import precision_completion_v10 as p
from scripts.rp1 import ecg_credentials_v10 as e
old=p.old

def equal(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b),(set(a),set(b))
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(float,np.floating)):assert np.isclose(a,b,rtol=1e-10,atol=1e-12),(a,b)
    else:assert a==b,(a,b)

def run():
    pc=p.lock();ec=e.check();old.check_frozen();counts=dict(precision_artifacts=0,precision_detection_inputs=0,precision_null_inputs=0,precision_tasks=0,shared_controls=0,ecg_embeddings=0,ecg_detection_inputs=0,ecg_null_inputs=0,ecg_tasks=0)
    for did in p.DATASETS:
        a,_,rep,idx,neg,raw,orig,represented,x,*_=old.context(did,'validation')
        for factor in p.OPS:
            folder=p.OUT/'controls'/did/f'q{factor}';p.verify_record(folder/'record.json')
            with np.load(folder/'arrays.npz') as z:
                np.testing.assert_array_equal(z['values'],p.process(represented,rep.quantum,factor))
                np.testing.assert_array_equal(z['other'],p.process(rep.decode(rep.encode(a['values'][neg])).astype(raw.dtype),rep.quantum,factor))
                full=a['values'].copy();full[idx]=z['values'];task=old.old.evaluate(did,full,'validation')
                np.testing.assert_allclose(z['prediction'],task['prediction'],rtol=1e-10,atol=1e-12)
            counts['shared_controls']+=1
    for job in pc['jobs']:
        did,name,r,factor=[job[k] for k in ('dataset','method','repeat','factor')]
        folder=p.OUT/'precision'/did/name/f'q{factor}'/f'r{r}';rec=p.verify_record(folder/'record.json');sf=p.source(did,name,r);sr=p.read(sf/'record.json')
        assert rec['evaluation_id']==job['evaluation_id'] and rec['source_record_sha256']==p.sha(sf/'record.json')
        a,_,rep,idx,neg,raw,orig,represented,x,*_=old.context(did,'validation')
        with np.load(sf/'candidate.npz') as z:expected=p.process(z['values'],rep.quantum,factor)
        with np.load(folder/'processed.npz') as z:np.testing.assert_array_equal(z['values'],expected)
        key=bytes.fromhex(sr['key_hex']);payload=bytes.fromhex(sr['payload_hex']);side=p.read(sf/'side.json');method=old.instance(name,did,'validation')
        with np.load(p.OUT/'controls'/did/f'q{factor}/arrays.npz') as z:control,other,controlpred=z['values'],z['other'],z['prediction']
        decoded,xx,ox=[p.ticks(v,rep.quantum).reshape(x.shape) for v in (expected,control,other)]
        for label,v in [('positive',decoded),('unmarked',xx),('other_data',ox)]:equal(method.detect(v,key,payload,side),rec[label]);counts['precision_detection_inputs']+=1
        # Replay the strongest null family, both inputs; other saved scores checked by decision recomputation.
        k=max(rec['null_trials'],key=lambda t:t['score'])['family'];badkey=old.seed(did,name,'validation',r,'null-key',k)
        badpayload=old.seed(did,name,'validation',r,'null-message',k)[:len(payload)] if name=='SelfID' else payload
        for label,v in [('marked',decoded),('unmarked',xx)]:
            saved=next(t for t in rec['null_trials'] if t['family']==k and t['input']==label)
            equal(method.detect(v,badkey,badpayload,side)['score'],saved['score']);counts['precision_null_inputs']+=1
        equal(p.decision(rec['positive'],rec['unmarked'],rec['other_data'],rec['null_trials'],sr['validation']['threshold']),rec['validation'])
        full=a['values'].copy();full[idx]=expected;task=old.old.evaluate(did,full,'validation');equal(old.clean(task['metrics']),rec['task_metrics'])
        with np.load(folder/'prediction.npz') as z:np.testing.assert_allclose(z['prediction'],task['prediction'],rtol=1e-10,atol=1e-12)
        with np.load(old.OUT/'controls'/did/'validation/arrays.npz') as z:base=z['represented_prediction']
        score_idx=np.flatnonzero((a['split']==3)&a.get('eligible',np.ones(len(a['split']),bool)));affected=np.isin(score_idx,idx)
        for scope,mask in [('full',np.ones(len(base),bool)),('affected',affected)]:
            equal(p.comparison(did,base[mask],controlpred[mask]),rec['paired'][scope]['processing_alone'])
            equal(p.comparison(did,controlpred[mask],task['prediction'][mask]),rec['paired'][scope]['watermark_increment'])
            equal(p.comparison(did,base[mask],task['prediction'][mask]),rec['paired'][scope]['total'])
        assert rec['values_sha256']==p.arrhash(expected)
        counts['precision_artifacts']+=1;counts['precision_tasks']+=1
    cal=[p.verify_record(e.OUT/'calibration'/f'r{r}/record.json') for r in range(3)]
    thresholds={profile:float(np.nextafter(max(s for c in cal for s in [c['unmarked']['score'],c['other_data']['score']]+[t['score'] for t in c['null_trials'][profile]]),np.inf)) for profile in e.PROFILES};thresholds['joint']=max(thresholds.values())
    equal(thresholds,p.read(e.OUT/'thresholds.json'))
    keys=[]
    for job in ec['jobs']:
        phase,r=job['phase'],job['repeat'];folder=e.OUT/phase/f'r{r}';rec=p.verify_record(folder/'record.json')
        a,_,rep,idx,neg,raw,ticks,represented,x,*_=old.context('D20',phase);method=old.instance('ECGMetadata','D20',phase)
        key=bytes.fromhex(rec['key_hex']);payload=bytes.fromhex(rec['payload_hex']);keys.append(rec['key_hex']);side=p.read(folder/'side.json')
        proposal,side2,diag=method.embed(x,key,payload);equal(side,side2)
        expected=rep.decode(rep.project(proposal.reshape(ticks.shape),ticks,10)).astype(raw.dtype)
        with np.load(folder/'candidate.npz') as z:np.testing.assert_array_equal(z['values'],expected)
        decoded=rep.encode(expected).reshape(x.shape);other=rep.encode(a['values'][neg]).reshape(x.shape)
        for label,v in [('positive',decoded),('unmarked',x),('other_data',other)]:equal(method.detect(v,key,payload,side),rec[label]);counts['ecg_detection_inputs']+=1
        for profile in e.PROFILES:
            trials=rec['null_trials'][profile];k=max(trials,key=lambda t:t['score'])['family'];badkey=e.seed(phase,r,'null-key',k);badpayload=e.seed(phase,r,'null-message',k)[:4]
            if profile=='candidate_message':kp,mp,sp=key,badpayload,side
            else:kp,mp,sp=badkey,payload,e.registered_side(method,x if profile=='paired_same_original' else other,badkey,side)
            for label,v in [('marked',decoded),('unmarked',x)]:
                saved=next(t for t in trials if t['family']==k and t['input']==label);equal(method.detect(v,kp,mp,sp)['score'],saved['score']);counts['ecg_null_inputs']+=1
            if phase=='validation':equal(p.decision(rec['positive'],rec['unmarked'],rec['other_data'],trials,thresholds[profile]),rec['validation'][profile])
        if phase=='validation':equal(p.decision(rec['positive'],rec['unmarked'],rec['other_data'],[t for pr in e.PROFILES for t in rec['null_trials'][pr]],thresholds['joint']),rec['validation']['joint'])
        full=a['values'].copy();full[idx]=expected;task=old.old.evaluate('D20',full,phase);equal(old.clean(task['metrics']),rec['task_metrics'])
        with np.load(folder/'prediction.npz') as z:np.testing.assert_allclose(z['prediction'],task['prediction'],rtol=1e-10,atol=1e-12)
        counts['ecg_embeddings']+=1;counts['ecg_tasks']+=1
    assert len(set(keys))==6
    historical={p.read(f)['key_hex'] for f in (old.OUT/'execution/D20/ECGMetadata').glob('*/*/record.json')};assert not set(keys)&historical
    p.write(p.OUT/'verification.json',dict(status='verified_by_local_targeted_replay',counts=counts,
      frozen_inputs_verified=True,decisions_recomputed=24+12,thresholds_calibration_only=True,
      null_replay='strongest saved family per artifact/profile, both marked/unmarked; all stored family scores included in decision recalculation',
      history='v6/v7/v9/zero previous verification reused; no repeated historical embedding/training',
      limits='Same implementation local replay, not independent reviewer or new-data replication'))
    print(counts,flush=True)
if __name__=='__main__':run()
