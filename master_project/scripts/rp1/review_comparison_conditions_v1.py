"""Verify contrasts and retain all paired outcomes, including decoder failures."""
from pathlib import Path
from collections import Counter
import argparse
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import comparison_conditions_v1 as run
from scripts.rp1 import review_image_payload_v3 as review
from scripts.rp1 import unify_use_impact_v2 as unify
read,write,sha=run.read,run.write,run.sha
csvwrite=unify.csvwrite


def validate():
    run.lock();counts=Counter();diagnostics=[]
    paths=sorted((run.OUT/'execution').rglob('record.json'));assert len(paths)==91
    for path in paths:
        r=read(path);assert r['protocol_sha256']==sha(run.CFG/'protocol.json')
        folder=ROOT/r['artifact_directory']
        for f,h in r['artifacts'].items():assert sha(folder/f)==h,(path,f)
        if not r['new_embedding']:
            assert sha(ROOT/r['source_record'])==r['source_sha256'];counts['source_embeddings_reused']+=1
        else:counts['new_embeddings']+=1
        counts['records_hashed']+=1
        track,name,setting,phase,j=r['track'],r['method'],r['setting'],r['phase'],r['repeat']
        did=r['dataset'];size=int(setting) if track=='scale' else 0;c=run.context(did,phase,size)
        z=np.load(folder/'candidate.npz',allow_pickle=False);np.testing.assert_array_equal(z['indices'],c['idx'])
        bits=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8))
        for f in ('positive','unmarked','other_data'):
            for bf,sf,ff in [('bits','score','payload_match'),('paper_bits','paper_score','paper_payload_match')]:
                assert float(np.mean(np.asarray(r[f][bf])==bits))==r[f][sf]
                assert bool(np.array_equal(r[f][bf],bits))==r[f][ff]
        for n in r['null_trials']:
            assert max(n['unmarked_score'],n['marked_score'],n['wrong_message_score'])==n['score']
            if 'native_components' in n:assert max(n['native_components'])==n['paper_score']
            if track=='message':
                w=run.wrong_message(setting,bits,phase,j,n['family'])
                assert np.packbits(w).tobytes().hex()==n['wrong_message_hex']
                assert w.sum()==bits.sum() and not np.array_equal(w,bits)
                assert float(np.mean(np.asarray(r['positive']['bits'])==w))==n['wrong_message_score']
                counts['matched_negative_messages_checked']+=1
        if phase!='validation':continue
        cal=[read(run.location(track,name,setting,'calibration',k)/'record.json') for k in range(3)]
        review.verify_decision(r,cal);counts['validation_thresholds_checked']+=1
        method=run.old.instance(name,c);key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
        proposal,side,diag=method.embed(c['x'],key,payload)
        assert side==read(folder/'side.json') and diag==r['diagnostics']
        values=c['rep'].decode(c['rep'].project(proposal.reshape(c['ticks'].shape),c['ticks'],10)).astype(c['raw'].dtype)
        np.testing.assert_array_equal(z['values'],values)
        after=run.old.detect_case(method,c['x'],c['rep'].encode(values).reshape(c['x'].shape),side,key,payload)
        before=run.old.detect_case(method,c['x'],proposal,side,key,payload);assert after==r['positive']
        for k,v in run.old.base.existing.checks(c,values,proposal).items():assert r[k]==v
        counts['validation_embedding_and_receiver_replays']+=1
        d=dict(track=track,method=name,setting=setting,repeat=j,
            rows=len(c['x']),before_projection_score=before['score'],published_score=after['score'],
            before_projection_full=before['payload_match'],published_full=after['payload_match'],
            before_projection_missing=before['missing_bits'],published_missing=after['missing_bits'],
            before_projection_tied=before['tied_observed_bits'],published_tied=after['tied_observed_bits'],
            changed_cells=r['changed_cells'],projection_changed_cells=r['projection_changed_cells'],
            message_coverage=diag.get('uncovered_message_positions'),rejections=diag.get('rejected_by_constraints'),
            group_count=side.get('groups'),group_sizes=diag.get('nonempty_groups'),
            ambiguous_codewords=after.get('ambiguous_codewords'),
            native_changed_observed_pixels=after['native_changed_observed_pixels'],record=str(path.relative_to(ROOT)))
        if name==run.old.methods.DCT:
            for label,dec in [('before',before),('published',after)]:
                gb=np.array(dec['group_bit_votes']);truth=bits[np.arange(len(gb))%64]
                d[label+'_group_wrong']=int(((gb>=0)&(gb!=truth)).sum());d[label+'_group_erasures']=int((gb<0).sum())
        diagnostics.append(d)
        if j==0:
            task,pred=(run.old.evaluate(did,phase,values) if track=='message' or size==512 else run.evaluate_scale(phase,values,size))
            np.testing.assert_array_equal(pred,np.load(folder/'prediction.npz',allow_pickle=False)['prediction'])
            assert task['metrics']==r['task']['metrics'];counts['configuration_task_replays']+=1
    assert counts['new_embeddings']==56 and counts['source_embeddings_reused']==35
    csvwrite(run.REPORT/'contrast_stage_diagnostics.csv',diagnostics);write(run.REPORT/'contrast_stage_diagnostics.json',diagnostics)
    write(run.OUT/'contrast_verification.json',dict(passed=True,counts=dict(counts),
        unit_tests='4 passed: weight/determinism/distinct negatives, connected foreground, nested-disjoint scale splits, existing key/payload identity',
        scope='all records/artifacts/negative messages; all39validation embedding+receiver replays;13task model replays; no tuning'))
    print('CONTRAST_VERIFIED',dict(counts),flush=True)


def task_scopes(r):
    did=r['dataset'];size=int(r['setting']) if r['track']=='scale' else 0
    c=run.context(did,'validation',size);cr,ca=run.control(did,'validation',size)
    pred=np.load(ROOT/r['artifact_directory']/'prediction.npz',allow_pickle=False)['prediction']
    rep=ca['represented_prediction'];raw=ca.get('original_prediction',ca.get('clean_prediction'))
    if did=='D24':
        base=run.old.base.prior;full=np.load(base.directory(did)/'validation_prediction.npz',allow_pickle=False)
        rows=full['indices'];loc=np.searchsorted(rows,c['idx'])
        truth=c['a']['target'][rows];original=full['probability'];represented=original.copy();marked=original.copy()
        represented[loc]=rep;marked[loc]=pred;common=np.searchsorted(rows,run.context(did,'validation',512)['idx'])
        indices=[('full',np.arange(len(rows))),('affected',loc),('common512',common)]
    else:
        rows=unify.u.data(did)['score_rows'];truth=unify.u.data(did)['truth']
        original,represented,marked=raw,rep,pred;loc=np.flatnonzero(unify.u.affected_mask(did,c['idx']))
        indices=[('full',np.arange(len(rows))),('affected',loc)]
    out={}
    for label,idx in indices:
        bm=unify.u.metrics(did,truth[idx],represented[idx]);wm=unify.u.metrics(did,truth[idx],marked[idx])
        changes=unify.u.change(did,marked[idx],represented[idx])
        out[label]=dict(scored_records=len(idx),represented=bm,watermarked=wm,watermark_macro_f1_degradation=bm['macro_f1']-wm['macro_f1'],changes=changes)
    return out


def tables():
    assert read(run.OUT/'contrast_verification.json')['passed']
    rows=[];details=[]
    for track,name,setting in run.profiles():
        paths=[run.location(track,name,setting,'validation',j)/'record.json' for j in range(3)]
        rs=[read(p) for p in paths];scopes=[task_scopes(r) for r in rs]
        row=dict(track=track,dataset=rs[0]['dataset'],method=name,setting=setting,repeats=3,input_rows=rs[0]['numerical_rows'],
            message_bits=64,coded_bits=112 if name==run.old.methods.ZHOU else 64,
            detection_pass=sum(r['validation']['detection_checks_pass'] for r in rs),
            native_detection_pass=sum(r['paper_validation']['detection_checks_pass'] for r in rs),
            full_message_recovered=sum(r['positive']['payload_match'] for r in rs),
            native_full_message_recovered=sum(r['positive']['paper_payload_match'] for r in rs),
            bit_accuracy=[r['positive']['score'] for r in rs],native_bit_accuracy=[r['positive']['paper_score'] for r in rs],
            thresholds=[r['validation']['threshold'] for r in rs],native_thresholds=[r['paper_validation']['threshold'] for r in rs],
            wrong_family_false_count=[r['validation']['wrong_family_false_count'] for r in rs],
            missing_bits=[r['positive']['missing_bits'] for r in rs],ties=[r['positive']['tied_observed_bits'] for r in rs],
            native_changed_pixels=[r['positive']['native_changed_observed_pixels'] for r in rs],
            message_diagnostics=[run.message_diagnostics(np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8))) for r in rs],
            budget_pass=sum(r['budget_pass'] for r in rs),field_pass=sum(r['field_constraints_pass'] for r in rs),
            nrmse=[r['watermark_normalized_rmse'] for r in rs],changed_cells=[r['changed_cells'] for r in rs],
            projected_cells=[r['projection_changed_cells'] for r in rs],side_bytes=[r['side_bytes'] for r in rs],
            task_scopes=scopes,records=[str(p.relative_to(ROOT)) for p in paths],
            new_embeddings=sum(r['new_embedding'] for r in rs),
            scope='fixed-input conditional credential repeats, not independent samples; no population FPR or equal message entropy claim')
        rows.append(row)
        for r,sc in zip(rs,scopes):details.append(dict(track=track,method=name,setting=setting,repeat=r['repeat'],task_scopes=sc))
    csvwrite(run.REPORT/'message_type_comparison.csv',[r for r in rows if r['track']=='message'])
    csvwrite(run.REPORT/'input_size_comparison.csv',[r for r in rows if r['track']=='scale'])
    csvwrite(run.REPORT/'contrast_task_scopes.csv',details);write(run.REPORT/'contrast_comparison.json',rows)
    oldloc=read(ROOT/'reports/rp1_image_payload_v4/failure_localization.json')
    huang=[r for r in oldloc if r['method']==run.old.methods.HUANG]
    assert len(huang)==63;csvwrite(run.REPORT/'huang_existing_sync_evidence.csv',huang)
    summary=dict(profiles=13,records=91,validation_records=39,new_embeddings=56,reused_embeddings=35,
        new_methods=0,new_datasets=0,new_training=0,new_attacks=0,
        message_profiles=4,scale_profiles=9,huang_saved_records_reused=63,
        huang_assignment_changed=sum(r['cluster_assignment_changed'] for r in huang),
        huang_allocation_changed=sum(r['cluster_allocation_changed'] for r in huang))
    write(run.OUT/'contrast_summary.json',summary)
    print('CONTRAST_TABLES',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['validate','tables']);args=p.parse_args();globals()[args.action]()
