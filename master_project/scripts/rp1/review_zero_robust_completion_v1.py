"""Independent artifact, detector, threshold and same-target task checks; grouped tables."""
from pathlib import Path
from collections import Counter
import argparse, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import zero_completion_v3 as z, hydraulic_robustness_v1 as h
from scripts.rp1 import hydraulic_receiver_addendum_v1 as fix
from scripts.rp1.review_covertype_expansion_v1 import csvread,csvwrite
from watermark.benchmark.numerical_timeseries_v1 import class_metrics
from watermark.benchmark.detection_protocol import upper_binomial
read,write,sha=z.read,z.write,z.sha
OUT=ROOT/'results/rp1_zero_robust_completion_v1';REPORT=ROOT/'reports/rp1_zero_robust_completion_v1'

def rel(p):return str(p.relative_to(ROOT))

def verify():
    z.lock();h.lock();fix.prepare();h.receiver=fix.receiver
    counts=Counter();details=[]
    paths=sorted((z.OUT/'execution').rglob('record.json'));assert len(paths)==192,len(paths)
    for p in paths:
        r=read(p);assert r['protocol_sha256']==sha(z.CFG)
        for f,digest in r['artifacts'].items():assert sha(p.parent/f)==digest
        assert sha(ROOT/r['source_control'])==r['source_control_sha256']
        assert r['modified_cells']==0 and r['zero_robustness'] is False
        counts['zero_records_hashed']+=1
        if r['phase']!='validation':continue
        d,n=r['dataset'],r['method'];c,x,other,ids=z.context(d,'validation',n);key=bytes.fromhex(r['key_hex']);payload=np.array(r['payload_bits'],np.uint8);cert=read(p.parent/'certificate.json')
        assert r['data_hash']==z.z1.content_hash(x,ids) and r['ids']==ids.tolist()
        changed=x.copy();changed[0,0]=r['changed_cell']['after'];assert np.count_nonzero(changed!=x)==1
        for field,v in [('same_data',x),('different_values_same_ids',other),('one_cell_change',changed)]:
            expected=z.verify(n,v,ids,key,cert,payload,c['names']);assert expected==r[field],(p,field)
            counts['zero_detection_replays']+=1
        for k in (0,len(r['null_trials'])-1):
            expected=z.verify(n,x,ids,z.seed(d,'validation',r['repeat'],'wrong-key',k),cert,payload,c['names'])
            assert expected['score']==r['null_trials'][k]['wrong_key_score'];counts['zero_wrong_key_spotchecks']+=1
        threshold=1.
        if n==z.z2.CX:
            cps=[z.folder(d,n,'calibration',k)/'record.json' for k in range(3)];cal=[read(f) for f in cps]
            for f in cps:assert sha(f)==r['calibration_records'][rel(f)]
            threshold=float(np.nextafter(max([a['different_values_same_ids']['score'] for a in cal]+[t['score'] for a in cal for t in a['null_trials']]),np.inf))
        assert r['validation']['threshold']==threshold
        for out,source in [('same_accepted','same_data'),('other_accepted','different_values_same_ids'),('changed_cell_accepted','one_cell_change')]:
            assert r['validation'][out]==(r[source]['score']>=threshold)
        assert r['validation']['wrong_family_false_count']==sum(t['score']>=threshold for t in r['null_trials'])
        assert not r['tampered_certificate']['accepted'];counts['zero_validation_records_recomputed']+=1
        details.append(dict(kind='zero',record=rel(p),status='verified'))
    z.context.cache_clear();z.base.context.cache_clear();z.base.v9.context.cache_clear()
    paths=sorted((h.OUT/'processing').rglob('record.json'));assert len(paths)==276,len(paths)
    assert {read(p)['dataset'] for p in paths}=={'D15'}
    classes=h.readnp(h.prior.v3.entry('D15')/'model.npz')['classes']
    for p in paths:
        r=read(p);assert r['protocol_sha256']==sha(h.CFG)
        for f,digest in r['artifacts'].items():assert sha(ROOT/f)==digest
        assert sha(ROOT/r['source_record'])==r['source_record_sha256']
        n,op=r['method'],r['operation'];c=h.context(n);old=read(ROOT/r['source_record']);pos=h.positions(c,op)
        saved=h.readnp(ROOT/r['processed_path']);candidate=h.readnp((ROOT/r['source_record']).parent/'candidate.npz')['values']
        np.testing.assert_array_equal(saved['marked'],h.transform(candidate,c,op,pos));np.testing.assert_array_equal(saved['unmarked'],h.transform(c['represented'],c,op,pos))
        np.testing.assert_array_equal(saved['indices'],c['idx'][pos]);assert r['new_embedding'] is False
        threshold=old.get('detection_validation',old.get('validation'))['threshold'];assert r['threshold']==threshold
        a=h.readnp(p.parent/'prediction.npz');target=c['a']['target'][saved['indices']];np.testing.assert_array_equal(a['target'],target)
        for pred,field in [('marked_prediction','task_metrics'),('processed_control_prediction','processed_control_task_metrics'),('represented_control_prediction','represented_control_task_metrics')]:
            recomputed=class_metrics(target,a[pred],classes)
            for key,val in recomputed.items():assert val==r[field][key],(p,field,key)
        assert r['prediction_changed_vs_processed_control']==np.count_nonzero(a['marked_prediction']!=a['processed_control_prediction'])
        assert r['prediction_changed_processing_alone']==np.count_nonzero(a['processed_control_prediction']!=a['represented_control_prediction'])
        counts['robust_records_hashed_and_task_metrics_recomputed']+=1
        # A full task-model replay per method/operation, all three repeats still metric-checked.
        if r['repeat']==0:
            task,arrays=h.task(c,n,op,pos,saved['marked'],saved['unmarked'],ROOT/r['source_record'])
            for f in arrays:np.testing.assert_array_equal(arrays[f],a[f])
            counts['robust_fixed_model_replays']+=1
        key,payload=h.credentials(n,r['repeat'],old);side=read((ROOT/r['source_record']).parent/'side.json');meth,policy=h.receiver(n,pos)
        cc=np.rint(saved['unmarked']/c['rep'].quantum).reshape(-1,c['x'].shape[-1]);mc=np.rint(saved['marked']/c['rep'].quantum).reshape(cc.shape)
        if r['detection_status']=='unsupported_compact_subset':
            try:h.detect(n,meth,cc,mc,side,key,payload)
            except (IndexError,ValueError,RuntimeError):counts['receiver_limitations_reproduced']+=1
            else:raise AssertionError(('Receiver limitation not reproduced',p))
        else:
            for field,v in [('positive',mc),('unmarked_control',cc)]:
                expected=h.detect(n,meth,cc,v,side,key,payload)
                assert expected['score']==r[field]['score'],(p,field)
                if 'bits' in expected:assert expected['bits']==r[field]['bits']
                counts['robust_detection_replays']+=1
            ov=h.transform(c['rep'].decode(c['rep'].encode(c['a']['values'][c['neg']])).astype(c['raw'].dtype),c,op,pos)
            oc=np.rint(ov/c['rep'].quantum).reshape(cc.shape);expected=h.detect(n,meth,cc,oc,side,key,payload)
            assert expected['score']==r['other_data']['score'];counts['robust_other_content_replays']+=1
            v=r['validation']
            assert v['positive_accepted']==h.accepted(n,r['positive'],threshold)
            assert v['unmarked_accepted']==h.accepted(n,r['unmarked_control'],threshold)
            assert v['other_accepted']==h.accepted(n,r['other_data'],threshold)
            if r['reuse_record']:
                oldprocessed=read(ROOT/r['reuse_record']);false=oldprocessed['detection_validation']['false_families'];count=oldprocessed['detection_validation']['families']
            else:
                count=len(r['null_trials']);false=sum(a['accepted'] for a in r['null_trials'])
                for k in (0,count-1):
                    bad=h.seed(n,r['repeat'],'wrong-key',k);badpayload=h.seed(n,r['repeat'],'wrong-message',k)[:len(payload)] if n=='SelfID' else payload
                    for label,values in [('unmarked_score',cc),('marked_score',mc)]:
                        expected=h.detect(n,meth,cc,values,side,bad,badpayload);assert expected['score']==r['null_trials'][k][label]
                        counts['robust_wrong_credential_spotchecks']+=1
            assert v['wrong_family_false_count']==false and v['wrong_family_count']==count
            assert v['conditional_upper95']==upper_binomial(false,count)
            assert v['detection_checks_pass']==(v['positive_accepted'] and not v['unmarked_accepted'] and not v['other_accepted'] and v['conditional_upper95']<=.05)
        details.append(dict(kind='robust',record=rel(p),status='verified'))
    write(OUT/'verification.json',dict(passed=True,counts=dict(counts),details=details,review_code_path=rel(Path(__file__)),review_code_sha256=sha(Path(__file__)),
        zero_protocol_sha256=sha(z.CFG),robust_protocol_sha256=sha(h.CFG),receiver_addendum_sha256=sha(fix.CFG)))
    print('VERIFIED',dict(counts),flush=True)

def tables():
    verification=read(OUT/'verification.json');assert verification['passed']
    zerorows=[];zerodetails=[]
    for d in z.DATASETS:
        for n in z.METHODS:
            paths=[z.folder(d,n,'validation',k)/'record.json' for k in range(3)];rr=[read(p) for p in paths]
            row=dict(dataset=d,method=n,status='evaluated_including_failures',repeats=3,registration_rows=[r['numeric_rows'] for r in rr],fields=rr[0]['fields'],
                source_shapes=[r['source_support_shape'] for r in rr],registered_cells=[r['registered_cells'] for r in rr],
                exact_self_pass=sum(r['same_data']['accepted'] for r in rr),calibrated_self_pass=sum(r['validation']['same_accepted'] for r in rr),
                other_content_accepted=sum(r['validation']['other_accepted'] for r in rr),changed_cell_accepted=sum(r['validation']['changed_cell_accepted'] for r in rr),
                wrong_key_exact_accepts=sum(a['wrong_key_accepted'] for r in rr for a in r['null_trials']),
                wrong_family_false_count=sum(r['validation']['wrong_family_false_count'] for r in rr),wrong_family_count=sum(len(r['null_trials']) for r in rr),
                certificate_tamper_rejected=sum(not r['tampered_certificate']['accepted'] for r in rr),modified_cells=0,
                registration_seconds=[r['registration_seconds'] for r in rr],verification_seconds=[r['verification_seconds'] for r in rr],certificate_bytes=[r['certificate_bytes'] for r in rr],
                information_bits=32 if n==z.z2.CX else 0,auxiliary='external frozen feature certificate; local registry emulation',
                task_result='original data and model outputs unchanged, reused',zero_robustness=False,protocol=rel(z.CFG),records=[rel(p) for p in paths],
                boundary='numerical-record support; not full dataset certification; known historical feature collisions retained')
            zerorows.append(row)
            for p,r in zip(paths,rr):zerodetails.append(dict(dataset=d,method=n,repeat=r['repeat'],numeric_rows=r['numeric_rows'],**r['validation'],record=rel(p)))
    csvwrite(REPORT/'zero_main_table.csv',zerorows);csvwrite(REPORT/'zero_validation_details.csv',zerodetails)
    robust=[];rd=[]
    for n in h.METHODS:
        for op in h.OPS:
            paths=[h.OUT/'processing'/h.DID/n/op/f'r{k}'/'record.json' for k in range(3)];rr=[read(p) for p in paths];ev=[r for r in rr if r['validation'] is not None]
            row=dict(dataset='D15',method=n,operation=op,repeats=3,source_support_samples=rr[0]['source_support_samples'],retained_samples=rr[0]['retained_samples'],
                information_bits=rr[0]['information_bits'],original_required=rr[0]['original_required'],side_bytes=[r['side_bytes'] for r in rr],
                clean_source_detection_pass=sum(r['source_detection_validation']['detection_checks_pass'] for r in rr),
                receiver_evaluable=len(ev),receiver_unsupported=3-len(ev),processed_detection_pass=sum(r['validation']['detection_checks_pass'] for r in ev),
                positive_accepted=sum(r['validation']['positive_accepted'] for r in ev),other_content_accepted=sum(r['validation']['other_accepted'] for r in ev),
                full_message_recovered=sum(r['positive'].get('payload_match',False) is True for r in ev) if rr[0]['information_bits'] else None,
                wrong_family_false_count=sum(r['validation']['wrong_family_false_count'] for r in ev),wrong_family_count=sum(r['validation']['wrong_family_count'] for r in ev),
                watermark_nrmse=[r['watermark_vs_processed_control_normalized_rmse'] for r in rr],processing_nrmse=[r['processing_control_normalized_rmse'] for r in rr],
                field_constraints_pass=sum(r['field_constraints_pass'] for r in rr),processed_control_constraints_pass=sum(r['processed_control_field_constraints_pass'] for r in rr),
                task_accuracy=[r['task_metrics']['accuracy'] for r in rr],processed_control_accuracy=[r['processed_control_task_metrics']['accuracy'] for r in rr],
                class_flips=[r['prediction_changed_vs_processed_control'] for r in rr],processing_class_flips=[r['prediction_changed_processing_alone'] for r in rr],
                scored_samples=[r['scored_samples'] for r in rr],seconds=[r['seconds'] for r in rr],reused_processing=sum(r['reuse_record'] is not None for r in rr),
                receiver_policy=rr[0]['receiver_policy'],receiver_limitations=[r.get('receiver_limitation') for r in rr],negative_pool=rr[0]['negative_pool'],
                parameters=rr[0]['source_parameters'],capability=rr[0]['source_capability'],protocol=rel(h.CFG),records=[rel(p) for p in paths],
                interpretation='source already failed; no causal robustness attribution' if not any(r['source_detection_validation']['detection_checks_pass'] for r in rr) else 'same saved input; source success and processed success reported separately')
            robust.append(row)
            for p,r in zip(paths,rr):rd.append(dict(dataset='D15',method=n,operation=op,repeat=r['repeat'],detection_status=r['detection_status'],
                validation=r['validation'],task_metrics=r['task_metrics'],class_flips=r['prediction_changed_vs_processed_control'],record=rel(p)))
    csvwrite(REPORT/'robustness_main_table.csv',robust);csvwrite(REPORT/'robustness_validation_details.csv',rd)
    zero=csvread(ROOT/'reports/rp1_coverage_scale_v1/zero_current_main_table.csv');lookup={(r['dataset'],r['method']):r for r in zerorows}
    for row in zero:
        k=(row['dataset'],row['method'])
        if k not in lookup:continue
        assert row['status']=='not_evaluated';n=lookup[k]
        profile=dict(protocol=rel(z.CFG),support=n['registration_rows'],fields=n['fields'],records=n['records'],zero_robustness=False)
        row.update(status='evaluated_including_failures',support_profiles=json.dumps(n['registration_rows']),note='本批原值核验/负例/单值完整性评价；无鲁棒性；限定数值登记范围',
            report=rel(REPORT/'report.md'),evidence_profiles=json.dumps([profile],ensure_ascii=False),new_summary=json.dumps(n,ensure_ascii=False))
    assert len(zero)==105 and Counter(r['status'] for r in zero)=={'evaluated_including_failures':98,'known_encoding_degeneracy':7}
    csvwrite(REPORT/'zero_current_main_table.csv',zero);csvwrite(ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv',zero)
    direct=csvread(ROOT/'reports/rp1_coverage_scale_v1/current_main_table.csv')
    for row in direct:
        if row['dataset']=='D15' and row['method'] in h.METHODS:
            row['current_robustness_profiles']=json.dumps([r for r in robust if r['method']==row['method']],ensure_ascii=False)
            row['robustness_report']=rel(REPORT/'report.md')
    assert len(direct)==546 and Counter(r['status'] for r in direct)=={'complete':422,'incompatible':124}
    csvwrite(REPORT/'current_main_table.csv',direct)
    summary=dict(data_sources=21,direct_methods=26,zero_methods=5,direct_registered_pairs=546,direct_status_counts=dict(Counter(r['status'] for r in direct)),
        zero_registered_pairs=105,zero_status_counts=dict(Counter(r['status'] for r in zero)),new_zero_pairs=48,new_zero_registration_records=192,new_zero_validation_records=144,
        new_robustness_datasets=['D15'],robustness_methods=23,robustness_structurally_incompatible_methods=['ST-Mark','DEM-DCT','ECGMetadata'],
        robustness_operation_profiles=92,robustness_records=276,reused_processing_records=24,new_processing_records=252,new_embeddings=0,new_training_runs=0,
        receiver_evaluable=sum(r['receiver_evaluable'] for r in robust),receiver_unsupported=sum(r['receiver_unsupported'] for r in robust),
        processed_detection_pass=sum(r['processed_detection_pass'] for r in robust),task_class_flips=sum(sum(r['class_flips']) for r in robust),
        zero_robustness_run=False,verification=rel(OUT/'verification.json'))
    write(OUT/'summary.json',summary);write(OUT/'tables.json',dict(zero=zerorows,robustness=robust));print('TABLES',summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','tables']);a=p.parse_args()
    verify() if a.action=='verify' else tables()
