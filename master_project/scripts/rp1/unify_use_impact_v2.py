"""Extend the audited task schema to all590 evaluated pairs using saved outputs."""
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
import argparse
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import use_impact_v1 as u, review_use_impact_v1 as old_review
from scripts.rp1 import task_quality_audit_v1 as audit, image_payload_v4 as images
from scripts.rp1 import comparison_conditions_v1 as batch
OUT=batch.OUT/'use_impact';REPORT=batch.REPORT;CFG=batch.CFG/'unification_protocol.json'
SOURCE=ROOT/'reports/rp1_image_payload_v4/current_formal_index.csv'
OLD_DETAILS=ROOT/'results/rp1_use_impact_v1/details.json'
read,write,sha,csvread,csvwrite=u.read,u.write,u.sha,u.csvread,u.csvwrite
original_outputs=u.outputs


def outputs(row,p,r):
    if 'rp1_image_payload_' not in str(p):return original_outputs(row,p,r)
    did=row['dataset'];cp=images.base.control_directory(did,'validation')
    cr,ca,raw,rep,rawmetrics,repmetrics=u.control(str(cp))
    candidate=p.parent/'candidate.npz';u.artifact_check(r,candidate)
    idx=u.npread(candidate)['indices'];np.testing.assert_array_equal(idx,ca['indices'])
    pp=p.parent/'prediction.npz';u.artifact_check(r,pp);marked=u.npread(pp)['prediction']
    assert marked.shape==raw.shape==rep.shape
    if len(marked)!=len(u.data(did)['truth']):
        assert did in ('D08','D17','D24')
        loc=np.searchsorted(u.data(did)['score_rows'],idx)
        np.testing.assert_array_equal(u.data(did)['score_rows'][loc],idx)
        original=u.full_raw(did).copy();np.testing.assert_allclose(original[loc],raw,rtol=1e-12,atol=1e-12)
        full_rep=original.copy();full_rep[loc]=rep
        full_wm=original.copy();full_wm[loc]=marked
        raw,rep,marked=original,full_rep,full_wm
        u.COUNTS['full_predictions_reconstructed_from_saved_support']+=1
    mask=u.affected_mask(did,idx)
    assert mask.any() and len(marked)==len(mask)
    np.testing.assert_array_equal(marked[~mask],rep[~mask])
    return raw,rep,marked,mask,idx,cp,rawmetrics,repmetrics


def install():
    u.OUT=OUT;u.REPORT=REPORT;u.SOURCE=SOURCE;u.outputs=outputs;old_review.OUT=OUT


def prepare():
    if CFG.exists():return lock()
    sources=[SOURCE,OLD_DETAILS,ROOT/'results/rp1_use_impact_v1/verification.json',
        Path(__file__),ROOT/'scripts/rp1/use_impact_v1.py',ROOT/'scripts/rp1/review_use_impact_v1.py',
        ROOT/'reports/rp1_task_quality_audit_v1/task_baseline_quality.csv',
        ROOT/'reports/rp1_image_payload_v4/grouped_comparison.json',ROOT/'configs/rp1/numerical_scope_v8/method_scope.json']
    write(CFG,dict(version='all-method-use-impact-v2',frozen_files={u.rel(p):sha(p) for p in sources},
        original_pairs_reused=422,new_pairs_normalized=168,expected_validation_records=1770,
        scope='Posthoc saved-prediction harmonization; no embedding, detection, training, model inference or attacks',
        semantics='same prior metric/units and input-dependency scopes; raw->represented->marked; optional output/no-degradation/sensitivity scenarios',
        provenance='old819 source index retained; old1266 normalized records reused; latest task-model/independent-input/training fields retained',
        comparison='preserve historical detection conditions, distinguish presence/message/fingerprint, encoded bits, source-value auxiliary and input support',
        application='no new actual-use tolerance; condition failure is not universal unusability',
        controls='D08/D17/D24 support predictions reconstructed into original full phase without rerunning models'))
    print('UNIFICATION_PREPARED',flush=True)


def lock():
    p=read(CFG)
    for f,h in p['frozen_files'].items():assert sha(ROOT/f)==h,f
    return p


def compute():
    install();lock();REPORT.mkdir(parents=True,exist_ok=True)
    old=read(OLD_DETAILS);ver=read(ROOT/'results/rp1_use_impact_v1/verification.json')
    assert ver['passed'] and sha(OLD_DETAILS)==ver['details_sha256'] and len(old)==1266
    done={(r['dataset'],r['method']) for r in old};source=csvread(SOURCE);added=[];long=[]
    for did in u.NAMES:
        for row in source:
            if row['dataset']!=did or row['group']=='zero_watermark' or row['status']=='incompatible' or (did,row['method']) in done:continue
            paths=u.parse(row['records']);assert len(paths)==3
            for filename in paths:
                p=ROOT/filename;r,mm=u.one(dict(row,protocol=row.get('source_protocols')),p)
                r.update(original_required=row['method']==images.methods.HUANG,
                    auxiliary_access='four_private_original_center_vectors' if row['method']==images.methods.HUANG else 'no_original_values',
                    coded_bits=112 if row['method']==images.methods.ZHOU else 64,
                    normalization_protocol_sha256=sha(CFG))
                write(OUT/'records'/did/row['method']/f"r{r['repeat']}.json",r)
                added.append(r);long.extend(mm)
        print('NORMALIZED',did,len(added),flush=True)
        u.data.cache_clear();u.control.cache_clear();u.full_raw.cache_clear()
    assert len(added)==504
    write(OUT/'details.json',old+added);csvwrite(REPORT/'new_method_metric_deltas.csv',long)
    write(OUT/'computation_receipt.json',dict(passed=True,reused_records=1266,newly_normalized_records=504,total_records=1770,
        counts=dict(u.COUNTS),new_task_model_runs=0,new_embeddings=0,new_training=0,
        sources=u.SOURCES,details_sha256=sha(OUT/'details.json'),protocol_sha256=sha(CFG)))


def verify():
    install();lock();allrows=read(OUT/'details.json');counts=Counter()
    original={(r['dataset'],r['method']):r for r in csvread(SOURCE)}
    receipt=read(OUT/'computation_receipt.json')
    for p,h in receipt['sources'].items():assert sha(ROOT/p)==h,p
    assert len(allrows)==1770 and receipt['details_sha256']==sha(OUT/'details.json')
    old=read(OLD_DETAILS);assert allrows[:1266]==old
    for r in allrows:
        assert sha(ROOT/r['record'])==r['record_sha256'];counts['source_records_hashed']+=1
        for scope in ('full','affected'):
            s=r['scopes'][scope]
            if r['dataset']!='D04':
                m=s['primary_metric'];b=s['metrics']['represented'][m];v=s['metrics']['watermarked'][m]
                loss=b-v if m=='macro_f1' else v-b
                assert loss==s['watermark_primary_degradation']
                assert s['scenario_conditions']['no_primary_performance_degradation']==('pass' if loss<=1e-12*max(1,abs(b)) else 'fail')
            counts['scope_conditions_checked']+=1
    # Old independent formula checks already exist. Only168 newly normalized
    # configurations need a new repeat0 formula/output check, with no models.
    for did in u.NAMES:
        for r in allrows[1266:]:
            if r['dataset']!=did or r['repeat']!=0:continue
            p=ROOT/r['record'];raw,rep,marked,mask,*_=outputs(original[(did,r['method'])],p,read(p))
            for scope,where in [('full',np.ones(len(raw),bool)),('affected',mask)]:
                y=u.data(did)['truth'][where];s=r['scopes'][scope]
                for label,pred in [('raw',raw[where]),('represented',rep[where]),('watermarked',marked[where])]:
                    mm=s['metrics'][label]
                    if did in u.CLASS:
                        np.testing.assert_allclose(old_review.independent_f1(y,u.labels(did,pred),u.data(did)['classes']),mm['macro_f1'],rtol=0,atol=1e-14)
                    elif did=='D20':
                        lab=u.labels(did,pred);f=[]
                        for j in range(y.shape[1]):
                            tp=np.count_nonzero((y[:,j]==1)&lab[:,j]);den=np.count_nonzero(y[:,j])+np.count_nonzero(lab[:,j]);f.append(2*tp/den if den else 0.)
                        np.testing.assert_allclose(np.mean(f),mm['macro_f1'],rtol=0,atol=1e-14)
                    elif did=='D04':assert np.mean(pred[...,0]!=y[...,0])==mm['mhw_membership_change_fraction']
                    else:
                        e=(pred-y).ravel();np.testing.assert_allclose(np.sqrt(e@e/len(e)),mm['rmse'],rtol=1e-12,atol=1e-12)
                    counts['new_independent_primary_checks']+=1
                pair=u.change(did,marked[where],rep[where]);assert pair==s['paired_changes']['watermark']
                counts['new_output_checks']+=1
        u.data.cache_clear();u.control.cache_clear();u.full_raw.cache_clear()
    write(OUT/'verification.json',dict(passed=True,counts=dict(counts),details_sha256=sha(OUT/'details.json'),
        reused_independent_formula_checks='results/rp1_use_impact_v1/verification.json',
        new_independent_repeat0_pairs=168,new_model_runs=0))
    print('UNIFIED_VERIFIED',dict(counts),flush=True)


def contract(row,rr):
    oldkey=u.parse(row.get('condition_key'))
    if oldkey:
        key=dict(oldkey);key.update(encoded_bits='not_standardized_in_historical_contract',
            message_generation='historical_method_specific',decoder_view='historical_registered_view')
        return key,[]
    first=rr[0];r=read(ROOT/first['record']);did=row['dataset']
    c=audit.control_summary(first['control_record'])
    baseline=read(ROOT/f'results/rp1_task_quality_audit_v1/baselines/{did}.json')
    access='four_private_original_center_vectors' if row['method']==images.methods.HUANG else 'no_original_reference'
    key=dict(dataset=did,task_model=baseline['model_sha256'],score_indices=baseline['score_indices_sha256'],
        embedding_support=audit.ahash(c['indices']),representation=c['representation_sha256'],represented_values=c['represented_values_sha256'],
        budget=c['budget_ticks'],function='message',information_bits=64,encoded_bits=first['coded_bits'],access=access,
        public_ID_required=True,credential='secret_key',message_generation='image-payload-v1 shared pseudorandom64',
        negative_identity='max_wrong_key_clean_and_marked_and_wrong_message',negative_families=59,calibration_families=39,
        unrelated_data_control=True,confidence=.95,target=.05,
        decoder_view='ECC decoded before image prior' if row['method']==images.methods.ZHOU else 'observed votes with erasures')
    return key,[]


def joint_scenarios(rr,scope):
    counts=Counter();den=len(rr)
    for r in rr:
        s=r['scopes'][scope]
        detector=r['detection_pass'] is True
        payload=not r['information_bits'] or r['full_message_recovered'] is True
        constraints=all(r[k]=='pass' for k in ('declared_field_check','declared_embedding_budget_check','finite_outputs_check'))
        base=detector and payload and constraints
        counts['watermark_and_protocol']+=base
        counts['watermark_protocol_and_exact_task_scenario']+=base and old_review.output_condition(r,scope)=='pass'
        if r['dataset']!='D04':
            sensitivity=next(iter(s['sensitivity'].values()))
            for tol,state in sensitivity.items():counts['watermark_protocol_and_task_tolerance_'+tol]+=base and state=='pass'
        else:
            # Independent components; do not collapse MHW and DHW into one unit.
            for comp,values in s['sensitivity'].items():
                for tol,state in values.items():counts[f'watermark_protocol_and_{comp}_{tol}']+=base and state=='pass'
    return dict(repeats=den,passes=dict(counts),interpretation='optional registered scenarios, not domain usability standards')


def publish():
    install();lock();assert read(OUT/'verification.json')['passed']
    records=read(OUT/'details.json');source=csvread(SOURCE);grouped=defaultdict(list)
    for r in records:grouped[(r['dataset'],r['method'])].append(r)
    prior_keys={(r['dataset'],r['method']) for r in read(OLD_DETAILS)}
    main=[];conditions=[];peers=defaultdict(list);field_changes=[]
    for row in source:
        r=dict(row);key=(r['dataset'],r['method']);rr=grouped.get(key,[])
        if not rr:
            r.update(current_comparison_status='zero_separate' if r['group']=='zero_watermark' else 'structure_incompatible',
                current_application_status='reuse unchanged-input task and verification separately' if r['group']=='zero_watermark' else 'not evaluated: no task outcome invented')
            main.append(r);continue
        if key not in prior_keys:
            normalized=old_review.group(dict(row,protocol=row.get('source_protocols')),rr)
            # Preserve all original nonempty fields in the source copy; the
            # harmonized report gets canonical task columns and explicit changes.
            for k,v in normalized.items():
                if k in ('dataset','method','dataset_name','status','group'):continue
                if r.get(k) not in ('',None) and str(r[k])!=str(v):
                    field_changes.append(dict(dataset=key[0],method=key[1],field=k,old_value=r[k],new_value=v,reason='standardized saved-output schema; immutable source retained'))
                r[k]=v
        ck,missing=contract(row,rr);gid=r['dataset']+'-'+audit.digest(ck)[:14]
        r.update(current_condition_key=ck,current_comparison_group=gid,current_conditions_unresolved=missing,
            coded_bits=ck['encoded_bits'],current_detector_access=ck['access'],
            current_full_joint_scenarios=joint_scenarios(rr,'full'),current_affected_joint_scenarios=joint_scenarios(rr,'affected'),
            current_application_status='no registered actual-use tolerance; optional conditions only',
            task_quality_status=row.get('task_quality_status') or images.previous.QUALITY[r['dataset']]['task_quality_status'],
            baseline_limitations=row.get('baseline_limitations') or images.previous.QUALITY[r['dataset']]['limitations'],
            source_index='reports/rp1_image_payload_v4/current_formal_index.csv')
        conditions.append(dict(dataset=key[0],method=key[1],group=gid,conditions=ck,
            input_rows=rr[0]['support_samples'],full_scored=rr[0]['full_scored_samples'],affected_scored=rr[0]['affected_scored_samples'],
            side_bytes=[x['side_bytes'] for x in rr],detection_pass=sum(x['detection_pass'] is True for x in rr),
            complete_message=sum(x['full_message_recovered'] is True for x in rr) if rr[0]['information_bits'] else None,
            comparison_note='same registered conditions only; coded/access differences retained; no global ranking'))
        peers[gid].append(key[1]);main.append(r)
    for r in main:
        if 'current_comparison_group' in r:
            p=sorted(peers[r['current_comparison_group']]);r.update(current_same_condition_methods=p,current_peer_count=len(p),
                current_comparison_status='same_registered_conditions' if len(p)>1 else 'separate_registered_conditions')
    assert len(main)==819 and len(grouped)==590
    csvwrite(REPORT/'use_impact_main_table.csv',main)
    csvwrite(REPORT/'direct_use_impact.csv',[r for r in main if r['group']!='zero_watermark'])
    csvwrite(REPORT/'zero_use_impact.csv',[r for r in main if r['group']=='zero_watermark'])
    csvwrite(REPORT/'comparison_conditions.csv',conditions);csvwrite(REPORT/'schema_mapping_changes.csv',field_changes)
    compact=[];summaries=[]
    for did in u.NAMES:
        for r in main:
            if r['dataset']!=did:continue
            compact.append({k:r.get(k) for k in ['dataset','dataset_name','method','group','status','information_bits','coded_bits','current_detector_access',
                'support_samples','detection_pass','full_message_recovered','field_check_pass','budget_check_pass','primary_metric',
                'affected_watermark_primary_degradation','affected_watermark_output_change','watermark_nrmse','side_bytes','pipeline_seconds',
                'current_affected_joint_scenarios','current_comparison_group','current_peer_count','task_quality_status','baseline_limitations','records']})
        rr=[r for r in main if r['dataset']==did and (did,r['method']) in grouped]
        summaries.append(dict(dataset=did,name=u.NAMES[did],evaluated_direct=len(rr),incompatible_direct=34-len(rr),
            detected_all3=sum(int(r['detection_pass'])==3 for r in rr),
            watermark_and_protocol_all3=sum(r['current_affected_joint_scenarios']['passes']['watermark_and_protocol']==3 for r in rr),
            joint_exact_task_all3=sum(r['current_affected_joint_scenarios']['passes']['watermark_protocol_and_exact_task_scenario']==3 for r in rr),
            scope='descriptive counts across registered conditions, not rankings',new_task_runs=0))
    csvwrite(REPORT/'applicability_main_table.csv',compact);csvwrite(REPORT/'dataset_summary.csv',summaries)
    flat=[]
    for r in records:
        for scope,s in r['scopes'].items():
            flat.append(dict(dataset=r['dataset'],method=r['method'],repeat=r['repeat'],scope=scope,
                scored_samples=s['scored_records'],primary=s['primary_metric'],metrics=s['metrics'],
                changes=s['paired_changes'],scenario_conditions=s['scenario_conditions'],sensitivity=s['sensitivity'],record=r['record']))
    csvwrite(REPORT/'repeat_scope_details.csv',flat)
    # Additive source index retains every old field exactly, with links to new evidence.
    indexed=[]
    for row in source:
        r=dict(row,unified_use_table='reports/rp1_comparison_conditions_v1/use_impact_main_table.csv',
            current_applicability_table='reports/rp1_comparison_conditions_v1/applicability_main_table.csv')
        if row['method'] in batch.SCALE_METHODS and row['dataset']=='D24':r['size_contrast_report']='reports/rp1_comparison_conditions_v1/report.md'
        if row['method'] in batch.MESSAGE_METHODS and row['dataset']=='D15':r['message_contrast_report']='reports/rp1_comparison_conditions_v1/report.md'
        indexed.append(r)
    csvwrite(REPORT/'current_formal_index.csv',indexed)
    for a,b in zip(source,csvread(REPORT/'current_formal_index.csv')):
        for k,v in a.items():assert b[k]==v
    write(OUT/'summary.json',dict(methods=39,direct_methods=34,zero_methods=5,datasets=21,main_rows=819,direct_rows=714,
        evaluated_direct=590,incompatible_direct=124,zero_rows=105,zero_evaluated=98,zero_degenerate=7,
        validation_records=1770,scoring_views=len(flat),reused_normalized_records=1266,newly_normalized_records=504,
        same_condition_groups=len(peers),old_source_fields_preserved=True,new_model_runs=0,new_embeddings=0,
        schema_mapping_changes=len(field_changes)))
    print('UNIFIED_PUBLISHED819/1770/3540',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','compute','verify','publish']);args=p.parse_args();globals()[args.action]()
