"""Recompute results, merge coverage by method identity, and write evidence tables."""
from pathlib import Path
from collections import Counter
import csv,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as run
from scripts.rp1 import covertype_capacity_v1 as capacity
from watermark.benchmark import li2005_numeric_v1 as li
from scripts.rp1.covertype_expansion_v1_execute import normalize
read,sha,write=run.read,run.sha,run.write

def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(normalize(run.previous.clean(v)),ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple,set,np.ndarray)) else v for k,v in r.items()})

def csvread(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def records(did,name):
    return [read(run.OUT/'execution'/did/name/'validation'/f'r{i}'/'record.json') for i in range(3)]

def grouped(did,name):
    rs=records(did,name);base_name='Shehab' if name==capacity.NAME else name
    changes=[r['task']['support_class_flips'] for r in rs]
    return dict(dataset=did,dataset_name=run.data(did)[1]['name'],method=base_name,configuration=name,
        status='complete',validation_repeats=3,detection_pass=sum(r['validation']['detection_checks_pass'] for r in rs),
        payload_recovered=sum(bool(r['positive'].get('payload_match')) for r in rs) if rs[0]['information_bits'] else None,
        recipient_identified=sum(bool(r.get('recipient_identified')) for r in rs) if name==li.NAME else None,
        paper_exact_fingerprint_pass=sum(bool(r['positive'].get('payload_match') and not r['unmarked'].get('payload_match') and not r['other_data'].get('payload_match') and run.upper_binomial(sum(t['score']==1 for t in r['null_trials']),len(r['null_trials']))<=.05) for r in rs) if name==li.NAME else None,
        paper_exact_null_false_counts=[sum(t['score']==1 for t in r['null_trials']) for r in rs] if name==li.NAME else None,
        precision2_presence_separated=sum(bool(r['precision2']['positive_accepted'] and not r['precision2']['processed_unmarked_accepted']) for r in rs),
        precision2_payload_recovered=sum(bool(r['precision2']['positive'].get('payload_match')) for r in rs) if rs[0]['information_bits'] else None,
        information_bits=rs[0]['information_bits'],original_required=rs[0]['capability'].get('original_access',False),
        secret_key=rs[0]['capability'].get('secret_key',True),support_samples=rs[0]['support_samples'],
        comparison_group='capacity2048-separate-support' if name==capacity.NAME else 'shared512-per-dataset',
        side_bytes=[r['side_bytes'] for r in rs],watermark_normalized_rmse=[r['watermark_normalized_rmse'] for r in rs],
        max_tick_change=[r['max_tick_change'] for r in rs],changed_cells=[r['changed_cells'] for r in rs],
        field_constraints_pass=sum(r['field_constraints_pass'] for r in rs),budget_pass=sum(r['budget_pass'] for r in rs),
        task_metrics=[r['task']['metrics'] for r in rs],support_task_metrics=[r['task']['support_metrics'] for r in rs],
        support_class_flips=changes,support_prediction_change_rmse=[r['task']['support_prediction_change_rmse'] for r in rs],
        embed_seconds=[r['embed_seconds'] for r in rs],detection_three_inputs_seconds=[r['detection_three_inputs_seconds'] for r in rs],
        task_seconds=[r['task']['seconds'] for r in rs],capability=rs[0]['capability'],
        protocol='covertype-classic-v1',protocol_path=str((run.CFG/'protocol.json').relative_to(ROOT)),
        records_paths=[str((run.OUT/'execution'/did/name/'validation'/f'r{i}'/'record.json').relative_to(ROOT)) for i in range(3)],
        current_applicability='分开查看检测、完整消息和任务变化；没有通用科学可用性阈值')

def check_record(path,rec):
    assert rec['protocol_sha256']==sha(run.CFG/'protocol.json')
    for f,h in rec['artifacts'].items():assert sha(path.parent/f)==h,(path,f)
    if rec.get('execution_addendum_sha256'):assert rec['execution_addendum_sha256']==sha(run.CFG/'serialization_addendum.json')
    if rec.get('capacity_profile_sha256'):assert rec['capacity_profile_sha256']==sha(run.CFG/'capacity2048.json')
    if rec.get('li2005_protocol_sha256'):assert rec['li2005_protocol_sha256']==sha(run.CFG/'li2005.json')

def verify():
    run.check_frozen()
    cfg=read(run.CFG/'li2005.json')
    for p,h in cfg['frozen_files'].items():assert sha(ROOT/p)==h
    cap=read(run.CFG/'capacity2048.json');assert sha(ROOT/cap['code_file'])==cap['code_sha256']
    add=read(run.CFG/'serialization_addendum.json');assert sha(ROOT/add['file'])==add['sha256']
    for p,h in cap['controls'].items():assert sha(ROOT/p)==h
    base_context=run.context;base_control=run.control
    count=0;detectors=0;tasks=0;zero_checks=0
    for p in sorted((run.OUT/'execution').rglob('record.json')):
        r=read(p);check_record(p,r);count+=1
        if r['phase']!='validation':continue
        did,name,phase=r['dataset'],r['method'],r['phase'];is_capacity=name==capacity.NAME
        run.context=capacity.context if is_capacity else base_context
        run.control=capacity.control if is_capacity else base_control
        c=run.context(did,phase);rep=c['rep'];saved=dict(np.load(p.parent/'candidate.npz',allow_pickle=False))
        np.testing.assert_array_equal(saved['indices'],c['idx']);candidate=saved['values'];y=rep.encode(candidate)
        assert candidate.shape==c['x'].shape
        assert np.all(c['a']['split'][saved['indices']]==run.PHASES[phase])
        budget=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10))
        assert np.all(abs(y-c['x'])<=budget+1e-9)
        assert (candidate>=c['lo']).all() and (candidate<=c['hi']).all()
        assert not c['ints'] or np.array_equal(candidate[:,c['ints']],np.rint(candidate[:,c['ints']]))
        if name==li.NAME:method=li.Li2005(c['ids'])
        else:method=run.instance('Shehab' if is_capacity else name,did,phase)
        key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex']);side=read(p.parent/'side.json')
        for field,x in [('positive',y),('unmarked',c['x']),('other_data',rep.encode(c['a']['values'][c['neg']]))]:
            current=run.detect(method,c['x'],x,side,key,payload)
            assert np.isclose(current['score'],r[field]['score'],atol=1e-12),p
            if 'bits' in current:assert current['bits']==r[field]['bits']
            detectors+=1
        task,pred=run.task_result(did,phase,candidate)
        saved_pred=np.load(p.parent/'task_prediction.npz',allow_pickle=False)['prediction']
        np.testing.assert_allclose(pred,saved_pred,rtol=1e-12,atol=1e-12)
        assert task['metrics']==r['task']['metrics']
        tasks+=1
        pr=run.precision2(c,y);arrays=run.control(did,phase)[1];px=rep.encode(arrays['processed_clean'])
        for field,x in [('positive',pr),('processed_unmarked',px)]:
            current=run.detect(method,px,x,side,key,payload)
            assert np.isclose(current['score'],r['precision2'][field]['score'],atol=1e-12)
            detectors+=1
        cal=[read(run.OUT/'execution'/did/name/'calibration'/f'r{i}'/'record.json') for i in range(3)]
        threshold=float(np.nextafter(max(v for rr in cal for v in [rr['unmarked']['score'],rr['other_data']['score']]+[n['score'] for n in rr['null_trials']]),np.inf))
        assert threshold==r['validation']['threshold']==r['precision2']['threshold']
        assert r['validation']['positive_accepted']==(r['positive']['score']>=threshold)
    run.context=base_context;run.control=base_control
    for p in (run.OUT/'zero').rglob('record.json'):
        r=read(p);check_record(p,r)
        if r['phase']!='validation':continue
        c=run.context(r['dataset'],r['phase']);cert=read(p.parent/'certificate.json');key=bytes.fromhex(r['key_hex']);payload=np.array(r['payload_bits'],np.uint8)
        for label,x in [('same_data',c['raw']),('different_values_same_ids',c['a']['values'][c['neg']])]:
            cur=run.zero_verify(r['method'],x,c['ids'],key,cert,cert['certificate_sha256'],c['names'],payload)
            recorded=next(o for o in r['outcomes'] if o['case']==label)
            assert cur['accepted']==recorded['accepted'] and np.isclose(cur['score'],recorded['score'])
            zero_checks+=1
        assert zhash(c)==r['data_hash'] and r['modified_cells']==0
    result=dict(passed=True,direct_records_hashed=count,validation_records=tasks,detector_recomputations=detectors,
                task_replays=tasks,zero_self_and_different_data_recomputations=zero_checks,
                source_and_code_freeze_verified=True,protected_fields='full prepared input hash unchanged; publications contain only ten mutable CoverType fields and row indices',
                review_code_sha256=sha(Path(__file__)))
    write(run.OUT/'verification.json',result);return result

def zhash(c):return run.z1.content_hash(c['raw'],c['ids'])

def tables():
    panel=[(d,n) for d,n in run.PANEL if n not in ['Shehab',run.classic.LI]]+[('D24',capacity.NAME)]+[(d,li.NAME) for d in ['D24','D08','D17']]
    new=[grouped(*p) for p in panel];csvwrite(run.REPORT/'grouped_main_table.csv',new)
    diagnostic=[grouped(*p) for p in run.DIAGNOSTIC]+[grouped(d,run.classic.LI) for d in ['D24','D08','D17']]
    csvwrite(run.REPORT/'component_diagnostics.csv',diagnostic)
    raw=[]
    for did,name in panel+run.DIAGNOSTIC:
        for r in records(did,name):
            raw.append(dict(dataset=did,method=name,repeat=r['repeat'],information_bits=r['information_bits'],support_samples=r['support_samples'],
                validation=r['validation'],positive=r['positive'],unmarked=r['unmarked'],other_data=r['other_data'],task=r['task'],precision2=r['precision2']))
    csvwrite(run.REPORT/'validation_details.csv',raw)
    previous=csvread(ROOT/'reports/rp1_evidence_completion_v10/main_table.csv')
    ids=sorted({r['dataset'] for r in previous}|{'D24'})
    current=previous+new
    for n,why in run.INCOMPATIBLE.items():
        current.append(dict(dataset='D24',dataset_name='UCI Forest CoverType',method=n,status='incompatible',reason=why,protocol='covertype-classic-v1'))
    for d in ids:
        if d not in ['D24','D08','D17']:
            current.append(dict(dataset=d,dataset_name=read(run.directory(d)/'metadata.json').get('name',d),method=li.NAME,status='not_evaluated',reason='new adapter has only three evaluated datasets; not classified as incompatible',protocol='covertype-classic-v1'))
    assert len(current)==26*21 and len({(r['dataset'],r['method']) for r in current})==len(current)
    csvwrite(run.REPORT/'current_main_table.csv',current)
    matrix=[]
    for method in sorted(set(r['method'] for r in current)):
        row={'method':method};entries=[r for r in current if r['method']==method]
        row.update({r['dataset']:r['status'] for r in entries});row.update(Counter(r['status'] for r in entries));matrix.append(row)
    csvwrite(ROOT/'docs/RP1_Method_Dataset_Coverage_Current.csv',matrix)
    zrows=[]
    for did,name in run.ZERO_PANEL+[(d,'CanonicalHash') for d in ['D24','D08','D17']]:
        rs=[read(run.OUT/'zero'/did/name/'validation'/f'r{i}'/'record.json') for i in range(3)]
        def accepted(case):return sum(bool(o['accepted']) for r in rs for o in r['outcomes'] if o['case']==case)
        zrows.append(dict(dataset=did,method=name,group='reference' if name=='CanonicalHash' else 'source_verification_basic_only' if name==run.z2.CX else 'fragile_integrity',
            support_rows=rs[0]['records'],validation_repeats=3,self_accepted=accepted('same_data'),different_content_accepted=accepted('different_values_same_ids'),
            one_cell_change_missed=accepted('one_cell_change'),collision_missed=accepted('feature_collision_diagnostic'),
            wrong_key_accepted=accepted('wrong_key'),wrong_key_trials=27,wrong_key_applicable=name!='CanonicalHash',certificate_tamper_accepted=accepted('certificate_tampering'),
            calibrated_positive_pass=sum(bool(r.get('calibrated_positive_accepted')) for r in rs) if name==run.z2.CX else None,
            threshold=[r.get('calibrated_threshold') for r in rs],modified_cells=0,embedded_bits=0,external_message_bits=rs[0]['external_message_bits'],
            certificate_bytes=[r['certificate_bytes'] for r in rs],registration_seconds=[r['registration_seconds'] for r in rs],verification_seconds=[r['self_verification_seconds'] for r in rs],
            task='original input unchanged; shared task result reused',robustness='not run in this batch',
            records_paths=[str((run.OUT/'zero'/did/name/'validation'/f'r{i}'/'record.json').relative_to(ROOT)) for i in range(3)]))
    csvwrite(run.REPORT/'zero_grouped_main_table.csv',zrows)
    oldzero=csvread(ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv')
    mapping={(r['dataset'],r['method']):r for r in oldzero}
    znew={(d,n) for d,n in run.ZERO_PANEL};allzero=run.ZERO_OLD+[run.classic.BC,run.classic.DCT]
    coverage=[]
    for d in ids:
        for n in allzero:
            row=mapping.get((d,n),dict(dataset=d,method=n,status='not_evaluated',group='source_verification_basic_only' if n==run.z2.CX else 'fragile_integrity'))
            if (d,n) in znew:row=dict(dataset=d,method=n,status='evaluated_including_failures',group='source_verification_basic_only' if n==run.z2.CX else 'fragile_integrity',support_profiles=[512],note='basic verification and integrity diagnostics only; no added robustness sweep',report=str((run.REPORT/'report.md').relative_to(ROOT)))
            coverage.append(row)
    csvwrite(ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv',coverage)
    statuses=Counter(r['status'] for r in current)
    summary=dict(data_sources=21,direct_methods=26,zero_methods=5,registered_direct_pairs=len(current),direct_status_counts=dict(statuses),
        new_direct_pairs=len(new),new_direct_validation_records=len(new)*3,component_and_prior_core_pairs=len(diagnostic),
        new_zero_pairs=len(run.ZERO_PANEL),zero_pairs_total=sum(r['status']!='not_evaluated' for r in coverage),
        zero_registered_pairs=len(coverage),zero_data_sources=len({r['dataset'] for r in coverage if r['status']!='not_evaluated'}),
        direct_records_total_this_batch=len(list((run.OUT/'execution').rglob('record.json'))),
        zero_registration_records_this_batch=len(list((run.OUT/'zero').rglob('record.json'))),
        historical_direct_validation_records=1149,current_basic_direct_validation_records=1149+len(new)*3,
        scope='Li2005 replaces the Li2003 T-core proxy in current counts; Li-M is a component profile; CanonicalHash is a control')
    write(run.OUT/'summary.json',summary);return new,zrows,summary

if __name__=='__main__':
    print(verify(),flush=True)
    _,_,summary=tables();print(summary,flush=True)
