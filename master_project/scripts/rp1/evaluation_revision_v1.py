"""Read-only reuse of saved watermarks: registries, science metrics and ML precheck.

No embedding, detector invocation, model fitting or model inference is imported.
Run with .venv/bin/python; all new outputs stay in this batch's directories.
"""
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/rp1_evaluation_revision_v1'
OUT = ROOT / 'results/rp1_evaluation_revision_v1'
CFG = ROOT / 'configs/rp1/evaluation_revision_v1/protocol.json'
INDEX = ROOT / 'reports/rp1_comparison_conditions_v1/use_impact_main_table.csv'
QUALITY = ROOT / 'reports/rp1_task_quality_audit_v1/task_baseline_quality.csv'
SOURCES = {}


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def evidence(p):
    p = Path(p)
    SOURCES.setdefault(rel(p), sha(p))
    return rel(p)


def read(p):
    p = Path(p); evidence(p)
    return json.loads(p.read_text())


def parse(s, default=None):
    if s in ('', None):
        return default
    try:
        return json.loads(s) if isinstance(s, str) else s
    except (TypeError, ValueError):
        return s


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def js(x):
    return json.dumps(clean(x), ensure_ascii=False, sort_keys=True, allow_nan=False)


def write(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(x), ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def rows(p):
    evidence(p)
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csvwrite(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in data for k in r))
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in data:
            w.writerow({k: js(v) if isinstance(v, (list, dict, tuple, np.ndarray)) else clean(v) for k, v in r.items()})


@lru_cache(None)
def quality():
    return {r['dataset']: r for r in rows(QUALITY)}


@lru_cache(None)
def directory(did):
    return (ROOT / quality()[did]['metadata']).parent


def npload(p, record=None):
    p = Path(p)
    if record:
        expected = record.get('artifacts', {}).get(rel(p), record.get('artifacts', {}).get(p.name))
        if expected:
            assert sha(p) == expected, p
    evidence(p)
    with np.load(p, allow_pickle=False) as a:
        return dict(a)


@lru_cache(None)
def control(p):
    p = Path(p); r = read(p)
    ap = p.parent / ('arrays.npz' if (p.parent/'arrays.npz').exists() else 'controls.npz')
    a = npload(ap)
    expected = r.get('arrays_sha256', r.get('controls_sha256'))
    assert not expected or sha(ap) == expected, p
    return r, a


def triples(row):
    ps = parse(row['records'], [])
    ns = parse(row['normalized_records'], [])
    assert len(ps) == len(ns) == 3, (row['dataset'], row['method'])
    for p, n in zip(ps, ns):
        r = read(ROOT/p); norm = read(ROOT/n)
        assert norm['record'] == p and norm['record_sha256'] == sha(ROOT/p)
        yield p, r, norm


DOMAINS = dict(zip(
    ['D01','D03','D04','D07','D08','D09','D10','D11','D12','D13','D14','D15','D16','D17','D18','D19','D20','D21','D22','D23','D24'],
    ['金融','交通需求','海洋','流体仿真','化学品质','家庭用电','空气质量','电子商务','航天传感','材料工程','人体活动','工业设备','建筑能耗','材料物性','气象','水文','心电','基因表达','化学传感','高能物理','生态林业']))
USES = dict(zip(DOMAINS,
    ['客户违约分类','租借量回归','MHW事件与DHW累计量','固定POD空间重建','葡萄酒质量回归','下一小时用电预测','下一小时PM2.5预测','购买行为分类','状态分类','抗压强度回归','活动分类','冷却器状态分类','下一10分钟能耗预测','临界温度回归','下一6小时温度预测','下一日流量预测','五类诊断标签多标签分类','癌症类型分类','气体种类分类','粒子事件分类','植被类型分类']))


def registry():
    source = rows(INDEX)
    conditions = {(r['dataset'], r['method']): parse(r['conditions']) for r in rows(ROOT/'reports/rp1_comparison_conditions_v1/comparison_conditions.csv')}
    records, combinations, representations = [], [], {}
    bymethod = defaultdict(list)
    for row in source:
        did, name = row['dataset'], row['method']
        base = dict(dataset=did, dataset_name=row['dataset_name'], method=name, group=row['group'], status=row['status'],
                    source_protocol=row['source_protocol'], comparison_group=row.get('current_comparison_group', ''),
                    information_bits=row['information_bits'], side_bytes=row['side_bytes'], original_required=row['original_required'],
                    detection_pass=row['detection_pass'], field_pass=row['field_check_pass'], budget_pass=row['budget_check_pass'],
                    full_message=row['full_message_recovered'], records=parse(row['records'], []), reason=row['reason'])
        if row['group'] == 'zero_watermark' or not row['normalized_records']:
            base['parameter_status'] = 'zero_registration_separate' if row['group']=='zero_watermark' else 'incompatible_no_execution'
            base['parameters'] = parse(row.get('parameters'), {})
            combinations.append(base); bymethod[name].append(base); continue
        cond = conditions[(did, name)]
        params, reps = [], []
        for p, r, norm in triples(row):
            cr = read(ROOT/norm['control_record'])
            if 'representation' not in cr:
                # Existing D24 Shehab capacity control stores task arrays only;
                # its representation is the same registered D24 control.
                assert did=='D24' and name=='Shehab' and 'capacity_controls' in norm['control_record']
                rep_source='results/rp1_covertype_expansion_v1/controls/D24/validation/record.json'
                cr=read(ROOT/rep_source)
            else:
                rep_source=norm['control_record']
            rep = cr['representation']; rh = hashlib.sha256(js(rep).encode()).hexdigest()
            representations.setdefault(rh, dict(representation=rep, source_control=rep_source))
            param = r.get('method_parameters', r.get('parameters', {})); params.append(param); reps.append(rh)
            positive = r.get('positive', {}); det = norm['detection']
            code = positive.get('coded_bits')
            code_count = len(code) if isinstance(code, list) else param.get('coded_bits', r.get('coded_bits'))
            records.append(dict(dataset=did, method=name, repeat=r['repeat'], record=p,
                parameters=param, representation_id=rh, common_budget_ticks=cond['budget'], information_bits=r.get('information_bits'),
                encoded_bits_observed=code_count, code_length_status='recorded' if code_count is not None else 'not_recorded',
                positive_score=positive.get('score'), message_ber=positive.get('message_ber'), erased_bits=positive.get('erased_bits'),
                payload_match=positive.get('payload_match'), full_message_recovered=norm['full_message_recovered'],
                threshold=det.get('threshold'), detection_pass=norm['detection_pass'], false_families=det.get('false_families'),
                negative_families=det.get('families'), conditional_upper95=det.get('conditional_rate_upper'),
                field_pass=norm['declared_field_check'], budget_pass=norm['declared_embedding_budget_check'],
                support_samples=norm['support_samples'], full_scored_samples=norm['full_scored_samples'],
                primary_delta=norm['scopes']['full']['watermark_primary_degradation'],
                watermark_nrmse=norm['watermark_nrmse'], side_bytes=norm['side_bytes']))
        assert len(set(reps)) == 1
        q = np.asarray(rep['quantum']); b = np.asarray(cond['budget'])
        base.update(parameter_status='from_three_saved_validation_records', parameters=params[0] if all(v==params[0] for v in params) else params,
                    parameters_constant_across_repeats=all(v==params[0] for v in params), representation_id=reps[0],
                    quantum_min=float(q.min()), quantum_max=float(q.max()), budget_ticks=b.tolist(),
                    physical_budget_min=float((q*b).min()), physical_budget_max=float((q*b).max()),
                    frozen_fields=int((b==0).sum()), support_samples=row['support_samples'],
                    full_scored=row['full_scored_samples'], affected_scored=row['affected_scored_samples'],
                    condition=cond, parameter_selection='registered defaults / training-derived scales; no claim of per-dataset optimal tuning')
        combinations.append(base); bymethod[name].append(base)
    assert len(source)==819 and len(records)==1770
    csvwrite(REPORT/'parameter_registry.csv', combinations)
    csvwrite(REPORT/'validation_details.csv', records)
    write(REPORT/'representations.json', representations)
    method_rows=[]
    scope = read(ROOT/'configs/rp1/numerical_scope_v9/method_scope.json')
    bibliog = {r['method']: r for r in scope['methods']}
    for name, arr in sorted(bymethod.items()):
        params = {js(r.get('parameters', {})) for r in arr if r['status'] != 'incompatible'}
        b = bibliog.get(name, {})
        method_rows.append(dict(method=name, group=arr[0]['group'], datasets=len(arr),
            evaluated=sum(bool(r['records']) for r in arr), parameter_profiles=[parse(p) for p in sorted(params)],
            original_paper=b.get('paper_title', ''), source=b.get('primary_source', ''),
            original_dataset_audit='see original_dataset_crosswalk.csv; not inferred from current dataset names'))
    csvwrite(REPORT/'method_parameter_summary.csv', method_rows)
    task_rows=[]
    for did, q in quality().items():
        rs=[r for r in source if r['dataset']==did and r['group']!='zero_watermark' and r['normalized_records']]
        metrics=set()
        for r in rs:
            native=parse(r['native_task_metrics'], [])
            if native: metrics.update(native[0].get('raw', {}).keys())
        scientific={'D04':'MHW事件、DHW及热应激等级','D07':'POD重建；本批补速度场派生量','D18':'面积加权误差、时空增量','D19':'逐流域NSE；本批补流量统计与状态','D20':'波形、时间差分和导联关系'}.get(did, '未登记独立领域量评价；现有任务见用途列')
        task_rows.append(dict(dataset=did, name=q['dataset_name'], domain=DOMAINS[did], use=USES[did],
            task_type=q['task_kind'], evaluation_mode='deterministic_scientific' if did=='D04' else 'fixed_model_inference',
            primary_metric=q['primary_metric'], native_metric_names=sorted(metrics), original_primary=q['original_primary'],
            original_baseline_metrics=parse(q['raw_metrics']), simple_references=parse(q['simple_references']),
            scientific_evaluation=scientific, scientific_vs_ml='overlap_allowed; domain and algorithm are separate axes',
            quality_status=q['task_quality_status'], limitations=q['limitations'],
            supplemental_model=('Shuttle macroF1 0.325503->0.940873; Gas0.450576->0.453773, class5 still zero recall; see supplemental report' if did in ['D12','D22'] else 'none required by this batch'),
            independent_evidence=('existing independent-input report' if did in ['D07','D18','D23'] else 'not transferred from other datasets'),
            training_evidence=('existing paired training-use report' if did in ['D19','D23','D24'] else 'not evaluated in training-use batch'),
            evaluated_direct_methods=len(rs), definition=q['task_definition'], source_metadata=q['metadata'],
            application_tolerance='not supplied; changes and conditional scenarios only'))
    csvwrite(REPORT/'dataset_task_metric_registry.csv', task_rows)
    failures=[]
    for r in source:
        if r['group']=='zero_watermark': continue
        flags=[]
        if r['status']=='incompatible': flags=['structure_incompatible']
        else:
            for field, label in [('detection_pass','detection_not_all3'),('field_check_pass','field_not_all3'),('budget_check_pass','budget_not_all3')]:
                if float(r[field] or 0)<3: flags.append(label)
            if float(r['information_bits'] or 0)>0 and float(r['full_message_recovered'] or 0)<3:
                flags.append('message_not_fully_recovered_all3')
        if flags:
            failures.append(dict(dataset=r['dataset'],method=r['method'],outcomes=flags,reason=r['reason'],
                detection_pass=r['detection_pass'],full_message=r['full_message_recovered'],
                not_causal_attribution='observed stage outcomes; causal explanation only where separately verified',records=parse(r['records'],[])))
    csvwrite(REPORT/'failure_outcomes.csv', failures)
    write(OUT/'registry_receipt.json', dict(combinations=len(source), direct_validation_records=len(records), datasets=len(task_rows),
        methods=len(method_rows), representation_profiles=len(representations), failure_rows=len(failures),sources=SOURCES))
    print('REGISTRY',len(source),len(records),len(task_rows),len(method_rows),flush=True)


def pde_quantities(x):
    n = len(x)
    a = np.asarray(x, float).reshape(n,64,64,8,2)
    # Distances are original source grid indices, not SI metres.
    du_dx=(a[:,2:,1:-1,:,0]-a[:,:-2,1:-1,:,0])/16.
    dv_dy=(a[:,1:-1,2:,:,1]-a[:,1:-1,:-2,:,1])/16.
    dv_dx=(a[:,2:,1:-1,:,1]-a[:,:-2,1:-1,:,1])/16.
    du_dy=(a[:,1:-1,2:,:,0]-a[:,1:-1,:-2,:,0])/16.
    sq=(a*a).sum(-1)
    return dict(speed=np.sqrt(sq), velocity_energy_proxy=.5*sq,
                divergence=du_dx+dv_dy, vorticity=dv_dx-du_dy,
                frame_mean_energy_proxy=(.5*sq).mean((1,2)))


def comparison(a,b):
    d=np.asarray(b,float)-np.asarray(a,float)
    return dict(rmse=float(np.sqrt(np.mean(d*d))),mae=float(np.mean(abs(d))),
        p95_abs=float(np.quantile(abs(d),.95)),max_abs=float(abs(d).max()),
        mean_signed=float(d.mean()),reference_rms=float(np.sqrt(np.mean(np.asarray(a,float)**2))),
        reference_mean=float(np.mean(a)),candidate_mean=float(np.mean(b)),count=int(d.size))


def flow_quantities(x, basins, references):
    q=np.asarray(x,float)[...,-1]
    high=np.asarray([references[str(b)]['high'] for b in basins])[:,None]
    low=np.asarray([references[str(b)]['low'] for b in basins])[:,None]
    return dict(q_mean=q.mean(1),Q5=np.quantile(q,.05,axis=1),Q50=np.quantile(q,.5,axis=1),
        Q95=np.quantile(q,.95,axis=1),runoff_depth32_mm=q.sum(1),q_peak=q.max(1),
        high_flow_days=q>high,low_flow_days=q<low,zero_flow_days=q==0,
        high_flow_fraction=(q>high).mean(1),low_flow_fraction=(q<low).mean(1),zero_flow_fraction=(q==0).mean(1))


def scientific():
    protocol=read(CFG); source=rows(INDEX); all_metrics=[]; basin_rows=[]; details=[]; receipt_counts=Counter()
    # A completed compatible subset can be extended without rescoring it.
    prior=OUT/'scientific_receipt.json'
    if prior.exists():
        previous=read(prior)
        assert previous['protocol_sha256']==sha(CFG)
        for p,h in previous['sources'].items():
            assert sha(ROOT/p)==h,p
        SOURCES.update(previous['sources'])
        all_metrics=rows(REPORT/'scientific_metrics.csv')
        basin_rows=rows(REPORT/'camels_basin_metrics.csv')
        details=read(OUT/'scientific_artifacts.json')
        receipt_counts.update(r['dataset'] for r in details)
    reused_count=len(details)
    completed={r['record'] for r in details}
    for did in protocol['scientific_datasets']:
        a=npload(directory(did)/'prepared.npz'); meta=read(directory(did)/'metadata.json')
        valid=np.flatnonzero((a['split']==3)&a['eligible']); raw=a['values'][valid]
        if did=='D07':
            assert raw.shape==(4,4096,8,2)
            assert np.array_equal(a['grid_x'],np.arange(0,512,8)) and np.array_equal(a['grid_y'],np.arange(0,512,8))
            assert np.all(np.diff(a['time'],axis=1)>0)
        else:
            assert str(a['field_names'][-1])==protocol['CAMELS']['flow_field']
            train=(a['split']==0)&a['eligible']; references={}
            for basin in np.unique(a['basin_id'][train]):
                v=a['values'][train&(a['basin_id']==basin),:,-1]
                references[str(basin)]=dict(high=9*float(np.median(v)),low=.2*float(v.mean()),
                    mean=float(v.mean()),median=float(np.median(v)),days=int(v.size),windows=len(v))
            write(OUT/'camels_training_references.json',references)
        pairs=[r for r in source if r['dataset']==did and r['group']!='zero_watermark' and r['normalized_records']]
        for row in pairs:
            for p,r,norm in triples(row):
                if p in completed:
                    continue
                cr,ca=control(ROOT/norm['control_record']);candidate=npload(ROOT/p.replace('record.json','candidate.npz'),r)
                idx=candidate['indices'];np.testing.assert_array_equal(idx,ca['indices'])
                loc=np.searchsorted(valid,idx);np.testing.assert_array_equal(valid[loc],idx)
                rep=raw.copy();wm=raw.copy();rep[loc]=ca['represented'];wm[loc]=candidate['values']
                assert np.isfinite(rep).all() and np.isfinite(wm).all()
                rep_diff=np.max(abs(wm[loc]-rep[loc]),axis=tuple(range(wm.ndim-1)))
                q=np.asarray(cr['representation']['quantum']); assert rep_diff.shape==q.shape
                shared=dict(dataset=did,method=row['method'],repeat=r['repeat'],record=p,
                    detection_pass=norm['detection_pass'],full_message=norm['full_message_recovered'],
                    field_pass=norm['declared_field_check'],budget_pass=norm['declared_embedding_budget_check'],
                    support_samples=len(idx),full_samples=len(valid),information_bits=norm['information_bits'],
                    comparison_group=row.get('current_comparison_group'),side_bytes=norm['side_bytes'])
                for scope,sel in [('full_validation',np.arange(len(valid))),('embedding_support',loc)]:
                    views={'raw':raw[sel],'represented':rep[sel],'watermarked':wm[sel]}
                    if did=='D07':
                        quantities={k:pde_quantities(v) for k,v in views.items()}
                    else:
                        basin=a['basin_id'][valid[sel]]
                        quantities={k:flow_quantities(v,basin,references) for k,v in views.items()}
                    for contrast,aa,bb in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]:
                        qa,qb=quantities[aa],quantities[bb]
                        for metric in qa:
                            cc=comparison(qa[metric],qb[metric])
                            if qa[metric].dtype==bool:
                                cc.update(changed=int(np.count_nonzero(qa[metric]!=qb[metric])),change_fraction=float(np.mean(qa[metric]!=qb[metric])))
                            if metric=='vorticity':
                                cc.update(changed=int(np.count_nonzero(np.sign(qa[metric])!=np.sign(qb[metric]))),
                                          change_fraction=float(np.mean(np.sign(qa[metric])!=np.sign(qb[metric]))))
                            all_metrics.append(dict(**shared,scope=scope,contrast=contrast,metric=metric,**cc))
                        if did=='D19':
                            for bid in np.unique(basin):
                                mask=basin==bid
                                flow_a=views[aa][mask,:,-1];flow_b=views[bb][mask,:,-1]
                                group=dict(**shared,scope=scope,contrast=contrast,basin=str(bid),windows=int(mask.sum()),days=int(mask.sum()*32))
                                for name,fn in [('mean',np.mean),('Q5',lambda x:np.quantile(x,.05)),('Q95',lambda x:np.quantile(x,.95))]:
                                    group[name+'_reference']=float(fn(flow_a));group[name+'_candidate']=float(fn(flow_b))
                                    group[name+'_delta']=group[name+'_candidate']-group[name+'_reference']
                                group['flow_rmse_change']=comparison(flow_a,flow_b)['rmse']
                                for flag in ['high_flow_days','low_flow_days','zero_flow_days']:
                                    group[flag+'_changed']=int(np.count_nonzero(qa[flag][mask]!=qb[flag][mask]))
                                basin_rows.append(group)
                details.append(dict(**shared,candidate_sha256=sha(ROOT/p.replace('record.json','candidate.npz')),
                    control_record=norm['control_record'],max_physical_change_by_field=rep_diff.tolist(),
                    full_task_watermark_delta=norm['scopes']['full']['watermark_primary_degradation']))
                receipt_counts[did]+=1
            print('SCIENCE',did,row['method'],receipt_counts[did],flush=True)
        control.cache_clear()
    csvwrite(REPORT/'scientific_metrics.csv',all_metrics);csvwrite(REPORT/'camels_basin_metrics.csv',basin_rows)
    write(OUT/'scientific_artifacts.json',details)
    csvwrite(REPORT/'scientific_artifacts.csv',details)
    write(OUT/'scientific_receipt.json',dict(counts=receipt_counts,artifacts=len(details),metric_rows=len(all_metrics),
        basin_rows=len(basin_rows),protocol_sha256=sha(CFG),implementation_sha256=sha(Path(__file__)),
        reused_metric_artifacts=reused_count,new_embeddings=0,new_models=0,new_inference=0,new_attacks=0,
        sources={k:v for k,v in SOURCES.items() if not k.startswith(('reports/rp1_evaluation_revision_v1/','results/rp1_evaluation_revision_v1/'))}))


def precheck():
    source=rows(INDEX);checks={};summaries=[];support_rows=[]
    for did in ['D15','D14','D21']:
        a=npload(directory(did)/'prepared.npz');m=read(directory(did)/'metadata.json');eligible=a['eligible']
        groups=a.get('configuration_group',a.get('subject_id',a.get('group_ids')))
        group_sets=[set(groups[(a['split']==s)&eligible].astype(str)) for s in range(4)]
        overlap={f'{i}-{j}':len(group_sets[i]&group_sets[j]) for i in range(4) for j in range(i+1,4)}
        for s,name in enumerate(['train','development','detection_calibration','validation']):
            where=(a['split']==s)&eligible;labels=a['target'][where];counts=dict(zip(*np.unique(labels,return_counts=True)))
            summaries.append(dict(dataset=did,phase=name,records=int(where.sum()),shape=list(a['values'][where].shape),
                class_counts=counts,unique_groups=len(group_sets[s]),normal=int((labels==100).sum()) if did=='D15' else None,
                anomaly=int((labels!=100).sum()) if did=='D15' else None,finite=bool(np.isfinite(a['values'][where]).all())))
        hashes=[hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in a['values']]
        hsets=[set(np.asarray(hashes)[(a['split']==s)&eligible]) for s in range(4)]
        exact_overlap={f'{i}-{j}':len(hsets[i]&hsets[j]) for i in range(4) for j in range(i+1,4)}
        checks[did]=dict(group_overlap=overlap,exact_numeric_record_overlap=exact_overlap,shape=list(a['values'].shape),
            existing_task=m.get('task',m.get('task_kind')),eligible_records=int(eligible.sum()),
            new_dataset_needed=False,task_training_executed=False)
        if did=='D15':
            zpath=ROOT/'data/raw/numerical_expansion_v1/hydraulic/source.zip';evidence(zpath)
            with zipfile.ZipFile(zpath) as z:
                member=next(n for n in z.namelist() if n.endswith('profile.txt'))
                original=np.loadtxt(io.BytesIO(z.read(member)))
            np.testing.assert_array_equal(original[a['cycle_index']-1],a['condition_profile'])
            np.testing.assert_array_equal(a['target'],a['condition_profile'][:,0])
            healthy=np.all(a['condition_profile'][:,:4]==np.array([100,100,0,130]),axis=1)&(a['condition_profile'][:,4]==0)
            checks[did].update(raw_labels_verified=True,all_components_healthy_counts={str(s):int((healthy&eligible&(a['split']==s)).sum()) for s in range(4)},
                target='cooler anomaly only; not all-component health',normal_only_training_available=True,
                limitation='only four1Hz temperature channels; held-out configurations, not independent test rigs')
            for row in source:
                if row['dataset']!=did or row['group']=='zero_watermark' or not row['normalized_records']:continue
                indices=[]
                for p in parse(row['records']):
                    rr=read(ROOT/p);candidate=npload(ROOT/p.replace('record.json','candidate.npz'),rr);indices.append(candidate['indices'])
                assert all(np.array_equal(indices[0],x) for x in indices)
                labels=a['target'][indices[0]]; normal=int((labels==100).sum());anomaly=int((labels!=100).sum())
                support_rows.append(dict(dataset=did,method=row['method'],support_records=len(labels),normal=normal,anomaly=anomaly,
                    full_validation_normal=int(((a['split']==3)&eligible&(a['target']==100)).sum()),
                    full_validation_anomaly=int(((a['split']==3)&eligible&(a['target']!=100)).sum()),
                    affected_scope_auc_defined=bool(normal and anomaly),
                    evaluation_policy='full validation AUROC/AP; affected score changes and recall; no affected FPR/AUROC if normal absent',
                    records=parse(row['records']),reembed_required=False))
        else:
            checks[did]['candidate_task']='clustering; train-only preprocessing and centroids, external labels for evaluation only'
            checks[did]['task_status']='data_prechecked_only; no cluster fitting, no adopted task claim'
    csvwrite(REPORT/'ml_precheck_splits.csv',summaries);csvwrite(REPORT/'hydraulic_anomaly_artifact_coverage.csv',support_rows)
    write(OUT/'ml_precheck.json',dict(datasets=checks,sources=SOURCES,source_protocol_sha256=sha(CFG)))
    print('PRECHECK',len(summaries),len(support_rows),checks['D15'],flush=True)


def verify():
    # Analytical checks target real errors: axis ordering, derivative spacing,
    # zero/threshold inequalities, nonlinear paired deltas and clean controls.
    x=np.zeros((1,64,64,8,2),float);xx=np.arange(64)*8;yy=np.arange(64)*8
    x[...,0]=2*xx[None,:,None,None]+3*yy[None,None,:,None]
    x[...,1]=5*xx[None,:,None,None]+7*yy[None,None,:,None]
    out=pde_quantities(x.reshape(1,4096,8,2))
    np.testing.assert_array_equal(out['divergence'],np.full((1,62,62,8),9.))
    np.testing.assert_array_equal(out['vorticity'],np.full((1,62,62,8),2.))
    flow=np.zeros((1,32,6));flow[0,:,-1]=np.arange(32)
    f=flow_quantities(flow,np.array(['b']),{'b':{'high':27.,'low':2.}})
    assert f['runoff_depth32_mm'][0]==496 and f['high_flow_days'].sum()==4 and f['low_flow_days'].sum()==2 and f['zero_flow_days'].sum()==1
    assert comparison(np.array([1.,3.]),np.array([2.,2.]))['rmse']==1.
    checks=read(OUT/'ml_precheck.json')
    assert all(not any(v['group_overlap'].values()) for v in checks['datasets'].values())
    rec=read(OUT/'scientific_receipt.json');assert rec['artifacts']==180 and rec['counts']=={'D07':90,'D19':90}
    changed=[]
    for receipt in ['registry_receipt.json','scientific_receipt.json','ml_precheck.json']:
        rr=read(OUT/receipt)
        for p,h in rr['sources'].items():
            if sha(ROOT/p)!=h:changed.append(p)
    assert not changed,changed
    # Independently recalculate selected real artifacts without metric helpers.
    details=read(OUT/'scientific_artifacts.json');table=rows(REPORT/'scientific_metrics.csv');recomputed=[]
    for did in ['D07','D19']:
        a=npload(directory(did)/'prepared.npz')
        for name in ['QIM','HGW','DCT2010-relational-adapted']:
            r=next(r for r in details if r['dataset']==did and r['method']==name and r['repeat']==0)
            ca=npload(ROOT/r['record'].replace('record.json','candidate.npz'));_,base=control(ROOT/r['control_record'])
            if did=='D07':
                b=base['represented'].astype(float).reshape(-1,64,64,8,2);v=ca['values'].astype(float).reshape(b.shape)
                db=(b[:,2:,1:-1,:,1]-b[:,:-2,1:-1,:,1]-b[:,1:-1,2:,:,0]+b[:,1:-1,:-2,:,0])/16
                dv=(v[:,2:,1:-1,:,1]-v[:,:-2,1:-1,:,1]-v[:,1:-1,2:,:,0]+v[:,1:-1,:-2,:,0])/16
                expected=float(np.linalg.norm((dv-db).ravel())/np.sqrt(dv.size));metric='vorticity'
            else:
                delta=ca['values'][:,:,-1].astype(float).sum(1)-base['represented'][:,:,-1].astype(float).sum(1)
                expected=float(np.linalg.norm(delta)/np.sqrt(len(delta)));metric='runoff_depth32_mm'
            got=next(t for t in table if t['dataset']==did and t['method']==name and t['repeat']=='0' and t['metric']==metric and t['contrast']=='watermark' and t['scope']=='embedding_support')
            np.testing.assert_allclose(float(got['rmse']),expected,rtol=1e-12,atol=1e-14)
            recomputed.append(dict(dataset=did,method=name,metric=metric,rmse=expected))
    write(OUT/'verification.json',dict(passed=True,analytical_checks=['affine_vector_field_derivatives','strict_flow_thresholds','runoff_depth','paired_rmse'],
        real_artifact_independent_formula_checks=recomputed,source_hashes_unchanged=True,metrics_sha256=sha(REPORT/'scientific_metrics.csv'),
        scope='all input hashes and counts; six real scalar cross-checks plus analytic tests, not a full independent implementation',
        new_embeddings=0,new_training=0,new_inference=0,new_attacks=0))
    print('VERIFIED',len(recomputed),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['registry','scientific','precheck','verify']);args=p.parse_args()
    globals()[args.action]()
