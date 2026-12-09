"""Independent delivery checks without re-embedding or refitting task models."""
from pathlib import Path
from collections import defaultdict
import sys,json,platform,re
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import parameter_anomaly_v1 as b, parameter_robustness_v1 as attacks
from watermark.benchmark.numerical_timeseries_v1 import sequence_features,predict,class_metrics
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import freeze_threshold


def alternative_metrics(y,s,t):
    y=np.asarray(y,bool);pos=s[y];neg=s[~y];auc=ap=None
    if len(pos) and len(neg):
        comparison=pos[:,None]-neg[None,:]
        auc=float(np.mean((comparison>0)+.5*(comparison==0)))
        ap=0.
        for threshold in np.unique(s):
            selected=s>=threshold
            ap+=int(((s==threshold)&y).sum())/len(pos)*float(y[selected].mean())
    return dict(auroc=auc,ap=ap,fpr=float((neg>t).mean()) if len(neg) else None,
                recall=float((pos>t).mean()) if len(pos) else None)


def independent_scores(model,x):
    result=[]
    for value in x:
        z=(value.ravel()-model['center'])/model['scale']
        distances=np.sqrt(((model['training_features']-z)**2).sum(1))
        result.append(float(np.sort(distances)[:20].mean()/np.sqrt(240)))
    return np.asarray(result)


def run():
    cfg=b.lock();acfg=attacks.lock();counts=defaultdict(int)
    # Tie/nonseparable/single-class cases, independent pairwise AUROC and AP.
    rng=np.random.default_rng(92)
    for n in (1,2,7,50):
        for _ in range(10):
            y=rng.integers(2,size=n).astype(bool);s=rng.integers(5,size=n).astype(float)
            result=b.anomaly_metrics(y,s,2);expected=alternative_metrics(y,s,2)
            for k,v in expected.items():
                if v is None:assert result[k] is None
                else:np.testing.assert_allclose(result[k],v,rtol=0,atol=1e-14)
            counts['metric_fixture_cases']+=1
    # Repeated old/source records must remain exactly untouched.
    prior=b.util.rows(b.util.INDEX);current=b.util.rows(b.REPORT/'use_impact_main_table.csv')
    assert len(prior)==len(current)==819
    for old,new in zip(prior,current):
        for k,v in old.items(): assert new[k]==v,(old['dataset'],old['method'],k)
        counts['unchanged_master_rows']+=1
    all_d=[r for r in b.util.rows(b.REPORT/'parameter_details.csv')]
    assert len(all_d)==36
    for p in b.profiles():
        group=[r for r in all_d if r['method']==p['method']]
        for repeat in range(3):
            rows=[r for r in group if int(r['repeat'])==repeat]
            for field in ('input_indices_sha256','input_ticks_sha256','key_sha256','payload_sha256','support_cycles','information_bits'):
                assert len({r[field] for r in rows})==1,(p['method'],field)
        for phase,n in [('development',1),('calibration',3),('validation',3)]:
            for repeat in range(n):
                path=b.record_path(p,phase,repeat);r=b.read(path)
                for f,h in r['artifacts'].items():
                    ap=ROOT/f if '/' in f else path.parent/f;assert b.sha(ap)==h,ap
                if p['status']!='reuse_existing':
                    counts['new_completed_embedding_records']+=1
                    if r.get('recovered_saved_development'):counts['recovered_without_reembedding']+=1
                    if phase=='validation':
                        cal=[b.read(b.record_path(p,'calibration',i)) for i in range(3)]
                        expected=freeze_threshold(cal) if p['method']=='AK' else b.im2.existing.threshold_from(cal)
                        assert r.get('detection_validation',r.get('validation'))['threshold']==expected
                        assert all('/calibration/' in f for f in r['calibration_records'])
                        counts['calibration_only_thresholds']+=1
                counts['parameter_phase_records']+=1
        # Replay detection only on every saved validation candidate.
        for repeat in range(3):
            source=b.record_path(p,'validation',repeat);r=b.read(source);arr=b.util.npload(source.parent/'candidate.npz',r);c=b.context(p,'validation')
            _,_,key,payload=b.credentials(p,'validation',repeat);method=b.instance(p,c,'validation');side=b.read(source.parent/'side.json')
            decoder=detect_case if p['method'] in ('AK','QIM') else b.im3.detect_case
            actual=decoder(method,c['x'],c['rep'].encode(arr['values']).reshape(c['x'].shape),side,key,payload)
            assert actual['score']==r['positive']['score']
            if 'bits' in actual:assert actual['bits']==r['positive']['bits']
            counts['saved_validation_detector_replays']+=1
    assert counts['new_completed_embedding_records']==42 and counts['parameter_phase_records']==84
    # Actual input selections/group counts must change, not merely JSON labels.
    for name in ('AK','ATBaM-adapted'):
        ps=[p for p in b.profiles() if p['method']==name]
        for repeat in range(3):
            sets=[]
            for p in ps:
                c=b.context(p,'validation');m=b.instance(p,c,'validation');_,_,key,_=b.credentials(p,'validation',repeat)
                selection=list(m._ak_cells(key)) if name=='AK' else m.positions(c['x'],key)[0].tolist()
                sets.append(set(v[0] if isinstance(v,tuple) else v for v in selection))
            assert sets[2]<sets[1]<sets[0]
            counts['actual_nested_selections']+=1
    for repeat in range(3):
        gs=[]
        for p in [v for v in b.profiles() if 'DCT2010' in v['method']]:
            side=b.read(b.record_path(p,'validation',repeat).parent/'side.json');gs.append(side['groups'])
            assert side['groups']==int(np.ceil(3840/p['value']))
        assert len(set(gs))==3;counts['actual_dct_group_changes']+=1
    # Frozen normal-only model and task threshold, independently reconstructed.
    raw=b.util.npload(b.DATA);model=b.util.npload(b.OUT/'anomaly_model/model.npz');meta=b.read(b.OUT/'anomaly_model/record.json')
    train=model['training_indices'];assert len(train)==437
    assert np.all(raw['target'][train]==100) and np.all(raw['split'][train]==0) and np.all(raw['eligible'][train])
    flattened=raw['values'][train].reshape(437,240)
    np.testing.assert_array_equal(model['center'],flattened.mean(0));np.testing.assert_array_equal(model['scale'],flattened.std(0))
    np.testing.assert_array_equal(model['training_features'],(flattened-model['center'])/model['scale'])
    baselines=b.util.npload(b.OUT/'anomaly_model/baseline_scores.npz')
    dev=baselines['development_scores'][~baselines['development_truth']]
    assert len(dev)==55 and meta['threshold']==np.sort(dev)[int(np.ceil(.95*(len(dev)-1)))]
    for phase in ('development','detection_calibration','validation'):
        scores=independent_scores(model,raw['values'][baselines[phase+'_indices']])
        np.testing.assert_allclose(scores,baselines[phase+'_scores'],rtol=1e-13,atol=1e-13)
        counts['independent_clean_score_recomputations']+=len(scores)
    ar=b.read(b.OUT/'anomaly_results.json');assert len(ar)==129
    seen=set();current_count=0
    for r in ar:
        value='current' if r['profile']=='current' else r['profile'].split('/')[-1]
        path=b.OUT/'anomaly'/r['method']/value/f'r{r["repeat"]}'/'scores.npz'
        assert b.sha(path)==r['scores_sha256'];arr=b.util.npload(path);idx=arr['indices'];truth=arr['truth'];sp=arr['support_positions']
        assert np.all(raw['split'][idx]==3) and np.all(raw['eligible'][idx]);np.testing.assert_array_equal(truth,raw['target'][idx]!=100)
        assert not set(train)&set(idx)
        assert r['normal_in_support']==int((~truth[sp]).sum())
        source=ROOT/r['record'];assert b.sha(source)==r['source_sha256'];assert b.sha(source.parent/'candidate.npz')==r['candidate_sha256']
        cand=b.util.npload(source.parent/'candidate.npz');seen.add((b.fp(cand['indices']),b.fp(cand['values'])))
        outside=np.setdiff1d(np.arange(len(idx)),sp);np.testing.assert_array_equal(arr['watermarked'][outside],arr['raw'][outside])
        np.testing.assert_allclose(arr['watermarked']-arr['raw'],(arr['watermarked']-arr['represented'])+(arr['represented']-arr['raw']),atol=1e-14)
        for scope,positions in [('full',np.arange(len(idx))),('affected',sp)]:
            for label,array in [('before','represented'),('after','watermarked')]:
                expected=alternative_metrics(truth[positions],arr[array][positions],meta['threshold'])
                stored=r[scope]['metrics_'+label]
                for k,v in expected.items():
                    if v is None:assert stored[k] is None
                    else:np.testing.assert_allclose(stored[k],v,rtol=0,atol=1e-13)
                counts['independent_metric_views']+=1
        if r['profile']=='current':current_count+=1
        if r['method'] in ('Ontology-guided','QIM','ATBaM-adapted') and r['repeat']==0 and r['profile']=='current':
            expected=independent_scores(model,cand['values'])
            np.testing.assert_allclose(expected,arr['watermarked'][sp],rtol=1e-13,atol=1e-13)
            counts['independent_marked_score_recomputations']+=len(sp)
    assert len(seen)==117 and current_count==93
    # Every attack reuses exact sources and old masks; classification is checked
    # on both modified and processed-unmarked input, not on mixed populations.
    attack_index=b.read(b.OUT/'robustness/index.json');assert len(attack_index)==144
    taskmodel=b.util.npload(b.DATA.parent/'model.npz')
    for e in attack_index:
        path=ROOT/e['record'];r=b.read(path);assert b.sha(path)==e['sha256']
        p=next(v for v in b.profiles() if v['method']==e['method'] and v['value']==e['parameter_value'])
        source=b.record_path(p,'validation',r['repeat']);sr=b.read(source)
        assert r['source_record']==b.rel(source) and r['source_sha256']==b.sha(source)
        oldcontrol=attacks.control_path(p,r['attack'],r['level'],r['repeat']);control=b.util.npload(oldcontrol)
        marked=b.util.npload(source.parent/'candidate.npz')['values'];mask=control['mask'];pos=control['positions']
        if r['attack']=='delete':expected=marked[pos].copy()
        else:
            expected=marked.copy()
            if r['attack']=='replace':expected[mask]=control['unmarked'][mask]
            else:expected.reshape(-1)[mask]=control['unmarked'].reshape(-1)[mask]
        # Existing ATBaM publication calls its file candidate.npz.
        ap=path.parent/('candidate.npz' if (path.parent/'candidate.npz').exists() else 'arrays.npz')
        aa=b.util.npload(ap);observed=aa['values'] if 'values' in aa else aa['marked']
        np.testing.assert_array_equal(expected,observed)
        predicted=predict(sequence_features(expected),taskmodel);clean_pred=predict(sequence_features(control['unmarked']),taskmodel)
        mm=class_metrics(control['target'],predicted,taskmodel['classes']);cm=class_metrics(control['target'],clean_pred,taskmodel['classes'])
        assert mm['accuracy']==r['task_marked']['accuracy'] and cm['accuracy']==r['task_control']['accuracy']
        assert r['class_flips']==int(np.count_nonzero(predicted!=clean_pred))
        counts['attack_transform_and_task_checks']+=1
        counts['attack_reused' if e['reused'] else 'attack_new']+=1
        if not e['reused']:
            for f,h in r['artifacts'].items():assert b.sha(path.parent/f)==h
            assert r['validation']['threshold']==sr.get('detection_validation',sr.get('validation'))['threshold']
    # Report links, code and environment provenance.
    for target in re.findall(r'\]\(([^)]+)\)',(b.REPORT/'report.md').read_text()):
        if not target.startswith(('https:','http:')):assert (b.REPORT/target).resolve().exists(),target
    imports={}
    for name in ('numpy','scipy'):
        imports[name]=__import__(name).__version__
    notes={
        'aggregation':'169/64 cycle supports and different negative protocols kept separate; no overall method ranking',
        'ecological_inference':'scores and individual threshold decisions retained alongside AUROC/AP',
        'selection':'fixed historical inputs and parameter grid; anomaly task is a posthoc extension on existing data',
        'collider_conditioning':'all31 compatible methods including failed detection retained',
        'base_rate':'normal/anomaly counts, AP prevalence reference and12 absent normal supports explicit',
        'regression_to_mean':'paired unchanged model/threshold; no selected extreme-run improvement claim',
        'survivorship':'failed profile and message recovery retained; all819 old rows unchanged',
        'multiple_comparisons':'no p-values or simultaneous generalization claims; all profiles/metrics published',
        'researcher_choices':'one frozen kNN20 baseline; no validation tuning; engineering amendments logged',
        'causal_scope':'numeric perturbation effects under a fixed pipeline; no clinical or all-purpose usability conclusion',
        'reverse_direction':'original->representation->watermark direction and separate additive score changes explicit'}
    b.write(b.OUT/'interpretation_checks.json',dict(coverage='11/11 addressed',checks=notes,
        uncertainty='3 credential repeats share input; min/max are descriptive;5% development quantile is not population FPR guarantee'))
    b.write(b.OUT/'verification.json',dict(status='passed',counts=dict(counts),historical_frozen_sources=len(cfg['sources']),
        attack_sources=len(acfg['files']),independent_anomaly_candidate_inputs=len(seen),
        verification_scope='artifact integrity, saved detector replay, independent score/metric and task recomputation; no new embedding or training',
        python=platform.python_version(),libraries=imports,platform=platform.platform(),
        scripts={b.rel(p):b.sha(p) for p in [Path(__file__),ROOT/'scripts/rp1/report_parameter_anomaly_v1.py',ROOT/'scripts/rp1/plot_parameter_anomaly_v1.py']},
        no_population_or_actual_use_verdict=True))
    print(json.dumps(dict(status='passed',counts=dict(counts)),indent=2),flush=True)


if __name__=='__main__':run()
