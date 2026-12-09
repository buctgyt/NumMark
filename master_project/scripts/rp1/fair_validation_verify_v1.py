"""Verify executed inputs, frozen selection, decoder outputs and paired attacks."""
from pathlib import Path
from collections import Counter
import json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import fair_validation_v1 as f
u=f.u

def close_dict(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:close_dict(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):close_dict(x,y)
    elif isinstance(a,(float,int,np.number)) and not isinstance(a,bool):
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
    else:assert a==b,(a,b)

def main():
    p=f.check_protocol();checks={'frozen_sources_unchanged':len(p['sources'])};s=u.read(f.OUT/'selection.json')
    assert s['protocol_sha256']==u.sha(f.CFG) and not s['validation_files_existing']
    expected=108;groups={};inputs=[];counts=Counter();fingerprints={}
    for d in f.DATASETS:
        contexts={z:f.context(d,z) for z in f.STAGES}
        sets={z:set(c['a']['indices'].tolist()) for z,c in contexts.items()}
        if d=='D04':
            assert not sets['validation_A']&sets['validation_B']
            for z,c in contexts.items():
                dd=c['a']['dates'][c['a']['score_mask']];year=2020 if z.startswith('validation') else (2014 if z=='development' else 2017)
                assert str(dd[0])==f'{year}-01-01' and str(dd[-1])==f'{year}-12-31'
                assert len(dd)==(366 if year==2020 else 365)
                assert not set(c['a']['indices'])&set(c['a']['other_indices'])
                assert len(np.unique(f.source(d)[0]['region_id'][c['a']['indices']]))==4
        else:
            for i,z in enumerate(f.STAGES):
                for zz in f.STAGES[:i]:assert not sets[z]&sets[zz]
            src=f.source(d)[0]
            train_groups=set(src['configuration_group' if d=='D15' else 'group_ids'][src['split']==0])
            for z,c in contexts.items():
                code=3 if z.startswith('validation') else (1 if z=='development' else 2)
                assert np.all(src['split'][c['a']['indices']]==code)
                assert not set(c['a']['indices'])&set(c['a']['other_indices'])
                assert not train_groups&set(c['a']['group_ids'])
            if d=='D15':
                for i,z in enumerate(f.STAGES):
                    for zz in f.STAGES[:i]:
                        assert not set(contexts[z]['a']['group_ids'])&set(contexts[zz]['a']['group_ids'])
            else:
                prior=f.forest.context(d,'validation');excluded=set(prior['idx'])|set(prior['neg'])
                assert not (sets['validation_A']|sets['validation_B'])&excluded
        for z,c in contexts.items():inputs.append(dict(dataset=d,stage=z,shape=c['shape'],records=len(c['raw']),
            positive_other_disjoint=True,input_sha256=u.sha(f.input_path(d,z))))
    checks['inputs_and_scoring_ranges_verified']=inputs
    for a in s['selected']:
        d,m=a['dataset'],a['method'];rs=[]
        for candidate in a['candidates']:
            q=ROOT/candidate['source'];assert u.sha(q)==candidate['source_sha256'];rs.append(u.read(q))
        ix=min(range(len(rs)),key=lambda i:f.rank(rs[i],i))
        assert a['selected']==rs[ix]['value'] and a['development_eligible']==rs[ix]['eligible']
        vv=list(dict.fromkeys([a['selected'],a['default']]))
        expected+=len(vv)*2
        for v in vv:
            for z in ('validation_A','validation_B'):
                assert f.record_path(d,m,v,z).exists()
                assert (f.OUT/'selection.json').stat().st_mtime_ns<f.record_path(d,m,v,z).stat().st_mtime_ns
    checks['selection_recomputed_development_only_before_validation']=True
    files=sorted((f.OUT/'execution').glob('*/*/*/*/r*/record.json'));assert len(files)==expected
    for path in files:
        r=u.read(path);d,m,v,z,rr=(r[k] for k in ('dataset','method','value','stage','credential'))
        c=f.context(d,z);x=np.load(path.parent/'candidate.npz')['values'];side=u.read(path.parent/'side.json');key,msg=f.credentials(d,z,rr)
        assert r['protocol_sha256']==u.sha(f.CFG)
        assert r['input_sha256']==u.sha(f.input_path(d,z))
        assert r['candidate_sha256']==u.sha(path.parent/'candidate.npz') and r['side_sha256']==u.sha(path.parent/'side.json')
        assert r['budget_pass'] and r['field_pass'] and not r['auxiliary_role']['original_access']
        ticks=c['rep'].encode(x).reshape(c['x'].shape)
        assert np.all(abs(ticks-c['x'])<=np.asarray(r['max_budget_ticks'])+1e-9)
        decoder=f.instance(m,v,c);close_dict(u.clean(f.decode(decoder,c,ticks,side,key,msg)),r['positive'])
        if m=='SCPW':
            diag=f.native_proposal(decoder,c,ticks,side,key,msg)
            assert diag['bits']==r['positive']['bits'] and diag['score']==r['positive']['score']
        group=groups.setdefault((d,z,rr),[]);group.append(r)
        fingerprints[(d,m,v,z,rr)]=u.fingerprint(x);counts[z]+=1
        if z=='calibration':assert len(r['null_trials'])==39;continue
        threshold=f.get_threshold(d,m,v);assert threshold==r['threshold']
        n=19 if z=='development' else 99;assert len(r['null_trials'])==n
        wrong=sum(a['score']>=threshold for a in r['null_trials']);assert wrong==r['wrong_count']
        assert r['wrong_upper95']==f.upper_binomial(wrong,n)
        passed=(r['positive']['valid'] and r['positive']['score']>=threshold)
        controls=(r['unmarked']['score']<threshold and r['other']['score']<threshold)
        assert r['eligible']==bool(passed and controls and (wrong==0 if z=='development' else f.upper_binomial(wrong,n)<=.05))
        if z.startswith('validation'):
            # One complete task and one negative family recomputed per saved validation result.
            task,prediction=f.task(c,x);close_dict(u.clean(task),r['task'])
            np.testing.assert_allclose(prediction,np.load(path.parent/'prediction.npz')['prediction'],rtol=0,atol=0)
            bk=f.seed(d,z,rr,0,'wrong-key');bp=np.unpackbits(np.frombuffer(f.seed(d,z,rr,0,'wrong-message')[:8],np.uint8))
            nn=r['null_trials'][0]
            assert nn['wrong_clean']==f.decode(decoder,c,c['x'],side,bk,msg)['score']
            assert nn['wrong_marked']==f.decode(decoder,c,ticks,side,bk,msg)['score']
            assert nn['wrong_message']==float(np.mean(np.asarray(r['positive']['bits'])==bp))
    for rows in groups.values():
        for key in ('input_sha256','payload_sha256','information_bits','max_budget_ticks'):
            assert len({json.dumps(r[key],sort_keys=True) for r in rows})==1
    checks['saved_values_decoding_tasks_and_negative_family_recomputed']=True
    checks['same_input_message_budget_and_score_support_within_stage']=True
    checks['parameter_value_fingerprints']={}
    for d in f.DATASETS:
        for m in f.METHODS:
            fp={str(v):fingerprints[(d,m,v,'development',0)] for v in f.GRID[m]}
            checks['parameter_value_fingerprints'][d+'/'+m]=dict(distinct_saved_arrays=len(set(fp.values())),values=fp)
            if m in ('QIM','SCPW','ATBaM-adapted'):assert len(set(fp.values()))==len(f.GRID[m])
        # Profile A remains exactly the pre-existing HGW adapter, not a new algorithm.
        c=f.context(d,'development');k,msg=f.credentials(d,'development',0)
        y,side,_=f.HGW(c['x'],d+'/fair-validation-v1').embed(c['x'],k,msg)
        yy,ss,_=f.instance('HGW','A',c).embed(c['x'],k,msg)
        np.testing.assert_array_equal(y,yy);assert side==ss
    checks['hgw_A_identical_to_existing_adapter']=True
    attack_count=0
    for path in sorted((f.OUT/'execution/D24').glob('*/*/validation_*/r0/attacks.json')):
        a=u.read(path);r=u.read(path.parent/'record.json');assert a['source_sha256']==u.sha(path.parent/'record.json')
        obs=a['observations'];assert len(obs)==120
        c=f.context('D24',a['stage']);v=a['value'];m=a['method'];key,msg=f.credentials('D24',a['stage'],0)
        saved=np.load(path.parent/'candidate.npz')['values'];side=u.read(path.parent/'side.json');n=len(saved)
        for rr in range(30):
            pos10=set(f.rng('attack',a['stage'],rr,'positions').permutation(n)[:int(n*.1)])
            pos50=set(f.rng('attack',a['stage'],rr,'positions').permutation(n)[:int(n*.5)])
            assert pos10<pos50
        for row in obs:
            assert row['detected']==(row['score']>=r['threshold'])
            assert abs(row['task_loss_pp']-100*(row['clean_f1']-row['marked_f1']))<1e-10
            assert 0<=row['ber']<=1
            if row['seed']!=0:continue
            pos=f.rng('attack',a['stage'],0,'positions').permutation(n)[:int(n*row['level']/100)]
            yc,ym=c['represented'].copy(),saved.copy();keep=np.arange(n)
            if row['attack']=='delete':keep=np.setdiff1d(keep,pos);yc,ym=yc[keep],ym[keep]
            else:
                donor=f.rng('attack',a['stage'],0,'donor').permutation(n)
                yc[pos]=ym[pos]=c['a']['other'][donor[pos]]
            assert u.fingerprint(ym)==row['input_sha256']
            cc=dict(c,a=dict(c['a'],target=c['a']['target'][keep],protected=c['a']['protected'][keep]),ids=c['ids'][keep],seq=None)
            decoder=f.instance(m,v,c,ids=cc['ids'],x=c['rep'].encode(yc))
            det=f.decode(decoder,c,c['rep'].encode(ym),side,key,msg)
            assert det['score']==row['score'] and det['message_ber']==row['ber']
            for name,values in [('clean',yc),('marked',ym)]:
                mm=f.classification_metrics(cc,f.predict(cc,values))
                assert mm['macro_f1']==row[name+'_f1'] and mm['log_loss']==row[name+'_logloss']
        attack_count+=len(obs)
    assert attack_count==960
    checks['paired_attacks_nested_masks_and_recomputed_seed0_each_condition']=True
    checks['execution_counts']=dict(counts,total_embeddings=len(files),attacks=attack_count)
    # Read-only reuse sources must be exact, and summary tables must retain failures.
    for name in ('existing_cost_reference.csv','shehab_historical_audit.csv'):
        for row in u.rows(f.REPORT/name):assert u.sha(ROOT/row['source'])==row['source_sha256']
    assert len(u.rows(f.REPORT/'validation_results.csv'))==44
    assert len(u.rows(f.REPORT/'development_candidates.csv'))==36
    assert len(u.rows(f.REPORT/'attack_observations.csv'))==960
    assert sum(r['eligible']=='True' for r in u.rows(f.REPORT/'validation_results.csv'))==39
    checks['historical_reuse_hashes_and_published_counts']=True
    checks['statistical_interpretation_review']=dict(checked='11/11',
        Simpson='input A/B and datasets reported separately; no pooled cross-task score',
        ecological='no individual/population inference from two input blocks',
        selection_bias='representative compatible methods selected deliberately; all36 candidates and failures retained',
        collider='eligibility filters are explicit conditions, not adjusted causal regressions',
        base_rate='conditional wrong-credential rates; no deployment posterior or ownership probability',
        regression_to_mean='default and selected paired on frozen held-out inputs, default retained',
        survivorship='five failed validation records retained; failed development fallbacks not promoted',
        look_elsewhere='no significance scan; all declared candidates and task metrics saved',
        forking_paths='grid/rank/calibration frozen before validation; thresholds not retuned',
        causality='within-input parameter/projection contrasts only; not a universal algorithm/data mechanism claim',
        reverse_causality='selection before validation; task outputs not passed into embedder',
        interval_scope='pointwise one-sided binomial bounds; no simultaneous coverage; attack shading is quantiles, not CI')
    output=list(f.REPORT.glob('*'))
    u.write(f.OUT/'verification.json',dict(passed=True,checks=checks,
        script_sha256={u.rel(q):u.sha(q) for q in [Path(__file__),ROOT/'scripts/rp1/fair_validation_v1.py',ROOT/'scripts/rp1/fair_validation_report_v1.py'] if q.exists()},
        report_sha256={u.rel(q):u.sha(q) for q in output if q.is_file()}))
    print('VERIFIED',json.dumps(checks['execution_counts']),flush=True)

if __name__=='__main__':main()
