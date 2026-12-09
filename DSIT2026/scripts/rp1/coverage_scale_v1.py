"""Incremental classic coverage and CoverType scale experiment.

All pre-existing model/adapter/data files are read-only. Run prepare before run.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse, hashlib, json, sys, time, traceback, platform
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as prior, literature_comparison_v9 as v9
from scripts.rp1.covertype_expansion_v1_execute import normalize
from watermark.benchmark import classic_numeric_v1 as classic, li2005_numeric_v1 as li
from watermark.benchmark.classic_execution_v2 import CachedLi2005, zero_features
from watermark.benchmark.legacy_adapters_v4 import make_method
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import upper_binomial

OUT = ROOT/'results/rp1_coverage_scale_v1'
CFG = ROOT/'configs/rp1/coverage_scale_v1'
REPORT = ROOT/'reports/rp1_coverage_scale_v1'
read, sha = prior.read, prior.sha
PHASES, REPEATS, NULLS = prior.PHASES, prior.REPEATS, prior.NULLS
DATASETS = [d for d in prior.old.IDS if d not in ('D08', 'D17')]
SIZES = (4096, 16384)
SCALE_METHODS = (li.NAME, 'QIM', 'Shehab')
classic.zero_features = zero_features


def write(path, value):
    prior.write(path, normalize(value))


def seed(did, phase, repeat, kind, *extra):
    # Reuse old CoverType key/payload identities; no size-dependent favorable keys.
    return prior.seed(did, phase, repeat, kind, *extra)


def mapping_ids(a, did, idx, shape):
    original = a.get('row_ids', np.arange(len(a['values'])))[idx].astype(str)
    inner = tuple(shape[1:-1])
    if not inner:
        ids = original
    else:
        # Explicit reversible mapping: public sample ID + original array coordinate.
        coords = list(np.ndindex(inner))
        ids = np.array([json.dumps([str(r), *coord], separators=(',', ':')) for r in original for coord in coords])
    assert len(set(ids.tolist())) == len(ids)
    return ids


@lru_cache(None)
def context(did, phase, size=0):
    if size:
        assert did == 'D24' and size in SIZES
        c = dict(prior.context(did, phase)); a = c['a']; rep = c['rep']
        choices = np.flatnonzero(a['split'] == PHASES[phase])
        order = np.random.default_rng(int.from_bytes(prior.seed(did, phase, 'support')[:8], 'big')).permutation(choices)
        assert len(order) >= 2*max(SIZES)
        idx, neg = np.sort(order[:size]), np.sort(order[max(SIZES):max(SIZES)+size])
        raw = a['values'][idx]; ticks = rep.encode(raw)
        c.update(idx=idx, neg=neg, raw=raw, ticks=ticks, x=ticks, represented=rep.decode(ticks).astype(raw.dtype),
                 ids=mapping_ids(a, did, idx, raw.shape), size=size)
    else:
        a, m, rep, idx, neg, raw, ticks, represented, x, *_ = v9.context(did, phase)
        _, fit, ints, lo, hi = prior.training(did)
        c = dict(a=a, m=m, rep=rep, fit=fit, ints=ints, lo=lo, hi=hi, idx=idx, neg=neg,
                 raw=raw, ticks=ticks, represented=represented, x=x, size=0,
                 ids=mapping_ids(a, did, idx, raw.shape), names=a['field_names'].astype(str).tolist())
    assert not set(c['idx']) & set(c['neg'])
    assert np.isfinite(c['raw']).all()
    assert len(c['ids']) == len(c['x'])
    return c


def instance(name, c, did, phase):
    if name == li.NAME:
        return CachedLi2005(c['ids'])
    # Preserve old algorithm context, field choice and numeric budget.
    return make_method(name, c['x'], c['ids'], c['names'], did+'/covertype-v1/'+phase,
                       c['fit'], c['m'], budget_ticks=10)


def profile(did, name, size=0):
    return OUT/('scale' if size else 'coverage')/did/name/(str(size) if size else 'shared')


def control_path(did, phase, size):
    return (OUT/'controls'/did/str(size)/phase if size else v9.OUT/'controls'/did/phase)


@lru_cache(None)
def control(did, phase, size=0):
    p = control_path(did, phase, size)
    r = read(p/'record.json')
    assert sha(p/'arrays.npz') == r['arrays_sha256']
    return r, dict(np.load(p/'arrays.npz', allow_pickle=False))


def evaluate(did, phase, candidate, size=0):
    c = context(did, phase, size); a = c['a']; idx = c['idx']
    if did == 'D24':
        saved = dict(np.load(prior.cover.DATA/f'{phase}_prediction.npz', allow_pickle=False))
        rows, probability = saved['indices'], saved['probability']
        pred = prior.cover.predict(candidate, a['protected'][idx], prior.model())
        probability[np.searchsorted(rows, idx)] = pred
        return dict(metrics=prior.cover.metrics(a['target'][rows], probability),
                    support_metrics=prior.cover.metrics(a['target'][idx], pred),
                    prediction=pred, affected=np.ones(len(idx), bool), total_scored_samples=len(rows),
                    prediction_scope='actual modified input support; full-phase metrics separately')
    values = a['values'].copy(); values[idx] = candidate
    r = prior.old.evaluate(did, values, phase)
    if did in ('D09', 'D10'):
        targets = a['task_target_indices']; pm = a['split'][targets] == PHASES[phase]
        affected = np.isin(a['task_input_indices'][pm], idx).any(axis=1)
    elif did == 'D16':
        rows = np.flatnonzero((a['split'] == PHASES[phase]) & a['eligible'])
        affected = np.isin(rows[:, None]-np.arange(6)[None, :], idx).any(axis=1)
    else:
        rows = np.flatnonzero((a['split'] == PHASES[phase]) & a.get('eligible', np.ones(len(a['split']), bool)))
        affected = np.isin(rows, idx)
    assert len(affected) == len(r['prediction'])
    return dict(metrics=r['metrics'], task_constraints=r.get('task_constraints', r.get('domain_diagnostics', {})),
                prediction=r['prediction'], affected=affected, total_scored_samples=len(affected),
                prediction_scope='whole scored phase; affected-output subset follows actual task input indices')


def task_result(did, phase, candidate, size=0, processed=False):
    t = time.monotonic(); r = evaluate(did, phase, candidate, size)
    _, arrays = control(did, phase, size)
    baseline = arrays['processed_prediction' if processed else 'represented_prediction']
    pred, affected = np.asarray(r.pop('prediction')), r.pop('affected')
    delta = pred-baseline
    r.update(affected_scored_samples=int(affected.sum()), prediction_change_rmse=float(np.sqrt(np.mean(delta**2))),
             affected_prediction_change_rmse=float(np.sqrt(np.mean(delta[affected]**2))) if affected.any() else None,
             prediction_change_max=float(abs(delta).max()), seconds=time.monotonic()-t)
    if did == 'D24' or did in prior.old.CLASSES:
        r['class_flips'] = int((pred.argmax(1) != baseline.argmax(1)).sum())
    return r, pred


def checks(c, candidate, proposed):
    rep = c['rep']; y = rep.encode(candidate).reshape(c['x'].shape)
    flat = candidate.reshape(-1, candidate.shape[-1]); ints=c['ints']
    bound = np.minimum(10, np.floor(.01*rep.std/rep.quantum+1e-10))
    return dict(budget_pass=bool((abs(y-c['x']) <= bound+1e-9).all()),
        field_constraints_pass=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all()
                                   and (not ints or np.array_equal(flat[:, ints], np.rint(flat[:, ints])))),
        changed_cells=int(np.count_nonzero(candidate != c['represented'])),
        max_tick_change=float(abs(y-c['x']).max()), projection_changed_cells=int(np.count_nonzero(y != proposed)),
        watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-c['represented'])/np.where(rep.std>0,rep.std,1))**2))))


def threshold_from(records):
    return float(np.nextafter(max(s for r in records for s in
        [r['unmarked']['score'], r['other_data']['score']]+[n['score'] for n in r['null_trials']]), np.inf))


def decisions(pos, clean, other, trials, threshold):
    false = sum(n['score'] >= threshold for n in trials)
    upper = upper_binomial(false, len(trials))
    return dict(threshold=threshold, positive_accepted=pos['score']>=threshold,
        unmarked_accepted=clean['score']>=threshold, other_data_accepted=other['score']>=threshold,
        wrong_family_false_count=false, wrong_family_count=len(trials), conditional_upper95=upper,
        detection_checks_pass=bool(pos['score']>=threshold and clean['score']<threshold and other['score']<threshold and upper<=.05),
        paper_exact_fingerprint_pass=bool(pos.get('payload_match') and not clean.get('payload_match') and
            not other.get('payload_match') and upper_binomial(sum(n['score']==1 for n in trials), len(trials))<=.05))


def run_one(did, name, size, phase, repeat):
    path = profile(did, name, size)/phase/f'r{repeat}'; dest = path/'record.json'
    if dest.exists():
        r = read(dest); assert r['protocol_sha256'] == sha(CFG/'protocol.json')
        for f, h in r['artifacts'].items(): assert sha(path/f) == h
        return r
    start = time.monotonic(); c = context(did, phase, size); rep=c['rep']; x=c['x']
    method = instance(name, c, did, phase)
    key = seed(did, phase, repeat, 'key')
    payload = li.buyer_code(key, f'benchmark-buyer-{repeat}') if name==li.NAME else seed(did,phase,repeat,'payload')[:8]
    t=time.monotonic(); proposal, side, diag = method.embed(x,key,payload); elapsed=time.monotonic()-t
    proposed = proposal.reshape(c['ticks'].shape)
    candidate = rep.decode(rep.project(proposed,c['ticks'],10)).astype(c['raw'].dtype)
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'candidate.npz',indices=c['idx'],values=candidate)
    write(path/'side.json',side)
    candidate = np.load(path/'candidate.npz',allow_pickle=False)['values']; side=read(path/'side.json')
    y=rep.encode(candidate).reshape(x.shape); other=rep.encode(c['a']['values'][c['neg']]).reshape(x.shape)
    t=time.monotonic()
    positive=detect_case(method,x,y,side,key,payload); clean=detect_case(method,x,x,side,key,payload)
    different=detect_case(method,x,other,side,key,payload); det_seconds=time.monotonic()-t
    process = bool(size and phase=='validation')
    if process:
        px=prior.precision2(c,x); py=prior.precision2(c,y); po=prior.precision2(c,other)
        ppos=detect_case(method,px,py,side,key,payload); pcl=detect_case(method,px,px,side,key,payload)
        pot=detect_case(method,px,po,side,key,payload)
    trials=[]; ptrials=[]; t=time.monotonic()
    for k in range(NULLS[phase]):
        bad=seed(did,phase,repeat,'wrong-key',k)
        s=[detect_case(method,x,xx,side,bad,payload)['score'] for xx in (x,y)]
        wrong=np.unpackbits(np.frombuffer(seed(did,phase,repeat,'wrong-recipient',k)[:8],np.uint8))
        wrongscore=float(np.mean(np.asarray(positive['bits'])==wrong))
        trials.append(dict(family=k,unmarked_score=s[0],marked_score=s[1],wrong_recipient_score=wrongscore,score=max(*s,wrongscore)))
        if process:
            ps=[detect_case(method,px,xx,side,bad,payload)['score'] for xx in (px,py)]
            ws=float(np.mean(np.asarray(ppos['bits'])==wrong))
            ptrials.append(dict(family=k,unmarked_score=ps[0],marked_score=ps[1],wrong_recipient_score=ws,score=max(*ps,ws)))
    null_seconds=time.monotonic()-t
    task,pred=task_result(did,phase,candidate,size)
    np.savez_compressed(path/'prediction.npz',prediction=pred)
    r=dict(dataset=did,method=name,size_profile=size,status='evaluated_including_failures',phase=phase,repeat=repeat,
        key_hex=key.hex(),payload_hex=payload.hex(),buyer=f'benchmark-buyer-{repeat}' if name==li.NAME else None,
        information_bits=64,capability=method.capability,parameters=method.p,positive=positive,unmarked=clean,other_data=different,
        null_trials=trials,diagnostics=diag,task=task,embed_seconds=elapsed,detection_three_inputs_seconds=det_seconds,
        null_seconds=null_seconds,side_bytes=(path/'side.json').stat().st_size,support_samples=len(c['idx']),
        numeric_rows=len(x),support_shape=list(c['raw'].shape),support_cells=c['raw'].size,
        **checks(c,candidate,proposal),protocol_sha256=sha(CFG/'protocol.json'))
    if phase=='validation':
        cal=[read(profile(did,name,size)/'calibration'/f'r{k}'/'record.json') for k in range(3)]
        threshold=threshold_from(cal)
        r['validation']=decisions(positive,clean,different,trials,threshold)
        if process:
            processed=rep.decode(py).astype(candidate.dtype)
            pt,pp=task_result(did,phase,processed,size,processed=True)
            np.savez_compressed(path/'precision2.npz',values=processed,prediction=pp)
            r['precision2']=dict(positive=ppos,unmarked=pcl,other_data=pot,null_trials=ptrials,
                validation=decisions(ppos,pcl,pot,ptrials,threshold),task=pt,no_reembedding=True,
                threshold_policy='clean-calibrated fixed threshold; processed clean, different content, wrong key and wrong recipient audited')
    r['seconds']=time.monotonic()-start
    r['artifacts']={f.name:sha(f) for f in path.iterdir() if f.name!='record.json'}
    write(dest,r)
    print('DIRECT',did,name,size,phase,repeat,positive['score'],flush=True)
    return r


def zero_one(did,name,phase,repeat):
    c=context(did,phase); x=c['raw'].reshape(c['x'].shape); other=c['a']['values'][c['neg']].reshape(x.shape)
    ids,cols=c['ids'],c['names']; path=OUT/'zero'/did/name/phase/f'r{repeat}'
    if (path/'record.json').exists(): return read(path/'record.json')
    start=time.monotonic(); key=prior.seed('zero',did,phase,repeat)
    original_hash=prior.z1.content_hash(x,ids); t=time.monotonic()
    cert=classic.register(name,x,ids,key,cols,c['rep'].quantum); reg_seconds=time.monotonic()-t
    write(path/'certificate.json',cert); expected=cert['certificate_sha256']
    write(path/'registry.json',dict(expected_hash=expected))
    cert=read(path/'certificate.json'); t=time.monotonic()
    self_check=classic.verify(x,ids,key,cert,expected,cols); verify_seconds=time.monotonic()-t
    altered=x.copy(); j=int(np.argmax(c['rep'].std))
    # Minimal finite physical-value edit; exact direction/amount recorded, no robustness sweep.
    altered[0,j] += c['rep'].quantum[j]
    outcomes=[dict(case='same_data',content_changed=False,**self_check)]
    for label,values in [('different_values_same_ids',other),('one_cell_change',altered)]:
        outcomes.append(dict(case=label,content_changed=prior.z1.content_hash(values,ids)!=original_hash,
                             **classic.verify(values,ids,key,cert,expected,cols)))
    for k in range(9):
        outcomes.append(dict(case='wrong_key',family=k,
            **classic.verify(x,ids,prior.seed('zero-wrong-key',did,phase,repeat,k),cert,expected,cols)))
    outcomes.append(dict(case='certificate_tampering',**classic.verify(x,ids,key,dict(cert,owner='forged'),expected,cols)))
    assert prior.z1.content_hash(x,ids)==original_hash
    r=dict(dataset=did,method=name,phase=phase,repeat=repeat,key_hex=key.hex(),data_hash=original_hash,
        status='evaluated_including_failures',records=len(x),support_samples=len(c['idx']),support_shape=list(c['raw'].shape),
        modified_cells=0,embedded_message_bits=0,external_message_bits=0,outcomes=outcomes,
        integrity_edit=dict(row=0,column=j,amount=float(c['rep'].quantum[j])),registration_seconds=reg_seconds,
        self_verification_seconds=verify_seconds,certificate_bytes=(path/'certificate.json').stat().st_size,
        task_control=str((control_path(did,phase,0)/'record.json').relative_to(ROOT)),
        task_policy='original values unchanged; frozen original task result reused',robustness='not run',
        collision_policy='reuse earlier mechanism evidence; no per-dataset positive-scaling experiments',
        protocol_sha256=sha(CFG/'protocol.json'),seconds=time.monotonic()-start,
        artifacts={f.name:sha(f) for f in path.iterdir() if f.name!='record.json'})
    write(path/'record.json',r); print('ZERO',did,name,phase,repeat,flush=True);return r


def prepare():
    if (CFG/'protocol.json').exists(): check_frozen(); print('REUSE_FROZEN'); return
    audit=[]; contexts=[]
    for did in DATASETS:
        all_nonnegative=True
        for phase in PHASES:
            c=context(did,phase); control(did,phase)
            # A precheck, not a completed watermark experiment.
            values=c['a']['values'][np.r_[c['idx'],c['neg']]]
            ticks=np.rint(values/c['rep'].quantum)
            assert np.isfinite(ticks).all() and abs(ticks).max()<2**62
            nonnegative=bool((ticks>=0).all()); all_nonnegative &= nonnegative
            contexts.append(dict(dataset=did,phase=phase,shape=list(c['raw'].shape),samples=len(c['idx']),numeric_rows=len(c['x']),
                support_indices=c['idx'],negative_indices=c['neg'],all_nonnegative_ticks=nonnegative,
                mapping='row_ids + C-order coordinate tuple for every original non-field axis; columns retain physical field names',
                physical_fields=c['names'],metadata_path=str((prior.directory(did)/'metadata.json').relative_to(ROOT)),
                control_path=str(control_path(did,phase,0).relative_to(ROOT)),
                finite=True,unique_ids=True,disjoint_negative_samples=True))
        for name in (li.NAME,classic.BC,classic.DCT):
            skip=name==classic.BC and all_nonnegative
            audit.append(dict(dataset=did,method=name,decision='known_encoding_degeneracy' if skip else 'run',
                reason='all selected positive/negative phases have nonnegative int64 ticks; MSB features identically zero; reuse prior content-collision evidence' if skip else
                'finite numerical fields and reversible stable-ID mapping; same frozen task and disjoint content controls',
                evidence='reports/rp1_covertype_expansion_v1/report.md' if skip else 'configs/rp1/coverage_scale_v1/mapping.json',
                counts_as_new_experiment=False if skip else None))
        print('PRECHECK',did,'BC_SKIP' if all_nonnegative else 'BC_RUN',flush=True)
    for size in SIZES:
        for phase in PHASES:
            c=context('D24',phase,size)
            original=evaluate('D24',phase,c['raw'],size); represented=evaluate('D24',phase,c['represented'],size)
            px=prior.precision2(c,c['x']); processed=evaluate('D24',phase,c['rep'].decode(px),size)
            p=control_path('D24',phase,size);p.mkdir(parents=True,exist_ok=True)
            for r in (original,represented,processed):r.pop('affected')
            np.savez_compressed(p/'arrays.npz',indices=c['idx'],negative_indices=c['neg'],represented=c['represented'],
                original_prediction=original.pop('prediction'),represented_prediction=represented.pop('prediction'),
                processed_prediction=processed.pop('prediction'),processed_clean=c['rep'].decode(px))
            write(p/'record.json',dict(original_task=original,represented_task=represented,processed_task=processed,
                arrays_sha256=sha(p/'arrays.npz'),support_samples=size,negative_pool_start=max(SIZES)))
            for name in SCALE_METHODS:instance(name,c,'D24',phase)
    write(CFG/'compatibility.json',audit);write(CFG/'mapping.json',contexts)
    files=set((ROOT/'src/watermark').rglob('*.py'))
    files.update((ROOT/'scripts/rp1').glob('prepare_*.py'))
    files.update(ROOT/'scripts/rp1'/n for n in ['coverage_scale_v1.py','covertype_expansion_v1.py',
        'covertype_expansion_v1_execute.py','literature_comparison_v9.py','literature_adaptation_v8.py',
        'domain_expansion_v5.py','legacy_uniform_v4.py','scientific_expansion_v3.py','numerical_batch_v1.py','numerical_methods_v2.py'])
    files.update([ROOT/'tests/test_classic_execution_v2.py',CFG/'compatibility.json',CFG/'mapping.json'])
    files.update(p for p in (OUT/'controls').rglob('*') if p.is_file())
    for did in DATASETS+['D24']:
        files.update(p for p in prior.directory(did).iterdir() if p.suffix in ('.npz','.json','.npy'))
        if did!='D24':
            for phase in PHASES:files.update(control_path(did,phase,0).iterdir())
    p=dict(version='coverage-scale-v1',coverage_datasets=DATASETS,scale_sizes=SIZES,scale_methods=SCALE_METHODS,
        repeats=REPEATS,null_families=NULLS,zero_wrong_keys=9,zero_robustness=False,
        selected_before_validation=True,budget='min(10ticks,floor(.01 training SD/quantum)); unchanged physical and integer bounds',
        support='coverage reuses v9; scale nested positive rows and negative pool starts at16384; old512/2048 negatives differ',
        threshold='per dataset/method/size calibration maximum null score nextafter; no validation tuning',
        precision='only six scale configurations; 2q rounding at fixed clean threshold with processed wrong-key/recipient/content controls',
        statistics='three key/message repeats, not three independent datasets; conditional negatives only, no population or simultaneous guarantee',
        optimization='Li keyed positions cached for one key and vectorized vote tally; BC identical int64 conversion moved outside group loop; equivalence checked against frozen adapters',
        runtime=dict(python=platform.python_version(),numpy=np.__version__),
        frozen_files={str(p.relative_to(ROOT)):sha(p) for p in sorted(files) if p.is_file()})
    write(CFG/'protocol.json',p);print('FROZEN',len(audit),'coverage decisions and6 scale configurations',flush=True)


def check_frozen():
    p=read(CFG/'protocol.json')
    for f,h in p['frozen_files'].items():
        assert sha(ROOT/f)==h, 'Frozen file changed: '+f
    return p


def combo(job):
    kind,did,name,size=job
    try:
        if kind=='zero':
            for phase in ('calibration','validation'):
                for r in range(3):zero_one(did,name,phase,r)
        else:
            for phase,count in REPEATS.items():
                for r in range(count):run_one(did,name,size,phase,r)
        return dict(kind=kind,dataset=did,method=name,size=size,status='complete')
    except Exception as e:
        r=dict(kind=kind,dataset=did,method=name,size=size,status='execution_error',reason=str(e),traceback=traceback.format_exc())
        write(OUT/'errors'/f'{kind}_{did}_{name}_{size}.json',r);return r


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run']);ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.action=='prepare':prepare();return
    check_frozen()
    jobs=[('direct' if a['method']==li.NAME else 'zero',a['dataset'],a['method'],0)
          for a in read(CFG/'compatibility.json') if a['decision']=='run']
    jobs += [('direct','D24',n,s) for s in SIZES for n in SCALE_METHODS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(combo,j) for j in jobs]):print('FINISHED',json.dumps(f.result()),flush=True)


if __name__=='__main__':main()
