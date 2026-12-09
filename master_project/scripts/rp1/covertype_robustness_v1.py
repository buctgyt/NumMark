"""Forest CoverType conventional attacks. Saved embeddings are read-only.

Survey III.C and Table 11 supply attack families/intensities, not unspecified
implementation details. Those are declared in the frozen local protocol.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from scripts.rp1 import covertype_expansion_v1 as base, covertype_capacity_v1 as cap
from scripts.rp1 import image_payload_v2 as im2, image_payload_v4 as im4
from scripts.rp1 import prepare_covertype_v1 as cover
from watermark.benchmark.classic_execution_v2 import CachedLi2005
from watermark.benchmark.image_payload_v3 import CachedGort
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import upper_binomial

OUT = ROOT/'results/rp1_covertype_robustness_v1'
REPORT = ROOT/'reports/rp1_covertype_robustness_v1'
CFG = ROOT/'configs/rp1/covertype_robustness_v1/protocol.json'
INDEX = ROOT/'reports/rp1_use_unified_v1/applicability_main_table.csv'
PDF = ROOT/'baselines_paper/【2022】Comparative Analysis of Relational Database.pdf'
ATTACKS = ('delete', 'update', 'replace', 'zero', 'multifaceted')
LEVELS = (10, 30, 50, 70, 90)
MIX = {10:(3,3,4), 30:(10,10,10), 50:(16,16,18), 70:(20,20,30), 90:(30,30,30)}
CASES = [('none', 0)] + [(a,l) for a in ATTACKS for l in LEVELS]

def seed(*parts):
    return hashlib.sha256(json.dumps(['covertype-robustness-v1', *parts], separators=(',',':')).encode()).digest()

def rng(*parts):
    return np.random.default_rng(int.from_bytes(seed(*parts)[:8], 'big'))

@lru_cache(None)
def panel():
    return {r['method']:r for r in u.rows(INDEX) if r['dataset']=='D24'
            and r['group'].startswith('direct') and r['records']}

@lru_cache(None)
def context(n):
    c = dict((cap if n==2048 else base).context('D24','validation'))
    c['budget'] = np.minimum(10, np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))
    c['fixed_column'] = int(np.flatnonzero(c['budget']>=1)[0])
    return c

def source(name,j):
    return ROOT/json.loads(panel()[name]['records'])[j]

def instance(name,c,ids=None):
    ids = c['ids'] if ids is None else ids
    if name=='Li2005-adapted': return CachedLi2005(ids)
    if name=='Gort2017-adapted':
        return CachedGort(ids, fixed_column=c['fixed_column'], budget=c['budget'],
                          lower=c['rep'].tick_lower, upper=c['rep'].tick_upper)
    if name in im2.methods.NAMES:
        return im2.methods.ImageMessage(name,ids,fixed_column=c['fixed_column'])
    if name in im4.NAMES: return im4.instance(name,c,ids=ids)
    # Only ID-based legacy adapters need their public-ID map reconstructed.
    if name in ('AK','B2Mark'):
        return base.instance(name,'D24','validation',x=np.zeros((len(ids),10)),ids=ids)
    return base.instance(name,'D24','validation',x=c['x'],ids=c['ids'])

def decode(m,original,values,side,key,payload):
    if m.name in ('SelfID','MomentCorr'): d=m.detect(values,key,payload,side)
    else: d=detect_case(m,original,values,side,key,payload)
    score=float(d['score'])
    d['claim_valid']=bool(d.get('claim_valid',np.isfinite(score)))
    if not np.isfinite(score): d['score']=0.; d['claim_valid']=False
    if 'paper_bits' in d:
        bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        d['paper_score']=float(np.mean(np.asarray(d['paper_bits'])==bits))
        d['paper_payload_match']=bool(np.array_equal(d['paper_bits'],bits))
    return d

def score(d):
    # evaluate_claim.claim_valid requires exact payload/CRC, whereas source
    # calibration uses the continuous score. Keep these two outcomes separate.
    return float(d['score'])

def decision(pos,clean,other,null,threshold,field='score'):
    def s(d): return float(d[field])
    count=sum(r[field]>=threshold for r in null)
    p,c,o = s(pos)>=threshold,s(clean)>=threshold,s(other)>=threshold
    upper=upper_binomial(count,len(null))
    return dict(threshold=threshold,positive_accepted=p,unmarked_accepted=c,other_data_accepted=o,
                wrong_family_false_count=count,wrong_family_count=len(null),conditional_upper95=upper,
                detection_checks_pass=bool(p and not c and not o and upper<=.05))

def control_path(n,a,l,j): return OUT/'controls'/str(n)/a/str(l)/f'r{j}'

def attack_map(n,a,l,j):
    """Nested masks shared by all methods with this support; no key dependence."""
    c=context(n); data=c['a']; p=10
    rows=rng(n,j,'row-order').permutation(n)
    cells=rng(n,j,'cell-order').permutation(n*p)
    pool=np.flatnonzero(data['split']==1)
    donors=rng(n,j,'record-donors').choice(pool,n,replace=False)
    # Same-field independent development values; no access to validation labels.
    updates=np.column_stack([data['values'][rng(n,j,'field',k).choice(pool,n),k] for k in range(p)])
    d,up,ins = (MIX[l] if a=='multifaceted' else
                (l,0,0) if a=='delete' else (0,l,0) if a=='update' else
                (0,0,l) if a=='replace' else (0,0,0))
    nd,ni=int(np.floor(n*d/100)),int(np.floor(n*ins/100))
    nc=int(np.floor(n*p*(l if a=='zero' else up)/100))
    # Disjoint deletion/replacement rows, original n is the denominator.
    deleted=rows[:nd]; replaced=rows[nd:nd+ni]
    keep=np.flatnonzero(~np.isin(np.arange(n),deleted))
    indices=c['idx'].copy(); indices[replaced]=donors[replaced]
    return dict(positions=keep,deleted=deleted,replaced=replaced,cells=cells[:nc],
                donors=donors,updates=updates,indices=indices[keep],
                ids=data['row_ids'][indices[keep]],
                protected=data['protected'][indices[keep]],target=data['target'][indices[keep]])

def transform(values,a,z):
    y=values.copy()
    if a in ('update','multifaceted'): y.ravel()[z['cells']]=z['updates'].ravel()[z['cells']]
    if a=='zero': y.ravel()[z['cells']]=0
    if len(z['replaced']): y[z['replaced']]=context(len(values))['a']['values'][z['donors'][z['replaced']]]
    return y[z['positions']]

def stats(values):
    return dict(mean=values.mean(0),variance=values.var(0),minimum=values.min(0),maximum=values.max(0))

def make_control(n,a,l,j):
    path=control_path(n,a,l,j); c=context(n); z=attack_map(n,a,l,j)
    z['unmarked']=transform(c['represented'],a,z)
    other=c['rep'].decode(c['rep'].encode(c['a']['values'][c['neg']]))
    z['other']=transform(other,a,z)
    z['prediction']=cover.predict(z['unmarked'],z['protected'],base.model())
    path.mkdir(parents=True,exist_ok=True); np.savez_compressed(path/'arrays.npz',**z)
    task=cover.metrics(z['target'],z['prediction'])
    u.write(path/'record.json',dict(support_rows=n,attack=a,level=l,repeat=j,
        deleted_rows=len(z['deleted']),replaced_rows=len(z['replaced']),selected_numeric_cells=len(z['cells']),
        remaining_rows=len(z['positions']),task_control=task,stats_control=stats(z['unmarked']),
        arrays_sha256=u.sha(path/'arrays.npz')))

def preflight():
    results=[]
    for name in panel():
        for j in range(3):
            p=source(name,j); r=u.read(p); z=dict(np.load(p.parent/'candidate.npz',allow_pickle=False))
            c=context(len(z['values'])); np.testing.assert_array_equal(z['indices'],c['idx'])
            m=instance(name,c)
            d=decode(m,c['x'],np.rint(z['values']/c['rep'].quantum),u.read(p.parent/'side.json'),
                     bytes.fromhex(r['key_hex']),bytes.fromhex(r['payload_hex']))
            assert np.isclose(d['score'],r['positive']['score'],rtol=0,atol=1e-12),(name,j,d['score'],r['positive']['score'])
            if 'bits' in r['positive']: np.testing.assert_array_equal(d['bits'],r['positive']['bits'])
            results.append(dict(method=name,repeat=j,support_rows=len(z['values']),score_replayed=True,
                                source_score=r['positive']['score'],source_detection_pass=r['validation']['detection_checks_pass']))
        print('PREFLIGHT',name,flush=True)
    u.write(OUT/'preflight.json',dict(records=results,count=len(results),passed=True))

def prepare():
    if CFG.exists(): return lock()
    assert len(panel())==27
    preflight()
    for n in (512,2048):
        for a,l in CASES:
            for j in range(3): make_control(n,a,l,j)
    files={Path(__file__),INDEX,PDF,cover.DATA/'prepared.npz',cover.DATA/'model.npz',cover.DATA/'metadata.json',
           base.OUT/'training/D24/Medical-CP/fit.json'}
    files.update((ROOT/'src/watermark').rglob('*.py'))
    files.update(Path(m.__file__) for m in (base,cap,im2,im4,cover,u))
    for name in panel():
        for j in range(3): files.update(source(name,j).parent/f for f in ('record.json','side.json','candidate.npz'))
    files.update((OUT/'controls').rglob('*.npz')); files.update((OUT/'controls').rglob('*.json'))
    u.write(CFG,dict(version='covertype-robustness-v1',methods=list(panel()),incompatible=base.INCOMPATIBLE,
        dataset='D24 Forest CoverType',new_embeddings=0,reused_embeddings=81,zero_watermark_attacks=False,
        supports={'512':'26 methods','2048':'Shehab, separate comparison'},attacks=ATTACKS,levels=LEVELS,
        mixed_delete_update_replace=MIX,repeats=3,null_families=59,
        survey=dict(pdf=u.rel(PDF),sha256=u.sha(PDF),pages='PDF12–13 /27981–27982, III.C, Table11',
                    scope='attack taxonomy and intensity reference, not exact reproduction of unspecified details'),
        attack_units='delete/replacement: floor(original row count*rate); update/zero: floor(original editable numeric cell count*rate)',
        replacement='equal-count removal and real development-split donor insertion; donor ID, protected fields and label travel with record; not append',
        updates='same-field development donor values, original labels and 44 categorical fields unchanged; zeros not clipped/repaired',
        mixed_order='numeric cell updates then disjoint deletion and record replacement; component denominators as above, Table11 sum is a label not unique-row coverage',
        randomness='nested masks, method-independent within support/repeat; same transformations of marked/clean/other controls',
        receiver='original side information frozen; real compact tables without zero padding or original-value filling; new IDs passed only to ID-aware decoders',
        reference='TabularMark original-access: same registered original table for update/zero; structural attacks unsupported without registered correspondence adapter',
        negatives='59 new predeclared families per method/repeat shared across strengths, wrong-key clean/marked and wrong-message maximum; fixed source calibration thresholds',
        baseline='current unattacked controls use same new null families as attacks; retain historical baseline decision separately',
        task='fixed original classifier on surviving/replacement records only; paired attacked-clean control with same IDs/labels; no model refit',
        interpretation='conditional evidence on fixed numerical supports, 3 credentials are not 3 independent datasets; unsupported interface separate from numerical detection failure',
        frozen_files={u.rel(p):u.sha(p) for p in sorted(files)}))
    print('FROZEN',len(files),flush=True)

def lock():
    p=u.read(CFG)
    for f,h in p['frozen_files'].items(): assert u.sha(ROOT/f)==h,f
    return p

def one(name,a,l,j):
    path=OUT/'execution'/name/a/str(l)/f'r{j}'; dest=path/'record.json'
    if dest.exists():
        r=u.read(dest); assert r['protocol_sha256']==u.sha(CFG)
        for f,h in r['artifacts'].items(): assert u.sha(path/f)==h
        return r
    start=time.monotonic(); sp=source(name,j); sr=u.read(sp)
    marked=np.load(sp.parent/'candidate.npz',allow_pickle=False)['values']; n=len(marked); c=context(n)
    cp=control_path(n,a,l,j); cr=u.read(cp/'record.json'); z=dict(np.load(cp/'arrays.npz',allow_pickle=False))
    values=transform(marked,a,z); ids=z['ids']; pos=z['positions']
    side=u.read(sp.parent/'side.json'); key=bytes.fromhex(sr['key_hex']); payload=bytes.fromhex(sr['payload_hex'])
    m=instance(name,c,ids=ids); q=c['rep'].quantum
    matrices=[np.rint(v/q) for v in (values,z['unmarked'],z['other'])]
    detection={}; status='evaluated'; reason=None
    if name=='TabularMark' and a in ('delete','replace','multifaceted'):
        status='unsupported_receiver'; reason='original-access positional decoder lacks registered-original mapping for structural changes'
    else:
        try:
            decoded=[decode(m,c['x'],v,side,key,payload) for v in matrices]
            positive,clean,other=decoded; null=[]
            for k in range(59):
                badkey=seed(name,j,'wrong-key',k); badpayload=seed(name,j,'wrong-message',k)[:len(payload)]
                nullpayload=badpayload if name=='SelfID' else payload
                wrong=[decode(m,c['x'],v,side,badkey,nullpayload) for v in (matrices[1],matrices[0])]
                scores=[score(d) for d in wrong]
                item=dict(family=k,wrong_key_clean=scores[0],wrong_key_marked=scores[1])
                if 'bits' in positive:
                    alt=np.unpackbits(np.frombuffer(badpayload,np.uint8))
                    item['wrong_message']=float(np.mean(np.asarray(positive['bits'])==alt))
                    scores.append(item['wrong_message'])
                item['score']=max(scores)
                if 'paper_score' in positive:
                    item['paper_score']=max([d['paper_score'] for d in wrong]+[
                        float(np.mean(np.asarray(positive['paper_bits'])==alt))])
                null.append(item)
            detection=dict(positive=positive,unmarked=clean,other_data=other,null_trials=null,
                           validation=decision(positive,clean,other,null,sr['validation']['threshold']))
            if 'paper_validation' in sr and 'paper_score' in positive:
                detection['paper_validation']=decision(positive,clean,other,null,sr['paper_validation']['threshold'],'paper_score')
        except (IndexError,ValueError) as e:
            if len(pos)==n: raise
            status='unsupported_receiver'; reason=type(e).__name__+': '+str(e)
    pred=cover.predict(values,z['protected'],base.model()); std=np.where(c['rep'].std>0,c['rep'].std,1)
    bounds=(values<c['lo'])|(values>c['hi']); integer=values!=np.rint(values)
    task=cover.metrics(z['target'],pred)
    r=dict(method=name,dataset='D24',attack=a,level=l,repeat=j,status=status,reason=reason,
        support_rows=n,scored_rows=len(pos),source_record=u.rel(sp),source_sha256=u.sha(sp),
        control_record=u.rel(cp/'record.json'),protocol_sha256=u.sha(CFG),new_embedding=False,
        information_bits=sr.get('information_bits',getattr(m,'information_bits',None)),
        coded_bits=(len(detection['positive']['coded_bits']) if 'coded_bits' in detection.get('positive',{})
                    else panel()[name]['coded_bits']),
        side_bytes=(sp.parent/'side.json').stat().st_size,capability=sr.get('capability',getattr(m,'capability',{})),
        method_parameters=sr.get('method_parameters'),source_validation=sr['validation'],
        selected_numeric_cells=cr['selected_numeric_cells'],deleted_rows=cr['deleted_rows'],replaced_rows=cr['replaced_rows'],
        task_marked=task,task_control=cr['task_control'],
        accuracy_delta=task['accuracy']-cr['task_control']['accuracy'],
        macro_f1_delta=task['macro_f1']-cr['task_control']['macro_f1'],
        class_flips=int(np.count_nonzero(pred.argmax(1)!=z['prediction'].argmax(1))),
        prediction_rmse=float(np.sqrt(np.mean((pred-z['prediction'])**2))),
        watermark_changed_cells=int(np.count_nonzero(values!=z['unmarked'])),
        watermark_nrmse=float(np.sqrt(np.mean(((values-z['unmarked'])/std)**2))),
        watermark_max_abs=float(np.max(abs(values-z['unmarked']))),
        attack_changed_cells_retained=int(np.count_nonzero(values!=marked[pos])),
        bounds_violations=int(bounds.sum()),integer_violations=int(integer.sum()),
        stats_marked=stats(values),stats_control=cr['stats_control'],
        seconds=time.monotonic()-start,**detection)
    path.mkdir(parents=True,exist_ok=True)
    # Store recipe+hash rather than another copy of all attack arrays.
    r['candidate_sha256']=hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
    np.savez_compressed(path/'prediction.npz',probability=pred,indices=z['indices'])
    r['artifacts']={'prediction.npz':u.sha(path/'prediction.npz')}
    u.write(dest,r)
    return r

def job(name):
    for a,l in CASES:
        for j in range(3): one(name,a,l,j)
        print('DONE',name,a,l,flush=True)
    return name

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','prepare','run'])
    p.add_argument('--workers',type=int,default=4);p.add_argument('--methods',nargs='*');args=p.parse_args()
    if args.action=='preflight': preflight()
    elif args.action=='prepare': prepare()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(job,n) for n in (args.methods or panel())]): print('METHOD_COMPLETE',f.result(),flush=True)
