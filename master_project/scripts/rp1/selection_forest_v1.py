"""Small fixed-budget parameter/attack/utility experiment; old artifacts read-only.

Common 512-row support; QIM strength 2/5/10 and ATBaM gamma 1/2/4.
One fixed validation credential r2, three separate calibration credentials.
Reuses baseline candidates and raw attack scores, recalibrates all profiles under
one declared negative-family policy. No selection on attack or utility outcomes.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_study_common_v1 as u
from scripts.rp1 import covertype_expansion_v1 as base
from scripts.rp1 import prepare_covertype_v1 as cover
from watermark.benchmark.parameter_tradeoff_v1 import atbam
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import upper_binomial

OUT=u.OUT/'forest'; CFG=u.CFG/'forest_protocol.json'
ATTACKS=('delete','update','replace','zero','multifaceted'); LEVELS=(10,30,50,70,90)
MIX={10:(3,3,4),30:(10,10,10),50:(16,16,18),70:(20,20,30),90:(30,30,30)}
PROFILES=[('QIM',v) for v in (2,5,10)]+[('ATBaM-adapted',v) for v in (1,2,4)]

def seed(*p):return hashlib.sha256(json.dumps(['selection-forest-v1',*p],separators=(',',':')).encode()).digest()
def old_seed(*p):return hashlib.sha256(json.dumps(['covertype-repeated-v2',*p],separators=(',',':')).encode()).digest()
def old_rng(*p):return np.random.default_rng(int.from_bytes(old_seed(*p)[:8],'big'))
def tag(n,v):return n+'/'+str(v)
def source(n,phase,r):
    folder='rp1_covertype_expansion_v1' if n=='QIM' else 'rp1_image_payload_v2'
    return ROOT/'results'/folder/'execution/D24'/n/phase/f'r{r}'/'record.json'
def context(phase):return base.context('D24',phase)
def instance(n,v,c,ids=None):
    ids=c['ids'] if ids is None else ids
    if n=='ATBaM-adapted':return atbam(ids,v,0)
    # QIM uses flattened values, not row IDs. Preserve its registered context
    # even when the detector receives a shortened table after deletion.
    m=base.instance(n,'D24',c['phase'],x=c['x'],ids=c['ids'])
    m.p['strength']=float(v)  # Projection still uses the same fixed cap=10.
    return m
def decode(m,x,y,s,k,p):return detect_case(m,x,y,s,k,p)
def frozen():
    d=u.read(CFG)
    for p,h in d['sources'].items():assert u.sha(ROOT/p)==h,p
    return d
def prepare():
    if CFG.exists():return frozen()
    paths={Path(__file__),Path(u.__file__),Path(base.__file__),Path(cover.__file__),
           cover.DATA/'prepared.npz',cover.DATA/'model.npz',cover.DATA/'metadata.json',
           ROOT/'scripts/rp1/covertype_robustness_repeated_v2.py'}
    for n in ('QIM','ATBaM-adapted'):
        for phase,rr in [('calibration',range(3)),('validation',[2])]:
            for r in rr:
                p=source(n,phase,r)
                paths.update(p.parent/f for f in ('record.json','candidate.npz','side.json'))
        paths.add(ROOT/'results/rp1_covertype_robustness_repeated_v2/execution'/n/'r2.json')
    paths.update((ROOT/'src/watermark/benchmark').glob('*.py'))
    paths.update((ROOT/'SciWaterBench/owb').glob('*.py'))
    c=context('validation');a=c['a']
    assert c['x'].shape==(512,10)
    for phase in ('development','calibration','validation'):
        cc=context(phase)
        for n in ('QIM','ATBaM-adapted'):
            if phase=='development':continue
            ar=np.load(source(n,phase,2).parent/'candidate.npz')
            np.testing.assert_array_equal(ar['indices'],cc['idx'])
    assert not set(context('calibration')['idx'])&set(c['idx'])
    d=dict(version='selection-forest-v1',profiles=PROFILES,input_rows=512,
        numerical_fields=10,information_bits=64,validation_credential=2,
        credential_selection='r2 is in both historical unattacked eligible sets, fixed before this parameter experiment; no population/key-generalization claim',
        fixed_budget_ticks=np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10)),
        parameter_scope='within-method; identical keys, payload and input across parameter levels; payload bit patterns and native redundancy differ between methods',
        calibration='three calibration credentials, 39 wrong-key/message families each; threshold nextafter(max negative score,+inf); no validation/attack tuning',
        validation='59 independent wrong-key/message families; positive, clean, other-content and binomial upper<=.05 checked separately',
        attacks=ATTACKS,levels=LEVELS,attack_repeats=30,attack_masks='bit-identical sampler to covertype-repeated-v2',
        task='frozen classifier; both attacked-clean and attacked-marked at all30 seeds; same remaining/replacement IDs and labels',
        attack_negative_sampling='one shared wrong-key/message family per seed per profile, as historical attack protocol; empirical rates only',
        failed_profiles='all profiles retain baseline failures; attack responses diagnostic if baseline checks fail, never ranked as qualified robustness',
        curves='straight segments; no artificial smoothing or monotonic enforcement',
        sources={u.rel(p):u.sha(p) for p in sorted(paths)})
    u.write(CFG,d);return d

def path(n,v,phase,r):return OUT/n/str(v)/phase/f'r{r}'
def embed(n,v,phase,r):
    dest=path(n,v,phase,r);p=dest/'record.json'
    if p.exists():
        d=u.read(p);assert d['protocol_sha256']==u.sha(CFG)
        return d
    c=dict(context(phase),phase=phase);sr=u.read(source(n,phase,r));key=bytes.fromhex(sr['key_hex']);payload=bytes.fromhex(sr['payload_hex'])
    m=instance(n,v,c);x=c['x'];rep=c['rep'];reused=(n=='QIM' and v==10) or (n=='ATBaM-adapted' and v==1)
    if reused:
        candidate=np.load(source(n,phase,r).parent/'candidate.npz')['values'];side=u.read(source(n,phase,r).parent/'side.json')
        candidate_path=source(n,phase,r).parent/'candidate.npz';seconds=None;diag=sr.get('diagnostics',{});projection_changes=sr.get('projection_changed_cells')
    else:
        t=time.monotonic();proposal,side,diag=m.embed(x,key,payload);seconds=time.monotonic()-t
        projected=rep.project(proposal,x,10);candidate=rep.decode(projected).astype(c['raw'].dtype)
        projection_changes=int(np.count_nonzero(projected!=proposal));dest.mkdir(parents=True,exist_ok=True)
        candidate_path=dest/'candidate.npz';np.savez_compressed(candidate_path,indices=c['idx'],values=candidate)
        u.write(dest/'side.json',side)
    y=rep.encode(candidate);other=rep.encode(c['a']['values'][c['neg']])
    positive,cl,ot=[decode(m,x,z,side,key,payload) for z in (y,x,other)]
    if reused:
        assert np.isclose(positive['score'],sr['positive']['score'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(positive['bits'],sr['positive']['bits'])
    null=[]
    for j in range(39 if phase=='calibration' else 59):
        bk=seed(phase,r,j,'wrong-key');bp=np.unpackbits(np.frombuffer(seed(phase,r,j,'wrong-message')[:8],np.uint8))
        scores=[decode(m,x,z,side,bk,payload)['score'] for z in (x,y)]
        alt=float(np.mean(np.asarray(positive['bits'])==bp))
        null.append(dict(family=j,wrong_clean=scores[0],wrong_marked=scores[1],wrong_message=alt,score=max(*scores,alt)))
    diff=y-x;bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10))
    d=dict(method=n,value=v,phase=phase,credential=r,reused_candidate=reused,
           source_record=u.rel(source(n,phase,r)),candidate_path=u.rel(candidate_path),candidate_sha256=u.sha(candidate_path),
           side=side,side_bytes=len(json.dumps(u.clean(side),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()),
           parameters=m.p,positive=positive,unmarked=cl,other=ot,null_trials=null,diagnostics=diag,
           projection_changed_cells=projection_changes,budget_ticks=bound,
           budget_pass=bool((abs(diff)<=bound+1e-9).all()),field_pass=bool(np.isfinite(candidate).all() and (candidate>=c['lo']).all() and (candidate<=c['hi']).all() and np.array_equal(candidate,np.rint(candidate))),
           changed_fraction=float(np.mean(candidate!=c['represented'])),max_tick_change=float(abs(diff).max()),
           nrmse=float(np.sqrt(np.mean(((candidate-c['represented'])/rep.std)**2))),embed_seconds=seconds,
           input_sha256=u.fingerprint(x),payload_sha256=hashlib.sha256(payload).hexdigest(),
           protocol_sha256=u.sha(CFG))
    if phase=='validation':
        cal=[u.read(path(n,v,'calibration',i)/'record.json') for i in range(3)]
        threshold=float(np.nextafter(max(s for q in cal for s in [q['unmarked']['score'],q['other']['score']]+[z['score'] for z in q['null_trials']]),np.inf))
        wrong=sum(z['score']>=threshold for z in null)
        d['validation']=dict(threshold=threshold,positive=positive['score']>=threshold,clean=cl['score']>=threshold,other=ot['score']>=threshold,
            wrong_count=wrong,wrong_n=len(null),wrong_upper95=upper_binomial(wrong,len(null)))
        d['eligible']=bool(d['field_pass'] and d['budget_pass'] and positive['score']>=threshold and cl['score']<threshold and ot['score']<threshold and upper_binomial(wrong,len(null))<=.05)
        pr=cover.predict(candidate,c['a']['protected'][c['idx']],base.model());pc=cover.predict(c['represented'],c['a']['protected'][c['idx']],base.model())
        d['task_marked']=cover.metrics(c['a']['target'][c['idx']],pr);d['task_clean']=cover.metrics(c['a']['target'][c['idx']],pc)
        d['task_loss_pp']=100*(d['task_clean']['macro_f1']-d['task_marked']['macro_f1']);d['class_changes']=int((pr.argmax(1)!=pc.argmax(1)).sum())
    u.write(p,d);print('EMBED',n,v,phase,r,'reuse',reused,'score',positive['score'],flush=True)
    return d

@lru_cache(None)
def mapping(a,l,t):
    c=context('validation');pool=np.flatnonzero(c['a']['split']==1)
    order=old_rng(t,'rows').permutation(512);donors=old_rng(t,'donors').choice(pool,512,replace=False)
    empty=np.array([],int);deleted=empty;updated=empty;replaced=empty;zeroed=empty;cut=int(512*l/100)
    if a=='delete':deleted=order[:cut]
    elif a=='update':updated=order[:cut]
    elif a=='replace':replaced=order[:cut]
    elif a=='zero':zeroed=order[:cut]
    else:
        d,up,ins=MIX[l];width=int(.3*512)
        deleted=order[:int(512*d/100)];updated=order[width:width+int(512*up/100)];replaced=order[2*width:2*width+int(512*ins/100)]
    keep=np.flatnonzero(~np.isin(np.arange(512),deleted));idx=c['idx'].copy();idx[replaced]=donors[replaced]
    return dict(deleted=deleted,updated=updated,replaced=replaced,zeroed=zeroed,keep=keep,donors=donors,indices=idx[keep])
def transform(v,z):
    y=v.copy();data=context('validation')['a']['values']
    y[z['updated']]=data[z['donors'][z['updated']]];y[z['zeroed']]=0;y[z['replaced']]=data[z['donors'][z['replaced']]]
    return y[z['keep']]

@lru_cache(maxsize=750)
def attack_control(a,l,t):
    c=context('validation');z=mapping(a,l,t);clean=transform(c['represented'],z)
    probability=cover.predict(clean,c['a']['protected'][z['indices']],base.model())
    metric=cover.metrics(c['a']['target'][z['indices']],probability)
    return clean,probability,metric

def attack_profile(n,v):
    dest=OUT/n/str(v)/'attacks.json'
    if dest.exists():
        d=u.read(dest);assert d['protocol_sha256']==u.sha(CFG);return d
    r=u.read(path(n,v,'validation',2)/'record.json');sr=u.read(source(n,'validation',2));k=bytes.fromhex(sr['key_hex']);p=bytes.fromhex(sr['payload_hex'])
    c=dict(context('validation'),phase='validation');values=np.load(ROOT/r['candidate_path'])['values'];other=c['rep'].decode(c['rep'].encode(c['a']['values'][c['neg']]))
    oldrows={}
    if r['reused_candidate']:
        old=u.read(ROOT/'results/rp1_covertype_robustness_repeated_v2/execution'/n/'r2.json')
        assert old['source_sha256']==u.sha(source(n,'validation',2))
        oldrows={(d['attack'],d['level'],d['attack_seed']):d for d in old['observations']}
    threshold=r['validation']['threshold'];observations=[]
    for a in ATTACKS:
        for l in LEVELS:
            for t in range(30):
                z=mapping(a,l,t);marked=transform(values,z);clean,pc,mc=attack_control(a,l,t)
                old=oldrows.get((a,l,t));m=instance(n,v,c,ids=c['a']['row_ids'][z['indices']])
                matrices=[np.rint(q/c['rep'].quantum) for q in (marked,clean,transform(other,z))]
                if old:
                    assert hashlib.sha256(marked.tobytes()).hexdigest()==old['candidate_sha256']
                    # Replay one point per intensity to verify the decoder, not merely file existence.
                    if t==0:
                        check=decode(m,c['x'],matrices[0],r['side'],k,p)
                        assert abs(check['score']-old['score'])<1e-12
                    d=dict(score=old['score'],message_ber=old['ber'],payload_match=old['full_message'],erased_bits=old['erasures'])
                    cs,os=old['clean_score'],old['other_score'];neg=max(old['wrong_key_marked'],old['wrong_key_clean'],old['wrong_message'])
                else:
                    d,dc,do=[decode(m,c['x'],q,r['side'],k,p) for q in matrices];cs,os=dc['score'],do['score']
                    bk=old_seed(n,2,t,'wrong-key');bp=old_seed(n,2,t,'wrong-message')[:8]
                    wrong=[decode(m,c['x'],q,r['side'],bk,p)['score'] for q in matrices[:2]]
                    neg=max(*wrong,float(np.mean(np.asarray(d['bits'])==np.unpackbits(np.frombuffer(bp,np.uint8)))))
                pm=cover.predict(marked,c['a']['protected'][z['indices']],base.model());mm=cover.metrics(c['a']['target'][z['indices']],pm)
                observations.append(dict(method=n,value=v,attack=a,level=l,seed=t,baseline_eligible=r['eligible'],
                    score=d['score'],detected=bool(d['score']>=threshold),ber=d.get('message_ber'),erasures=d.get('erased_bits'),
                    clean_accepted=bool(cs>=threshold),other_accepted=bool(os>=threshold),wrong_family_accepted=bool(neg>=threshold),
                    clean_score=cs,other_score=os,wrong_score=neg,threshold=threshold,
                    task_clean_f1=mc['macro_f1'],task_marked_f1=mm['macro_f1'],task_loss_pp=100*(mc['macro_f1']-mm['macro_f1']),
                    class_changes=int((pm.argmax(1)!=pc.argmax(1)).sum()),scored_rows=len(marked),
                    changed_cells=int(np.count_nonzero(marked!=clean)),reused_attack_scores=bool(old)))
            print('ATTACK',n,v,a,l,flush=True)
    d=dict(method=n,value=v,baseline_eligible=r['eligible'],observations=observations,protocol_sha256=u.sha(CFG))
    u.write(dest,d);return d

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','embed','attack']);args=p.parse_args()
    prepare()
    if args.action=='prepare':return
    if args.action=='embed':
        for n,v in PROFILES:
            for r in range(3):embed(n,v,'calibration',r)
            embed(n,v,'validation',2)
    else:
        for n,v in PROFILES:attack_profile(n,v)

if __name__=='__main__':main()
