"""Survey-aligned tuple attacks with repeated attack randomization.

Reuses fixed successful baseline credentials; never selects or tunes on attacks.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import argparse
import hashlib
import json
import sys
import time
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_robustness_v1 as old
from scripts.rp1 import evaluation_revision_v1 as u
OUT=ROOT/'results/rp1_covertype_robustness_repeated_v2'
REPORT=ROOT/'reports/rp1_covertype_robustness_repeated_v2'
CFG=ROOT/'configs/rp1/covertype_robustness_repeated_v2/protocol.json'
REPEATS=30
UNSUPPORTED={'Farfoura-PEE','Medical-CP','SCPW','SDHSW','WATERMILL'}

def seed(*parts):return hashlib.sha256(json.dumps(['covertype-repeated-v2',*parts],separators=(',',':')).encode()).digest()
def rng(*parts):return np.random.default_rng(int.from_bytes(seed(*parts)[:8],'big'))

@lru_cache(None)
def eligible():
    result=defaultdict(list)
    for n in old.panel():
        for j in range(3):
            r=u.read(old.OUT/'execution'/n/'none/0'/f'r{j}'/'record.json')
            if r['validation']['detection_checks_pass']:result[n].append(j)
    assert len(result)==14 and sum(map(len,result.values()))==34
    return dict(result)

@lru_cache(None)
def realization(t):
    c=old.context(512); a=c['a'];pool=np.flatnonzero(a['split']==1)
    return rng(t,'rows').permutation(512),rng(t,'donors').choice(pool,512,replace=False)

def mapping(attack,level,t):
    order,donors=realization(t);n=512;cut=int(n*level/100)
    empty=np.array([],dtype=int);deleted=empty;updated=empty;replaced=empty;zeroed=empty
    if attack=='delete':deleted=order[:cut]
    elif attack=='update':updated=order[:cut]
    elif attack=='replace':replaced=order[:cut]
    elif attack=='zero':zeroed=order[:cut]
    elif attack=='multifaceted':
        d,up,ins=old.MIX[level];width=int(.30*n)
        deleted=order[:int(n*d/100)]
        updated=order[width:width+int(n*up/100)]
        replaced=order[2*width:2*width+int(n*ins/100)]
    else:raise ValueError(attack)
    assert not set(deleted)&set(updated) and not set(deleted)&set(replaced) and not set(updated)&set(replaced)
    keep=np.flatnonzero(~np.isin(np.arange(n),deleted));c=old.context(n)
    indices=c['idx'].copy();indices[replaced]=donors[replaced]
    return dict(deleted=deleted,updated=updated,replaced=replaced,zeroed=zeroed,keep=keep,donors=donors,indices=indices[keep])

def transform(values,z):
    y=values.copy();a=old.context(512)['a']
    y[z['updated']]=a['values'][z['donors'][z['updated']]]
    y[z['zeroed']]=0
    y[z['replaced']]=a['values'][z['donors'][z['replaced']]]
    return y[z['keep']]

def prepare():
    if CFG.exists():return lock()
    old.lock();chosen=eligible();c=old.context(512)
    files={Path(__file__),ROOT/'scripts/rp1/covertype_robustness_v1.py',old.PDF,old.CFG,
           old.base.cover.DATA/'prepared.npz',old.base.cover.DATA/'model.npz'}
    # Include actual dynamically loaded implementation files verified in v1.
    runtime=u.read(old.OUT/'verified_runtime_sources.json')['files']
    for p,h in runtime.items():assert u.sha(ROOT/p)==h,p
    files.update(ROOT/p for p in runtime)
    for n,jj in chosen.items():
        for j in jj:
            files.update(old.source(n,j).parent/f for f in ('record.json','candidate.npz','side.json'))
    files.update(old.OUT/'execution'/n/'none/0'/f'r{j}'/'record.json' for n in old.panel() for j in range(3))
    for t in range(REPEATS):
        order,donors=realization(t)
        assert np.all(c['a']['split'][donors]==1)
        assert not set(c['a']['group_ids'][donors])&set(c['a']['group_ids'][c['idx']])
        for a in old.ATTACKS:
            previous=None
            for l in old.LEVELS:
                z=mapping(a,l,t)
                if previous is not None:
                    for field in ('deleted','updated','replaced','zeroed'):assert set(previous[field])<=set(z[field])
                previous=z
    u.write(CFG,dict(version='covertype-repeated-attacks-v2',eligible=chosen,registered_methods=27,
        baseline_ineligible=[n for n in old.panel() if n not in chosen],baseline_rule='v1 unattacked full checks pass; fixed before new random attacks',
        dataset='D24 Forest CoverType',input_rows=512,source_rows=581012,new_embeddings=0,reused_embeddings=34,
        survey_source=u.rel(old.PDF),survey_locators='III.C; PDF12 Figure4 /27981; PDF13 Figure5 and Table11 /27982',
        survey_known='five attack types;10/30/50/70/90%;figures use tuple percentages; straight segments between points',
        survey_not_reported='complete detection-rate numerator/denominator and repeat counts; exact selected fields, update generation and ID handling',
        repetitions_per_credential=REPEATS,attacks=old.ATTACKS,levels=old.LEVELS,mixed_components=old.MIX,
        units='original record count for every attack; floor(n*p/100)',
        update='all10 editable numeric fields of selected records replaced by a real development donor numeric row; original public ID, label and categorical fields retained',
        zero='all10 editable numeric fields of selected records set to zero; no repair',
        replace='remove selected records and insert real development records with their IDs, numeric/categorical fields and labels',
        mixed='disjoint nested deletion/update/replacement sets; update then delete/replace, Table11 components; categorical fields and labels only change on replacement',
        randomization='30 independent attack seeds shared across methods and credentials; nested record sets across intensities; paired controls',
        detector='unchanged original side info, credential and calibrated threshold; correct-key acceptance separate from exact message and negatives',
        negatives='per attack seed: clean and other-content under correct key; one wrong-key family=max(clean/marked wrong-key, wrong-message); no new all-checks gate',
        inference='conditional on these fixed successful baseline credentials, fixed512 rows and declared attack sampler; observations across credentials share attack seeds',
        interval='per-credential exact binomial CI at1-alpha/K, averaged endpoints; Bonferroni simultaneous coverage for conditional mean; no independence across credentials assumed',
        task='paired fixed classifier at prespecified attack seed0 only; no task inference for seeds1..29',
        unsupported={n:'no compact-row index remapping in current decoder: deletion and multifaceted' for n in UNSUPPORTED},
        no_smoothing=True,no_threshold_tuning=True,
        frozen_files={u.rel(p):u.sha(p) for p in sorted(files)}))
    print('FROZEN',len(files),'files;',34*25*30,'planned attack observations',flush=True)

def lock():
    p=u.read(CFG)
    for f,h in p['frozen_files'].items():assert u.sha(ROOT/f)==h,f
    return p

def execute(n,j):
    path=OUT/'execution'/n/f'r{j}.json'
    if path.exists():
        r=u.read(path);assert r['protocol_sha256']==u.sha(CFG);return n,j,len(r['observations'])
    start=time.monotonic();sp=old.source(n,j);sr=u.read(sp);side=u.read(sp.parent/'side.json')
    c=old.context(512);a=c['a'];values=np.load(sp.parent/'candidate.npz',allow_pickle=False)['values']
    key=bytes.fromhex(sr['key_hex']);payload=bytes.fromhex(sr['payload_hex'])
    threshold=u.read(old.OUT/'execution'/n/'none/0'/f'r{j}'/'record.json')['validation']['threshold']
    other=c['rep'].decode(c['rep'].encode(a['values'][c['neg']]));obs=[];tasks=[];unsupported=[]
    for attack in old.ATTACKS:
        for level in old.LEVELS:
            if n in UNSUPPORTED and attack in ('delete','multifaceted'):
                unsupported.append(dict(attack=attack,level=level,status='unsupported_receiver',planned_repeats=REPEATS));continue
            for t in range(REPEATS):
                z=mapping(attack,level,t);marked=transform(values,z);clean=transform(c['represented'],z);different=transform(other,z)
                ids=a['row_ids'][z['indices']];m=old.instance(n,c,ids=ids)
                matrices=[np.rint(v/c['rep'].quantum) for v in (marked,clean,different)]
                d,cl,ot=[old.decode(m,c['x'],v,side,key,payload) for v in matrices]
                badkey=seed(n,j,t,'wrong-key');badpayload=seed(n,j,t,'wrong-message')[:len(payload)]
                wk=[old.decode(m,c['x'],v,side,badkey,payload)['score'] for v in (matrices[0],matrices[1])]
                alt=float(np.mean(np.asarray(d['bits'])==np.unpackbits(np.frombuffer(badpayload,np.uint8)))) if 'bits' in d else None
                row=dict(attack=attack,level=level,attack_seed=t,score=d['score'],detected=bool(d['score']>=threshold),
                    ber=d.get('message_ber'),full_message=d.get('payload_match'),erasures=d.get('erased_bits'),bits=d.get('bits'),
                    clean_score=cl['score'],other_score=ot['score'],clean_accepted=bool(cl['score']>=threshold),other_accepted=bool(ot['score']>=threshold),
                    wrong_key_marked=wk[0],wrong_key_clean=wk[1],wrong_message=alt,
                    wrong_family_accepted=bool(max(wk+([alt] if alt is not None else []))>=threshold),
                    remaining_rows=len(marked),deleted_rows=len(z['deleted']),updated_rows=len(z['updated']),
                    replaced_rows=len(z['replaced']),zeroed_rows=len(z['zeroed']),
                    candidate_sha256=hashlib.sha256(marked.tobytes()).hexdigest())
                obs.append(row)
                if t==0:
                    probabilities=[old.cover.predict(v,a['protected'][z['indices']],old.base.model()) for v in (marked,clean)]
                    metrics=[old.cover.metrics(a['target'][z['indices']],p) for p in probabilities]
                    tasks.append(dict(attack=attack,level=level,attack_seed=0,scored_rows=len(marked),
                        marked=metrics[0],clean=metrics[1],accuracy_delta=metrics[0]['accuracy']-metrics[1]['accuracy'],
                        class_flips=int(np.count_nonzero(probabilities[0].argmax(1)!=probabilities[1].argmax(1))),
                        changed_cells=int(np.count_nonzero(marked!=clean))))
            print('DONE',n,j,attack,level,flush=True)
    result=dict(method=n,credential=j,threshold=threshold,source_record=u.rel(sp),source_sha256=u.sha(sp),
        protocol_sha256=u.sha(CFG),new_embedding=False,observations=obs,task_seed0=tasks,
        unsupported=unsupported,seconds=time.monotonic()-start)
    u.write(path,result);return n,j,len(obs)

def interval(success,total,alpha):
    return (0. if success==0 else float(beta.ppf(alpha/2,success,total-success+1)),
            1. if success==total else float(beta.ppf(1-alpha/2,success+1,total-success)))

def report():
    lock();results=[u.read(OUT/'execution'/n/f'r{j}.json') for n,jj in eligible().items() for j in jj]
    by=defaultdict(list);detail=[];tasks=[];unsupported=[]
    for r in results:
        for row in r['observations']:
            detail.append(dict(method=r['method'],credential=r['credential'],**row))
            by[(r['method'],row['attack'],row['level'],r['credential'])].append(row)
        tasks += [dict(method=r['method'],credential=r['credential'],**t) for t in r['task_seed0']]
        unsupported += [dict(method=r['method'],credential=r['credential'],**t) for t in r['unsupported']]
    main=[];coverage=[]
    for n in old.panel():
        jj=eligible().get(n,[])
        coverage.append(dict(method=n,baseline_full_pass=len(jj),baseline_total=3,
            status='repeat_attack_evaluated' if jj else 'baseline_not_qualified_for_conditional_robustness',
            tested_credentials=jj,not_a_method_exclusion=True))
        if not jj:continue
        for attack in old.ATTACKS:
            for level in old.LEVELS:
                groups=[by[(n,attack,level,j)] for j in jj];rr=[r for group in groups for r in group]
                if not rr:
                    main.append(dict(method=n,attack=attack,level=level,baseline_qualified=len(jj),status='unsupported_receiver',observations=0));continue
                assert all(len(g)==REPEATS for g in groups)
                intervals=[interval(sum(r['detected'] for r in g),REPEATS,.05/len(jj)) for g in groups]
                bers=[r['ber'] for r in rr if r['ber'] is not None]
                main.append(dict(method=n,attack=attack,level=level,baseline_qualified=len(jj),status='evaluated',observations=len(rr),
                    attack_seeds=REPEATS,detected=sum(r['detected'] for r in rr),
                    detection_rate=np.mean([r['detected'] for r in rr]),conditional_ci95_low=np.mean([v[0] for v in intervals]),
                    conditional_ci95_high=np.mean([v[1] for v in intervals]),
                    ber_mean=np.mean(bers) if bers else None,ber_q10=np.quantile(bers,.1) if bers else None,ber_q90=np.quantile(bers,.9) if bers else None,
                    full_message_rate=np.mean([r['full_message'] for r in rr]) if bers else None,
                    clean_accept_rate=np.mean([r['clean_accepted'] for r in rr]),other_accept_rate=np.mean([r['other_accepted'] for r in rr]),
                    wrong_family_accept_rate=np.mean([r['wrong_family_accepted'] for r in rr])))
    u.csvwrite(REPORT/'main_table.csv',main);u.csvwrite(REPORT/'method_coverage.csv',coverage)
    u.csvwrite(REPORT/'attack_details.csv',detail);u.csvwrite(REPORT/'task_seed0.csv',tasks);u.csvwrite(REPORT/'unsupported.csv',unsupported)
    summary=dict(registered_methods=27,eligible_methods=14,eligible_credentials=34,repeats=30,
        planned_observations=25500,evaluated_observations=len(detail),unsupported_observations=sum(r['planned_repeats'] for r in unsupported),
        task_seed0_evaluations=len(tasks),new_embeddings=0,input_rows=512,zero_watermark_attacks=0)
    assert summary['evaluated_observations']+summary['unsupported_observations']==25500
    u.write(OUT/'summary.json',summary);print('SUMMARY',summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','report']);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='report':report()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(execute,n,j) for n,jj in eligible().items() for j in jj]):print('COMPLETE',f.result(),flush=True)
