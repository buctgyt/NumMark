"""Matched payload and nested input-size contrasts; frozen v4 methods unchanged."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import image_payload_v4 as old
OUT=ROOT/'results/rp1_comparison_conditions_v1'
CFG=ROOT/'configs/rp1/comparison_conditions_v1'
REPORT=ROOT/'reports/rp1_comparison_conditions_v1'
read,write,sha=old.read,old.write,old.sha
SIZES=(512,1024,2048)
SCALE_METHODS=(old.methods.DCT,old.methods.ZHOU,old.methods.HU)
MESSAGE_METHODS=(old.methods.ZHOU,old.methods.SARD)
REPEATS,NULLS=old.base.REPEATS,old.base.NULLS


def seed(*parts):
    return hashlib.sha256(json.dumps(('comparison-conditions-v1',*parts),separators=(',',':')).encode()).digest()


def payload_bits(did,phase,repeat):
    return np.unpackbits(np.frombuffer(old.seed(did,phase,repeat,'payload')[:8],np.uint8))


def message(kind,ones,identity):
    """Fixed-weight random or four-neighbour connected foreground, both 64 bits.

    Generator probabilities and effective entropy differ; fixed length/weight do
    not imply equal information capacity. Coordinates are canonical sorted IDs.
    """
    rng=np.random.default_rng(int.from_bytes(seed('message',kind,*identity)[:8],'big'))
    if kind=='random':
        bits=np.zeros(64,np.uint8);bits[rng.choice(64,ones,replace=False)]=1
        return bits
    assert kind=='structured' and 0<ones<64
    cells={int(rng.integers(64))}
    while len(cells)<ones:
        frontier=set()
        for v in cells:
            i,j=divmod(v,8)
            for di,dj in ((0,1),(0,-1),(1,0),(-1,0)):
                u,w=i+di,j+dj
                if 0<=u<8 and 0<=w<8 and u*8+w not in cells:frontier.add(u*8+w)
        choices=sorted(frontier);cells.add(choices[int(rng.integers(len(choices)))])
    bits=np.zeros(64,np.uint8);bits[list(cells)]=1
    return bits


def wrong_message(kind,bits,phase,repeat,k):
    for attempt in range(100):
        wrong=message(kind,int(bits.sum()),('D15',phase,repeat,'wrong',k,attempt))
        if not np.array_equal(wrong,bits):return wrong
    raise RuntimeError('Failed to generate distinct matched negative')


def message_diagnostics(bits):
    a=np.asarray(bits).reshape(8,8)
    return dict(bit_length=64,ones=int(a.sum()),
        neighbour_disagreements=int(np.count_nonzero(a[1:]!=a[:-1])+np.count_nonzero(a[:,1:]!=a[:,:-1])),
        adjacency_edges=112)


@lru_cache(None)
def context(did,phase,size=0):
    c=dict(old.context(did,phase))
    if did=='D15' or size==512:return c
    assert did=='D24' and size in SIZES
    # Preserve BOTH original positive and negative512 blocks. Extend from unused
    # rows, so large positive supports never include an old negative example.
    a=c['a'];pool=np.flatnonzero(a['split']==old.base.PHASES[phase])
    rest=np.setdiff1d(pool,np.r_[c['idx'],c['neg']])
    rng=np.random.default_rng(int.from_bytes(seed('scale-support',phase)[:8],'big'))
    rest=rng.permutation(rest);extra=size-512;reserve=max(SIZES)-512
    assert len(rest)>=2*reserve
    idx=np.sort(np.r_[c['idx'],rest[:extra]])
    neg=np.sort(np.r_[c['neg'],rest[reserve:reserve+extra]])
    raw=a['values'][idx];ticks=c['rep'].encode(raw)
    c.update(idx=idx,neg=neg,raw=raw,ticks=ticks,x=ticks,
        represented=c['rep'].decode(ticks).astype(raw.dtype),
        ids=a.get('row_ids',np.arange(len(a['values'])))[idx].astype(str))
    assert not set(idx)&set(neg)
    return c


def evaluate_scale(phase,values,size):
    c=context('D24',phase,size);a=c['a'];prior=old.base.prior
    saved=np.load(prior.directory('D24')/f'{phase}_prediction.npz',allow_pickle=False)
    rows=saved['indices'];prob=saved['probability'].copy();loc=np.searchsorted(rows,c['idx'])
    np.testing.assert_array_equal(rows[loc],c['idx'])
    pred=prior.cover.predict(values,a['protected'][c['idx']],prior.model());prob[loc]=pred
    return dict(metrics=prior.cover.metrics(a['target'][rows],prob),
        support_metrics=prior.cover.metrics(a['target'][c['idx']],pred),
        full_scored_samples=len(rows),affected_scored_samples=len(c['idx']),
        prediction_scope='saved support probabilities; unchanged full predictions reused'),pred


def control_path(did,phase,size=0):
    return old.base.control_directory(did,phase) if did=='D15' or size==512 else OUT/'controls'/did/str(size)/phase


@lru_cache(None)
def control(did,phase,size=0):
    p=control_path(did,phase,size);r=read(p/'record.json')
    assert sha(p/'arrays.npz')==r['arrays_sha256']
    return r,dict(np.load(p/'arrays.npz',allow_pickle=False))


def profiles():
    return [('message',n,k) for n in MESSAGE_METHODS for k in ('random','structured')]+[('scale',n,str(s)) for n in SCALE_METHODS for s in SIZES]


def location(track,name,setting,phase,j):
    return OUT/'execution'/track/name/str(setting)/phase/f'r{j}'


def prepare():
    if (CFG/'protocol.json').exists():return lock()
    frozen=old.lock()['frozen_files'].copy()
    frozen[str((old.CFG/'protocol.json').relative_to(ROOT))]=sha(old.CFG/'protocol.json')
    for p in (Path(__file__),ROOT/'tests/test_comparison_conditions_v1.py'):frozen[str(p.relative_to(ROOT))]=sha(p)
    mapping={}
    for phase in old.base.PHASES:
        mapping[phase]={}
        for size in SIZES:
            c=context('D24',phase,size);p=control_path('D24',phase,size)
            if size>512:
                raw,rp=evaluate_scale(phase,c['raw'],size);represented,bp=evaluate_scale(phase,c['represented'],size)
                p.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(p/'arrays.npz',indices=c['idx'],negative_indices=c['neg'],represented=c['represented'],original_prediction=rp,represented_prediction=bp)
                write(p/'record.json',dict(original_task=raw,represented_task=represented,
                    representation=c['rep'].to_dict(),field_budget_ticks=c['budget'].tolist(),arrays_sha256=sha(p/'arrays.npz')))
            control('D24',phase,size)
            for f in p.glob('*'):
                if f.is_file():frozen[str(f.relative_to(ROOT))]=sha(f)
            mapping[phase][str(size)]=dict(indices=c['idx'].tolist(),negative_indices=c['neg'].tolist())
        for track,name,setting in profiles():
            if track=='message' or setting=='512':
                did='D15' if track=='message' else 'D24'
                for j in range(REPEATS[phase]):
                    p=old.location(did,name,phase,j)
                    for f in p.iterdir():
                        if f.is_file():frozen[str(f.relative_to(ROOT))]=sha(f)
    write(CFG/'mapping.json',mapping);frozen[str((CFG/'mapping.json').relative_to(ROOT))]=sha(CFG/'mapping.json')
    write(CFG/'protocol.json',dict(version='comparison-conditions-v1',profiles=profiles(),
        scope='Two targeted diagnostics; same existing methods/data sources, no new all-dataset embedding or attack sweep.',
        prior_results_seen=True,parameter_tuning=False,information='64 serialized message bits; fixed-weight structured family has different entropy, no equal-entropy claim',
        message='Hydraulic Zhou/Sardroudi: same v4 keys/input and fixed original random payload versus connected foreground with same weight; compare native before/after',
        message_negatives='matched generator and per-repeat weight, exclude exact true message;39cal/59val; recompute wrong-key views; random artifacts/task reused',
        message_thresholds='each type and decoder separately calibrated; cross-generator scores never pooled',
        scale='CoverType DCT/Zhou/Hu512,1024,2048; positive and negative independently nested, original512 each retained; same v4 messages and keys at each size',
        scale_thresholds='calibrate separately by size, same39/59 original random negative seeds; no val/attack tuning',
        task='fixed existing models; full phase plus all modified support and common original512 scores; no training',
        repeats=REPEATS,null_families=NULLS,planned_records=91,new_embeddings=56,reused_embeddings=35,
        new_attack_runs=0,new_training_runs=0,stopping='run frozen13 profiles; all outcomes retained, no favorable size/message selection',
        uncertainty='3 credential repeats on fixed inputs; sizes nested not independent; fixed-weight wrong-message draws conditional; descriptive only',
        frozen_files=frozen))
    print('PREPARED',len(frozen),'files;91 records;56 new embeddings',flush=True)


def lock():
    p=read(CFG/'protocol.json')
    for f,h in p['frozen_files'].items():assert sha(ROOT/f)==h,f
    return p


def one(track,name,setting,phase,j):
    path=location(track,name,setting,phase,j)
    if (path/'record.json').exists():
        r=read(path/'record.json');assert r['protocol_sha256']==sha(CFG/'protocol.json');return r
    did='D15' if track=='message' else 'D24';size=0 if track=='message' else int(setting)
    source=old.location(did,name,phase,j)/'record.json'
    if track=='scale' and size==512:
        sr=read(source)
        r=dict(sr,track=track,setting=setting,new_embedding=False,task_reused=True,
            source_record=str(source.relative_to(ROOT)),source_sha256=sha(source),
            protocol_sha256=sha(CFG/'protocol.json'),artifact_directory=str(source.parent.relative_to(ROOT)))
        write(path/'record.json',r);return r
    start=time.monotonic();c=context(did,phase,size);method=old.instance(name,c)
    key=old.seed(did,phase,j,'key');bits=payload_bits(did,phase,j)
    if track=='message' and setting=='structured':bits=message(setting,int(bits.sum()),(did,phase,j,'positive'))
    payload=np.packbits(bits).tobytes();reuse=track=='message' and setting=='random'
    if reuse:
        sr=read(source);values=np.load(source.parent/'candidate.npz',allow_pickle=False)['values']
        side=read(source.parent/'side.json');diag=sr['diagnostics'];task=sr['task']
        artifact_directory=source.parent;checks={k:sr[k] for k in ('budget_pass','field_constraints_pass','changed_cells','max_tick_change','projection_changed_cells','watermark_normalized_rmse')}
        embed_seconds=0.
    else:
        t=time.monotonic();proposal,side,diag=method.embed(c['x'],key,payload);embed_seconds=time.monotonic()-t
        values=c['rep'].decode(c['rep'].project(proposal.reshape(c['ticks'].shape),c['ticks'],10)).astype(c['raw'].dtype)
        path.mkdir(parents=True,exist_ok=True);np.savez_compressed(path/'candidate.npz',indices=c['idx'],values=values);write(path/'side.json',side)
        values=np.load(path/'candidate.npz',allow_pickle=False)['values'];side=read(path/'side.json')
        task,pred=(old.evaluate(did,phase,values) if track=='message' else evaluate_scale(phase,values,size))
        np.savez_compressed(path/'prediction.npz',prediction=pred)
        artifact_directory=path;checks=old.base.existing.checks(c,values,proposal)
    y=c['rep'].encode(values).reshape(c['x'].shape);other=c['rep'].encode(c['a']['values'][c['neg']]).reshape(c['x'].shape)
    t=time.monotonic();positive,clean,different=[old.detect_case(method,c['x'],a,side,key,payload) for a in (y,c['x'],other)]
    detection_seconds=time.monotonic()-t
    if reuse:
        for d,s in ((positive,'positive'),(clean,'unmarked'),(different,'other_data')):assert d==sr[s]
    null=[]
    for k in range(NULLS[phase]):
        bad=old.seed(did,phase,j,'wrong-key',k)
        decoded=[old.detect_case(method,c['x'],a,side,bad,payload) for a in (c['x'],y)]
        wrong=(wrong_message(setting,bits,phase,j,k) if track=='message' else np.unpackbits(np.frombuffer(old.seed(did,phase,j,'wrong-message',k)[:8],np.uint8)))
        scores=[d['score'] for d in decoded]+[float(np.mean(np.asarray(positive['bits'])==wrong))]
        nscores=[d['paper_score'] for d in decoded]+[float(np.mean(np.asarray(positive['paper_bits'])==wrong))]
        if reuse:
            assert scores[0]==sr['null_trials'][k]['unmarked_score'] and scores[1]==sr['null_trials'][k]['marked_score']
        null.append(dict(family=k,unmarked_score=scores[0],marked_score=scores[1],wrong_message_score=scores[2],
            native_components=nscores,score=max(scores),paper_score=max(nscores),wrong_message_hex=np.packbits(wrong).tobytes().hex()))
    r=dict(dataset=did,method=name,phase=phase,repeat=j,track=track,setting=setting,status='evaluated_including_failures',
        key_hex=key.hex(),payload_hex=payload.hex(),information_bits=64,coded_bits=112 if name==old.methods.ZHOU else 64,
        new_embedding=not reuse,task_reused=reuse,source_record=str(source.relative_to(ROOT)) if reuse else None,
        source_sha256=sha(source) if reuse else None,artifact_directory=str(artifact_directory.relative_to(ROOT)),
        message_diagnostics=message_diagnostics(bits),parameters=method.p,capability=method.capability,
        positive=positive,unmarked=clean,other_data=different,null_trials=null,diagnostics=diag,task=task,
        support_samples=len(c['idx']),numerical_rows=len(c['x']),support_shape=list(c['raw'].shape),
        embed_seconds=embed_seconds,detection_three_inputs_seconds=detection_seconds,
        side_bytes=(artifact_directory/'side.json').stat().st_size,**checks)
    if phase=='validation':
        cal=[read(location(track,name,setting,'calibration',i)/'record.json') for i in range(3)]
        for target,score in (('validation','score'),('paper_validation','paper_score')):
            threshold=float(np.nextafter(max(v for a in cal for v in [a['unmarked'][score],a['other_data'][score]]+[n[score] for n in a['null_trials']]),np.inf))
            r[target]=old.base.existing.decisions(*[dict(d,score=d[score]) for d in (positive,clean,different)],[dict(n,score=n[score]) for n in null],threshold)
    r.update(seconds=time.monotonic()-start,protocol_sha256=sha(CFG/'protocol.json'),
        artifacts={f:sha(artifact_directory/f) for f in ('candidate.npz','side.json','prediction.npz')})
    write(path/'record.json',r)
    print(track,name,setting,phase,j,'score',positive['score'],'native',positive['paper_score'],'new',not reuse,flush=True)
    return r


def job(profile):
    for phase in old.base.PHASES:
        for j in range(REPEATS[phase]):one(*profile,phase,j)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        lock()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(job,pr) for pr in profiles()]):f.result()
