"""Equivalent receiver caches for the frozen main presence experiment.

No watermark, threshold, attack, random key or observation count changes.
"""
from pathlib import Path
import sys,hashlib,copy,argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import common_attacks_v1 as c
native_receiver=c.presence_receiver;native_eval=c.p_eval
B2={};TAB={};CHECKED=set()
ADDENDUM=ROOT/'configs/rp1/common_attacks_v1/presence_cache_addendum.json'

def receiver(o,context,z,name,did,donor_public=None):
    if name!='B2Mark':return native_receiver(o,context,z,name,did,donor_public)
    node=next(q for q in c.msg.m.nodes(o) if 'coords' in q.__dict__)
    if B2.get('o') is not o or B2.get('donors') is not donor_public:
        original=node.tags[node.tag_inverse]
        def tag(s):
            h=hashlib.sha256(str(s).encode()).digest()
            def digits(v):return (str(float(v)).replace('.','')+'00')[:2] if v else '00'
            return digits(int.from_bytes(h[:4],'big'))+digits(int.from_bytes(h[4:8],'big'))
        donor=np.array([tag(s) for s in donor_public]);tags,inverse=np.unique(np.r_[original,donor],return_inverse=True)
        B2.clear();B2.update(o=o,donors=donor_public,tags=tags,base=inverse[:len(original)],replacement=inverse[len(original):])
    out=c.forest.clone_receiver(o);target=next(q for q in c.msg.m.nodes(out) if 'coords' in q.__dict__)
    inverse=B2['base'].reshape(len(context['raw']),-1).copy()
    inverse[z['replaced']]=B2['replacement'].reshape(inverse.shape)[z['replaced']]
    target.tags=B2['tags'];target.tag_inverse=inverse[z['keep']].ravel()
    # Native tag names and grouping are exactly preserved, including after
    # compaction; unused cached tags cannot contribute to the score.
    return out

def evaluate(name,context,o,y,side,key,payload,threshold):
    if name!='TabularMark':return native_eval(name,context,o,y,side,key,payload,threshold)
    node=c.msg.m.nodes(o)[-1];p,nw,k=node.p['p'],node.p['nw'],node.p.get('k',500)
    token=(y.size,node.context,p,nw,k,key)
    try:
        lib=c.legacy('tabularmark_v3')
        if token not in TAB:
            indices,seeds=lib.schedule(y.size,nw,key,node.context,k)
            memberships=np.zeros((nw,k),bool)
            for i,s in enumerate(seeds):
                _,green,edges=lib.partition(s,p,k);memberships[i,green]=True
            TAB[token]=(indices,edges,memberships)
        indices,edges,memberships=TAB[token]
        if context['x'].shape!=y.shape:raise ValueError('Aligned, equal-size Original and suspect required')
        diffs=y.ravel()[indices]-context['x'].ravel()[indices]
        bins=np.minimum(np.searchsorted(edges,diffs,side='right')-1,k-1)
        valid=np.isfinite(diffs)&(diffs>=-p)&(diffs<=p)
        hits=int(np.count_nonzero(valid & memberships[np.arange(nw),np.maximum(bins,0)]))
        score=float(2*(hits-.5*nw)/np.sqrt(nw))
        result=dict(status='evaluated',score=score,accepted=bool(score>=threshold))
        if token not in CHECKED:
            expected=native_eval(name,context,o,y,side,key,payload,threshold)
            assert result==expected,(result,expected);CHECKED.add(token)
        return result
    except AssertionError:raise
    except Exception as e:return dict(status='detector_failure',score=None,accepted=None,error=repr(e))

def install():c.presence_receiver=receiver;c.p_eval=evaluate

def one(job,probe=False):
    B2.clear();TAB.clear();CHECKED.clear();install()
    if probe and job['method']=='B2Mark':
        context,o,r,w,side,key,payload=c.pres.build(job,job['records'][0]);threshold=r.get('validation',r.get('detection_validation'))['threshold']
        z0=c.forest.mapping(context,'replace',90,0)
        ids=o.ds.metadata['row_ids'];donors=c.donor_ids(context,ids,z0,job['dataset'])
        checks=[]
        for attack in c.ATTACKS:
            z=c.forest.mapping(context,attack,50,0);values=c.forest.transform(context,w,z);y=context['rep'].encode(values).reshape(-1,context['x'].shape[-1])
            optimized=receiver(o,context,z,job['method'],job['dataset'],donors);native=native_receiver(o,context,z,job['method'],job['dataset'],donors)
            a=c.msg.m.nodes(optimized)[-1];b=c.msg.m.nodes(native)[-1]
            assert np.array_equal(a.tags[a.tag_inverse],b.tags[b.tag_inverse])
            for kk in (key,hashlib.sha256(key+b'cache-equivalence').digest()):
                got=native_eval(job['method'],context,optimized,y,side,kk,payload,threshold)
                expected=native_eval(job['method'],context,native,y,side,kk,payload,threshold)
                assert got==expected;checks.append(dict(attack=attack,key='correct' if kk==key else 'wrong',score=got['score']))
        return dict(config_id=job['config_id'],checks=checks,status='passed')
    r=c.work(job,probe)
    return dict(config_id=job['config_id'],status=r['status'],seconds=r.get('seconds'))

def main(probe,workers):
    protocol=c.msg.A.read(c.CFG);jobs=[j for j in protocol['jobs'] if j['kind']=='presence']
    if probe:
        jobs=[j for j in jobs if j['method'] in ('B2Mark','TabularMark')]
        c.write(ADDENDUM,dict(status='frozen_before_cached_resume',base_protocol_sha256=c.msg.A.sha(c.CFG),implementation=c.msg.rel(Path(__file__)),implementation_sha256=c.msg.A.sha(Path(__file__)),
            changes='Cache unchanged native B2Mark public-ID tags; cache unchanged native TabularMark partitions per size/context/parameter/key. No changes to watermark/attack/threshold/randomization/metrics.',
            verification='All9 datasets: B2Mark five attacks at50%, correct and wrong key against native implementation, identical per-row tags; TabularMark native equality at every new cached key.',
            resume='Reuse completed configurations and completed credential checkpoints; only unfinished computations are restarted. Base protocol unchanged.'))
    else:
        add=c.msg.A.read(ADDENDUM);assert add['implementation_sha256']==c.msg.A.sha(Path(__file__))
        assert add['base_protocol_sha256']==c.msg.A.sha(c.CFG)
        assert c.msg.A.read(c.OUT/'presence-cache-verification.json')['status']=='passed'
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(one,j,probe) for j in jobs]):
            r=f.result();results.append(r);print('DONE',r,flush=True)
    c.write(c.OUT/('presence-cache-verification.json' if probe else 'run-presence-cached.json'),dict(status='passed' if probe else 'complete',results=results,addendum_sha256=c.msg.A.sha(ADDENDUM)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['probe','run']);p.add_argument('--workers',type=int,default=8);a=p.parse_args();main(a.action=='probe',a.workers)
