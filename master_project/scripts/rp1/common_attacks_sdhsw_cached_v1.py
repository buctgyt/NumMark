"""Batch independent SDHSW histogram bins, with native restoration equivalence."""
from pathlib import Path
import sys,hashlib,json,argparse,collections
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import common_attacks_v1 as c
lib=c.legacy('watermark.literature_v9');native=lib.sdhsw_decode_restore
CACHE={};ADDENDUM=ROOT/'configs/rp1/common_attacks_v1/sdhsw_cache_addendum.json'

def decode(q,key,side):
    rows,cols=side['rows'],side['cols'];token=(rows,key)
    if token not in CACHE:CACHE[token]=lib.logistic_order(rows,key)
    order=CACHE[token];pk=order+1;z=q[order,:cols].astype(np.int64).copy();votes=np.zeros((side['information_bits'],2),int)
    for layer in (1,0):
        grouped=collections.defaultdict(list)
        for rec in side['layers'][layer]:grouped[rec['start'],rec['stop'],rec['column']].append(rec)
        for (a,b,col),recs in grouped.items():
            recs=sorted(recs,key=lambda r:r['peak']);peaks=np.array([r['peak'] for r in recs]);bitids=np.array([r['bits'] for r in recs])
            # Original embedding only selects histogram peaks followed by empty
            # bins. Distinct peak/peak+1 pairs therefore do not overlap.
            if len(peaks)>1 and not np.all(np.diff(peaks)>=2):return native(q,key,side)
            table=z[a:b];r,e=lib.square_errors(table,col,layer);v=abs(e)
            slots=np.searchsorted(peaks,v,side='right')-1;safe=np.maximum(slots,0)
            eligible=(slots>=0)&((v==peaks[safe])|(v==peaks[safe]+1))
            shifted=v==peaks[safe]+1;parity=pk[a+r]%2
            bits=np.where(shifted,1-parity,parity);ids=bitids[safe,1-parity]
            votes+=np.bincount((2*ids+bits)[eligible],minlength=votes.size).reshape(votes.shape)
            move=eligible&shifted;table[r[move],col]-=np.where(e[move]>=0,1,-1)
    out=q.astype(np.int64).copy();out[order,:cols]=z
    bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
    return bits,out,votes

def probe(job):
    context,o,policy,records=c.msg.build(job);r=records[0];w=c.msg.u.load(ROOT/r['saved_product'])['values'];side=c.read(r['side_file']);key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
    checks=[]
    # The adapter may reshape selected columns. Intercept its actual native
    # decoder argument so all existing mapping/shape rules remain untouched.
    def checked(q,k,s):
        a=native(q,k,s);b=decode(q,k,s)
        assert all(np.array_equal(x,y) for x,y in zip(a,b)),job['config_id']
        checks.append(dict(shape=list(q.shape),rows=s['rows'],bins=sum(map(len,s['layers']))))
        return b
    lib.sdhsw_decode_restore=checked
    cases=[('none',0)] if job['dataset']=='D24' else [('none',0)]+[(a,l) for a in ('update','replace','zero') for l in (10,50,90) if not c.blocked(job,a)]
    for attack,level in cases:
        v=w if attack=='none' else c.forest.transform(context,w,c.mapping(context,attack,level,0))
        c.msg.m.decode(c.forest.clone_receiver(o),context,c.msg.m.restored(context,v),side,key,payload)
    lib.sdhsw_decode_restore=native
    assert checks
    return dict(config_id=job['config_id'],status='passed',native_array_vote_bit_checks=checks)

def run_one(job):
    CACHE.clear();lib.sdhsw_decode_restore=decode
    result=c.work(job)
    return dict(config_id=job['config_id'],status=result['status'],seconds=result.get('seconds'))

def main(isprobe,workers):
    p=c.msg.A.read(c.CFG);jobs=[j for j in p['jobs'] if j['kind']=='message' and j['method']=='SDHSW']
    if isprobe:
        c.write(ADDENDUM,dict(base_protocol_sha256=c.msg.A.sha(c.CFG),implementation=c.msg.rel(Path(__file__)),implementation_sha256=c.msg.A.sha(Path(__file__)),
            change='Cache native logistic order; batch independent non-overlapping peak/peak+1 bins within each unchanged-predictor SDHSW layer. Native fallback if bins overlap.',
            verification='All9 existing dataset configurations: actual adapter input, decoded bits, full restored array and vote matrix equal native results; clean and10/50/90% update/replace/zero where supported.',
            invariant='Same watermarked data, side information, key, message, decoder result, attack sampler and all30 attack seeds. Completed checkpoints preserved.'))
    else:
        add=c.msg.A.read(ADDENDUM);assert add['implementation_sha256']==c.msg.A.sha(Path(__file__))
        assert c.msg.A.read(c.OUT/'sdhsw-cache-verification.json')['status']=='passed'
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(probe if isprobe else run_one,j) for j in jobs]):
            r=f.result();results.append(r);print('DONE',r['config_id'],r['status'],flush=True)
    c.write(c.OUT/('sdhsw-cache-verification.json' if isprobe else 'run-sdhsw-cached.json'),dict(status='passed' if isprobe else 'complete',results=results,addendum_sha256=c.msg.A.sha(ADDENDUM)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['probe','run']);p.add_argument('--workers',type=int,default=6);a=p.parse_args();main(a.action=='probe',a.workers)
