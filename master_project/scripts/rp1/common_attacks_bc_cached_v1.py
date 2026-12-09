"""Cache BC's key/ID field permutation; preserve its exact signed-bit features."""
from pathlib import Path
import sys,hashlib,math,collections,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import common_attacks_v1 as c
module=c.zero.z.zc;native=module.zero_features;CACHE=collections.OrderedDict()
ADDENDUM=ROOT/'configs/rp1/common_attacks_v1/bc_cache_addendum.json'

def features(name,x,ids,key,quantum):
    if name!=module.BC:return native(name,x,ids,key,quantum)
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)!=len(ids) or not np.isfinite(x).all():raise ValueError('Aligned finite numerical table required')
    n,p=x.shape;groups=max(1,math.ceil(n/64));token=(key,p)
    if token not in CACHE:
        CACHE[token]={}
        if len(CACHE)>2:CACHE.popitem(last=False)
    CACHE.move_to_end(token);stored=CACHE[token];perms=[];numbers=[]
    for ident in ids:
        s=str(ident)
        if s not in stored:
            tag=hashlib.sha256(key+s.encode()+key).digest();remaining=list(range(p));perm=[]
            for k in range(p):
                digest=hashlib.sha256(key+f'{s}/{k}'.encode()).digest()
                perm.append(remaining.pop(int.from_bytes(digest,'big')%len(remaining)))
            stored[s]=(int.from_bytes(tag,'big'),perm)
        number,perm=stored[s];numbers.append(number%groups);perms.append(perm)
    ticks=np.rint(x/np.asarray(quantum)).astype(np.int64)
    bits=(ticks[np.arange(n)[:,None],np.asarray(perms)]<0).astype(int).tolist()
    result={}
    # Same insertion order as the reference, including duplicate public IDs.
    for i in sorted(range(n),key=lambda i:(numbers[i],str(ids[i]))):result[f'{numbers[i]}/{ids[i]}']=bits[i]
    return result

def probe(job):
    context=c.zero.cover.context(job['dataset'],'validation') if job['dataset']=='D24' else c.zero.base.context(job['dataset'],'validation')
    a=c.msg.u.load(ROOT/job['input']);x,ids,cols=[a[k] for k in ('values','ids','columns')]
    r=c.read(job['record']);cert=c.read(job['certificate']);key=bytes.fromhex(r['key_hex']);checks=[]
    for attack in ['none']+c.ATTACKS:
        y,ii=(x,ids) if attack=='none' else c.zero_mapping(context,x,ids,job,attack,50,0)[:2]
        for kk in (key,hashlib.sha256(key+b'cache-check').digest()):
            expected=native(module.BC,y,ii,kk,cert['quantum']);got=features(module.BC,y,ii,kk,cert['quantum'])
            assert expected==got and list(expected)==list(got)
            checks.append(dict(attack=attack,key='correct' if kk==key else 'wrong',feature_rows=len(got)))
    return dict(config_id=job['config_id'],status='passed',checks=checks)

def one(job):
    CACHE.clear();module.zero_features=features
    result=c.work(job)
    return dict(config_id=job['config_id'],repeat=job['repeat'],status=result['status'],seconds=result.get('seconds'))

def main(isprobe,workers):
    cfg=c.msg.A.read(c.CFG);jobs=[j for j in cfg['jobs'] if j['kind']=='zero' and j['method']==module.BC]
    if isprobe:
        jobs=[j for j in jobs if j['repeat']==0]
        c.write(ADDENDUM,dict(base_protocol_sha256=c.msg.A.sha(c.CFG),implementation=c.msg.rel(Path(__file__)),implementation_sha256=c.msg.A.sha(Path(__file__)),
            change='Cache native SHA256 key/public-ID bucket hashes and shrinking-modulus field permutations; continue deriving signs from each attacked input using unchanged quantum. At most two key caches per worker.',
            verification='All seven existing BC dataset registrations, clean plus five attacks at50%, correct/wrong keys: entire feature dictionary and key insertion order equal native implementation.',
            invariant='No change to certificate, threshold, numerical representation, verification decision, attack conditions or30 seeds; preserve complete jobs.'))
    else:
        add=c.msg.A.read(ADDENDUM);assert add['implementation_sha256']==c.msg.A.sha(Path(__file__)) and add['base_protocol_sha256']==c.msg.A.sha(c.CFG)
        assert c.msg.A.read(c.OUT/'bc-cache-verification.json')['status']=='passed'
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(probe if isprobe else one,j) for j in jobs]):
            r=f.result();results.append(r);print('DONE',r['config_id'],r['status'],flush=True)
    c.write(c.OUT/('bc-cache-verification.json' if isprobe else 'run-bc-cached.json'),dict(status='passed' if isprobe else 'complete',results=results,addendum_sha256=c.msg.A.sha(ADDENDUM)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['probe','run']);p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.action=='probe',a.workers)
