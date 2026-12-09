"""Five prespecified record attacks, reusing immutable products and certificates.

The receiver sees surviving public IDs, never the deleted positional map.
Unsupported compaction is recorded rather than padded or silently repaired.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[_k]='1'
from pathlib import Path
import sys, json, hashlib, time, argparse, traceback, copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import protection_extension_v1 as msg, presence_attack_extension_v1 as pres, zero_attack_extension_v1 as zero
from scripts.rp1 import recovery_robustness_v1 as forest
from scripts.rp1 import common_attacks_inventory_v1 as inventory
from watermark.benchmark.methods import evaluate_claim
from watermark.benchmark.common import legacy
OUT=ROOT/'results/rp1_common_attacks_v1';CFG=ROOT/'configs/rp1/common_attacks_v1/protocol.json'
ATTACKS=forest.ATTACKS;LEVELS=forest.LEVELS;SEEDS=list(range(30))
read,write,fp=msg.read,msg.write,msg.A.fingerprint

def unsupported(kind,name,attack):
    return attack in ('delete','multifaceted') and ((kind=='message' and name!='QIM') or (kind=='presence' and name in ('PKF','TabularMark')))

def blocked(job,attack):
    return unsupported(job['kind'],job['method'],attack) or (job['kind']=='message' and job['dataset']=='D21' and job['method'] in ('HGW','SDHSW') and attack in ('update','replace','multifaceted'))

def mapping(c,attack,level,seed):
    pool=np.flatnonzero(c['a']['split']==1);pool=pool[~np.isin(pool,c['idx'])]
    if len(pool):return forest.mapping(c,attack,level,seed)
    assert attack in ('delete','zero'), 'No disjoint development donors'
    n=len(c['raw']);sig=fp(np.asarray(c['idx']))
    g=np.random.default_rng(int.from_bytes(hashlib.sha256(('recovery-attacks-v1/'+sig+'/'+str(seed)).encode()).digest()[:8],'big'))
    selected=g.permutation(n)[:n*level//100];empty=np.array([],int)
    d=selected if attack=='delete' else empty;z=selected if attack=='zero' else empty
    keep=np.flatnonzero(~np.isin(np.arange(n),d))
    return dict(deleted=d,updated=empty,replaced=empty,zeroed=z,keep=keep,donors=np.zeros(n,int),indices=c['idx'][keep])

def jobid(job):
    return job['config_id']+('-'+hashlib.sha256(job['record'].encode()).hexdigest()[:10] if job['kind']=='zero' else '')

def path(job): return OUT/'execution'/job['kind']/jobid(job)

def prepare():
    assert not CFG.exists(), 'Protocol already frozen'
    jobs=[];sources={}
    for kind,module in [('message',msg),('presence',pres),('zero',zero)]:
        prior=msg.A.read(module.CFG);sources[msg.rel(module.CFG)]=msg.A.sha(module.CFG)
        for original in prior['jobs']:
            j=dict(original,kind=kind)
            # Same saved Forest products/configurations already have 30-seed
            # row attacks. Reuse these, including failures and unsupported cases.
            if kind=='message' and j['dataset']=='D24':
                p=forest.OUT/j['method']/'record.json';r=msg.A.read(p)
                assert r['status']=='complete' and r['input_sha256']==j['input_sha256']
                j['reuse']=msg.rel(p);sources[j['reuse']]=msg.A.sha(p)
            jobs.append(j)
        for p,h in prior.get('sources',{}).items():
            # Older source code may have an unrelated documentation-only change;
            # saved artifacts themselves must retain their frozen bytes.
            if p.endswith(('.npz','.json')):
                assert msg.sha(p)==h,p
                sources[p]=h
    for p in [Path(__file__),Path(inventory.__file__),Path(forest.__file__),Path(msg.__file__),Path(pres.__file__),Path(zero.__file__),
              ROOT/'src/watermark/benchmark/methods.py',ROOT/'src/watermark/benchmark/coverage2_methods.py',ROOT/'src/watermark/benchmark/numerical_adapters_v2.py']:
        sources[msg.rel(p)]=msg.A.sha(p)
    write(CFG,dict(version='common-record-attacks-v1',status='frozen_before_main_attacks',jobs=jobs,sources=sources,
        datasets=inventory.DATASETS,attacks=ATTACKS,levels=LEVELS,seeds=SEEDS,mix=forest.MIX,
        units={'message_presence':'First axis of the saved native sample tensor: complete table rows, complete windows/signals/spatial grids; all editable numeric fields.',
               'zero':'One registered numeric row. Existing certificates sometimes cover flattened samples; keep this separate from whole-window inputs.'},
        realization='Reuse recovery-attacks-v1 sampler: hash original index array + seed, nested record permutations; identical inputs share positions and development donors across methods and credentials. Zero uses input+ID hash and its registered row unit.',
        delete='Compact surviving records, preserve their public IDs. No padding, imputation, original positional oracle, or new registration.',
        update='Copy all numeric fields of each selected record from one development donor; retain original public ID and protected fields.',
        replace='Same number of inserted development records, including new public IDs. Protected fields travel with donor, though no post-attack model is evaluated.',
        zero='Set all numeric fields of selected records to zero, no clipping or repair by the attack; record native detector encoding separately.',
        mixed='Disjoint deletion/update/replacement sets use Forest Table11 proportions; total actual rate uses floored integer counts.',
        frozen='All existing parameters, outputs, keys, messages, side information, certificates and calibration thresholds. No new embedding, training or registration.',
        repeats='30 attack realizations per existing credential; the three old credentials are repeated measurements on existing inputs, not three independent datasets.',
        negatives='Presence and zero: one wrong key per attack seed, fixed across conditions, shared over existing credential replicates within config; 30 per credential and condition. Report empirical FPR and denominator; no claim that zero/30 establishes population FPR<5%. Existing clean negative tests remain separate.',
        metrics='Message: mean/max BER, defined count, decoder errors separate. Presence: TPR/FPR and score; zero: source acceptance or fragile-tamper rejection according to registered role. Clean failures retained.',
        utility='Join original-to-saved-watermarked-data total utility from existing master; no re-training, no composite ranking. Attack damage is not attributed to watermark embedding.',
        reuse='Only matching saved configuration and row protocol. Existing scalar noise, D15 cell attacks and zero weak attacks are supplemental evidence, not main-protocol completion.',
        unsupported='HGW/SDHSW/WATERMILL and PKF/TabularMark compact deletion/mixed unsupported in current receiver; failure is not BER=1 or TPR=0.',
        scope='Recent 46 message configurations,45 presence configurations,162 existing zero certificates. Full22-dataset inventory retains configurations outside this completion panel.',
        new_embeddings=0,new_models=0,new_registrations=0))
    print('FROZEN',len(jobs),'jobs; reused',sum('reuse' in j for j in jobs),flush=True)

def flat_positions(c,z):
    inner=int(np.prod(c['raw'].shape[1:-1]))
    return (z['keep'][:,None]*inner+np.arange(inner)).ravel()

def donor_ids(c, original_ids, z, did):
    """Substitute the public outer record ID, retaining native coordinate syntax."""
    n=len(c['raw']);inner=int(np.prod(c['raw'].shape[1:-1]))
    ids=np.asarray(original_ids).astype(object).reshape(n,inner).copy()
    rawids=c['a']['row_ids'].astype(str)
    for k in range(n):
        old,new=str(rawids[c['idx'][k]]),str(rawids[z['donors'][k]])
        for t in range(inner):
            value=str(ids[k,t])
            if value==old: ids[k,t]=new
            elif value.startswith(did+'/'+old): ids[k,t]=did+'/'+new+value[len(did+'/'+old):]
            else: raise ValueError('Unverified native public-ID formatting: '+value)
    return np.asarray(ids.ravel(),str)

def presence_receiver(o,c,z,name,did,donor_public=None):
    out=forest.clone_receiver(o)
    if name in ('AK','B2Mark'):
        node=next(q for q in msg.m.nodes(out) if ('rows' if name=='AK' else 'coords') in q.__dict__)
        orig=getattr(node,'rows',None)
        if orig is None: orig=o.ds.metadata['row_ids']
        ids=np.asarray(orig).astype(object).reshape(len(c['raw']),-1).copy()
        if len(z['replaced']):
            if donor_public is None: donor_public=donor_ids(c,orig,z,did)
            ids[z['replaced']]=donor_public.reshape(ids.shape)[z['replaced']]
        ids=np.asarray(ids[z['keep']].ravel(),str)
        if name=='AK': node.rows=ids
        else:
            coords=np.array([[int.from_bytes(hashlib.sha256(str(r).encode()).digest()[j:j+4],'big') for j in (0,4)] for r in ids])
            def digits(v):return (str(float(v)).replace('.','')+'00')[:2] if v else '00'
            node.tags,node.tag_inverse=np.unique([digits(a)+digits(b) for a,b in coords],return_inverse=True)
    return out

class FastAK:
    """Reuse native HMAC cells; only the exact integer hit counting is vectorized."""
    def __init__(self,o,c):
        self.node=next(n for n in msg.m.nodes(o) if 'rows' in n.__dict__)
        self.c=c;self.orig={}
    def cells(self, rows, key):
        n=copy.copy(self.node);n.rows=rows
        a=np.asarray(list(n._ak_cells(key)),dtype=np.int64).reshape(-1,4)
        assert len(a)==len(rows) and np.array_equal(a[:,0],np.arange(len(rows))), 'Fast path requires gamma=1'
        return a[:,1:]
    def base(self,key):
        if key not in self.orig:self.orig[key]=self.cells(self.node.rows,key)
        return self.orig[key]
    def score(self,y,key,z,donor_cells):
        cells=self.base(key).reshape(len(self.c['raw']),-1,3).copy()
        cells[z['replaced']]=donor_cells.reshape(cells.shape)[z['replaced']]
        cells=cells[z['keep']].reshape(-1,3)
        q=self.node._integers(y);i=np.arange(len(cells));j,b,e=cells.T
        hits=int(np.count_nonzero(((q[i,j]>>b)&1)==e));total=len(i)
        return dict(score=float((hits-total/2)/np.sqrt(total/4)) if total else -1.,claim_valid=bool(total))

def p_eval(name,c,o,y,side,key,payload,threshold):
    try:
        if name=='MomentCorr':v=o.detect(y,key,payload,side)
        else:v=evaluate_claim(o.detect(y,key,side,original=c['x'] if o.capability['original_access'] else None),payload)
        score=float(v['score'])
        return dict(status='evaluated',score=score,accepted=bool(np.isfinite(score) and score>=threshold and v.get('claim_valid',True)))
    except Exception as e:return dict(status='detector_failure',score=None,accepted=None,error=repr(e))

def source_check(job):
    if job['kind']=='message':
        for p in job['products']:
            assert msg.sha(p['path'])==p['sha256'] and msg.sha(p['side'])==p['side_sha256']
    elif job['kind']=='zero':
        a=msg.u.load(ROOT/job['input']);assert fp(a['values'])==job['input_sha256'] and fp(a['ids'])==job['ids_sha256']

class CachedQIM:
    """Cache native public-size/key maps; preserve native floating-point sums."""
    def __init__(self,o):
        nodes=msg.m.nodes(o)
        assert all(type(n).__name__ in ('NumericalMethod','Method') for n in nodes)
        self.strength=nodes[-1].p['strength'];self.maps={};self.checked=set()
        self.lib=legacy('owb.methods')
    def decode(self,y,key,payload):
        token=(y.size,key)
        if token not in self.maps:self.maps[token]=self.lib.ScalarMethod('QIM').prepare(y.size,key)._maps
        bits,aux=self.maps[token];counts=np.bincount(bits,minlength=240)
        scores=self.lib.lattice_scores(y.ravel(),self.strength,2*self.strength*aux)
        answer=self.lib.result(np.bincount(bits,weights=scores,minlength=240)/counts)
        expected=np.unpackbits(np.frombuffer(payload,np.uint8));decoded=np.asarray(answer['decoded_frame_bits'][:64])
        return dict(ber=float(np.mean(decoded!=expected)),message_bits=len(expected),erased_bits=0,crc=answer['crc_pass'])

def message(job,probe=False):
    c,o,policy,recs=msg.build(job);assert fp(c['raw'])==job['input_sha256']
    results=[];fast=CachedQIM(o) if job['method']=='QIM' else None
    for repeat,r in enumerate(recs[:1] if probe else recs):
        dest=path(job)/f'r{repeat}.json'
        if dest.exists() and not probe:results.append(msg.A.read(dest));continue
        w=msg.u.load(ROOT/r['saved_product'])['values'];side=read(r['side_file']);key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
        clean=msg.m.decode(forest.clone_receiver(o),c,msg.m.restored(c,w),side,key,payload);assert clean['ber']==0
        observations=[]
        for seed in ([0] if probe else SEEDS):
            for attack in ATTACKS:
                if blocked(job,attack):continue
                for level in ([50] if probe else LEVELS):
                    z=mapping(c,attack,level,seed);v=forest.transform(c,w,z);cc=dict(c)
                    cc['x']=c['x'][flat_positions(c,z)]
                    rr=dict(attack=attack,level=level,seed=seed,remaining_records=len(v),selected_records=sum(len(z[k]) for k in ('deleted','updated','replaced','zeroed')))
                    try:
                        y=msg.m.restored(c,v)
                        if fast:
                            d=fast.decode(y,key,payload)
                            if (y.size,key) not in fast.checked:
                                native=msg.m.decode(forest.clone_receiver(o),cc,y,side,key,payload)
                                assert all(d[k]==native[k] for k in d),(d,native)
                                fast.checked.add((y.size,key))
                        else:d=msg.m.decode(forest.clone_receiver(o),cc,y,side,key,payload)
                        assert 0<=d['ber']<=1
                        rr.update(status='evaluated',ber=d['ber'],message_bits=d['message_bits'],erased_bits=d.get('erased_bits'),crc=d.get('crc'))
                    except AssertionError:raise
                    except Exception as e:rr.update(status='decoder_failure',ber=None,error=repr(e))
                    if seed==0:rr['attacked_hash']=fp(v)
                    observations.append(rr)
        result=dict(repeat=repeat,source=r['saved_product'],clean=clean,observations=observations,protocol_sha256=msg.A.sha(CFG))
        if not probe:write(dest,result);print('PROGRESS',jobid(job),repeat,len(observations),flush=True)
        results.append(result)
    return results

def presence(job,probe=False):
    results=[];fast=None
    for path0 in (job['records'][:1] if probe else job['records']):
        record=read(path0);repeat=record['repeat'];dest=path(job)/f'r{repeat}.json'
        if dest.exists() and not probe:results.append(msg.A.read(dest));continue
        c,o,r,w,side,key,payload=pres.build(job,path0);name=job['method'];threshold=r.get('validation',r.get('detection_validation'))['threshold']
        clean=pres.evaluate(name,c,o,w,side,key,payload,threshold)
        assert clean['status']=='evaluated' and np.isclose(clean['score'],r['positive']['score'],rtol=1e-10,atol=1e-10)
        if name=='AK' and fast is None:fast=FastAK(o,c)
        observations=[]
        for seed in ([0] if probe else SEEDS):
            wrong=hashlib.sha256(f'common-record-attacks-v1/null/{job["config_id"]}/{seed}'.encode()).digest()
            z0=forest.mapping(c,'replace',90,seed);donor_public=None;donor_cells={}
            if name in ('AK','B2Mark'):
                orig=getattr(o,'rows',None)
                if orig is None:orig=o.ds.metadata['row_ids']
                donor_public=donor_ids(c,orig,z0,job['dataset'])
                if fast:
                    for kk in (key,wrong):donor_cells[kk]=fast.cells(donor_public,kk)
            for attack in ATTACKS:
                if unsupported('presence',name,attack):continue
                for level in ([50] if probe else LEVELS):
                    z=forest.mapping(c,attack,level,seed);v=forest.transform(c,w,z);cc=dict(c);cc['x']=c['x'][flat_positions(c,z)]
                    y=c['rep'].encode(v).reshape(-1,c['x'].shape[-1])
                    ro=None if fast else presence_receiver(o,c,z,name,job['dataset'],donor_public)
                    outputs=[]
                    for kk in (key,wrong):
                        if fast:
                            vv=fast.score(y,kk,z,donor_cells[kk]);got=dict(status='evaluated',score=vv['score'],accepted=bool(vv['score']>=threshold and vv['claim_valid']))
                            if seed==0 and level==50:
                                native=presence_receiver(o,c,z,name,job['dataset'],donor_public)
                                ref=p_eval(name,cc,native,y,side,kk,payload,threshold)
                                assert got==ref,(got,ref)
                        else:got=p_eval(name,cc,ro,y,side,kk,payload,threshold)
                        outputs.append(got)
                    observations.append(dict(attack=attack,level=level,seed=seed,remaining_records=len(v),positive=outputs[0],wrong_key=outputs[1],**({'attacked_hash':fp(v)} if seed==0 else {})))
        result=dict(repeat=repeat,source=path0,threshold=threshold,clean=clean,input_sha256=fp(c['raw']),shape=list(w.shape),observations=observations,protocol_sha256=msg.A.sha(CFG))
        if not probe:write(dest,result);print('PROGRESS',jobid(job),repeat,len(observations),flush=True)
        results.append(result)
    return results

def zero_mapping(c,x,ids,job,attack,level,seed):
    n=len(x);a=c['a'];inner=int(np.prod(a['values'].shape[1:-1]));pool=np.flatnonzero(a['split']==1)
    assert len(pool)
    label=f'common-record-attacks-v1/zero/{fp(x)}/{fp(ids)}/{seed}'
    g=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
    order=g.permutation(n);draw=g.choice(len(pool)*inner,n,replace=len(pool)*inner<n)
    outer=pool[draw//inner];offset=draw%inner;coords=np.unravel_index(offset,a['values'].shape[1:-1]) if inner>1 else ()
    donor=a['values'][(outer,*coords)] if inner>1 else a['values'][outer]
    # All inserted identities are genuine public development identities with
    # the registered coordinate convention. Anonymous historical record labels
    # use an explicit disjoint development namespace.
    rawids=a['row_ids'][outer].astype(str)
    if str(ids[0]).startswith('record-'):newids=np.array([f'development-record-{k}' for k in draw])
    elif str(ids[0]).startswith('['):newids=np.array([json.dumps([str(s),*[int(q[i]) for q in coords]],separators=(',',':')) for i,s in enumerate(rawids)])
    else:newids=rawids
    empty=np.array([],int);d=up=rep=z=empty;k=n*level//100
    if attack=='delete':d=order[:k]
    elif attack=='update':up=order[:k]
    elif attack=='replace':rep=order[:k]
    elif attack=='zero':z=order[:k]
    else:
        nd,nu,nr=forest.MIX[level];width=n*30//100;d=order[:n*nd//100];up=order[width:width+n*nu//100];rep=order[2*width:2*width+n*nr//100]
    keep=np.flatnonzero(~np.isin(np.arange(n),d));y=x.copy();ii=ids.astype(object).copy()
    y[up]=donor[up];y[rep]=donor[rep];y[z]=0;ii[rep]=newids[rep]
    effective=int(np.count_nonzero(np.any(y!=x,axis=1)|(ii!=ids)))+len(d)
    return y[keep],np.asarray(ii[keep],str),dict(selected_records=len(d)+len(up)+len(rep)+len(z),effective_records=effective,remaining_records=len(keep),actual_fraction=effective/n)

def zero_work(job,probe=False):
    a=msg.u.load(ROOT/job['input']);x,ids,cols=[a[k] for k in ('values','ids','columns')]
    c=zero.cover.context(job['dataset'],'validation') if job['dataset']=='D24' else zero.base.context(job['dataset'],'validation')
    r=read(job['record']);cert=read(job['certificate']);t=job['threshold'];name=job['method'];dest=path(job)/f'r{job["repeat"]}.json'
    if dest.exists() and not probe:return [msg.A.read(dest)]
    clean=zero.verify(name,x,ids,cols,r,cert,t);observations=[]
    for seed in ([0] if probe else SEEDS):
        wrong=dict(r,key_hex=hashlib.sha256(f'common-record-attacks-v1/null/{job["config_id"]}/{seed}'.encode()).hexdigest())
        for attack in ATTACKS:
            for level in ([50] if probe else LEVELS):
                y,ii,detail=zero_mapping(c,x,ids,job,attack,level,seed)
                pos=zero.verify(name,y,ii,cols,r,cert,t);neg=zero.verify(name,y,ii,cols,wrong,cert,t)
                observations.append(dict(attack=attack,level=level,seed=seed,positive=pos,wrong_key=neg,**detail,**({'attacked_hash':fp(y),'ids_hash':fp(ii)} if seed==0 else {})))
    assert fp(x)==job['input_sha256'] and fp(ids)==job['ids_sha256']
    result=dict(repeat=job['repeat'],source=job['record'],clean=clean,observations=observations,protocol_sha256=msg.A.sha(CFG))
    if not probe:write(dest,result)
    return [result]

def work(job,probe=False):
    start=time.monotonic();final=path(job)/'complete.json'
    if final.exists() and not probe:
        r=msg.A.read(final);assert r['protocol_sha256']==msg.A.sha(CFG);return r
    if 'reuse' in job:return dict(job=job,status='reused',source=job['reuse'])
    source_check(job)
    records={'message':message,'presence':presence,'zero':zero_work}[job['kind']](job,probe)
    result=dict(job=job,status='complete',records=records,seconds=time.monotonic()-start,protocol_sha256=msg.A.sha(CFG),unsupported=[a for a in ATTACKS if blocked(job,a)])
    if not probe:write(final,result)
    return result

def run(kind,workers,probe=False):
    p=msg.A.read(CFG)
    for f,h in p['sources'].items():assert msg.sha(f)==h,f
    jobs=[j for j in p['jobs'] if kind=='all' or j['kind']==kind]
    if probe:
        # All message configurations, all native presence inputs and every zero
        # method/input group get a receiver smoke check before the main run.
        seen=set();selected=[]
        for j in jobs:
            identity=(j['kind'],j['config_id'],tuple(j.get('shape',[])))
            if identity not in seen:seen.add(identity);selected.append(j)
        jobs=selected
    errors=[];results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs={pool.submit(work,j,probe):j for j in jobs}
        for f in as_completed(fs):
            j=fs[f]
            try:
                r=f.result();results.append(r);print('DONE',jobid(j),r['status'],round(r.get('seconds',0),2),flush=True)
            except Exception as e:
                errors.append(dict(job=j,error=repr(e),traceback=traceback.format_exc()));print('ERROR',jobid(j),repr(e),flush=True)
    write(OUT/(f'preflight-{kind}.json' if probe else f'run-{kind}.json'),dict(results=results if probe else [dict(id=jobid(r['job']),status=r['status']) for r in results],errors=errors))
    if errors:raise RuntimeError(f'{len(errors)} jobs failed; see run log')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','probe','run']);p.add_argument('--kind',default='all',choices=['all','message','presence','zero']);p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    prepare() if args.action=='prepare' else run(args.kind,args.workers,args.action=='probe')
