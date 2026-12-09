"""Fresh, joint conditional false-acceptance check of the four 64-bit profiles.

Reuses frozen thresholds and saved 2021 files. No threshold tuning on new nulls.
Native-score equivalence against archived positives/null draws is checked first.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import hashlib,hmac,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import netCDF4
import comparable_best_v8 as b
import daily_remaining_v2 as d
import three_adapted_methods_v4 as imp
from owb.payload import result,evaluate
ROOT=b.ROOT;OUT=b.OUT/'detection64';YEAR=2021

def init():
    global POINTS,ROOTKEY,KEY,X,C,DATES,META,YS,PAR,THRESHOLDS,SUMS,CLAIM
    s=b.read(b.OUT/'selection.json');POINTS=[r for r in s['selections'] if r['cohort']=='message_64'];assert len(POINTS)==4
    ROOTKEY=d.old.read_hex_root(ROOT/'keys/watermark_v1.key');KEY=d.old.manifest_key(ROOTKEY,'embed_001');CLAIM=d.CLAIM
    dates,x,C=b.load_daily();sel=dates.astype('datetime64[Y]')==np.datetime64('2021');DATES=dates[sel];X=np.ascontiguousarray(x[sel].T)
    META={};YS={};PAR=b.parameters();THRESHOLDS={r['point']:float(r['threshold']) for r in b.rows(b.OUT/'daily_all_configurations.csv')};SUMS={}
    for p in POINTS:
        pid=p['point'];r=next(r for r in b.read(ROOT/'results'/p['branch']/'candidates.json') if r['point']==pid and r['year']==YEAR)
        assert b.sha(ROOT/r['path'])==r['sha256']
        with netCDF4.Dataset(ROOT/r['path']) as nc:YS[pid]=np.ascontiguousarray(np.asarray(nc['sst'][:]).T)
        if 'aux_path' in r:
            assert b.sha(ROOT/r['aux_path'])==r['aux_sha256'];r['aux']=dict(np.load(ROOT/r['aux_path']))
        META[pid]=r
        if p['method']=='RCV-adapted':
            g=PAR[pid]['group_days'];n=X.shape[1]//g
            for host,a in [('Original',X),('marked',YS[pid])]:SUMS[host]=np.floor(a[:,:n*g]).reshape(len(a),n,g).sum(axis=2).astype(int)

def detect(p,key,host):
    pid=p['point'];method=p['method'];a=X if host=='Original' else YS[pid];par=PAR[pid]
    if method=='QIM':
        k=d.old.derived_key(key,f'RP1-daily-v1/year/{YEAR}');qm=d.old.ScalarMethod('QIM').prepare(a.size,k);bits,aux=qm._maps
        counts=np.bincount(bits,minlength=240);scores=np.bincount(bits,weights=d.old.lattice_scores(a.ravel(),par['strength'],2*par['strength']*aux),minlength=240)/counts
        dec=result(scores);ev=evaluate(dec,d.PAYLOAD);score=float(1-ev['coded_BER']);exact=bool(dec['crc_pass'] and ev['payload_recovered']);ber=float(ev['payload_BER'])
    elif method=='HGW-OISST-adapted':
        k=d.yearkey(key,YEAR);side=META[pid]['side'];groups=d.hgw.group_ids(d.pk_for(C,DATES),k,128)%64
        scale=b.read(b.REF/'extraction.json')['scale_factor'];pack=np.rint(a/scale).astype(np.int64).ravel();values=np.full(64,-1,int)
        for gs,pr in side['params'].items():
            g=int(gs);h=abs(pack[groups==g]-side['predictor']);step=1 if pr['direction']=='right' else -1
            n0,n1=int(np.sum(h==pr['peak'])),int(np.sum(h==pr['peak']+step));values[g]=-1 if n0==n1 else int(n1>n0)
        score=float(np.mean(values==CLAIM));ber=1-score;exact=bool(np.array_equal(values,CLAIM))
    elif method=='RCV-adapted':
        k=d.yearkey(key,YEAR);sums=SUMS[host];g=par['group_days'];targets=d.pairs(C,k,par['n_pairs'])[:,1];votes=np.zeros((64,2),int)
        lookup={int(v):d.rcv.digest(k,f'RCV/verify/{int(v)}')[0]&1 for v in np.unique(sums[targets])}
        for z in targets:
            for j,v in enumerate(sums[z]):
                bid=d.rcv.bit_id(k,int(C['indices'][z]),DATES[j*g:(j+1)*g].astype(int),64);votes[bid,lookup[int(v)]]+=1
        values=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int));score=float(np.mean(values==CLAIM));ber=1-score;exact=bool(np.array_equal(values,CLAIM))
    elif method=='GAHSW-OISST-adapted':
        k=imp.keyed(key,f'RP1-three-adapted-v4/daily/{YEAR}');meta=META[pid];dec=imp.detect(a,k,meta['side'],meta['aux']);values=np.array(dec['bits']);score=float(np.mean(values==CLAIM));ber=1-score;exact=bool(np.array_equal(values,CLAIM))
    else:raise ValueError(method)
    return dict(point=pid,method=method,host=host,score=score,payload_BER=ber,exact=exact,threshold=THRESHOLDS[pid],accepted=bool(exact and score>=THRESHOLDS[pid]))

def equivalence():
    checks=[]
    for p in POINTS:
        branch=p['branch'];folder=ROOT/'results'/branch
        if p['method']=='QIM':
            positive=b.read(folder/'detection/positive.json');nulls=[r for i in range(3) for r in b.read(folder/f'detection/validation_{i:02d}.json')]
            schedule=lambda i:hmac.new(ROOTKEY,f'RP1-daily-v1/validation/{i:03d}'.encode(),hashlib.sha256).digest()
        else:
            path=folder/('detection/short/summary.json' if branch=='rp1_daily_remaining_v2' else 'detection/summary.json');ss=b.read(path);positive=ss['positive'];nulls=ss['nulls']
            tag='RP1-daily-remaining-v2/validation' if branch=='rp1_daily_remaining_v2' else 'RP1-three-adapted-v4/daily/validation'
            schedule=lambda i,tag=tag:hmac.new(ROOTKEY,f'{tag}/{i:03d}'.encode(),hashlib.sha256).digest()
        for r in positive+[r for r in nulls if r['stage']=='validation' and r['key_index']<3]:
            if r['point']!=p['point'] or r.get('year',r['host'])!=YEAR:continue
            host=r.get('label',r['host']);key=KEY if r['stage']=='positive' else schedule(r['key_index']);got=detect(p,key,host)
            expected=bool(r.get('calibrated_accept',r.get('accepted',False)))
            assert abs(got['score']-r['score'])<1e-14,(p,got,r)
            assert got['accepted']==expected,(p,got,r)
            checks.append(dict(point=p['point'],stage=r['stage'],index=r['key_index'],host=host,score=got['score'],accepted=got['accepted']))
    assert len(checks)==32,len(checks)
    b.dump(OUT/'equivalence.json',dict(status='PASS',checks=checks,script_sha256=b.sha(__file__)))

def family(i):
    key=hmac.new(ROOTKEY,f'RP1-comparable-best-v8/null/{i:04d}'.encode(),hashlib.sha256).digest()
    rr=[detect(p,key,host) for p in POINTS for host in ['Original','marked']]
    value=dict(index=i,key_sha256=hashlib.sha256(key).hexdigest(),any_false_accept=any(r['accepted'] for r in rr),checks=rr)
    b.dump(OUT/'draws'/f'{i:04d}.json',value);return i

def run(workers):
    OUT.mkdir(parents=True,exist_ok=True);init();equivalence()
    positive=[detect(p,KEY,host) for p in POINTS for host in ['Original','marked']];b.dump(OUT/'positive.json',positive)
    assert all(r['accepted']==(r['host']=='marked') for r in positive)
    missing=[i for i in range(300) if not (OUT/'draws'/f'{i:04d}.json').exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n,i in enumerate(pool.map(family,missing),1):
            if n%20==0:print('new conditional null families',n,'/',len(missing),flush=True)
    rr=[b.read(OUT/'draws'/f'{i:04d}.json') for i in range(300)];assert len({r['key_sha256'] for r in rr})==300
    k=sum(r['any_false_accept'] for r in rr);table=[]
    for p in POINTS:
        count=sum(any(c['accepted'] for c in r['checks'] if c['point']==p['point']) for r in rr)
        table.append(dict(point=p['point'],method=p['method'],false_families=count,n=300,upper95=b.cp_upper(count,300)))
    b.savecsv(OUT/'per_method.csv',table);b.dump(OUT/'summary.json',dict(status='COMPLETE',families=300,joint_false_families=k,joint_upper95=b.cp_upper(k,300),joint_target=.01,target_met=b.cp_upper(k,300)<=.01,
        positive_saved_2021_hosts=4,correct_key_Original_false_accepts=0,selection_sha256=b.sha(b.OUT/'selection.json'),protocol_sha256=b.sha(b.REG),script_sha256=b.sha(__file__),
        conditional_population='Fresh random wrong keys on one fixed 2021 Original/candidate host for each of four methods; ANY across four methods and two host classes per family. Not a time-population, multiple embedding-key or adaptive-adversary guarantee.'))
    print('COMPLETE',k,'/300; joint upper95',b.cp_upper(k,300),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();run(a.workers)
