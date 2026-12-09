"""Normal daily detection and independent null-reference families, never science-driven."""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import daily_remaining_v2 as m
from owb.payload import evaluate,result
OUT=m.OUT

def init():
    global CFG,EX,DATES,X,C,YEARS,CACHE,META,POINTS,SRP_N,ST_FEATURES,RCV_SUMS
    CFG,EX,DATES,_,xx,C=m.load();X=np.ascontiguousarray(xx.T);YEARS=DATES.astype('datetime64[Y]').astype(int)+1970
    POINTS=m.points();CACHE={p['id']:np.ascontiguousarray(m.candidate(p['id']).T) for p in POINTS}
    META={(r['point'],r['year']):r for r in m.read(OUT/'candidates.json')};SRP_N=X.shape[1]//52*52
    ST_FEATURES={};RCV_SUMS={}
    for yr in range(2013,2022):
        sel=YEARS==yr
        ST_FEATURES['Original',yr]=m.st_features(X[:,sel],C)
        for p in POINTS:
            if p['method']=='ST-Mark':ST_FEATURES[p['id'],yr]=m.st_features(CACHE[p['id']][:,sel],C)
            if p['method']=='RCV-adapted':
                g=p['group_days'];nn=int(sel.sum())//g
                for host,a in [('Original',X[:,sel]),('marked',CACHE[p['id']][:,sel])]:RCV_SUMS[p['id'],yr,host]=np.floor(a[:,:nn*g]).reshape(len(a),nn,g).sum(axis=2).astype(int)

def bit_score(bits,claim):
    bits=np.asarray([(-1 if b is None else b) for b in bits],int);truth=np.asarray(claim,int)
    return dict(score=float(np.mean(bits==truth)),accepted=bool(np.array_equal(bits,truth)),BER=float(np.mean(bits!=truth)),erasures=int(np.sum(bits<0)))

def family(arg):
    stage,i,which=arg;key=m.key_for(stage,i);rows=[]
    if which=='srp':
        pp=[p for p in POINTS if p['method']=='SRP-WM'];arrays=[X]+[CACHE[p['id']] for p in pp];scores=m.srp_scores(arrays,key,SRP_N)
        for j,p in enumerate(pp):
            for host,s in [('Original',scores[0]),('marked',scores[j+1])]:
                decoded=result(s);ev=evaluate(decoded,m.PAYLOAD)
                rows.append(dict(stage=stage,key_index=i,point=p['id'],year='coherent2013_2021',host=host,score=1-ev['coded_BER'],BER=ev['coded_BER'],crc_pass=decoded['crc_pass'],accepted=bool(decoded['crc_pass'] and ev['payload_recovered'])))
        return rows
    for yr in range(2013,2022):
        sel=YEARS==yr;dd=DATES[sel];k=m.yearkey(key,yr);x=X[:,sel];pk=m.pk_for(C,dd)
        hg=m.hgw.group_ids(pk,k,128)
        for p in [p for p in POINTS if p['method']!='SRP-WM']:
            side=META[p['id'],yr]['side']
            for host,a in [('Original',x),('marked',CACHE[p['id']][:,sel])]:
                method=p['method']
                if method=='HGW-OISST-adapted':
                    pack=np.rint(a/EX['scale_factor']).astype(np.int64).ravel();ng=p['payload_bits'];groups=hg%ng;bits=[None]*ng
                    for gs,par in side['params'].items():
                        g=int(gs);h=abs(pack[groups==g]-side['predictor']);step=1 if par['direction']=='right' else -1
                        n0,n1=int(np.sum(h==par['peak'])),int(np.sum(h==par['peak']+step));bits[g]=None if n0==n1 else int(n1>n0)
                    claim=np.unpackbits(np.frombuffer((m.PAYLOAD*2)[:ng//8],np.uint8));r=bit_score(bits,claim)
                elif method=='TemporalDWT-QIM':
                    decoded=m.TemporalDWT().detect(a,k,p);ev=evaluate(decoded,m.PAYLOAD)
                    r=dict(score=1-ev['coded_BER'],BER=ev['coded_BER'],accepted=bool(decoded['native_accept'] and ev['payload_recovered']),crc_pass=decoded['crc_pass'])
                elif method=='RCV-adapted':
                    sums=RCV_SUMS[p['id'],yr,host];votes=np.zeros((64,2),int);g=p['group_days'];targets=m.pairs(C,k,p['n_pairs'])[:,1]
                    unique=np.unique(sums[targets]);bitlookup={int(v):m.rcv.digest(k,f'RCV/verify/{int(v)}')[0]&1 for v in unique}
                    for z in targets:
                        for j,v in enumerate(sums[z]):
                            bid=m.rcv.bit_id(k,int(C['indices'][z]),dd[j*g:(j+1)*g].astype(int),64);votes[bid,bitlookup[int(v)]]+=1
                    bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int));r=bit_score(bits,m.CLAIM);r['minimum_votes']=int(votes.sum(axis=1).min())
                elif method=='Shehab-sparse-adapted':
                    ids,pk3=m.selection(a,C,dd,k,p['n_selected']);decoded=m.sh.detect(pk3,a.ravel()[ids],k,side);r=bit_score(decoded['bits'],m.SH)
                else:
                    # Re-extract candidate features; no Original carrier map at detector.
                    bits,counts=m.st_decode(a,C,p,side,None if stage=='positive' else k,features=ST_FEATURES['Original' if host=='Original' else p['id'],yr])
                    claim=np.asarray(m.st.module('watermark_embedding_sst',.25).load_watermark(str(m.st.SRC/'watermark2.bin')),int) if p['payload_bits']==216 else m.SH
                    r=bit_score(bits,claim);r['native_exact_match']=r['accepted'];r['covered_groups']=int(np.sum(counts>0));r['accepted']=bool(r['accepted'] and np.all(counts>0))
                rows.append(dict(stage=stage,key_index=i,point=p['id'],year=yr,host=host,**r))
    return rows

def run(which,workers):
    folder=OUT/'detection'/which;folder.mkdir(parents=True,exist_ok=True);init()
    if not (folder/'positive.json').exists():m.dump(folder/'positive.json',family(('positive',0,which)));print(which,'positive complete',flush=True)
    for stage,count in [('calibration',20),('validation',60)]:
        missing=[i for i in range(count) if not (folder/f'{stage}_{i:02d}.json').exists()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,rows in zip(missing,pool.map(family,[(stage,i,which) for i in missing])):
                m.dump(folder/f'{stage}_{i:02d}.json',rows);print(which,stage,i+1,'/',count,flush=True)
    rows=[];positive=m.read(folder/'positive.json')
    for stage,count in [('calibration',20),('validation',60)]:
        for i in range(count):rows.extend(m.read(folder/f'{stage}_{i:02d}.json'))
    thresholds={p['id']:0. for p in POINTS if (p['method']=='SRP-WM')==(which=='srp')}
    # Exact message/CRC/coverage requirements stay mandatory. Scalar score alone never accepts.
    for pid in thresholds:
        negatives=[r for r in positive if r['point']==pid and r['host']=='Original']+[r for r in rows if r['point']==pid and r['stage']=='calibration']
        thresholds[pid]=float(np.nextafter(max(r['score'] for r in negatives),np.inf))
    for r in positive+rows:r['calibrated_accept']=bool(r['accepted'] and r['score']>=thresholds[r['point']])
    summary=[]
    for pid in thresholds:
        pos=[r for r in positive if r['point']==pid and r['host']=='marked'];null=[r for r in rows if r['point']==pid and r['stage']=='validation']
        summary.append(dict(id=pid,positive_blocks=sum(r['calibrated_accept'] for r in pos),total_blocks=len(pos),
            native_positive_blocks=sum(r['accepted'] for r in pos),max_positive_BER=max(r['BER'] for r in pos),
            threshold=thresholds[pid],Original_false_accepts=sum(r['calibrated_accept'] for r in positive if r['point']==pid and r['host']=='Original'),
            validation_false_families=sum(any(r['calibrated_accept'] for r in null if r['key_index']==i) for i in range(60))))
    m.dump(folder/'summary.json',dict(status='COMPLETE',points=summary,positive=positive,nulls=rows,validation_families=60,
        scope='One embedding key, false-reference families; ST uses geometric anchors not secret keys; coherent SRP detector operates on whole3276-day host, not9 independent detections.',script_sha256=m.sha(__file__)))
    print(which,'COMPLETE',summary,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('which',choices=['short','srp']);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args();run(args.which,args.workers)
