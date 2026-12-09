#!/usr/bin/env python3
"""Candidate-only detector verification, with disjoint calibration/validation draws.

Accelerators cache native operations or aggregate their identical votes. They do
not change a bit rule, embedding, key, payload or old result. validate-equivalence
must pass before any calibration draw. All scientific thresholds are unchanged.
"""
from __future__ import annotations
import scan_baseline_parameters_v3 as b
import argparse,contextlib,io,json,time,hashlib,ctypes,os
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
from scipy.stats import beta,binom
from owb.payload import result as payload_result,frame
from baselines_v07.methods import haar
from watermark.carrier import carrier_vector,pair_sign
OUT=b.ROOT/'results/rp1_detection_science_v3'
PILOT=b.ROOT/'results/rp1_strength_study_v3'
CTX={}
ST_MODULE=b.st.module


def load_points():
    import csv
    rows=list(csv.DictReader((PILOT/'pilot_results_combined.csv').open()))
    return [dict(point_id=r['point_id'],method=r['method'],parameters=json.loads(r['parameters']))
            for r in rows if r['exact_claim']=='True']


def protocol():
    OUT.mkdir(exist_ok=True,parents=True)
    p=OUT/'protocol.json'
    if p.exists():assert b.sha(p)==(OUT/'protocol.sha256').read_text().strip();return json.loads(p.read_text())
    points=load_points();assert len(points)==52
    r=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),status='PRE_EXECUTION',points=points,
        scope='conditional false-acceptance calibration on saved pilot hosts; scientific extension; RP2 excluded',
        calibration_draws=20,validation_draws=60,draw_id_prefix='wrong_rp1_detection_science_v3_',
        draw_independence='fresh domain-separated HKDF pseudorandom key/seed per draw, shared across methods within draw',
        nulls={'clean':'Original at fixed host, fresh key; ST uses a uniformly sampled 52-week Original window and the fixed correct public reference',
               'wrong':'saved marked host, fresh key; ST uses two independently sampled distinct ocean coordinates as incorrect reference'},
        clean_ST_window_sampling='with replacement from starts 0..1618 on fixed 1670-week archive; overlapping/repeated windows allowed; conditional finite-archive sampler, not independent ocean years',
        AK_rule='alpha=min(1e-4, 0.5*minimum AK clean/wrong p in calibration); alpha=0 rejects everything; freeze before validation',
        message_rule='exact declared payload plus native CRC where present; HGW all bits present; ST full 216-bit match replaces uncalibrated NC>=.75 for ownership decision',
        ST_native_rule_retained=True,positive_detection_requirement='correct identity on pilot and on added 2015 data',
        validation_target=.05,confidence='one-sided 95% exact binomial upper bound; per point and trial-wise ANY false accept over all 52 points and both null classes',
        population_limit='conditional on fixed saved candidates, payload and sampled key/reference/window distribution; no new-time or multi-embedding-key sensitivity guarantee',
        eligible_rule='pilot exact recovery AND validation upper bound <=.05 for each null AND exact recovery on extension; all exclusions retained',
        science_original_selection='earliest subsequent registered 52-week block containing Original-positive and Original-negative warm weeks',
        original_selected_block=[1305,1357],original_selected_support={'warm_weeks':35,'non_warm_weeks':17},
        science_windows=[[1253,1305],[1305,1357]],complete_seasons_expected=7,
        scientific_reference='existing Original-only retrospective 1991-2020 seasonal reference; no fitting watermarked climatology',
        region={'lat':[-5,5],'lon_east':[190,240]},scientific_thresholds_from='configs/rp1/rp1_confirmation_registry_v2.json',
        spatial_distortion_admission_gate=False,test_access=False,rp2=False,rounding_or_attack_experiments=False,
        source_pilot_summary_sha256=b.sha(PILOT/'pilot_results_combined.csv'),
        scientific_registry_sha256=b.sha(b.ROOT/'configs/rp1/rp1_confirmation_registry_v2.json'),
        sources=['https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm',
                 'https://ecowatch.noaa.gov/thematic/marine-heatwaves'])
    b.dump(p,r);(OUT/'protocol.sha256').write_text(b.sha(p)+'\n');return r


def key_for(stage,i):
    root=b.read_hex_root(b.ROOT/'keys/watermark_v1.key')
    return b.manifest_key(root,f'wrong_rp1_detection_science_v3_{stage}_{i:03d}')


def st_features(grid,lat,lon):
    ext=ST_MODULE('watermark_extraction_sst')
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        pts=ext.extract_candidate_points(grid,lon,lat,None,np.all(np.isfinite(grid),axis=0))
    inds=np.array([p['indices'] for p in pts]);coords=np.array([p['coords'] for p in pts],dtype=float)
    return coords,np.asarray(grid[:,inds[:,0],inds[:,1]],dtype=float)


def st_groups(coords,pa,pb):
    # Scalar geometry and formatting EXACTLY as published source; cache elsewhere.
    ext=ST_MODULE('watermark_extraction_sst');aa=np.round(np.asarray(pa,dtype=float),2);bb=np.round(np.asarray(pb,dtype=float),2)
    vv=bb-aa;n2=np.linalg.norm(vv);groups=np.full(len(coords),-1,dtype=int)
    for j,point in enumerate(coords):
        v1=np.round(point,2)-aa;n1=np.linalg.norm(v1)
        if n1<1e-12 or n2<1e-12:continue
        angle=np.arccos(np.clip(np.dot(v1,vv)/(n1*n2),-1.,1.))
        groups[j]=ext.compute_geometric_signature(angle,n1/n2)%216
    return groups


def st_decode(features,pa,pb,delta,groups=None):
    coords,values=features
    if groups is None:groups=st_groups(coords,pa,pb)
    rem=np.remainder(values,delta)
    votes=np.sum(~((rem<.25*delta)|(rem>.75*delta)),axis=0)
    bit=(votes>values.shape[0]/2).astype(np.uint8);valid=groups>=0
    ones=np.bincount(groups[valid],weights=bit[valid],minlength=216)
    counts=np.bincount(groups[valid],minlength=216)
    return (ones>counts/2).astype(np.uint8)


def fast_anchors(points):
    # Exact ordered argmax of squared half-degree distances. Integer differences
    # make ties exact; scalar sqrt in native code preserves the same order.
    p=np.array([v['coords'] for v in points],float);best=-1.;pair=None
    for i in range(len(p)-1):
        d=np.sum((p[i+1:]-p[i])**2,axis=1);j=int(np.argmax(d))
        if d[j]>best:best=float(d[j]);pair=(i,i+1+j)
    return points[pair[0]]['coords'],points[pair[1]]['coords']


def hgw_decode(x,meta,groups256):
    ng=meta['ng'];g=groups256%ng;h=np.abs(x.astype(np.int64)-meta['predictor'])
    peaks=np.full(ng,-99999,dtype=np.int64);step=np.zeros(ng,dtype=np.int64)
    for gs,p in meta['params'].items():
        peaks[int(gs)]=p['peak'];step[int(gs)]=1 if p['direction']=='right' else -1
    n0=np.bincount(g[h==peaks[g]],minlength=ng)
    n1=np.bincount(g[h==peaks[g]+step[g]],minlength=ng)
    votes={gs:[int(n0[int(gs)]),int(n1[int(gs)])] for gs in meta['params']}
    bits=[None]*ng
    for gs,(a,c) in votes.items():
        if a!=c:bits[int(gs)]=int(c>a)
    return dict(bits=bits,votes=votes)


def srp_decode_many(arrays,key):
    """Native centered PN numerator; positive normalization cannot change bits.

    Decoder repeats by hard bit majority, not score magnitude. Bincount changes
    sum order only; native bit equivalence is checked before experiments.
    """
    n,T=arrays[0].shape;tot=np.zeros((len(arrays),240));counts=None
    for pair in range(T//2):
        block_id,pair_id=divmod(pair,26)
        parts,pn=carrier_vector(key,block_id,pair_id,n,240);sign=pair_sign(key,block_id,pair_id)
        slot=np.empty(n,np.int16);carrier=np.empty(n,np.int8)
        for j,g in enumerate(parts):slot[g]=j;carrier[g]=pn[j]*sign
        counts=np.bincount(slot,minlength=240)
        for k,x in enumerate(arrays):
            diff=(x[:,2*pair]-x[:,2*pair+1])*.5
            means=np.bincount(slot,weights=diff,minlength=240)/counts
            tot[k]+=np.bincount(slot,weights=(diff-means[slot])*carrier,minlength=240)
    return [payload_result(v) for v in tot]


def prepare_context():
    global CTX
    r=protocol();d=b.inputs();points=r['points'];xs={};records={};stf={}
    for p in points:
        branch='srp_long_host_v1' if p['method']=='SRP-WM' else 'pilot_v1'
        folder=PILOT/branch/'points'/p['point_id'];rec=json.loads((folder/'result.json').read_text())
        assert b.sha(folder/'candidate.nc')==rec['candidate_sha256']
        records[p['point_id']]=rec
        if p['method']=='SRP-WM':
            with b.netCDF4.Dataset(folder/'candidate_676.nc') as nc:xs[p['point_id']]=np.asarray(nc['sst'][:]).reshape(676,-1)[:,d['idx']].T.copy()
        else:xs[p['point_id']]=b.read_nc(folder/'candidate.nc',d,p['method'] in ('AK','HGW-OISST-adapted'),p['method']=='ST-Mark')
        if p['method']=='ST-Mark':
            a=np.full((52,180*360),np.nan);a[:,d['idx']]=xs[p['point_id']].T
            stf[p['point_id']]=st_features(a.reshape(52,180,360)[:,::-1,:],d['lat'][::-1],d['lon'])
    with b.netCDF4.Dataset(b.ROOT/'data/processed/oisst_train_original.nc') as nc:
        v=nc['sst'];v.set_auto_maskandscale(False);raw=np.asarray(v[:])
    allx=np.asarray(raw.reshape(1670,-1)[:,d['idx']].T,dtype=float)*.01;del raw
    original676=allx[:,629:1305].copy()
    ref=json.loads((PILOT/'pilot_v1/st_reference.json').read_text())
    CTX=dict(protocol=r,d=d,points=points,xs=xs,records=records,stf=stf,allx=allx,original676=original676,
        ref=ref,mark=np.unpackbits(np.frombuffer((b.st.SRC/'watermark2.bin').read_bytes(),np.uint8)),
        pk=(d['idx'][:,None]+np.arange(1253,1305)[None,:]*64800).ravel())


def matched(result,payload=b.PAYLOAD):
    return b.detection_summary(result,payload)['claim_accept']


def run_draw(stage,i):
    t=time.monotonic();c=CTX;d=c['d'];key=key_for(stage,i);out={};keyhash=hashlib.sha256(key).hexdigest()
    points=c['points'];xs=c['xs']
    # AK uses the exact native C marking kernel's original_matches statistic.
    ak=b.AK();cfg=dict(lat_index=d['idx']//360,lon_index=d['idx']%360,time_start=1253,gamma=1,xi=1)
    dig,mark=ak.prepare(d['packed'],key,cfg);tmp=np.empty_like(d['packed']);stats=np.zeros(3,np.uint64)
    for p in [p for p in points if p['method']=='AK']:
        vals={}
        for label,x in [('clean',d['packed']),('wrong',xs[p['point_id']])]:
            b.AK.__module__  # kernel is read-only; no candidate is modified
            from baselines_v07.methods import LIB
            LIB.ak_apply(x.ctypes.data,tmp.ctypes.data,dig.ctypes.data,mark.ctypes.data,x.size,p['parameters']['gamma'],p['parameters']['xi'],stats.ctypes.data)
            n,m=int(stats[0]),int(stats[1]);vals[label]={'p':float(binom.sf(m-1,n,.5)) if n else 1.,'n':n,'m':m}
        out[p['point_id']]=vals
    del dig,mark,tmp
    hg=[p for p in points if p['method']=='HGW-OISST-adapted']
    groups256=b.hgw.group_ids(c['pk'],key,256)
    for p in hg:
        folder=PILOT/'pilot_v1/points'/p['point_id'];meta=json.loads((folder/'side_information.json').read_text())
        payload=(b.PAYLOAD*4)[:p['parameters']['payload_bits']//8]
        out[p['point_id']]={label:dict(accept=b.hgw.verify(hgw_decode(x.ravel(),meta,groups256),payload)['accepted'])
                          for label,x in [('clean',d['packed']),('wrong',xs[p['point_id']])]}
    del groups256
    qm=b.ScalarMethod('QIM');qm.prepare(d['x'].size,key);qm.prepare=lambda n,k:qm
    for p in [p for p in points if p['method']=='QIM']:
        out[p['point_id']]={label:dict(accept=matched(qm.detect(x,key,p['parameters'])))
                    for label,x in [('clean',d['x']),('wrong',xs[p['point_id']])]}
    del qm
    dw=b.TemporalDWT();state=dw.prepare(d['x'],key);slot,u=state[1:]
    dw.prepare=lambda x,k:(haar(x)[1].T.ravel(),slot,u)
    for p in [p for p in points if p['method']=='TemporalDWT-QIM']:
        out[p['point_id']]={label:dict(accept=matched(dw.detect(x,key,p['parameters'])))
                  for label,x in [('clean',d['x']),('wrong',xs[p['point_id']])]}
    sp=[p for p in points if p['method']=='SRP-WM']
    values=srp_decode_many([c['original676']]+[xs[p['point_id']] for p in sp],key)
    for p,v in zip(sp,values[1:]):out[p['point_id']]={'clean':dict(accept=matched(values[0])),'wrong':dict(accept=matched(v))}
    rng=np.random.default_rng(int.from_bytes(key[:16],'big'));start=int(rng.integers(0,1619))
    ids=rng.choice(d['idx'],size=2,replace=False)
    pa=[float(d['lon'][ids[0]%360]),float(d['lat'][ids[0]//360])]
    pb=[float(d['lon'][ids[1]%360]),float(d['lat'][ids[1]//360])]
    assert [pa,pb]!=[c['ref']['Pa'],c['ref']['Pb']]
    grid=np.full((52,64800),np.nan);grid[:,d['idx']]=c['allx'][:,start:start+52].T
    features=st_features(grid.reshape(52,180,360)[:,::-1,:],d['lat'][::-1],d['lon']);del grid
    correct_groups=st_groups(features[0],c['ref']['Pa'],c['ref']['Pb'])
    group_cache={}
    for p in [p for p in points if p['method']=='ST-Mark']:
        f=c['stf'][p['point_id']];h=hashlib.sha256(f[0].tobytes()).hexdigest()
        if h not in group_cache:group_cache[h]=st_groups(f[0],pa,pb)
        vals={}
        for label,bits in [('clean',st_decode(features,c['ref']['Pa'],c['ref']['Pb'],p['parameters']['delta'],correct_groups)),('wrong',st_decode(f,pa,pb,p['parameters']['delta'],group_cache[h]))]:
            native=b.st.score(bits,c['mark']);vals[label]=dict(accept=native['exact_recovery'],native_NC_accept=native['paper_NC_ge_075'],agreement=1-native['payload_BER'])
        out[p['point_id']]=vals
    result=dict(stage=stage,draw=i,key_id=f'wrong_rp1_detection_science_v3_{stage}_{i:03d}',key_sha256=keyhash,ST_clean_window=[start,start+52],ST_wrong_reference=[pa,pb],points=out,runtime_seconds=time.monotonic()-t)
    b.dump(OUT/'draws'/stage/f'{i:03d}.json',result)
    return i,result['runtime_seconds']


def run(stage,workers):
    protocol();assert (OUT/'equivalence.json').exists()
    eq=json.loads((OUT/'equivalence.json').read_text());assert eq['status']=='PASS'
    if stage=='validation':assert (OUT/'thresholds.json').exists();assert b.sha(OUT/'thresholds.json')==(OUT/'thresholds.sha256').read_text().strip()
    prepare_context();n=20 if stage=='calibration' else 60
    pending=[i for i in range(n) if not (OUT/'draws'/stage/f'{i:03d}.json').exists()]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
        futures={pool.submit(run_draw,stage,i):i for i in pending}
        for f in as_completed(futures):i,seconds=f.result();print(stage,i,'seconds',round(seconds,2),flush=True)


def freeze_thresholds():
    p=OUT/'thresholds.json'
    if p.exists():assert b.sha(p)==(OUT/'thresholds.sha256').read_text().strip();return
    draws=[json.loads((OUT/'draws/calibration'/f'{i:03d}.json').read_text()) for i in range(20)]
    ps=[v['p'] for d in draws for point in d['points'].values() for v in point.values() if 'p' in v]
    alpha=min(1e-4,.5*min(ps));r=dict(AK_alpha=alpha,calibration_min_AK_p=min(ps),ST_rule='all 216 bits match',other_message_rule='native decoder exact payload and CRC where present',calibration_draws=20,validation_not_read=True,created_at_utc=datetime.now(timezone.utc).isoformat())
    b.dump(p,r);(OUT/'thresholds.sha256').write_text(b.sha(p)+'\n');print(r,flush=True)


def upper(k,n):return 1. if k==n else float(beta.ppf(.95,k+1,n-k))


def summarize():
    r=protocol();thresholds=json.loads((OUT/'thresholds.json').read_text());alpha=thresholds['AK_alpha']
    draws=[json.loads((OUT/'draws/validation'/f'{i:03d}.json').read_text()) for i in range(60)]
    def accept(v):return v['p']<alpha if 'p' in v else v['accept']
    rows=[];any_flags=[]
    for d in draws:any_flags.append(any(accept(v) for p in d['points'].values() for v in p.values()))
    for p in r['points']:
        rec=[]
        for label in ['clean','wrong']:
            k=sum(accept(d['points'][p['point_id']][label]) for d in draws)
            rec.append(dict(null=label,accepted=k,n=60,rate=k/60,upper95=upper(k,60)))
        folder=PILOT/('srp_long_host_v1' if p['method']=='SRP-WM' else 'pilot_v1')/'points'/p['point_id']
        pilot=json.loads((folder/'result.json').read_text())
        positive=pilot['detection']['marked']['native_p']<alpha if p['method']=='AK' else pilot['detection']['marked']['claim_accept']
        rows.append(dict(p,positive=positive,controls=rec,eligible=bool(positive and all(x['upper95']<=.05 for x in rec))))
    any_k=sum(any_flags)
    out=dict(status='COMPLETE',thresholds=thresholds,points=rows,
        trial_any_false_accept=dict(k=any_k,n=60,upper95=upper(any_k,60),target=.05,meets_conditional_target=upper(any_k,60)<=.05),
        eligible_count=sum(p['eligible'] for p in rows),not_pilot_detectable=12,
        statistical_scope=r['population_limit'],all_52_points_and_both_nulls_in_trial_any=True)
    b.dump(OUT/'detection_summary.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('points','thresholds')},indent=2),flush=True)


def equivalence():
    protocol();prepare_context();c=CTX;d=c['d'];key=b.manifest_key(b.read_hex_root(b.ROOT/'keys/watermark_v1.key'),'embed_001');wrong=b.manifest_key(b.read_hex_root(b.ROOT/'keys/watermark_v1.key'),'wrong_001');checks=[]
    # Every existing ST positive/Original/swapped-reference extraction bit.
    grid=np.full((52,64800),np.nan);grid[:,d['idx']]=d['x'].T
    of=st_features(grid.reshape(52,180,360)[:,::-1,:],d['lat'][::-1],d['lon'])
    for p in [p for p in c['points'] if p['method']=='ST-Mark']:
        rec=c['records'][p['point_id']]
        for label,f,pa,pb in [('marked',c['stf'][p['point_id']],c['ref']['Pa'],c['ref']['Pb']),('original',of,c['ref']['Pa'],c['ref']['Pb']),('wrong',c['stf'][p['point_id']],c['ref']['Pb'],c['ref']['Pa'])]:
            bits=st_decode(f,pa,pb,p['parameters']['delta']);assert bits.tolist()==rec['detection'][label]['bits'],(p,label)
        checks.append(p['point_id']+' ST all native fixture bits equal')
    # HGW compare all bit votes, not only the final Boolean decision.
    for k,label in [(key,'marked'),(wrong,'wrong')]:
        groups=b.hgw.group_ids(c['pk'],k,256)
        for p in [p for p in c['points'] if p['method']=='HGW-OISST-adapted']:
            meta=json.loads((PILOT/'pilot_v1/points'/p['point_id']/'side_information.json').read_text())
            v=hgw_decode(c['xs'][p['point_id']].ravel(),meta,groups);native=c['records'][p['point_id']]['detection'][label]
            assert v['bits']==native['bits'] and v['votes']==native['votes'],p
            checks.append(p['point_id']+' HGW '+label+' all votes equal')
    # Native SRP normalization is positive; verify all recovered coded bits.
    sp=[p for p in c['points'] if p['method']=='SRP-WM']
    for k,label in [(key,'marked'),(wrong,'wrong')]:
        vals=srp_decode_many([c['xs'][p['point_id']] for p in sp],k)
        for p,v in zip(sp,vals):
            assert v['coded_bits']==c['records'][p['point_id']]['detection'][label]['coded_bits'],(p,label)
            checks.append(p['point_id']+' SRP '+label+' all coded bits equal')
    # Native AK kernel statistics equal independently executed native detector.
    ak=b.AK();cfg=dict(lat_index=d['idx']//360,lon_index=d['idx']%360,time_start=1253,gamma=1,xi=1);state=ak.prepare(d['packed'],wrong,cfg)
    for p in [p for p in c['points'] if p['method']=='AK']:
        cfg.update(p['parameters']);_,stats=ak.embed_prepared(c['xs'][p['point_id']],state,cfg)
        native=c['records'][p['point_id']]['detection']['wrong'];assert stats['selected']==native['n'] and stats['original_matches']==native['m']
        checks.append(p['point_id']+' AK exact native n,m')
    # QIM and Haar invoke the unchanged native detector; test cached preparation.
    qm=b.ScalarMethod('QIM');qm.prepare(d['x'].size,key);qm.prepare=lambda n,k:qm
    dw=b.TemporalDWT();state=dw.prepare(d['x'],key);slot,u=state[1:];dw.prepare=lambda x,k:(haar(x)[1].T.ravel(),slot,u)
    for p in [p for p in c['points'] if p['method'] in ('QIM','TemporalDWT-QIM')]:
        method=qm if p['method']=='QIM' else dw;v=method.detect(c['xs'][p['point_id']],key,p['parameters'])
        assert v['coded_bits']==c['records'][p['point_id']]['detection']['marked']['coded_bits']
        checks.append(p['point_id']+' cached native coded bits equal')
    b.dump(OUT/'equivalence.json',dict(status='PASS',checks=checks,source_sha256=b.sha(Path(__file__))))
    print('Native equivalence PASS',len(checks),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','equivalence','calibration','freeze','validation','summary']);a.add_argument('--workers',type=int,default=4);args=a.parse_args()
    if args.stage=='prepare':protocol();print('Protocol saved')
    elif args.stage=='equivalence':equivalence()
    elif args.stage in ('calibration','validation'):run(args.stage,args.workers)
    elif args.stage=='freeze':freeze_thresholds()
    else:summarize()
