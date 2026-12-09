"""Registered simple subset-release controls, generation and held-out nulls."""
import argparse
import hashlib
import hmac
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import subset_release_diagnosis_v1 as s
import block_control_core as c

f,a,r,n,b,h=s.f,s.a,s.r,s.n,s.b,s.h
REG=r.ROOT/'configs/rp2_events/block_controls_v1.json'
OUT=r.ROOT/'results/rp2_events_block_controls_v1'


def layout(year):
    dates=n.DATES[n.YEARS==year];months=dates.astype('datetime64[M]').astype(int)%12
    blocks=(n.C['region_id'][:,None]*12+months[None,:]).ravel().astype(int)
    specs=s.specs(year);membership=np.zeros((len(specs),48))
    for i,sp in enumerate(specs):membership[i,np.unique(blocks[sp['_indices']])]=1
    return n.m.pk_for(n.C,dates),blocks,specs,membership


def decode_rows(dec,year,case,method,label,specs):
    expected=np.frombuffer(bytes.fromhex(case['payload_hex']),np.uint8)
    return [dict(year=year,case=case['id'],method=method,host=label,query=sp['id'],
        region=sp['region'],time_scale=sp['time_scale'],window=sp['window'],
        crc=bool(dec['crc'][i]),eligible=bool(dec['eligible'][i]),agreement=float(dec['agreement'][i]),
        score=float(dec['score'][i]),empty_groups=int(dec['empty_groups'][i]),
        payload_hex=bytes(dec['raw'][i,:8]).hex(),
        payload_recovered=bool(np.array_equal(dec['raw'][i,:8],expected))) for i,sp in enumerate(specs)]


def generate():
    if (OUT/'start.json').exists():raise RuntimeError('Preserve started experiment')
    OUT.mkdir(exist_ok=True);a.initialize();cfg=b.read(REG)
    paths=[REG,r.Path(__file__),r.Path(c.__file__),r.Path(h.h.__file__),r.Path(f.p.__file__),
           r.Path(s.__file__),r.Path(r.__file__),r.Path(f.__file__),r.Path(a.__file__),
           r.ROOT/'scripts/rp2_events/constraints.py',r.ROOT/'scripts/rp1/daily_mhw_dhw_v1.py',
           r.ROOT/cfg['case_source'],r.ROOT/cfg['region_source'],b.REF/'original_packed.npy',
           b.REF/'dates.npy',b.REF/'coordinates.npz',b.REF/'mhw_climatology.npz',
           b.REF/'dhw_climatology.npz',n.OUT/'err_packed.npy']
    b.dump(OUT/'start.json',dict(config=cfg,hashes={str(p.relative_to(r.ROOT)):b.sha(p) for p in paths},
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    b.dump(OUT/'public_layout.json',dict(coordinates={k:v.tolist() for k,v in n.C.items()},
        block_rule='region_id*12+calendar_month-1; date/global-grid PK; complete blocks only',
        years=cfg['years'],information_bits=64,frame_bits=80,repetition=3))
    rows=[];detection=[];blocklogs=[];witnesses=[]
    for year in cfg['years']:
        sel=n.YEARS==year;shape=n.PACK[sel].shape;raw=n.PACK[sel].T.ravel()
        pk,block,specs,membership=layout(year);masks=f.masks(year)
        local=np.array([v.T.ravel() for v in masks['local']])
        for case in a.CASES:
            key=n.m.yearkey(h.root_key(case),year);groups,aux=c.coordinate_maps(pk,key)
            np.testing.assert_array_equal(groups,h.h.group_ids(pk,key,240))
            word=n.w.frame(bytes.fromhex(case['payload_hex']))[1]
            proposals={};metas={};restores={}
            for method in cfg['methods']:
                name=method['id'];folder=OUT/str(year)/case['id']/name;start=time.monotonic()
                meta=None
                if method['kind']=='parity':
                    values=raw.copy()
                    for bid in range(48):
                        ids=np.flatnonzero(block==bid)
                        z,log=f.p.embed(raw[ids],groups[ids],np.argsort(pk[ids]),local[:,ids],word)
                        values[ids]=z
                        blocklogs.append(dict(year=year,case=case['id'],method=name,block=bid,
                            infeasible_groups=log['infeasible_groups'],changed=log['changed']))
                elif method.get('minimum_edits'):
                    values=raw.copy()
                    for bid in range(48):
                        ids=np.flatnonzero(block==bid)
                        z,fail=c.minimum_qim(raw[ids],groups[ids],aux[ids],local[:,ids],word,
                            method['step'],n.Q,method['target_signed_score'])
                        values[ids]=z
                        blocklogs.append(dict(year=year,case=case['id'],method=name,block=bid,
                            infeasible_groups=fail,changed=int(np.count_nonzero(z!=raw[ids]))))
                elif method['kind']=='QIM':
                    values=np.rint(c.quantize(raw*n.Q,word[groups],method['step'],2*method['step']*aux)/n.Q).astype(np.int16)
                else:
                    if 'HGW' not in proposals:
                        values=raw.copy();meta={};rev={}
                        for bid in range(48):
                            ids=np.flatnonzero(block==bid)
                            z,side,diag=h.h.embed(raw[ids],pk[ids],np.packbits(word).tobytes(),key,profile='A')
                            np.testing.assert_array_equal(h.h.restore(z,pk[ids],side,key),raw[ids])
                            values[ids]=z;meta[str(bid)]=h.decode_meta(side);rev[str(bid)]=side
                            blocklogs.append(dict(year=year,case=case['id'],method='HGW_proposal',block=bid,
                                rejected_groups=diag['rejected_groups'],changed=int(np.count_nonzero(z!=raw[ids]))))
                        proposals['HGW']=values;metas['HGW']=meta;restores['HGW']=rev
                    values=proposals['HGW'].copy();meta=metas['HGW']
                proposal=n.PACK.copy();proposal[sel]=values.reshape(shape[::-1]).T
                if method['filter']=='local':
                    proposal,log=a.CONSTRAINTS.apply(proposal,'local')
                else:
                    delta=proposal.astype(np.int64)-n.PACK.astype(np.int64)
                    allowed=(delta==0)|((n.ERR>0)&(abs(delta)<n.ERR))
                    allowed&=(proposal>=-300)&(proposal<=4500)
                    proposal=np.where(allowed,proposal,n.PACK).astype(np.int16)
                back=r.save_host(folder/'host.nc',proposal[sel],n.DATES[sel],n.C,n.Q)
                proposal[sel]=back;flat=back.T.ravel()
                auxbytes=0;restore=None
                if meta is not None:
                    folder.joinpath('decoder_aux.json').write_bytes(h.h.serialize(meta))
                    folder.joinpath('reversible_aux.json').write_bytes(h.h.serialize(restores['HGW']))
                    auxbytes=len(h.h.serialize(meta));restore=True
                    for bid in range(48):
                        ids=np.flatnonzero(block==bid)
                        restore &= bool(np.array_equal(h.h.restore(flat[ids],pk[ids],restores['HGW'][str(bid)],key),raw[ids]))
                metrics,events=r.scientific(proposal,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
                for label,xx in [('marked',flat),('Original',raw)]:
                    scores,counts=c.block_scores(xx,groups,aux,block,method,n.Q,meta)
                    dec=c.query_decode(scores,counts,membership)
                    detection.extend(decode_rows(dec,year,case,name,label,specs))
                delta=back.astype(np.int64)-n.PACK[sel];changed=delta!=0
                row=dict(year=year,case=case['id'],method=name,changed=int(changed.sum()),
                    RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*n.Q),max_change_C=float(abs(delta).max()*n.Q),
                    input_conditions_pass=bool(np.all(abs(delta[changed])<n.ERR[sel][changed]) and np.all((back>=-300)&(back<=4500))),
                    roundtrip_exact=True,decoder_aux_bytes=auxbytes,restoration_exact=restore,
                    **metrics,host_path=str((folder/'host.nc').relative_to(r.ROOT)),host_sha256=b.sha(folder/'host.nc'),
                    decoder_aux_sha256=b.sha(folder/'decoder_aux.json') if meta else '',seconds=time.monotonic()-start)
                rows.append(row);b.dump(folder/'summary.json',row);b.dump(folder/'events.json',events)
                # Real cropped file: decode with just crop coordinates and public parameters.
                sp=next(v for v in specs if v['region']==2 and v['window']=='M02')
                cc,dd=sp['_cells'],sp['_days'];coords={k:v[cc] for k,v in n.C.items()}
                crop=r.save_host(folder/'crop_GBR_Feb.nc',back[np.ix_(dd,cc)],n.DATES[sel][dd],coords,n.Q)
                witnesses.append(dict(path=str((folder/'crop_GBR_Feb.nc').relative_to(r.ROOT)),sha256=b.sha(folder/'crop_GBR_Feb.nc')))
                b.savecsv(OUT/'hosts.csv',rows);b.savecsv(OUT/'positive_raw.csv',detection)
                print(year,case['id'],name,'changes',row['changed'],'science',row['all_target_states_preserved'],flush=True)
    b.dump(OUT/'embedding_blocks.json',blocklogs);b.dump(OUT/'saved_crops.json',witnesses)
    b.dump(OUT/'generation.json',dict(status='COMPLETE',hosts=len(rows),queries=len(detection),
        hashes={v:b.sha(OUT/v) for v in ['hosts.csv','positive_raw.csv','embedding_blocks.json','saved_crops.json']}))


def init_nulls():
    global CFG,HOSTS
    CFG=b.read(REG);n.setup();HOSTS={}
    for year in CFG['years']:
        pk,block,specs,membership=layout(year);hosts=[]
        for row in b.rows(OUT/'hosts.csv'):
            if int(row['year'])!=year:continue
            path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
            method=next(m for m in CFG['methods'] if m['id']==row['method'])
            meta=b.read(path.parent/'decoder_aux.json') if method['kind']=='HGW' else None
            if meta:assert b.sha(path.parent/'decoder_aux.json')==row['decoder_aux_sha256']
            hosts.append((row,method,n.read_packed(path).T.ravel(),meta))
        HOSTS[year]=(pk,block,specs,membership,n.PACK[n.YEARS==year].T.ravel(),hosts)


def null_family(arg):
    stage,index=arg
    root=hmac.new(n.ROOTKEY,CFG['null_domain'].format(stage=stage,index=index).encode(),hashlib.sha256).digest()
    maxima={m['id']:-1. for m in CFG['methods']};counts={m:0 for m in maxima};passed=[]
    for year,(pk,block,specs,membership,original,hosts) in HOSTS.items():
        groups,aux=c.coordinate_maps(pk,n.m.yearkey(root,year));cache={}
        for row,method,marked,meta in hosts:
            for label,xx in [('marked',marked),('Original',original)]:
                tag=method['id']
                if label=='Original' and meta is None and tag in cache:dec=cache[tag]
                else:
                    sc,cnt=c.block_scores(xx,groups,aux,block,method,n.Q,meta)
                    dec=c.query_decode(sc,cnt,membership)
                    if label=='Original' and meta is None:cache[tag]=dec
                counts[tag]+=len(specs)
                eligible=dec['crc']&dec['eligible']
                for i in np.flatnonzero(eligible):
                    agreement=float(dec['agreement'][i]);maxima[tag]=max(maxima[tag],agreement)
                    passed.append(dict(stage=stage,family=index,year=year,case=row['case'],method=tag,
                        host=label,query=specs[i]['id'],agreement=agreement,payload_hex=bytes(dec['raw'][i,:8]).hex(),
                        exact_registered_message=bytes(dec['raw'][i,:8]).hex()==next(v for v in b.read(r.ROOT/CFG['case_source'])['cases'] if v['id']==row['case'])['payload_hex']))
    return dict(stage=stage,family=index,maxima=maxima,query_counts=counts,CRC_eligible=passed)


def collect(stage,count):
    rows=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_nulls) as pool:
        for i,row in enumerate(pool.map(null_family,[(stage,i) for i in range(count)])):
            rows.append(row)
            if (i+1)%10==0:
                print(stage,i+1,'/',count,flush=True)
                b.dump(OUT/f'{stage}_progress.json',dict(completed=i+1,total=count))
    b.dump(OUT/f'{stage}_families.json',rows);return rows


def detect():
    if (OUT/'thresholds.json').exists():raise RuntimeError('Detection started; do not retune')
    cfg=b.read(REG)
    for name,digest in b.read(OUT/'generation.json')['hashes'].items():assert b.sha(OUT/name)==digest
    calibration=collect('calibration',cfg['calibration_families']);positive=b.rows(OUT/'positive_raw.csv')
    thresholds={}
    for m in cfg['methods']:
        name=m['id'];evidence=[dict(agreement=v['maxima'][name],crc=v['maxima'][name]>=0,eligible=True) for v in calibration]
        evidence += [dict(agreement=float(v['agreement']),crc=v['crc']=='True',eligible=v['eligible']=='True') for v in positive if v['method']==name and v['host']=='Original']
        thresholds[name]=c.calibration_floor(evidence)
    b.dump(OUT/'thresholds.json',dict(thresholds=thresholds,calibration_sha256=b.sha(OUT/'calibration_families.json'),rule=cfg['calibration_rule']))
    validation=collect('validation',cfg['validation_families'])
    for row in positive:
        row['detector_accept']=row['crc']=='True' and row['eligible']=='True' and float(row['agreement'])>=thresholds[row['method']]
        row['recovered_and_accepted']=row['detector_accept'] and row['payload_recovered']=='True'
    b.savecsv(OUT/'positive_detection.csv',positive)
    per_method=[];families=cfg['validation_families'];allfalse=[]
    for method in cfg['methods']:
        name=method['id'];nf=sum(v['maxima'][name]>=thresholds[name] for v in validation)
        per_method.append(dict(method=name,false_families=nf,families=families,upper95=b.cp_upper(nf,families),threshold=thresholds[name]))
    for fam in validation:
        allfalse.extend(v for v in fam['CRC_eligible'] if v['agreement']>=thresholds[v['method']])
    joint=sum(any(v['maxima'][m]>=thresholds[m] for m in thresholds) for v in validation)
    b.dump(OUT/'false_accepts.json',allfalse)
    b.dump(OUT/'detection.json',dict(status='COMPLETE',per_method=per_method,joint_false_families=joint,
        families=families,joint_upper95=b.cp_upper(joint,families),
        validation_queries=sum(sum(v['query_counts'].values()) for v in validation),
        hashes={name:b.sha(OUT/name) for name in ['thresholds.json','calibration_families.json','validation_families.json','positive_detection.csv','false_accepts.json']}))
    print('Detection complete; joint false families',joint,'/',families,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','detect']);args=parser.parse_args()
    globals()[args.stage]()
