"""Frozen parity control: new calendar years, then exploratory crop boundaries."""
import argparse
import hashlib
import hmac
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import block_controls_v1 as v
import parity_crop_core as crop

f,a,r,n,b,h,c=v.f,v.a,v.r,v.n,v.b,v.h,v.c
REG=r.ROOT/'configs/rp2_events/block_confirmation_v1.json'
OUT=r.ROOT/'results/rp2_events_block_confirmation_v1'
METHOD=dict(id='Parity_local',kind='parity',filter='local')


def read_day(arg):
    date,coords,scale=arg;ss=str(date)
    path=r.ROOT/f'data/raw/oisst_v2_1_daily/{ss[:4]}/oisst-avhrr-v02r01.{ss.replace("-", "")}.nc'
    with r.netCDF4.Dataset(path) as ds:
        actual=str(r.netCDF4.num2date(ds['time'][0],ds['time'].units))[:10];assert actual==ss
        np.testing.assert_array_equal(ds['lat'][:][coords['indices']//1440],coords['lat'])
        np.testing.assert_array_equal(ds['lon'][:][coords['indices']%1440],coords['lon'])
        arrays=[]
        for name in ['sst','err']:
            var=ds[name];var.set_auto_maskandscale(False)
            assert var.dtype==np.dtype('int16') and float(var.scale_factor)==scale and float(var.add_offset)==0
            arr=np.asarray(var[:]).ravel()[coords['indices']].astype(np.int16)
            assert np.all(arr!=var._FillValue)
            if name=='err':assert np.all(arr>0) and var.long_name=='Estimated error standard deviation of analysed_sst'
            arrays.append(arr)
    return *arrays,dict(date=ss,path=str(path.relative_to(r.ROOT)),sha256=b.sha(path))


def extract():
    if (OUT/'start.json').exists():raise RuntimeError('Preserve started confirmation')
    cfg=b.read(REG);OUT.mkdir(exist_ok=True);n.setup()
    assert b.read(r.ROOT/cfg['frozen_threshold_source'])['thresholds']['Parity_local']==cfg['threshold']
    dates=np.arange(np.datetime64(cfg['context_dates'][0]),np.datetime64(cfg['context_dates'][1])+1)
    assert all((r.ROOT/f'data/raw/oisst_v2_1_daily/{str(d)[:4]}/oisst-avhrr-v02r01.{str(d).replace("-", "")}.nc').exists() for d in dates)
    paths=[REG,r.Path(__file__),r.Path(crop.__file__),r.Path(c.__file__),r.Path(f.p.__file__),r.Path(f.__file__),
           r.Path(v.__file__),r.Path(r.__file__),r.ROOT/'scripts/rp2_events/constraints.py',r.ROOT/'scripts/rp1/daily_mhw_dhw_v1.py',
           r.ROOT/cfg['case_source'],r.ROOT/cfg['region_source'],r.ROOT/cfg['frozen_threshold_source'],
           b.REF/'coordinates.npz',b.REF/'mhw_climatology.npz',b.REF/'dhw_climatology.npz',
           r.ROOT/'results/rp2_events_block_detection_v2/completion.json']
    b.dump(OUT/'start.json',dict(config=cfg,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        hashes={str(p.relative_to(r.ROOT)):b.sha(p) for p in paths},selection_before_new_SST_outcomes=True,
        previous_scope='daily RP2 2014/2020 with 2013-2021 context; historical weekly included 2022-Jan2023',
        inspection_limit='Searched repository RP2 configs and research definitions; original data inventory/header checks do not imply unseen physical data worldwide.'))
    packed=[];error=[];sources=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(sst,err,source) in enumerate(pool.map(read_day,[(d,n.C,n.Q) for d in dates],chunksize=8)):
            packed.append(sst);error.append(err);sources.append(source)
            if (i+1)%100==0:print('extracted',i+1,'/',len(dates),flush=True)
    np.save(OUT/'dates.npy',dates);np.save(OUT/'original_packed.npy',np.stack(packed));np.save(OUT/'err_packed.npy',np.stack(error))
    b.dump(OUT/'sources.json',sources)
    b.dump(OUT/'extraction.json',dict(status='COMPLETE',days=len(dates),cells=len(n.C['indices']),scale=n.Q,
        dates=[str(dates[0]),str(dates[-1])],err_min_ticks=int(np.min(error)),err_max_ticks=int(np.max(error)),
        hashes={name:b.sha(OUT/name) for name in ['dates.npy','original_packed.npy','err_packed.npy','sources.json']}))


def initialize(science=False):
    cfg=b.read(REG);n.setup()
    n.DATES=np.load(OUT/'dates.npy');n.PACK=np.load(OUT/'original_packed.npy');n.ERR=np.load(OUT/'err_packed.npy')
    n.X=n.PACK.astype(float)*n.Q;n.YEARS=n.DATES.astype('datetime64[Y]').astype(int)+1970
    a.CASES=b.read(r.ROOT/cfg['case_source'])['cases']
    if science:
        a.CL=dict(np.load(b.REF/'mhw_climatology.npz'));a.DC=dict(np.load(b.REF/'dhw_climatology.npz'))
        a.TROP=np.isin(n.C['region_id'],[2,3])
        om,oc,oe=r.science.mhw_events(n.DATES,n.X,a.CL['seasonal'],a.CL['threshold'])
        _,od,ol,ol7=r.science.dhw_metrics(n.X,a.DC['mmm']);a.REFERENCE=om,oc,oe,od,ol,ol7
        _,_,doy=r.science.calendar(n.DATES)
        a.CONSTRAINTS=r.EventConstraints(n.PACK,n.Q,n.ERR,a.CL['seasonal'][doy],a.CL['threshold'][doy],a.DC['mmm'],a.TROP)


def records(dec,specs,year,case,host,policy,floor):
    accept=c.accepts(dec,floor);expected=np.frombuffer(bytes.fromhex(case['payload_hex']),np.uint8)
    return [dict(year=year,case=case['id'],host=host,policy=policy,query=sp['id'],
        family=sp.get('family','primary'),region=sp['region'],width=sp.get('width',4),position=sp.get('position','whole'),
        days=sp['days'],cells=sp['cells'],complete_blocks=sp.get('complete_blocks',''),
        time_scale=sp.get('time_scale','crop'),crc=bool(dec['crc'][i]),agreement=float(dec['agreement'][i]),
        eligible=bool(dec['eligible'][i]),empty_groups=int(dec['empty_groups'][i]),payload_hex=bytes(dec['raw'][i,:8]).hex(),
        payload_recovered=bool(np.array_equal(dec['raw'][i,:8],expected)),detector_accept=bool(accept[i]),
        recovered_and_accepted=bool(accept[i] and np.array_equal(dec['raw'][i,:8],expected))) for i,sp in enumerate(specs)]


def generate():
    if (OUT/'generation.json').exists() or (OUT/'hosts.csv').exists():raise RuntimeError('Preserve candidates')
    initialize(True);cfg=b.read(REG);hosts=[];positives=[];logs=[];coverage=[];boundary=[]
    regions=b.read(r.ROOT/cfg['region_source'])['regions']
    for year in cfg['years']:
        sel=n.YEARS==year;raw=n.PACK[sel].T.ravel();pk,block,specs,mem=v.layout(year)
        geos,queries=crop.plans(n.C,n.DATES[sel],regions,cfg)
        b.dump(OUT/f'queries_{year}.json',queries)
        mm=f.masks(year);allowed=np.array([z.T.ravel() for z in mm['local']])
        om,oc,oe,od,ol,ol7=a.REFERENCE
        for ri in range(4):
            cells=n.C['region_id']==ri;mask=sel[:,None]&cells[None,:]
            events=[e for e in oe if cells[e['cell']] and e['end']>=f'{year}-01-01' and e['start']<=f'{year}-12-31']
            coverage.append(dict(year=year,region=ri,cells=int(cells.sum()),days=int(sel.sum()),
                MHW_member_cell_days=int(om[mask].sum()),MHW_nonmember_cell_days=int((~om[mask]).sum()),
                MHW_events_overlapping=len(events),MHW_complete_overlapping=sum(not e['censored'] for e in events),
                MHW_censored_overlapping=sum(e['censored'] for e in events),
                DHW_ge4_cell_days=int((od[mask]>=4).sum()) if ri>=2 else None,
                DHW_ge8_cell_days=int((od[mask]>=8).sum()) if ri>=2 else None,
                DHW_daily_levels=sorted(np.unique(ol[mask]).astype(int).tolist()) if ri>=2 else []))
        for case in a.CASES:
            key=n.m.yearkey(h.root_key(case),year);g,aux=c.coordinate_maps(pk,key)
            word=n.w.frame(bytes.fromhex(case['payload_hex']))[1];values=raw.copy()
            for bid in range(48):
                ids=np.flatnonzero(block==bid);z,log=f.p.embed(raw[ids],g[ids],np.argsort(pk[ids]),allowed[:,ids],word)
                values[ids]=z;logs.append(dict(year=year,case=case['id'],block=bid,changed=log['changed'],
                    initial_mismatch_groups=log['initial_mismatch_groups'],infeasible_groups=log['infeasible_groups']))
            folder=OUT/str(year)/case['id'];back=r.save_host(folder/'host.nc',values.reshape(n.PACK[sel].T.shape).T,n.DATES[sel],n.C,n.Q)
            output=n.PACK.copy();output[sel]=back
            metrics,events=r.scientific(output,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
            b.dump(folder/'events.json',events)
            delta=back.astype(int)-n.PACK[sel].astype(int);changed=delta!=0
            row=dict(year=year,case=case['id'],changed=int(changed.sum()),RMS_C=float(np.sqrt(np.mean(delta**2))*n.Q),
                max_change_C=float(abs(delta).max()*n.Q),input_conditions_pass=bool(np.all(abs(delta[changed])<n.ERR[sel][changed]) and np.all((back>=-300)&(back<=4500))),
                roundtrip_exact=True,**metrics,host_path=str((folder/'host.nc').relative_to(r.ROOT)),host_sha256=b.sha(folder/'host.nc'))
            hosts.append(row);b.dump(folder/'summary.json',row)
            for label,x in [('marked',back.T.ravel()),('Original',raw)]:
                sc,ct=c.block_scores(x,g,aux,block,METHOD,n.Q);dec=c.query_decode(sc,ct,mem)
                positives.extend(records(dec,specs,year,case,label,'frozen_complete_queries',cfg['threshold']))
                partial,whole=crop.decode_crops(x,g,len(n.DATES[sel]),geos,queries)
                boundary.extend(records(partial,queries,year,case,label,'all_observed_parts',cfg['threshold']))
                boundary.extend(records(whole,queries,year,case,label,'complete_blocks_only',cfg['threshold']))
            # Keep one spatial and one time-offset crop as real native files.
            for tag in ['GBR_nearby_w2_center_M02','NE_Pacific_w4_center_M01_plus7_30d']:
                q=next(z for z in queries if z['id']==tag);cells=geos[q['geometry']]['cells']
                dd=np.flatnonzero((n.DATES[sel]>=np.datetime64(q['start']))&(n.DATES[sel]<=np.datetime64(q['end'])))
                r.save_host(folder/f'{tag}.nc',back[np.ix_(dd,cells)],n.DATES[sel][dd],{k:vv[cells] for k,vv in n.C.items()},n.Q)
            b.savecsv(OUT/'hosts.csv',hosts);b.savecsv(OUT/'primary.csv',positives);b.savecsv(OUT/'boundary.csv',boundary)
            print('generated',year,case['id'],'science',metrics['all_target_states_preserved'],'changes',row['changed'],flush=True)
    joint=[]
    for case in a.CASES:
        output=n.PACK.copy()
        for year in cfg['years']:output[n.YEARS==year]=n.read_packed(OUT/str(year)/case['id']/'host.nc')
        metrics,events=r.scientific(output,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        joint.append(dict(case=case['id'],years=cfg['years'],**metrics));b.dump(OUT/'joint'/f"{case['id']}_events.json",events)
    b.dump(OUT/'joint_science.json',joint);b.dump(OUT/'embedding.json',logs);b.savecsv(OUT/'coverage.csv',coverage)
    b.dump(OUT/'generation.json',dict(status='COMPLETE',hosts=len(hosts),primary_rows=len(positives),boundary_rows=len(boundary),
        hashes={name:b.sha(OUT/name) for name in ['hosts.csv','primary.csv','boundary.csv','coverage.csv','joint_science.json','embedding.json']}))


def init_nulls():
    global CFG,HOSTS
    initialize();CFG=b.read(REG);HOSTS={};regions=b.read(r.ROOT/CFG['region_source'])['regions']
    for year in CFG['years']:
        pk,block,specs,mem=v.layout(year);geos,queries=crop.plans(n.C,n.DATES[n.YEARS==year],regions,CFG)
        xx=[('Original',n.PACK[n.YEARS==year].T.ravel())]
        for case in a.CASES:xx.append((case['id'],n.read_packed(OUT/str(year)/case['id']/'host.nc').T.ravel()))
        HOSTS[year]=(pk,block,specs,mem,geos,queries,xx)


def family(index):
    root=hmac.new(n.ROOTKEY,CFG['null_domain'].format(index=index).encode(),hashlib.sha256).digest()
    flags=dict(primary=False,boundary_partial=False,boundary_complete=False);false=[];counts={k:0 for k in flags}
    for year,(pk,block,specs,mem,geos,queries,hosts) in HOSTS.items():
        g,aux=c.coordinate_maps(pk,n.m.yearkey(root,year))
        for label,x in hosts:
            sc,ct=c.block_scores(x,g,aux,block,METHOD,n.Q)
            pd=c.query_decode(sc,ct,mem);bd,wd=crop.decode_crops(x,g,len(x)//len(n.C['indices']),geos,queries)
            for name,dec,qq in [('primary',pd,specs),('boundary_partial',bd,queries),('boundary_complete',wd,queries)]:
                accept=c.accepts(dec,CFG['threshold']);flags[name]|=bool(accept.any());counts[name]+=len(qq)
                for i in np.flatnonzero(accept):false.append(dict(family=index,year=year,host=label,policy=name,query=qq[i]['id'],
                    payload_hex=bytes(dec['raw'][i,:8]).hex(),agreement=float(dec['agreement'][i])))
    return dict(family=index,flags=flags,query_counts=counts,false_accepts=false)


def detect():
    if (OUT/'detection.json').exists():raise RuntimeError('Detection complete')
    cfg=b.read(REG);rr=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_nulls) as pool:
        for i,row in enumerate(pool.map(family,range(cfg['null_families']))):
            rr.append(row)
            if (i+1)%10==0:print('new wrong-key families',i+1,'/',cfg['null_families'],flush=True)
    b.dump(OUT/'null_families.json',rr)
    counts={name:sum(z['flags'][name] for z in rr) for name in rr[0]['flags']}
    counts['joint']=sum(any(z['flags'].values()) for z in rr)
    b.dump(OUT/'detection.json',dict(status='COMPLETE',families=len(rr),threshold=cfg['threshold'],
        counts=counts,upper95={k:b.cp_upper(val,len(rr)) for k,val in counts.items()},
        query_counts={k:sum(z['query_counts'][k] for z in rr) for k in rr[0]['query_counts']},
        nulls_sha256=b.sha(OUT/'null_families.json')))
    print('Wrong-key validation complete',counts,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['extract','generate','detect']);args=ap.parse_args();globals()[args.stage]()
