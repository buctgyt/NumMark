"""Compare fixed annual candidates after public space/time subsetting."""
import hashlib
import hmac
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import feasibility_diagnosis_v1 as f
import strong_controls_v1 as h
import exact_constraint_core as ec
import subset_detection_core as c

a,r,n,b=f.a,f.r,f.n,f.b
REG=r.ROOT/'configs/rp2_events/subset_release_diagnosis_v1.json'
OUT=r.ROOT/'results/rp2_events_subset_release_diagnosis_v1'
EXACT=r.ROOT/'results/rp2_events_exact_constraint_study_v1'


def specs(year):
    dates=n.DATES[n.YEARS==year];months=dates.astype('datetime64[M]').astype(int)%12+1
    windows=[('year','annual',np.ones(len(dates),bool))]
    windows += [(f'Q{q}','quarter',(months>=(q-1)*3+1)&(months<=q*3)) for q in range(1,5)]
    windows += [(f'M{m:02d}','month',months==m) for m in range(1,13)]
    regions=b.read(r.ROOT/b.read(REG)['region_source'])['regions']
    result=[]
    for region in [-1,0,1,2,3]:
        cells=np.arange(len(n.C['indices'])) if region==-1 else np.flatnonzero(n.C['region_id']==region)
        label='all_study_cells' if region==-1 else regions[region]['id']
        for window,kind,mask in windows:
            dd=np.flatnonzero(mask)
            indices=(cells[:,None]*len(dates)+dd[None,:]).ravel()
            result.append(dict(id=f'{label}_{window}',year=year,region=region,region_name=label,
                window=window,time_scale=kind,start_date=str(dates[dd[0]]),end_date=str(dates[dd[-1]]),
                cells=len(cells),days=len(dd),values=len(indices),parent_fraction=len(indices)/(len(dates)*len(n.C['indices'])),
                full_host=region==-1 and window=='year',_indices=indices,_cells=cells,_days=dd))
    return result


def public(spec):return {k:v for k,v in spec.items() if not k.startswith('_')}


def sources():
    result=[]
    for path,method in [(f.OUT/'parity_results.csv','parity_full'),(EXACT/'annual_results.csv','parity_majority')]:
        for row in b.rows(path):result.append(dict(row,method=method,kind='parity',source_csv=str(path.relative_to(r.ROOT))))
    for row in b.rows(a.OUT/'results.csv'):
        if (row['group'],row['method']) in [('ablation','none'),('reduction','integer_local')]:
            name='QIM_full' if row['group']=='ablation' else 'QIM_local'
            result.append(dict(row,method=name,kind='QIM',source_csv=str((a.OUT/'results.csv').relative_to(r.ROOT))))
    for row in b.rows(h.OUT/'hgw_results.csv'):
        if row['method'] in ['HGW240','HGW240_local']:
            result.append(dict(row,kind='HGW',source_csv=str((h.OUT/'hgw_results.csv').relative_to(r.ROOT))))
    for row in result:
        path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256'],path
        if row['kind']=='HGW':assert b.sha(path.parent/'decoder_aux.json')==row['decoder_aux_sha256']
    assert len(result)==36
    return result


def maps(case,year):
    size=n.PACK[n.YEARS==year].size;key=f.key_for(case,year)
    pg,_=f.maps(size,key);qg,qa=n.w.ScalarMethod('QIM').prepare(size,key)._maps
    hg=h.h.group_ids(n.m.pk_for(n.C,n.DATES[n.YEARS==year]),n.m.yearkey(h.root_key(case),year),240)
    return {'parity':(pg,None),'QIM':(qg,qa),'HGW':(hg,None)}


def threshold(kind):
    if kind=='parity':return 0.
    return b.read(h.OUT/'threshold.json')['threshold'] if kind=='HGW' else a.FLOOR


def scores(x,g,kind,aux=None,meta=None):
    return c.subset_scores(x,g,kind,aux=aux,qim_step=a.CFG['strength_C'],scale=n.Q,lattice=n.w.lattice_scores,meta=meta)


def outcome(score,votes,kind,payload):
    dec=c.decode_batch(score[None,:],threshold(kind),votes[None,:] if kind=='HGW' else None)
    uncoded,coded=n.w.frame(payload)
    return dict(detector_accept=bool(dec['accept'][0]),crc_pass=bool(dec['crc'][0]),score=float(dec['score'][0]),
                payload_hex=bytes(dec['raw'][0,:8]).hex(),payload_recovered=bool(np.array_equal(dec['frame'][0,:64],uncoded[:64])),
                payload_bit_errors=int(np.count_nonzero(dec['frame'][0,:64]!=uncoded[:64])),
                coded_bit_errors=int(np.count_nonzero(dec['bits'][0]!=coded)),empty_groups=int(np.count_nonzero(votes==0)))


def generate():
    if (OUT/'start.json').exists():raise RuntimeError('Started experiment exists')
    OUT.mkdir(exist_ok=True);a.initialize();cfg=b.read(REG);src=sources()
    paths=[REG,r.Path(__file__),r.Path(c.__file__),r.Path(ec.__file__),r.Path(f.__file__),r.Path(h.__file__),
           r.ROOT/'SciWaterBench/owb/methods.py',r.ROOT/'src/watermark/hgw_adapter/core.py',
           r.ROOT/cfg['region_source'],r.ROOT/cfg['case_source'],h.OUT/'threshold.json',
           f.OUT/'completion.json',EXACT/'completion.json',h.OUT/'completion.json',a.OUT/'completion.json',
           b.REF/'original_packed.npy',b.REF/'dates.npy',b.REF/'coordinates.npz',n.OUT/'err_packed.npy']
    paths+=list({r.ROOT/v['source_csv'] for v in src})
    b.dump(OUT/'start.json',dict(config=cfg,hashes={str(p.relative_to(r.ROOT)):b.sha(p) for p in paths},
                               started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    b.dump(OUT/'sources.json',src)
    # Public geometry/order only; no original SST or selected edits.
    b.dump(OUT/'public_parent_layout.json',dict(years=cfg['years'],order='cell-major then consecutive day',
        coordinates={k:v.tolist() for k,v in n.C.items()},scope='fixed four-region 932-cell study, not global grid'))
    rows=[];secondary=[];witnesses=[]
    allspec=[]
    for year in cfg['years']:
        sp=specs(year);allspec.extend(public(v) for v in sp)
        mm=f.masks(year);local=np.array([v.T.ravel() for v in mm['local']]);original=n.PACK[n.YEARS==year].T.ravel()
        for case in a.CASES:
            key=f.key_for(case,year);mapping=maps(case,year);naive={}
            payload=bytes.fromhex(case['payload_hex'])
            for spec in sp:
                ids=spec['_indices'];size=len(ids)
                if size not in naive:
                    pg,_=f.maps(size,key);qg,qa=n.w.ScalarMethod('QIM').prepare(size,key)._maps
                    naive[size]={'parity':(pg,None),'QIM':(qg,qa)}
                pg=naive[size]['parity'][0];og=f.p.parities(original[ids],pg,240)
                safe=np.bincount(pg[np.any(local[:,ids],axis=0)],minlength=240)>0
                frame,word=n.w.frame(payload);_,bound=ec.majority_target(og,frame)
                req=np.maximum(2-(og.reshape(80,3)==frame[:,None]).sum(axis=1),0)
                available=((og!=word)&safe).reshape(80,3).sum(axis=1)
                secondary.append(dict(**public(spec),case=case['id'],scenario='subset_before_embedding_analytic_only',
                    safe_groups=int(safe.sum()),full_codeword_feasible=bool(np.all(safe|(og==word))),
                    majority_feasible=bool(np.all(available>=req)),full_codeword_changes=int(np.count_nonzero(og!=word)),
                    majority_changes=bound,science_basis='existing independent masks with complete context; not saved/full-science replay'))
            for source in [v for v in src if int(v['year'])==year and v['case']==case['id']]:
                kind=source['kind'];packed=n.read_packed(r.ROOT/source['host_path']);flat=packed.T.ravel()
                meta=b.read((r.ROOT/source['host_path']).parent/'decoder_aux.json') if kind=='HGW' else None
                groups,aux=mapping[kind]
                for spec in sp:
                    ids=spec['_indices'];values=flat[ids];g=groups[ids];av=aux[ids] if aux is not None else None
                    for mode in (['parent_aligned'] if kind=='HGW' else ['parent_aligned','renumbered']):
                        if mode=='renumbered':g,av=naive[len(ids)][kind]
                        sc,votes=scores(values,g,kind,av,meta);osc,ov=scores(original[ids],g,kind,av,meta)
                        ans=outcome(sc,votes,kind,payload);oa=outcome(osc,ov,kind,payload)
                        row=dict(**public(spec),case=case['id'],method=source['method'],mapping_mode=mode,**ans,
                            recovered_and_accepted=ans['payload_recovered'] and ans['detector_accept'],
                            Original_accept=oa['detector_accept'],Original_payload_recovered=oa['payload_recovered'],
                            visible_modified_values=int(np.count_nonzero(values!=original[ids])),
                            parent_science_preserved=source['all_target_states_preserved']=='True',
                            subset_values_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                            decoder_aux_bytes=int(source.get('decoder_aux_bytes',0)),public_parent_layout_required=kind!='HGW')
                        rows.append(row)
                    if spec['region']==2 and spec['window']=='M01':
                        folder=OUT/'saved_subsets'/str(year)/case['id']/source['method']
                        cells=spec['_cells'];dd=spec['_days'];coords={k:v[cells] for k,v in n.C.items()}
                        back=r.save_host(folder/'host.nc',values.reshape(len(cells),len(dd)).T,n.DATES[n.YEARS==year][dd],coords,n.Q)
                        np.testing.assert_array_equal(back.T.ravel(),values)
                        witnesses.append(dict(year=year,case=case['id'],method=source['method'],subset=spec['id'],
                            path=str((folder/'host.nc').relative_to(r.ROOT)),sha256=b.sha(folder/'host.nc')))
                print('subsets',year,case['id'],source['method'],flush=True)
            b.savecsv(OUT/'subset_results.csv',rows);b.savecsv(OUT/'reembedding_feasibility.csv',secondary)
    b.dump(OUT/'subsets.json',allspec);b.dump(OUT/'saved_subsets.json',witnesses)
    b.dump(OUT/'generation.json',dict(status='COMPLETE',sources=len(src),subset_definitions=len(allspec),
        rows=len(rows),aligned_rows=sum(v['mapping_mode']=='parent_aligned' for v in rows),
        secondary_analytic_rows=len(secondary),roundtrip_witnesses=len(witnesses),results_sha256=b.sha(OUT/'subset_results.csv')))


def batch_window_scores(flat,groups,kind,aux,meta,sp,days):
    """Aggregate by day/region/bit once, then use exact calendar window sums."""
    cells=len(n.C['indices']);g=groups.reshape(cells,days);x=flat.reshape(cells,days)
    if kind=='QIM':ev=n.w.lattice_scores(flat*n.Q,a.CFG['strength_C'],2*a.CFG['strength_C']*aux).reshape(cells,days)
    elif kind=='parity':ev=x&1
    else:
        peak=np.full(240,-100000);step=np.ones(240,int)
        for name,p in meta['params'].items():peak[int(name)]=p['peak'];step[int(name)]=1 if p['direction']=='right' else -1
        dist=abs(x-meta['predictor']);zero=dist==peak[g];one=dist==peak[g]+step[g]
        ev=one.astype(int)-zero;weights=one.astype(int)+zero
    result=np.empty((len(sp),240));counts=np.empty_like(result)
    for region in [-1,0,1,2,3]:
        keep=np.ones(cells,bool) if region==-1 else n.C['region_id']==region
        codes=(np.arange(days)[None,:]*240+g[keep]).ravel()
        raw=np.bincount(codes,weights=ev[keep].ravel(),minlength=days*240).reshape(days,240)
        cnt=np.bincount(codes,weights=weights[keep].ravel() if kind=='HGW' else None,minlength=days*240).reshape(days,240)
        prefix=np.vstack([np.zeros((1,240)),raw.cumsum(axis=0)])
        cp=np.vstack([np.zeros((1,240)),cnt.cumsum(axis=0)])
        for i,spec in enumerate(sp):
            if spec['region']!=region:continue
            lo,hi=int(spec['_days'][0]),int(spec['_days'][-1])+1
            numerator=prefix[hi]-prefix[lo];denominator=cp[hi]-cp[lo];counts[i]=denominator
            result[i]=2*(numerator.astype(np.int64)&1)-1 if kind=='parity' else np.divide(numerator,denominator,out=np.zeros(240),where=denominator>0)
    return result,counts


def init_nulls():
    global CFG,HOSTS,SPECS
    n.setup();a.CFG=b.read(a.REG);a.FLOOR=b.read(r.ROOT/a.CFG['threshold_source'])['threshold']
    CFG=b.read(REG);HOSTS={};SPECS={}
    src=b.read(OUT/'sources.json')
    for year in CFG['years']:
        SPECS[year]=specs(year);HOSTS[year]=[]
        for row in src:
            if int(row['year'])!=year:continue
            path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
            meta=b.read(path.parent/'decoder_aux.json') if row['kind']=='HGW' else None
            HOSTS[year].append((row,n.read_packed(path).T.ravel(),meta))


def null_family(index):
    root=hmac.new(n.ROOTKEY,CFG['null_domain'].format(index=index).encode(),hashlib.sha256).digest()
    counts={m:dict(tests=0,false=0,full_tests=0,full_false=0) for m in CFG['methods']};hits=[]
    for year,hosts in HOSTS.items():
        sp=SPECS[year];days=np.count_nonzero(n.YEARS==year);size=days*len(n.C['indices'])
        key=n.hostkey(root,{'method':'QIM'},year)
        pg,_=f.maps(size,key);qg,qa=n.w.ScalarMethod('QIM').prepare(size,key)._maps
        hg=h.h.group_ids(n.m.pk_for(n.C,n.DATES[n.YEARS==year]),n.m.yearkey(root,year),240)
        mapping={'parity':(pg,None),'QIM':(qg,qa),'HGW':(hg,None)}
        original=n.PACK[n.YEARS==year].T.ravel();original_done=set()
        for row,values,meta in hosts:
            kind=row['kind'];method=row['method'];g,aux=mapping[kind]
            pending=[('marked',values)]
            # HGW Original must use each case's different auxiliary information.
            orig_id=(method,row['case']) if kind=='HGW' else (method,'shared')
            if orig_id not in original_done:pending.append(('Original',original));original_done.add(orig_id)
            for label,flat in pending:
                score,votes=batch_window_scores(flat,g,kind,aux,meta,sp,days)
                dec=c.decode_batch(score,threshold(kind),votes if kind=='HGW' else None)
                counts[method]['tests']+=len(sp);counts[method]['false']+=int(dec['accept'].sum())
                counts[method]['full_tests']+=1;counts[method]['full_false']+=int(dec['accept'][0])
                for j in np.flatnonzero(dec['accept']):
                    hits.append(dict(family=index,year=year,method=method,case=row['case'] if label=='marked' or kind=='HGW' else 'shared',
                        host=label,subset=sp[j]['id'],full_host=sp[j]['full_host'],payload_hex=bytes(dec['raw'][j,:8]).hex(),score=float(dec['score'][j])))
    return dict(family=index,counts=counts,hits=hits)


def detect():
    if (OUT/'detection.json').exists():raise RuntimeError('Completed detection exists')
    cfg=b.read(REG);families=[];hits=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_nulls) as pool:
        for i,obj in enumerate(pool.map(null_family,range(cfg['wrong_key_families']))):
            hits.extend(obj.pop('hits'));families.append(obj)
            if (i+1)%25==0:print('subset wrong-key families',i+1,'/',cfg['wrong_key_families'],flush=True)
    stats={}
    for method in cfg['methods']:
        false=sum(v['counts'][method]['false']>0 for v in families)
        stats[method]=dict(families=len(families),false_families=false,
            conditional_upper95=b.cp_upper(false,len(families)),test_rows=sum(v['counts'][method]['tests'] for v in families),
            false_rows=sum(v['counts'][method]['false'] for v in families),
            full_host_false_families=sum(v['counts'][method]['full_false']>0 for v in families))
    false=sum(any(v['false'] for v in fam['counts'].values()) for fam in families)
    b.dump(OUT/'null_families.json',families);b.dump(OUT/'false_accepts.json',hits)
    b.dump(OUT/'detection.json',dict(status='COMPLETE',families=len(families),joint_false_families=false,
        joint_conditional_upper95=b.cp_upper(false,len(families)),per_method=stats,
        rule='Existing thresholds, all registered aligned subsets; no crop calibration',results_sha256=b.sha(OUT/'subset_results.csv')))


if __name__=='__main__':
    parser=r.argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','detect'])
    args=parser.parse_args();generate() if args.stage=='generate' else detect()
