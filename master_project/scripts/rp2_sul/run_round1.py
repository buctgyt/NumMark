"""Frozen development diagnosis and same-encoder controls. No neural training."""
import os
for _task_var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_task_var] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import sys
import time
import numpy as np
import netCDF4
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/rp2_events'))
import ablation_reduction_v1 as a
from subset_detection_core import decode_batch
from core import SULState, coordinate_groups, parities, pair_window_feasible
r, n, b = a.r, a.n, a.b
CFG_PATH = ROOT/'configs/rp2_sul/round1_v1.json'
OUT = ROOT/'results/rp2_sul_v1'
CFG = json.loads(CFG_PATH.read_text())


def dump(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert, allow_nan=False)+'\n')


def now(): return datetime.now(timezone.utc).isoformat()


def save_host(path, packed, dates, coords):
    back=r.save_host(path,packed,dates,coords,n.Q)
    with netCDF4.Dataset(path,'a') as ds:
        ds.description='RP2 SUL development: two tropical research regions, native daily integer SST; not global raster'
    return back


def assert_frozen():
    freeze = b.read(OUT/'freeze.json')
    for p, digest in freeze['hashes'].items():
        if b.sha(ROOT/p) != digest:
            raise RuntimeError(f'Frozen source/input changed: {p}')
    return freeze


def freeze():
    if (OUT/'freeze.json').exists(): raise RuntimeError('Freeze already exists')
    paths = [CFG_PATH, ROOT/'docs/RP2_SUL_Round1_Protocol_v1.0.md',
             ROOT/CFG['case_source'], ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json',
             b.REF/'original_packed.npy', b.REF/'dates.npy', b.REF/'coordinates.npz',
             b.REF/'mhw_climatology.npz', b.REF/'dhw_climatology.npz',
             n.OUT/'err_packed.npy', ROOT/'keys/watermark_v1.key',
             ROOT/'scripts/rp1/daily_mhw_dhw_v1.py', ROOT/'scripts/rp1/native_precision_v9.py',
             ROOT/'scripts/rp1/run_daily_watermarks_v1.py', ROOT/'scripts/rp1/daily_remaining_v2.py',
             ROOT/'scripts/rp1/comparable_best_v8.py', ROOT/'SciWaterBench/owb/payload.py',
             ROOT/'src/watermark/payload.py', ROOT/'SciWaterBench/owb/keys.py',
             ROOT/'scripts/rp2_events/ablation_reduction_v1.py', ROOT/'scripts/rp2_events/run_pilot_v1.py',
             ROOT/'scripts/rp2_events/constraints.py', ROOT/'scripts/rp2_events/subset_detection_core.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    dump(OUT/'freeze.json', dict(frozen_utc=now(), config=CFG,
         hashes={str(p.relative_to(ROOT)):b.sha(p) for p in paths},
         before_real_candidate_diagnosis=True, before_generation=True,
         independent_confirmation=False, trained_selector=False))
    print('Protocol, sources and inputs FROZEN', flush=True)


def initialize():
    assert_frozen(); a.initialize()
    global CASES, ALL_CELLS, COORDS
    CASES = [v for v in b.read(ROOT/CFG['case_source'])['cases'] if v['id'] in CFG['cases']]
    ALL_CELLS = np.flatnonzero(np.isin(n.C['region_id'], CFG['regions']))
    COORDS = {k:v[ALL_CELLS] for k,v in n.C.items()}
    assert [str(n.DATES[0]),str(n.DATES[-1])] == CFG['context']


def state_for(year, region):
    cc = np.flatnonzero(n.C['region_id'] == region)
    dd = np.flatnonzero(n.YEARS == year)
    first, last = int(dd[0]), int(dd[-1])
    mapping = {int(c):i for i,c in enumerate(cc)}
    events = [dict(e,cell=mapping[e['cell']]) for e in a.REFERENCE[2]
              if e['cell'] in mapping and e['end_index'] >= first and e['start_index'] <= last
              and not e['censored']]
    _,_,doy = r.science.calendar(n.DATES)
    state = SULState(n.PACK[:,cc], n.ERR[:,cc], n.Q, a.CL['seasonal'][doy][:,cc],
                     a.CL['threshold'][doy][:,cc], a.DC['mmm'][cc],
                     r.science.cell_area(n.C['lat'][cc]), events, first,last,
                     CFG['science']['window_guard_C_days'])
    return state, cc, dd


def key_for(case, year):
    return hmac.new(n.ROOTKEY, CFG['key_domain'].format(case=case['id'],year=year).encode(), hashlib.sha256).digest()


def public_layout(year):
    dates = n.DATES[n.YEARS == year]
    months = dates.astype('datetime64[M]').astype(int)%12+1
    pks = n.m.pk_for(COORDS, dates)
    blocks = ((COORDS['region_id'][:,None]-2)*12+months[None,:]-1).ravel().astype(int)
    specs=[]
    for ri in CFG['regions']:
        offset=(ri-2)*12
        for m in range(1,13): specs.append(dict(id=f'r{ri}_m{m:02d}',region=ri,months=[m],blocks=[offset+m-1]))
        for q in range(4): specs.append(dict(id=f'r{ri}_q{q+1}',region=ri,months=list(range(3*q+1,3*q+4)),blocks=list(range(offset+3*q,offset+3*q+3))))
        specs.append(dict(id=f'r{ri}_year',region=ri,months=list(range(1,13)),blocks=list(range(offset,offset+12))))
    specs.append(dict(id='both_year',region=-1,months=list(range(1,13)),blocks=list(range(24))))
    membership=np.zeros((len(specs),24))
    for i,sp in enumerate(specs): membership[i,sp['blocks']]=1
    return dates,pks,blocks,specs,membership


def decode_blocks(bits, counts, membership, floor=0.5):
    observed=counts>0
    number=membership@observed.astype(float)
    signs=np.where(observed,2*bits.astype(float)-1,0)
    scores=np.divide(membership@signs,number,out=np.zeros((len(membership),240)),where=number>0)
    dec=decode_batch(scores,votes=number)
    triples=(scores>0).reshape(-1,80,3)
    coherent=(triples==triples[:,:,:1]).all(axis=2)&(scores.reshape(-1,80,3)!=0).all(axis=2)
    dec['agreement']=coherent.mean(axis=1);dec['eligible']=(number>0).all(axis=1)
    dec['accept']=dec['crc']&dec['eligible']&(dec['agreement']>=floor)
    return dec


def extract_blocks(values, groups, blocks):
    ids=blocks*240+groups
    counts=np.bincount(ids,minlength=24*240).reshape(24,240)
    bits=(np.bincount(ids,weights=np.asarray(values,np.int64)&1,minlength=24*240).astype(np.int64)&1).reshape(24,240)
    return bits, counts


def diagnose():
    if (OUT/'diagnosis.json').exists(): raise RuntimeError('Diagnosis already completed')
    initialize(); start=time.monotonic(); summaries=[]; pairs=[]
    for year in CFG['years']:
        for region in CFG['regions']:
            st,cc,dd=state_for(year,region); shape=(2,len(dd),len(cc))
            loss=np.full(shape,np.nan); comp=np.full(shape+(3,),np.nan)
            feasible=np.zeros(shape,bool); margin=np.full(shape,np.nan)
            allowed=st.point_masks[:,dd,:]
            for di,tt,c in np.argwhere(allowed):
                di,tt,c=int(di),int(tt),int(c);t=int(dd[tt]);d=(-1,1)[di]
                en,_=st.preview(t,c,d);v=st.components(en)
                comp[di,tt,c]=v;loss[di,tt,c]=v.mean()
                feasible[di,tt,c]=st.feasible(t,c,d);margin[di,tt,c]=st.margin(t,c,d)
            path=OUT/'diagnosis'/f'{year}_r{region}.npz'
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,loss=loss,components=comp,feasible=feasible,
                                point_allowed=allowed,margin=margin,dates=n.DATES[dd],
                                global_cell_indices=n.C['indices'][cc])
            months=n.DATES[dd].astype('datetime64[M]').astype(int)%12+1
            for month in range(1,13):
                selector=np.broadcast_to((months==month)[None,:,None],shape)
                valid=selector&feasible
                values=loss[valid];mg=margin[valid]
                finite=np.isfinite(mg)
                corr=float(spearmanr(mg[finite],values[finite]).statistic) if finite.sum()>2 and np.ptp(mg[finite])>0 and np.ptp(values[finite])>0 else None
                summaries.append(dict(year=year,region=region,month=month,
                    physical_actions=sum(int(np.count_nonzero((st.err[dd][months==month]>1)&
                        (st.original[dd][months==month].astype(int)+direction>=-300)&
                        (st.original[dd][months==month].astype(int)+direction<=4500))) for direction in (-1,1)),
                    point_allowed=int((selector&allowed).sum()),single_feasible=int(valid.sum()),
                    min_SUL=float(values.min()) if len(values) else None,
                    p10_SUL=float(np.quantile(values,.1)) if len(values) else None,
                    median_SUL=float(np.median(values)) if len(values) else None,
                    p90_SUL=float(np.quantile(values,.9)) if len(values) else None,
                    max_SUL=float(values.max()) if len(values) else None,
                    zero_SUL=int((values==0).sum()),margin_SUL_spearman=corr))
                # Explicit event and heat-active strata, with no independence claim.
                for member in (False,True):
                    for hot in (False,True):
                        strata=valid&(a.REFERENCE[0][dd][:,cc][None,:,:]==member)&(st.active[dd][None,:,:]==hot)
                        vv=loss[strata]
                        summaries.append(dict(year=year,region=region,month=month,stratum=f'mhw{int(member)}_hot{int(hot)}',
                            single_feasible=len(vv),min_SUL=float(vv.min()) if len(vv) else None,
                            median_SUL=float(np.median(vv)) if len(vv) else None,max_SUL=float(vv.max()) if len(vv) else None))
                selected=0
                for t in dd[months==month]:
                    t=int(t)
                    if t==st.last or n.DATES[t+1].astype('datetime64[M]')!=n.DATES[t].astype('datetime64[M]'): continue
                    candidates=np.flatnonzero(st.point_masks[:,t,:].all(axis=0)&st.point_masks[:,t+1,:].all(axis=0))
                    for c in candidates:
                        c=int(c)
                        for d in (-1,1):
                            edits=[(t,c,d),(t+1,c,-d)]
                            l1=float(st.diagnostic_edits(edits[:1]).mean());l2=float(st.diagnostic_edits(edits[1:]).mean())
                            together=float(st.diagnostic_edits(edits).mean())
                            pairs.append(dict(year=year,region=region,month=month,date=str(n.DATES[t]),
                                global_index=int(n.C['indices'][cc[c]]),first_direction=d,
                                first_single_feasible=st.feasible(t,c,d),second_single_feasible=st.feasible(t+1,c,-d),
                                joint_feasible=pair_window_feasible(st,edits),singleton_sum=l1+l2,pair_SUL=together,
                                nonadditivity=together-l1-l2))
                        selected+=1
                        if selected>=CFG['diagnosis']['pairs_per_region_month']:break
                    if selected>=CFG['diagnosis']['pairs_per_region_month']:break
            print('diagnosed',year,region,'point actions',allowed.sum(),'window feasible',feasible.sum(),flush=True)
    b.savecsv(OUT/'singleton_summary.csv',summaries);b.savecsv(OUT/'pair_diagnostics.csv',pairs)
    dump(OUT/'diagnosis.json',dict(status='COMPLETE',completed_utc=now(),seconds=time.monotonic()-start,
         sampled_pair_directions=len(pairs),scope='four year-region arrays; two developmental years',
         hashes={str(p.relative_to(OUT)):b.sha(p) for p in sorted((OUT/'diagnosis').glob('*.npz'))}))


def direct_metrics(packed_full, year, region):
    """Independent full science rerun; no incremental state/loss arrays used."""
    cc=np.flatnonzero(n.C['region_id']==region);dd=np.flatnonzero(n.YEARS==year)
    x=n.PACK[:,cc].astype(float)*n.Q;y=packed_full[:,cc].astype(float)*n.Q
    cl={k:v[:,cc] for k,v in a.CL.items() if k in ('seasonal','threshold')}
    om,oc,oe=r.science.mhw_events(n.DATES,x,cl['seasonal'],cl['threshold'])
    ym,yc,ye=r.science.mhw_events(n.DATES,y,cl['seasonal'],cl['threshold'])
    oh,od,ol,ol7=r.science.dhw_metrics(x,a.DC['mmm'][cc])
    yh,yd,yl,yl7=r.science.dhw_metrics(y,a.DC['mmm'][cc])
    signature=lambda es:[(e['cell'],e['start_index'],e['end_index'],e['category'],e['censored']) for e in es]
    hard=dict(mhw_membership_changes=int((om!=ym).sum()),mhw_category_changes=int((oc!=yc).sum()),
              event_structure_equal=signature(oe)==signature(ye),dhw_daily_changes=int((ol!=yl).sum()),
              dhw_7day_changes=int((ol7!=yl7).sum()),dhw_ge4_changes=int(((od>=4)!=(yd>=4)).sum()),
              dhw_ge8_changes=int(((od>=8)!=(yd>=8)).sum()))
    _,_,doy=r.science.calendar(n.DATES)
    mu,th=cl['seasonal'][doy],cl['threshold'][doy]
    category=lambda z:np.clip(np.floor((z-mu)/(th-mu)),0,4)
    branch=lambda z:np.where(z>=1,2,np.where(z>0,1,0))
    hard.update(point_threshold_changes=int(((x>th)!=(y>th)).sum()),
        point_category_changes=int((category(x)!=category(y)).sum()),
        HotSpot_branch_changes=int((branch(oh)!=branch(yh)).sum()),
        all_DHW_bin_changes=int((np.searchsorted([4.,8.,12.,16.,20.],od[83:],side='right')!=
                                np.searchsorted([4.,8.,12.,16.,20.],yd[83:],side='right')).sum()))
    hard_ok=hard['event_structure_equal'] and all(v==0 for k,v in hard.items() if k.endswith('_changes'))
    areas=r.science.cell_area(n.C['lat'][cc]); weights=areas/areas.sum()
    reg=(y[dd]-x[dd])@weights
    selected=[i for i,e in enumerate(oe) if not e['censored'] and e['end_index']>=dd[0] and e['start_index']<=dd[-1]]
    if not hard['event_structure_equal']: return dict(**hard,hard_pass=False,SUL=None)
    mean=np.array([ye[i]['mean_anomaly_C']-oe[i]['mean_anomaly_C'] for i in selected])
    peak=np.array([ye[i]['peak_anomaly_C']-oe[i]['peak_anomaly_C'] for i in selected])
    cumulative=np.array([ye[i]['cumulative_intensity_C_days']-oe[i]['cumulative_intensity_C_days'] for i in selected])
    ds=slice(int(dd[0]),int(dd[-1])+84);dhw=yd[ds]-od[ds];hot=yh[dd]-oh[dd]
    rms=lambda v:float(np.sqrt(np.mean(v*v)))
    rr,mm,pp,dh=rms(reg),rms(mean),rms(peak),rms(dhw)
    components=np.array([rr/n.Q,(mm+pp)/(2*n.Q),dh/(12*n.Q)])
    delta=packed_full[dd][:,cc].astype(np.int32)-n.PACK[dd][:,cc]
    changed=delta!=0
    input_ok=bool(np.all(abs(delta[changed])==1) and np.all(abs(delta[changed])<n.ERR[dd][:,cc][changed]) and
                  np.all((packed_full[dd][:,cc]>=-300)&(packed_full[dd][:,cc]<=4500)))
    return dict(**hard,hard_pass=bool(hard_ok),input_pass=input_ok,components=components,SUL=float(components.mean()),
         regional_RMS_C=rr,regional_max_C=float(abs(reg).max()),MHW_mean_RMS_C=mm,MHW_peak_RMS_C=pp,
         MHW_mean_max_C=float(abs(mean).max()),MHW_peak_max_C=float(abs(peak).max()),
         MHW_events=len(selected),MHW_cumulative_RMS_C_days=rms(cumulative),DHW_RMS_C_weeks=dh,
         DHW_max_C_weeks=float(abs(dhw).max()),HotSpot_RMS_C=rms(hot),HotSpot_max_C=float(abs(hot).max()),
         changed=int(changed.sum()),input_RMS_C=rms(delta.astype(float))*n.Q,
         changed_only_RMS_C=n.Q if changed.any() else 0.,modified_fraction=float(changed.mean()),
         max_input_C=float(abs(delta).max())*n.Q)


def generate():
    if (OUT/'generation.json').exists() or (OUT/'generation_start.json').exists(): raise RuntimeError('Preserve started generation')
    initialize();dump(OUT/'generation_start.json',dict(started_utc=now()));start=time.monotonic()
    hosts=[];region_rows=[];block_rows=[];positive=[];all_logs=[]
    for year in CFG['years']:
        dates,pks,blocks,specs,membership=public_layout(year);yearmask=n.YEARS==year
        dump(OUT/f'public_layout_{year}.json',dict(coordinates={k:v for k,v in COORDS.items()},queries=specs,
                                                grouping='date/global grid key',year=year))
        for case in CASES:
            key=key_for(case,year);groups=coordinate_groups(pks,key)
            raw=n.PACK[yearmask][:,ALL_CELLS].T.ravel()
            obits,counts=extract_blocks(raw,groups,blocks)
            frame,word=n.w.frame(bytes.fromhex(case['payload_hex']))
            for method in CFG['methods']:
                started=time.monotonic();full=n.PACK.copy();logs=[];incremental={};selection_seconds=0.;checked=0
                for region in CFG['regions']:
                    st,cc,dd=state_for(year,region)
                    index_in_all=np.flatnonzero(COORDS['region_id']==region)
                    rg=groups.reshape(len(ALL_CELLS),len(dates))[index_in_all].T
                    static=np.load(OUT/'diagnosis'/f'{year}_r{region}.npz')['loss']
                    months=dates.astype('datetime64[M]').astype(int)%12+1
                    seed=int.from_bytes(hashlib.sha256(key+f'/ordering/{region}'.encode()).digest()[:8],'big')
                    rng=np.random.default_rng(seed)
                    orders={}
                    for month in range(1,13):
                        bid=(region-2)*12+month-1;ids=np.flatnonzero(months==month)
                        wrong=np.flatnonzero(obits[bid]!=word);remaining=list(map(int,wrong))
                        for bit in remaining:
                            opts=[]
                            for tt,c in np.argwhere((rg==bit)&(months[:,None]==month)):
                                for di,d in enumerate((-1,1)):
                                    t=int(dd[tt]);c=int(c);tt=int(tt)
                                    if st.point_masks[di,t,c]:opts.append((t,c,d,di,tt))
                            perm=rng.permutation(len(opts));orders[month,bit]=[opts[i] for i in perm]
                        for sweep in range(CFG['encoder']['group_sweeps']):
                            pending=[]
                            for bit in remaining:
                                before=time.monotonic();best=None;bestvalue=np.inf
                                for t,c,d,di,tt in orders[month,bit]:
                                    checked+=1
                                    if not st.feasible(t,c,d):continue
                                    if method=='random':best=(t,c,d);break
                                    if method=='margin_rule':value=-st.margin(t,c,d)
                                    elif method=='static_sul':value=static[di,tt,c]
                                    else:value=float(st.components(st.preview(t,c,d)[0]).mean())
                                    if value<bestvalue:
                                        bestvalue=value;best=(t,c,d)
                                if best is None:pending.append(bit)
                                else:
                                    t,c,d=best;pre=st.score();st.apply(t,c,d)
                                    logs.append(dict(year=year,case=case['id'],method=method,region=region,month=month,
                                        bit=bit,sweep=sweep,date=str(n.DATES[t]),global_index=int(n.C['indices'][cc[c]]),
                                        delta_ticks=d,before_SUL=pre,after_SUL=st.score()))
                                selection_seconds+=time.monotonic()-before
                            if len(pending)==len(remaining):break
                            remaining=pending
                            if not remaining:break
                        block_rows.append(dict(year=year,case=case['id'],method=method,region=region,month=month,
                            initial_mismatches=len(wrong),unresolved=len(remaining),unresolved_bits=json.dumps(remaining),
                            changed=len(wrong)-len(remaining)))
                    full[:,cc]=(st.original.astype(np.int32)+st.delta).astype(np.int16)
                    incremental[region]=st.components()
                folder=OUT/'hosts'/str(year)/case['id']/method
                back=save_host(folder/'host.nc',full[yearmask][:,ALL_CELLS],dates,COORDS)
                full[np.ix_(np.flatnonzero(yearmask),ALL_CELLS)]=back
                actual=[]
                for region in CFG['regions']:
                    met=direct_metrics(full,year,region)
                    if met['SUL'] is not None:
                        np.testing.assert_allclose(met['components'],incremental[region],atol=2e-9,rtol=2e-7)
                    rr=dict(year=year,case=case['id'],method=method,region=region,**met)
                    region_rows.append(rr);actual.append(met)
                for label,values in [('marked',back.T.ravel()),('Original',raw)]:
                    bits,ct=extract_blocks(values,groups,blocks);dec=decode_blocks(bits,ct,membership)
                    for j,sp in enumerate(specs):
                        positive.append(dict(year=year,case=case['id'],method=method,host=label,query=sp['id'],
                            crc=bool(dec['crc'][j]),eligible=bool(dec['eligible'][j]),agreement=float(dec['agreement'][j]),
                            recovered_payload=bytes(dec['raw'][j,:8]).hex(),payload_recovered=bool(np.array_equal(dec['raw'][j,:8],np.frombuffer(bytes.fromhex(case['payload_hex']),np.uint8))),
                            coded_bit_errors=int(np.count_nonzero(dec['bits'][j]!=word))))
                changed=back.astype(np.int32)-n.PACK[yearmask][:,ALL_CELLS]
                row=dict(year=year,case=case['id'],method=method,SUL=float(np.mean([v['SUL'] for v in actual])),
                    max_region_SUL=max(v['SUL'] for v in actual),hard_pass=all(v['hard_pass'] for v in actual),
                    input_pass=all(v['input_pass'] for v in actual),changed=int(np.count_nonzero(changed)),
                    RMS_C=float(np.sqrt(np.mean(changed.astype(float)**2)))*n.Q,
                    selection_seconds=selection_seconds,seconds=time.monotonic()-started,candidate_checks=checked,
                    unresolved=sum(v['unresolved'] for v in block_rows if (v['year'],v['case'],v['method'])==(year,case['id'],method)),
                    host_path=str((folder/'host.nc').relative_to(ROOT)),host_sha256=b.sha(folder/'host.nc'))
                hosts.append(row);all_logs.extend(logs);dump(folder/'summary.json',row);dump(folder/'edits.json',logs)
                dump(folder/'region_metrics.json',actual)
                b.savecsv(OUT/'hosts.csv',hosts)
                print('generated',year,case['id'],method,'SUL',round(row['SUL'],8),'edits',row['changed'],
                      'unresolved',row['unresolved'],'seconds',round(row['seconds'],2),flush=True)
    b.savecsv(OUT/'region_metrics.csv',[dict(v,components=json.dumps(v['components'].tolist())) for v in region_rows])
    b.savecsv(OUT/'block_results.csv',block_rows);b.savecsv(OUT/'positive_raw.csv',positive)
    b.savecsv(OUT/'selected_edits.csv',all_logs)
    dump(OUT/'generation.json',dict(status='COMPLETE',hosts=len(hosts),seconds=time.monotonic()-start,
        completed_utc=now(),hashes={p:b.sha(OUT/p) for p in ['hosts.csv','region_metrics.csv','block_results.csv','positive_raw.csv','selected_edits.csv']}))


def init_nulls():
    global NULL_DATA
    assert_frozen();n.setup()
    global ALL_CELLS,COORDS
    ALL_CELLS=np.flatnonzero(np.isin(n.C['region_id'],CFG['regions']));COORDS={k:v[ALL_CELLS] for k,v in n.C.items()}
    rows=b.rows(OUT/'hosts.csv');NULL_DATA={}
    for year in CFG['years']:
        dates,pks,blocks,specs,membership=public_layout(year)
        original=n.PACK[n.YEARS==year][:,ALL_CELLS].T.ravel()
        candidates=[]
        for row in rows:
            if int(row['year'])!=year:continue
            path=ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
            values=n.read_packed(path).T.ravel();changed=np.flatnonzero(values!=original)
            assert np.all(abs(values[changed].astype(int)-original[changed])==1)
            candidates.append((row,changed))
        NULL_DATA[year]=(pks,blocks,specs,membership,original,candidates)


def null_family(arg):
    stage,index=arg;best=-1.;records=[];queries=0
    for year,(pk,blocks,specs,membership,original,candidates) in NULL_DATA.items():
        key=hmac.new(n.ROOTKEY,CFG['detector']['null_domain'].format(stage=stage,index=index,year=year).encode(),hashlib.sha256).digest()
        groups=coordinate_groups(pk,key);base,counts=extract_blocks(original,groups,blocks)
        for row,changed in [(dict(case='all',method='all'),np.array([],int))]+candidates:
            bits=base.copy()
            flips=(np.bincount((blocks*240+groups)[changed],minlength=24*240).reshape(24,240)&1)
            bits^=flips
            dec=decode_blocks(bits,counts,membership);queries+=len(specs)
            for i in np.flatnonzero(dec['crc']&dec['eligible']):
                v=float(dec['agreement'][i]);best=max(best,v)
                records.append(dict(year=year,case=row['case'],method=row['method'],query=specs[i]['id'],
                    agreement=v,payload=bytes(dec['raw'][i,:8]).hex()))
    return dict(stage=stage,index=index,max_agreement=best,queries=queries,eligible_CRC=records)


def collect_nulls(stage,count):
    records=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_nulls) as pool:
        for i,rr in enumerate(pool.map(null_family,[(stage,j) for j in range(count)])):
            records.append(rr)
            if (i+1)%10==0:
                print(stage,i+1,'/',count,flush=True)
                dump(OUT/f'{stage}_progress.json',dict(completed=i+1,total=count))
    dump(OUT/f'{stage}_families.json',records)
    return records


def detect():
    if (OUT/'threshold.json').exists():raise RuntimeError('Preserve started detection')
    assert_frozen();start=time.monotonic()
    cal=collect_nulls('calibration',CFG['detector']['calibration_families'])
    positives=b.rows(OUT/'positive_raw.csv')
    evidence=[v['max_agreement'] for v in cal if v['max_agreement']>=0]
    evidence += [float(v['agreement']) for v in positives if v['host']=='Original' and v['crc']=='True' and v['eligible']=='True']
    floor=max(CFG['detector']['minimum_agreement'],max(evidence)+1e-12 if evidence else 0.)
    dump(OUT/'threshold.json',dict(floor=floor,frozen_utc=now(),calibration_sha256=b.sha(OUT/'calibration_families.json'),
                                  no_positive_scores_used=True,before_validation=True))
    records=collect_nulls('validation',CFG['detector']['validation_families'])
    false=sum(v['max_agreement']>=floor for v in records);total=len(records)
    for v in positives:
        v['detector_accept']=v['crc']=='True' and v['eligible']=='True' and float(v['agreement'])>=floor
        v['recovered_and_accepted']=v['detector_accept'] and v['payload_recovered']=='True'
    b.savecsv(OUT/'positive_detection.csv',positives)
    dump(OUT/'detection.json',dict(status='COMPLETE',floor=floor,false_families=false,families=total,
        conditional_joint_upper95=b.cp_upper(false,total),formal_queries=sum(v['queries'] for v in records),
        correct_key_original_accepts=sum(v['detector_accept'] for v in positives if v['host']=='Original'),
        marked_queries=sum(v['host']=='marked' for v in positives),
        marked_recovered_and_accepted=sum(v['recovered_and_accepted'] for v in positives if v['host']=='marked'),
        seconds=time.monotonic()-start,completed_utc=now()))
    print('Detection complete, false key families',false,'/',total,'floor',floor,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','diagnose','generate','detect'])
    args=parser.parse_args();globals()[args.stage]()
