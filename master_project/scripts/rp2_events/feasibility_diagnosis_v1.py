"""Fixed-scope feasibility diagnostics and a known-idea parity counter-control."""
import hashlib
import hmac
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ablation_reduction_v1 as a
import parity_control as p
from owb.keys import hash_records, hash_order

r,n,b=a.r,a.n,a.b
REG=r.ROOT/'configs/rp2_events/feasibility_diagnosis_v1.json'
OUT=r.ROOT/'results/rp2_events_feasibility_diagnosis_v1'


def maps(size,key):
    order=hash_order(hash_records(key,b'RP2-feasibility-parity-v1/group',size))
    groups=np.empty(size,dtype=np.uint8)
    for bit,ids in enumerate(np.array_split(order,240)):groups[ids]=bit
    return groups,order


def key_for(case,year):
    # Reuse identical key material/year derivation from existing QIM cases;
    # the new domain above separates the new algorithm's grouping.
    return a.case_key(case,year)


def decode(codes,key,mapping=None):
    groups=(mapping if mapping is not None else maps(codes.size,key)[0])
    bits=p.parities(np.ascontiguousarray(codes.T).ravel(),groups,240)
    dec=r.result(2*bits.astype(float)-1)
    dec['accept']=bool(dec['crc_pass'])
    dec['score_name']='exact_group_parity_not_comparable_to_QIM_analogue_margin'
    return dec


def masks(year):
    c=a.CONSTRAINTS;sel=n.YEARS==year
    low=c.sums-c.lower-np.where(c.lower==0,-c.guard,c.guard)
    high=c.upper-c.guard-c.sums
    low[:83]=np.inf;high[:83]=np.inf
    minlow=np.full(low.shape,np.inf);minhigh=minlow.copy()
    for lag in range(84):
        minlow[:len(low)-lag]=np.minimum(minlow[:len(low)-lag],low[lag:])
        minhigh[:len(low)-lag]=np.minimum(minhigh[:len(low)-lag],high[lag:])
    physical=[];point=[];local=[];single=[];effects=[]
    for delta in (-1,1):
        z=c.original.copy();z[sel]=(z[sel].astype(np.int64)+delta).astype(np.int16)
        ok,e=c.point_allowed(z)
        phys=(n.ERR[sel]>1)&(z[sel]>=-300)&(z[sel]<=4500)
        loc=ok.copy();loc[:,c.tropical]&=(abs(e)<=c.local_budget)[:,c.tropical]
        singleok=ok & (~c.tropical[None,:] | (e==0) | ((e>=-minlow)&(e<minhigh)))
        physical.append(phys);point.append(ok[sel]);local.append(loc[sel]);single.append(singleok[sel]);effects.append(e[sel])
    return dict(physical=np.array(physical),point=np.array(point),local=np.array(local),single=np.array(single),effects=np.array(effects))


def safe_pair(c,t,j,e1,e2):
    aa,zz=max(83,t),min(len(c.sums),t+85)
    ix=np.arange(aa,zz)
    change=(ix<t+84)*e1+(ix>=t+1)*e2
    new=c.sums[aa:zz,j]+change
    # Unchanged windows are feasible even if Original is exactly on a lower boundary.
    return bool(np.all((new>=c.lower[aa:zz,j])&(new<c.upper[aa:zz,j])))


def witnesses(year,mm):
    sel=n.YEARS==year;days=np.flatnonzero(sel);c=a.CONSTRAINTS;answers=[]
    rejected=mm['single']&~mm['local']
    ids=np.argwhere(np.moveaxis(rejected,0,-1)) # chronological day, cell, direction
    specifications=[]
    if len(ids):
        t,j,d=map(int,ids[0]);specifications.append(('local_rejects_safe_single',[(int(days[t]),j,-1 if d==0 else 1)]))
    # Count adjacent possibilities using only Original; no payload or detector outcome.
    found=None;tested=0
    for t,j,d in np.argwhere(np.moveaxis(mm['point']&~mm['single'],0,-1)):
        t,j,d=int(t),int(j),int(d)
        if t+1>=len(days) or not mm['point'][1-d,t+1,j]:continue
        e1,e2=mm['effects'][d,t,j],mm['effects'][1-d,t+1,j]
        if abs(e1+e2)>1e-10 or e1==0:continue
        tested+=1
        if safe_pair(c,int(days[t]),j,e1,e2):
            found=[(int(days[t]),j,-1 if d==0 else 1),(int(days[t+1]),j,1 if d==0 else -1)];break
    if found:specifications.append(('initially_rejected_edit_in_safe_joint_pair',found))
    for label,edits in specifications:
        z=n.PACK.copy()
        for t,j,delta in edits:z[t,j]+=delta
        back=r.save_host(OUT/'witnesses'/str(year)/label/'host.nc',z[sel],n.DATES[sel],n.C,n.Q)
        z[sel]=back
        metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        assert metrics['all_target_states_preserved'] and not any(v for k,v in metrics.items() if k.startswith('event_'))
        answers.append(dict(year=year,type=label,watermark_candidate=False,edits=[dict(date=str(n.DATES[t]),cell=j,
            latitude=float(n.C['lat'][j]),longitude=float(n.C['lon'][j]),delta_ticks=d,
            original_C=float(n.PACK[t,j]*n.Q),local_budget_C_days=float(c.local_budget[t,j])) for t,j,d in edits],
            **metrics))
    return dict(year=year,single_safe_but_local_rejected_directed_choices=int(rejected.sum()),
                adjacent_pair_candidates_examined_until_first=tested,joint_pair_found=bool(found),witnesses=answers)


def gain_bounds(year,case,mm):
    sel=n.YEARS==year;key=a.case_key(case,year)
    groups,aux=n.w.ScalarMethod('QIM').prepare(n.PACK[sel].size,key)._maps
    codes=np.ascontiguousarray(n.PACK[sel].T).ravel().astype(np.int64)
    signs=2*n.w.frame(bytes.fromhex(case['payload_hex']))[1].astype(float)-1
    q=a.CFG['strength_C'];dither=2*q*aux
    base=n.w.lattice_scores(codes*n.Q,q,dither)
    gains=np.array([(n.w.lattice_scores((codes+d)*n.Q,q,dither)-base)*signs[groups] for d in (-1,1)])
    counts=np.bincount(groups,minlength=240)
    base_sum=np.bincount(groups,weights=base*signs[groups],minlength=240)
    target=np.array(b.read(a.OUT/'targets'/str(year)/f"{case['id']}.json")['full_QIM_signed_scores'])
    needed=np.maximum(target*counts+1e-10-base_sum,0)
    record=dict(year=year,case=case['id']);perbit=[]
    for maskname in ('physical','local'):
        allowed=np.array([np.ascontiguousarray(v.T).ravel() for v in mm[maskname]])
        best=np.maximum(np.where(allowed,gains,0).max(axis=0),0)
        available=np.bincount(groups,weights=best,minlength=240)
        minima=[];shortfalls=[]
        for bit in range(240):
            g=np.sort(best[groups==bit])[::-1];prefix=np.cumsum(g)
            k=0 if needed[bit]<=0 else int(np.searchsorted(prefix,needed[bit]))+1
            assert k<=len(g)
            minima.append(k);shortfalls.append(float(needed[bit]-(prefix[k-2] if k>1 else 0)))
        record[maskname+'_minimum_changes']=sum(minima)
        record[maskname+'_minimum_available_to_required_ratio']=float(np.min(available[needed>0]/needed[needed>0]))
        record[maskname+'_all_bits_feasible']=bool(np.all(available>=needed))
        for bit in range(240):perbit.append(dict(year=year,case=case['id'],mask=maskname,bit=bit,
            needed_gain=float(needed[bit]),available_gain=float(available[bit]),minimum_changes=minima[bit],
            shortfall_if_one_fewer_change=shortfalls[bit]))
    return record,perbit


def generate():
    OUT.mkdir(exist_ok=True)
    if (OUT/'start.json').exists():raise RuntimeError('Do not overwrite started experiment')
    a.initialize();cfg=b.read(REG)
    paths=[REG,r.Path(__file__),r.Path(p.__file__),r.ROOT/'scripts/rp2_events/constraints.py',r.Path(r.__file__),
           r.ROOT/cfg['case_source'],a.OUT/'completion.json',a.OUT/'results.csv',n.OUT/'err_packed.npy',
           b.REF/'original_packed.npy',b.REF/'dates.npy',b.REF/'coordinates.npz',b.REF/'mhw_climatology.npz',b.REF/'dhw_climatology.npz']
    b.dump(OUT/'start.json',dict(config=cfg,hashes={str(v.relative_to(r.ROOT)):b.sha(v) for v in paths},
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    diagnostics=[];bounds=[];perbit=[];examples=[];rows=[]
    for year in cfg['years']:
        sel=n.YEARS==year;mm=masks(year)
        diagnostics.append(dict(year=year,annual_points=int(n.PACK[sel].size),
            **{f'{name}_directed_choices':int(mm[name].sum()) for name in ('physical','point','local','single')},
            local_any_direction_points=int(np.any(mm['local'],axis=0).sum())))
        examples.append(witnesses(year,mm))
        for case in a.CASES:
            bound,detail=gain_bounds(year,case,mm);bounds.append(bound);perbit.extend(detail)
            key=key_for(case,year);groups,order=maps(n.PACK[sel].size,key)
            codes=np.ascontiguousarray(n.PACK[sel].T).ravel()
            allowed=np.array([np.ascontiguousarray(v.T).ravel() for v in mm['local']])
            message=bytes.fromhex(case['payload_hex']);bits=n.w.frame(message)[1]
            result,log=p.embed(codes,groups,order,allowed,bits)
            folder=OUT/'parity'/str(year)/case['id']
            back=r.save_host(folder/'host.nc',result.reshape(n.PACK[sel].T.shape).T,n.DATES[sel],n.C,n.Q)
            z=n.PACK.copy();z[sel]=back
            dec=decode(back,key,groups);ev=r.evaluate(dec,message);original=decode(n.PACK[sel],key,groups)
            metrics,events=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
            delta=back.astype(np.int64)-n.PACK[sel].astype(np.int64);changed=delta!=0
            row=dict(year=year,case=case['id'],method='internal_partition_parity_local',payload_bits=64,coded_bits=240,
                detector_accept=dec['accept'],Original_accept=original['accept'],**ev,
                changed=int(changed.sum()),RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*n.Q),
                max_change_C=float(abs(delta).max()*n.Q),input_conditions_pass=bool(np.all(abs(delta[changed])<n.ERR[sel][changed]) and np.all((back>=-300)&(back<=4500))),
                decoder_aux_bytes=0,independent_dry_matrix_rank=log['independent_dry_matrix_rank'],
                minimum_safe_positions_per_group=min(log['safe_positions_per_group']),
                matches_partition_code_minimum=log['changed']==log['initial_mismatch_groups'] and not log['infeasible_groups'],
                QIM_margin_matched=False,host_path=str((folder/'host.nc').relative_to(r.ROOT)),host_sha256=b.sha(folder/'host.nc'),**metrics)
            for name,obj in [('summary',row),('embedding',log),('detection',dec),('original_detection',original),('events',events)]:b.dump(folder/f'{name}.json',obj)
            rows.append(row);b.savecsv(OUT/'parity_results.csv',rows)
            print(year,case['id'],'QIM local bound',bound['local_minimum_changes'],'available/required',bound['local_minimum_available_to_required_ratio'],
                'parity changes',row['changed'],'states',row['all_target_states_preserved'],'recover',row['payload_recovered'],flush=True)
    b.dump(OUT/'constraint_space.json',diagnostics);b.dump(OUT/'witnesses.json',examples)
    b.dump(OUT/'QIM_bounds.json',bounds);b.savecsv(OUT/'QIM_per_bit.csv',perbit)
    b.dump(OUT/'generation.json',dict(status='COMPLETE',parity_hosts=len(rows),results_sha256=b.sha(OUT/'parity_results.csv')))


def init_nulls():
    global CFG,HOSTS
    CFG=b.read(REG);n.setup();HOSTS={}
    for year in CFG['years']:
        sel=n.YEARS==year;hosts=[('Original',n.PACK[sel])]
        for row in b.rows(OUT/'parity_results.csv'):
            if int(row['year'])==year:
                path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
                hosts.append((row['case'],n.read_packed(path)))
        HOSTS[year]=hosts


def null_family(i):
    root=hmac.new(n.ROOTKEY,CFG['parity_control']['null_domain'].format(index=i).encode(),hashlib.sha256).digest()
    rr=[]
    for year,hosts in HOSTS.items():
        key=n.hostkey(root,{'method':'QIM'},year);groups,_=maps(hosts[0][1].size,key)
        for label,codes in hosts:
            dec=decode(codes,key,groups)
            rr.append(dict(family=i,year=year,host=label,accept=dec['accept'],payload_hex=dec['payload_hex']))
    return rr


def detect():
    cfg=b.read(REG);count=cfg['parity_control']['wrong_key_families']
    if (OUT/'detection.json').exists():raise RuntimeError('Completed detection exists')
    rr=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_nulls) as pool:
        for i,rows in enumerate(pool.map(null_family,range(count))):
            rr.extend(rows)
            if (i+1)%25==0:print('parity wrong-key families',i+1,'/',count,flush=True)
    false=sum(any(v['accept'] for v in rr if v['family']==i) for i in range(count))
    b.savecsv(OUT/'wrong_keys.csv',rr)
    b.dump(OUT/'detection.json',dict(status='COMPLETE',families=count,false_families=false,conditional_upper95=b.cp_upper(false,count),
        host_rows=len(rr),rule='common frame CRC only, no truth, no calibrated threshold',
        Original_correct_key_false_accepts=sum(v['Original_accept']=='True' for v in b.rows(OUT/'parity_results.csv')),
        source_results_sha256=b.sha(OUT/'parity_results.csv')))


if __name__=='__main__':
    parser=r.argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','detect'])
    args=parser.parse_args();generate() if args.stage=='generate' else detect()
