"""Saved-file checks and independent prefix-sum exhaustive block validation."""
import itertools
import numpy as np
import exact_constraint_study_v1 as s


def verify():
    a,r,n,b,out=s.a,s.r,s.n,s.b,s.OUT
    if (out/'verification.json').exists(): raise RuntimeError('Verification exists')
    a.initialize()
    for path,digest in b.read(out/'start.json')['hashes'].items():
        assert b.sha(r.ROOT/path)==digest,path
    annual=[]
    cases={v['id']:v for v in a.CASES}
    for row in b.rows(out/'annual_results.csv'):
        year=int(row['year']); sel=n.YEARS==year; path=r.ROOT/row['host_path']
        assert b.sha(path)==row['host_sha256']
        z=n.PACK.copy(); z[sel]=n.read_packed(path)
        groups,_=s.f.maps(z[sel].size,s.f.key_for(cases[row['case']],year))
        original=n.PACK[sel].T.ravel().astype(np.int64)
        marked=z[sel].T.ravel().astype(np.int64)
        before=np.array([np.bitwise_xor.reduce(original[groups==i]&1) for i in range(240)])
        after=np.array([np.bitwise_xor.reduce(marked[groups==i]&1) for i in range(240)])
        frame,_=n.w.frame(bytes.fromhex(cases[row['case']]['payload_hex']))
        np.testing.assert_array_equal((after.reshape(80,3).sum(axis=1)>=2).astype(int),frame)
        # Separate direct scalar lower-bound implementation.
        bound=sum(max(0,2-sum(before[3*i+j]==frame[i] for j in range(3))) for i in range(80))
        delta=z[sel].astype(np.int64)-n.PACK[sel].astype(np.int64); changed=delta!=0
        assert changed.sum()==bound==int(row['changed'])
        assert np.all(abs(delta[changed])==1) and np.all(abs(delta[changed])<n.ERR[sel][changed])
        assert ((z[sel]>=-300)&(z[sel]<=4500)).all()
        metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        for k,v in metrics.items(): assert str(v)==row[k],k
        assert metrics['all_target_states_preserved'] and all(not v for k,v in metrics.items() if k.startswith('event_'))
        annual.append(dict(year=year,case=row['case'],lower_bound=int(bound),science_recomputed=True,direct_XOR_majority=True))
        print('verified annual',year,row['case'],flush=True)
    rr=b.rows(out/'syndrome_results.csv'); byblock={}
    for row in rr: byblock.setdefault(row['block'],[]).append(row)
    blocks=[]
    for spec in b.read(out/'selected_blocks.json'):
        m=dict(np.load(out/'blocks'/spec['id']/'model.npz'))
        t,j,size=spec['start_index'],spec['cell'],spec['days']
        d=np.array(list(itertools.product((-1,0,1),repeat=size)),np.int64)
        # Independent prefix sums of actual float effective-temperature changes,
        # not the generator's integer matrix multiplication/bounds conversion.
        old=n.PACK[t:t+size,j].astype(np.int64); c=a.CONSTRAINTS
        x=old*n.Q; y=(old[None,:]+d)*n.Q
        hs=np.maximum(y-c.mmm[j],0); oh=np.maximum(x-c.mmm[j],0)
        effective=np.where(hs>=1,hs,0)-np.where(oh>=1,oh,0)[None,:]
        prefix=np.pad(effective.cumsum(axis=1),((0,0),(1,0)))
        starts=np.clip(m['ends']-83-t,0,size); ends=np.clip(m['ends']+1-t,0,size)
        new=m['sums'][None,:]+prefix[:,ends]-prefix[:,starts]
        window=((new>=m['lower_C'])&(new<m['upper_C'])).all(axis=1)
        allowed=(d==0)|np.where(d<0,m['point'][0],m['point'][1])
        valid=window & allowed.all(axis=1)
        costs=np.count_nonzero(d,axis=1)
        for mapping,g in [('identity8',np.arange(size)),('partition4',np.arange(size)//2)]:
            # XOR integer bit masks directly, separate from core syndromes().
            synd=np.zeros(len(d),np.int64)
            for i in range(size): synd^=(d[:,i]!=0).astype(np.int64)*(1<<int(g[i]))
            for row in byblock[spec['id']]:
                if row['mapping']!=mapping:continue
                target=int(row['syndrome']); eligible=valid&(synd==target)
                expected=int(costs[eligible].min()) if eligible.any() else -1
                assert expected==int(row['exact_cost']),(spec['id'],mapping,target,expected,row)
        blocks.append(dict(block=spec['id'],assignments=len(d),direct_float_prefix_validation=True))
    # Save/replay first example of each gap type and mapping, not a watermark
    # performance sample. Also replay both signs of the sole impossible target.
    selected=[];seen=set()
    for ex in b.read(out/'examples.json'):
        key=(ex['kind'],ex['mapping'])
        if key not in seen:
            seen.add(key);selected.append(ex)
    specs={v['id']:v for v in b.read(out/'selected_blocks.json')}
    witnesses=[]
    for i,ex in enumerate(selected):
        spec=specs[ex['block']];year=spec['year'];sel=n.YEARS==year
        z=n.PACK.copy();t=spec['start_index'];j=spec['cell']
        z[t:t+spec['days'],j]+=np.array(ex['edits'],np.int16)
        path=out/'saved_mechanisms'/f'feasible_{i}'/'host.nc'
        z[sel]=r.save_host(path,z[sel],n.DATES[sel],n.C,n.Q)
        metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        assert metrics['all_target_states_preserved'] and not any(v for k,v in metrics.items() if k.startswith('event_'))
        witnesses.append(dict(example=ex,host_path=str(path.relative_to(r.ROOT)),host_sha256=b.sha(path),**metrics))
    impossible=[]
    for row in rr:
        if row['exact_cost']!='-1' or row['mapping']!='identity8':continue
        spec=specs[row['block']];target=int(row['syndrome'])
        needed=[i for i in range(spec['days']) if target & (1<<i)]
        for signs in itertools.product((-1,1),repeat=len(needed)):
            z=n.PACK.copy();sel=n.YEARS==spec['year']
            for pos,sign in zip(needed,signs):z[spec['start_index']+pos,spec['cell']]+=sign
            path=out/'saved_mechanisms'/f'impossible_component_{len(impossible)}'/'host.nc'
            z[sel]=r.save_host(path,z[sel],n.DATES[sel],n.C,n.Q)
            metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
            impossible.append(dict(block=row['block'],syndrome=target,positions=needed,signs=list(signs),
                                   host_path=str(path.relative_to(r.ROOT)),host_sha256=b.sha(path),**metrics))
    b.dump(out/'saved_mechanisms.json',witnesses);b.dump(out/'impossible_target_components.json',impossible)
    b.dump(out/'verification.json',dict(status='PASS',annual_hosts=annual,blocks=blocks,
        all_syndrome_cases=len(rr),saved_feasible_mechanisms=len(witnesses),
        impossible_components_scientifically_checked=len(impossible),
        caveat='Block optimum is exact under frozen coordinate set and sufficient point/bin constraints, not arbitrary final-label preservation.',
        verifier_sha256=b.sha(r.Path(__file__)),source_hashes_unchanged=True))
    print('PASS',len(annual),'annual hosts',len(blocks),'blocks',len(rr),'syndrome cases',flush=True)


if __name__=='__main__':verify()
