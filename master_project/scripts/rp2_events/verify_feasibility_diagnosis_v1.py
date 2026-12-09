"""Verify saved parity controls and real constraint counterexamples."""
import hashlib
import numpy as np
import feasibility_diagnosis_v1 as f


def run():
    a,r,n,b,out=f.a,f.r,f.n,f.b,f.OUT
    a.initialize()
    if (out/'verification.json').exists():raise RuntimeError('Verification exists')
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    cases={c['id']:c for c in a.CASES};rows=b.rows(out/'parity_results.csv');checks=[]
    for year in [2014,2020]:
        selected=n.YEARS==year;mm=f.masks(year)
        for row in rows:
            if int(row['year'])!=year:continue
            path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
            z=n.PACK.copy();z[selected]=n.read_packed(path)
            key=f.key_for(cases[row['case']],year);groups,_=f.maps(z[selected].size,key)
            codes=np.ascontiguousarray(z[selected].T).ravel().astype(np.int64)
            # Direct XOR, independent from the bincount parity implementation.
            bits=np.array([np.bitwise_xor.reduce(codes[groups==j]&1) for j in range(240)])
            np.testing.assert_array_equal(bits,n.w.frame(bytes.fromhex(cases[row['case']]['payload_hex']))[1])
            dec=f.decode(z[selected],key,groups);assert dec==b.read(path.parent/'detection.json')
            delta=z[selected].astype(np.int64)-n.PACK[selected].astype(np.int64);change=delta!=0
            assert change.sum()==int(row['changed']) and np.all(abs(delta[change])==1)
            assert np.all(abs(delta[change])<n.ERR[selected][change])
            allowed=np.array([np.ascontiguousarray(v.T).ravel() for v in mm['local']])
            dd=np.ascontiguousarray(delta.T).ravel();ids=np.flatnonzero(dd)
            assert np.all(allowed[(dd[ids]>0).astype(int),ids])
            dry=np.any(allowed,axis=0);rank=len(set(groups[dry].tolist()))
            assert rank==int(row['independent_dry_matrix_rank'])==240
            original=np.ascontiguousarray(n.PACK[selected].T).ravel().astype(np.int64)
            old=np.array([np.bitwise_xor.reduce(original[groups==j]&1) for j in range(240)])
            assert int(np.count_nonzero(bits!=old))==int(row['changed'])
            metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
            for k,v in metrics.items():assert str(v)==row[k],k
            assert metrics['all_target_states_preserved'] and all(v==0 for k,v in metrics.items() if k.startswith('event_'))
            checks.append(dict(year=year,case=row['case'],direct_XOR_correct=True,rank=rank,partition_code_minimum_changes=int(row['changed']),science_recomputed=True))
            print('verified parity',year,row['case'],flush=True)
    examples=b.read(out/'witnesses.json');components=[]
    for yr in examples:
        year=yr['year'];sel=n.YEARS==year
        for witness in yr['witnesses']:
            path=out/'witnesses'/str(year)/witness['type']/'host.nc'
            z=n.PACK.copy();z[sel]=n.read_packed(path)
            expected=n.PACK.copy()
            for e in witness['edits']:
                t=int(np.flatnonzero(n.DATES==np.datetime64(e['date']))[0]);expected[t,e['cell']]+=e['delta_ticks']
            np.testing.assert_array_equal(z,expected)
            metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
            for k,v in metrics.items():assert v==witness[k]
            if len(witness['edits'])==2:
                for i,e in enumerate(witness['edits']):
                    zz=n.PACK.copy();t=int(np.flatnonzero(n.DATES==np.datetime64(e['date']))[0]);zz[t,e['cell']]+=e['delta_ticks']
                    folder=out/'witness_components'/str(year)/f'component_{i}'
                    zz[sel]=r.save_host(folder/'host.nc',zz[sel],n.DATES[sel],n.C,n.Q)
                    metrics,_=r.scientific(zz,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
                    components.append(dict(year=year,component=i,edit=e,**metrics))
    b.dump(out/'witness_components.json',components)
    old_bounds=b.read(a.OUT/'restricted_lower_bounds.json');new_bounds=b.read(out/'QIM_bounds.json')
    for row in new_bounds:
        old=next(v for v in old_bounds if v['year']==row['year'] and v['case']==row['case'])
        assert row['physical_minimum_changes']==row['local_minimum_changes']==old['minimum_changes_without_scientific_constraints']
    b.dump(out/'verification.json',dict(status='PASS',saved_parity_hosts=len(checks),checks=checks,
        real_saved_witnesses=sum(len(v['witnesses']) for v in examples),individual_pair_components=len(components),
        source_hashes_unchanged=True,QIM_bounds_match_prior_verified_lower_bounds=True,
        verifier_sha256=hashlib.sha256(r.Path(__file__).read_bytes()).hexdigest()))


if __name__=='__main__':run()
