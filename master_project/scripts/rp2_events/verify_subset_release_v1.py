"""Recompute all aligned scores by independent aggregation and saved witnesses."""
import numpy as np
import subset_release_diagnosis_v1 as s


def run():
    a,r,n,b,out=s.a,s.r,s.n,s.b,s.OUT
    if (out/'verification.json').exists():raise RuntimeError('Verification exists')
    a.initialize()
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    sources=s.sources();rows=b.rows(out/'subset_results.csv');look={(int(v['year']),v['case'],v['method'],v['id'],v['mapping_mode']):v for v in rows}
    witnesses={(v['year'],v['case'],v['method']):v for v in b.read(out/'saved_subsets.json')}
    checked=0;direct=0;stable=0;full=0;analytic=0
    secondary={(int(v['year']),v['case'],v['id']):v for v in b.rows(out/'reembedding_feasibility.csv')}
    for year in b.read(s.REG)['years']:
        sp=s.specs(year);days=np.count_nonzero(n.YEARS==year);original=n.PACK[n.YEARS==year].T.ravel()
        mm=s.f.masks(year);local=np.array([v.T.ravel() for v in mm['local']])
        for case in a.CASES:
            mapping=s.maps(case,year);key=s.f.key_for(case,year);payload=bytes.fromhex(case['payload_hex'])
            frame,word=n.w.frame(payload)
            for spec in sp:
                ids=spec['_indices'];g,order=s.f.maps(len(ids),key);allowed=local[:,ids]
                old=s.f.p.parities(original[ids],g,240)
                safe=np.bincount(g[np.any(allowed,axis=0)],minlength=240)>0
                target=old.copy();feasible=True
                for j in range(80):
                    triple=np.arange(3*j,3*j+3);need=max(0,2-int((old[triple]==frame[j]).sum()))
                    possible=triple[(old[triple]!=frame[j]) & safe[triple]]
                    if len(possible)<need:feasible=False
                    target[possible[:need]]=frame[j]
                row=secondary[(year,case['id'],spec['id'])]
                assert feasible==(row['majority_feasible']=='True')
                if feasible:
                    y,log=s.f.p.embed(original[ids],g,order,allowed,target)
                    assert not log['infeasible_groups'] and log['changed']==int(row['majority_changes'])
                    dec=s.c.decode_batch((2*s.f.p.parities(y,g,240).astype(float)-1)[None,:])
                    assert dec['accept'][0] and bytes(dec['raw'][0,:8])==payload
                    changed=y!=original[ids];assert np.all(abs(y[changed].astype(int)-original[ids][changed].astype(int))==1)
                    assert ((y>=-300)&(y<=4500)).all()
                    analytic+=1
            for source in [v for v in sources if int(v['year'])==year and v['case']==case['id']]:
                kind=source['kind'];method=source['method'];path=r.ROOT/source['host_path']
                flat=n.read_packed(path).T.ravel();g,aux=mapping[kind]
                meta=b.read(path.parent/'decoder_aux.json') if kind=='HGW' else None
                score,votes=s.batch_window_scores(flat,g,kind,aux,meta,sp,days)
                os,ov=s.batch_window_scores(original,g,kind,aux,meta,sp,days)
                dec=s.c.decode_batch(score,s.threshold(kind),votes if kind=='HGW' else None)
                orig=s.c.decode_batch(os,s.threshold(kind),ov if kind=='HGW' else None)
                for j,spec in enumerate(sp):
                    row=look[(year,case['id'],method,spec['id'],'parent_aligned')]
                    assert abs(float(row['score'])-dec['score'][j])<1e-10
                    assert str(bool(dec['accept'][j]))==row['detector_accept']
                    assert str(bool(orig['accept'][j]))==row['Original_accept']
                    assert bytes(dec['raw'][j,:8]).hex()==row['payload_hex']
                    assert str(int(np.count_nonzero(dec['frame'][j,:64]!=frame[:64])))==row['payload_bit_errors']
                    if spec['full_host']:
                        assert dec['accept'][j] and bytes(dec['raw'][j,:8])==payload
                        full+=1
                    checked+=1
                witness=witnesses[(year,case['id'],method)];p=r.ROOT/witness['path']
                assert b.sha(p)==witness['sha256']
                back=n.read_packed(p).T.ravel();spec=next(v for v in sp if v['id']==witness['subset']);ids=spec['_indices']
                np.testing.assert_array_equal(back,flat[ids])
                if kind=='parity':
                    bits=np.array([np.bitwise_xor.reduce(back[g[ids]==bit]&1,initial=0) for bit in range(240)])
                    dd=r.result(2*bits.astype(float)-1)
                elif kind=='HGW':
                    cc={k:v[spec['_cells']] for k,v in n.C.items()};dates=n.DATES[n.YEARS==year][spec['_days']]
                    pk=n.m.pk_for(cc,dates);hkey=n.m.yearkey(s.h.root_key(case),year)
                    np.testing.assert_array_equal(g[ids],s.h.h.group_ids(pk,hkey,240));stable+=1
                    slow=s.h.h.extract(back,pk,meta,hkey)
                    _,_,v0,v1=s.h.extract_fast(back.reshape(1,-1),meta,g[ids])
                    assert slow['bits']==[None if z==o else int(o>z) for z,o in zip(v0,v1)]
                    dd=r.result(np.divide(v1-v0,v0+v1,out=np.zeros(240),where=v0+v1>0))
                else:
                    q=a.CFG['strength_C'];dither=2*q*aux[ids];x=back*n.Q
                    zero=dither+q*2*np.rint((x-dither)/q/2)
                    one=dither+q*(2*np.rint(((x-dither)/q-1)/2)+1)
                    evidence=((x-zero)**2-(x-one)**2)/q**2
                    vals=np.array([evidence[g[ids]==bit].mean() if (g[ids]==bit).any() else 0 for bit in range(240)])
                    dd=r.result(vals)
                assert dd['payload_hex']==look[(year,case['id'],method,spec['id'],'parent_aligned')]['payload_hex']
                direct+=1
            print('verified subset sources',year,case['id'],flush=True)
    b.dump(out/'verification.json',dict(status='PASS',aligned_rows=checked,full_host_controls=full,
        saved_subset_direct_checks=direct,HGW_stable_primary_key_checks=stable,
        secondary_in_memory_constructions=analytic,secondary_saved_science_replay=False,
        source_hashes_unchanged=True,verifier_sha256=b.sha(r.Path(__file__)),
        science='Existing annual evidence reused; all diagnostic subsets are exact unmodified selections. No truncated-history science recomputed.'))
    print('PASS',checked,'aligned detections',direct,'saved subsets',analytic,'secondary constructions',flush=True)


if __name__=='__main__':run()
