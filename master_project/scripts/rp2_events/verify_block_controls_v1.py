"""Check isolated saved crops, independent score calculations, and frozen inputs."""
import numpy as np
import block_controls_v1 as v


def run():
    c,a,r,n,b,h,out=v.c,v.a,v.r,v.n,v.b,v.h,v.OUT
    if (out/'verification.json').exists():raise RuntimeError('Verification exists')
    n.setup();cfg=b.read(v.REG);cases={c['id']:c for c in b.read(r.ROOT/cfg['case_source'])['cases']}
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest,path
    lookup={(int(z['year']),z['case'],z['method'],z['query'],z['host']):z for z in b.rows(out/'positive_raw.csv')}
    checked=0;isolated=0;physical=0;minimum=[]
    for year in cfg['years']:
        pk,block,specs,mem=v.layout(year);raw=n.PACK[n.YEARS==year].T.ravel()
        err=n.ERR[n.YEARS==year].T.ravel();dates=n.DATES[n.YEARS==year]
        for cid,case in cases.items():
            key=n.m.yearkey(h.root_key(case),year);g,aux=c.coordinate_maps(pk,key)
            word=n.w.frame(bytes.fromhex(case['payload_hex']))[1]
            for row in [z for z in b.rows(out/'hosts.csv') if int(z['year'])==year and z['case']==cid]:
                method=next(m for m in cfg['methods'] if m['id']==row['method']);path=r.ROOT/row['host_path']
                assert b.sha(path)==row['host_sha256'];flat=n.read_packed(path).T.ravel()
                delta=flat.astype(np.int64)-raw.astype(np.int64);changed=delta!=0
                assert changed.sum()==int(row['changed'])
                assert np.all(abs(delta[changed])<err[changed]) and np.all((flat>=-300)&(flat<=4500));physical+=1
                meta=b.read(path.parent/'decoder_aux.json') if method['kind']=='HGW' else None
                sc,ct=c.block_scores(flat,g,aux,block,method,n.Q,meta)
                independent=np.zeros_like(sc);counts=np.zeros_like(ct)
                for bid in range(48):
                    ids=np.flatnonzero(block==bid);x=flat[ids];groups=g[ids]
                    if method['kind']=='HGW':
                        slow=h.h.extract(x,pk[ids],meta[str(bid)],key)
                        for bit in range(240):
                            z,o=slow['votes'].get(str(bit),[0,0]);counts[bid,bit]=z+o
                            independent[bid,bit]=(o-z)/(o+z) if o+z else 0
                    else:
                        if method['kind']=='QIM':
                            q=method['step'];d=2*q*aux[ids];xx=x*n.Q
                            zero=d+2*q*np.rint((xx-d)/(2*q));one=d+q*(2*np.rint(((xx-d)/q-1)/2)+1)
                            evidence=((xx-zero)**2-(xx-one)**2)/q**2
                        for bit in range(240):
                            values=x[groups==bit];counts[bid,bit]=len(values)
                            if not len(values):continue
                            if method['kind']=='parity':independent[bid,bit]=2*int(np.bitwise_xor.reduce(values.astype(np.int64)&1))-1
                            else:independent[bid,bit]=evidence[groups==bit].mean()
                    if method['kind']=='parity':
                        original_bits=np.array([np.bitwise_xor.reduce(raw[ids][groups==bit].astype(np.int64)&1,initial=0) for bit in range(240)])
                        minimum.append(dict(year=year,case=cid,block=bid,
                            fixed_full_codeword_unconstrained_lower_bound=int(np.count_nonzero(original_bits!=word)),
                            actual_changes=int(np.count_nonzero(flat[ids]!=raw[ids])),
                            full_codeword_recovered=bool(np.array_equal(sc[bid]>0,word))))
                np.testing.assert_allclose(sc,independent,atol=1e-8,rtol=1e-9);np.testing.assert_array_equal(ct,counts)
                dd=c.query_decode(independent,counts,mem)
                for i,sp in enumerate(specs):
                    z=lookup[(year,cid,method['id'],sp['id'],'marked')]
                    assert bytes(dd['raw'][i,:8]).hex()==z['payload_hex']
                    assert str(bool(dd['crc'][i]))==z['crc']
                    assert str(bool(dd['eligible'][i]))==z['eligible']
                    assert abs(float(dd['agreement'][i])-float(z['agreement']))<1e-12;checked+=1
                # Read only the crop file to rebuild coordinates, dates and hash maps.
                with r.netCDF4.Dataset(path.parent/'crop_GBR_Feb.nc') as ds:
                    ds['sst'].set_auto_maskandscale(False);x=np.asarray(ds['sst'][:],np.int16).T.ravel()
                    coords={k:np.asarray(ds[k][:]) for k in n.C}
                    tt=np.asarray(ds['time'][:]).astype('datetime64[D]')
                cppk=n.m.pk_for(coords,tt);cg,ca=c.coordinate_maps(cppk,key)
                cb=(coords['region_id'][:,None]*12+(tt.astype('datetime64[M]').astype(int)%12)[None,:]).ravel().astype(int)
                cs,cc=c.block_scores(x,cg,ca,cb,method,n.Q,meta)
                qq=next(i for i,sp in enumerate(specs) if sp['region']==2 and sp['window']=='M02')
                sp=specs[qq];np.testing.assert_array_equal(x,flat[sp['_indices']])
                d=c.query_decode(cs,cc,mem[qq:qq+1])
                assert bytes(d['raw'][0,:8]).hex()==lookup[(year,cid,method['id'],sp['id'],'marked')]['payload_hex'];isolated+=1
            print('Verified',year,cid,flush=True)
    for z in b.read(out/'saved_crops.json'):assert b.sha(r.ROOT/z['path'])==z['sha256']
    b.savecsv(out/'parity_block_bounds.csv',minimum)
    b.dump(out/'verification.json',dict(status='PASS',physical_hosts=physical,independent_query_decodings=checked,
        standalone_saved_crop_checks=isolated,source_hashes_unchanged=True,
        scientific_evidence='Every merged annual host was recomputed with full context in generation; no truncated-crop science claim.',
        hashes={name:b.sha(out/name) for name in ['hosts.csv','positive_raw.csv','parity_block_bounds.csv']},
        verifier_sha256=b.sha(r.Path(__file__))))


if __name__=='__main__':run()
