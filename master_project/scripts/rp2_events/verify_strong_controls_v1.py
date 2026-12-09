"""Read back all HGW controls and reused QIM comparisons before selection."""
import numpy as np
import strong_controls_v1 as s


def run():
    a,r,n,b=s.a,s.r,s.n,s.b
    a.initialize()
    out=s.OUT
    if (out/'verification.json').exists():raise RuntimeError('Verification exists')
    for name,digest in b.read(out/'start.json')['source_hashes'].items():
        assert b.sha(r.ROOT/name)==digest,name
    records=b.rows(out/'hgw_results.csv')
    cases={v['id']:v for v in a.CASES}
    checked=[]
    for row in records:
        year=int(row['year']);sel=n.YEARS==year
        path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
        for name in ('decoder','reversible'):
            assert b.sha(path.parent/f'{name}_aux.json')==row[f'{name}_aux_sha256']
        z=n.PACK.copy();z[sel]=n.read_packed(path)
        delta=z[sel].astype(np.int64)-n.PACK[sel].astype(np.int64)
        changed=delta!=0
        assert changed.sum()==int(row['changed']) and np.all(abs(delta[changed])==1)
        passed=bool(np.all(abs(delta[changed])<n.ERR[sel][changed]) and np.all((z[sel]>=-300)&(z[sel]<=4500)))
        assert str(passed)==row['input_conditions_pass']
        assert np.isclose(np.sqrt(np.mean(delta.astype(float)**2))*n.Q,float(row['RMS_C']),rtol=0,atol=1e-15)
        meta=b.read(path.parent/'decoder_aux.json');side=b.read(path.parent/'reversible_aux.json')
        key=n.m.yearkey(s.root_key(cases[row['case']]),year)
        pk=n.m.pk_for(n.C,n.DATES[sel]);groups=s.h.group_ids(pk,key,meta['ng'])
        dec=s.decoding(z[sel],meta,groups)
        assert dec==b.read(path.parent/'detection.json')
        assert s.decoding(n.PACK[sel],meta,groups)==b.read(path.parent/'original_detection.json')
        restore=np.array_equal(s.h.restore(np.ascontiguousarray(z[sel].T).ravel(),pk,side,key),np.ascontiguousarray(n.PACK[sel].T).ravel())
        assert str(restore)==row['restoration_exact']
        metrics,_=r.scientific(z,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
        for k,v in metrics.items():assert str(v)==row[k],(row['method'],k)
        checked.append(dict(year=year,case=row['case'],method=row['method'],saved_file_replay=True))
        print('verified',year,row['case'],row['method'],flush=True)
    # Reuse only verified historical files, not re-generated hosts under old names.
    reused=[]
    for row in b.rows(a.OUT/'results.csv'):
        if not ((row['group']=='ablation' and row['method']=='none') or row['group']=='reduction'):continue
        path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
        year=int(row['year']);z=n.read_packed(path)
        dec=r.decode(z,a.case_key(cases[row['case']],year),n.Q,a.CFG['strength_C'],a.FLOOR)
        assert dec==b.read(path.parent/'detection.json')
        reused.append(dict(year=year,case=row['case'],method=row['method'],host_sha256=row['host_sha256']))
    assert len(checked)==30 and len(reused)==24
    # Wrong-key vectorized votes checked against original reference extractor.
    cfg=b.read(s.REG);checks=0
    for i in [0,149,299]:
        root=s.hmac.new(n.ROOTKEY,cfg['null_domain'].format(stage='validation',index=i).encode(),s.hashlib.sha256).digest()
        for row in records:
            year=int(row['year']);sel=n.YEARS==year;key=n.m.yearkey(root,year)
            pk=n.m.pk_for(n.C,n.DATES[sel]);path=r.ROOT/row['host_path'];side=b.read(path.parent/'decoder_aux.json')
            # Sample all methods, years and cases under three fixed null families.
            x=n.read_packed(path)
            fast=s.decoding(x,side,s.h.group_ids(pk,key,side['ng']))
            ref=s.h.extract(np.ascontiguousarray(x.T).ravel(),pk,side,key)
            assert fast['native_bits']==[-1 if v is None else v for v in ref['bits']]
            checks+=1
    b.dump(out/'verification.json',dict(status='PASS',HGW_hosts=len(checked),QIM_reused_hosts=len(reused),
        checked=checked,reused=reused,wrong_key_reference_extractor_checks=checks,
        source_hashes_unchanged=True,science_recomputed=True,verifier_sha256=b.sha(__file__)))


if __name__=='__main__':run()
