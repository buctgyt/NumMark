"""Same-message HGW controls; keep historical evidence immutable.

HGW240 is an explicit framing adaptation, filtered HGW an internal control.
No expected message enters extraction or unknown-message detection.
"""
import argparse
import hashlib
import hmac
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import ablation_reduction_v1 as a

r, n, b = a.r, a.n, a.b
h = n.m.hgw
REG = r.ROOT/'configs/rp2_events/strong_controls_v1.json'
OUT = r.ROOT/'results/rp2_events_strong_controls_v1'


def root_key(case):
    if case['id'] == 'rp1_reference':
        return n.w.manifest_key(n.ROOTKEY, case['key_id'])
    return hmac.new(n.ROOTKEY, f"RP2-events-pilot-v1/embed/{case['key_id']}".encode(), hashlib.sha256).digest()


def extract_fast(packed, meta, groups):
    """Vectorized equivalent of hgw.extract; no truth or Original input."""
    count = meta['ng']
    peak = np.full(count, -100000, dtype=np.int64)
    step = np.ones(count, dtype=np.int64)
    for gs, par in meta['params'].items():
        peak[int(gs)] = par['peak']
        step[int(gs)] = 1 if par['direction'] == 'right' else -1
    x = np.ascontiguousarray(packed.T).ravel().astype(np.int64)
    distance = abs(x-meta['predictor'])
    v0 = np.bincount(groups, weights=(distance == peak[groups]) & (x != h.FILL), minlength=count).astype(int)
    v1 = np.bincount(groups, weights=(distance == peak[groups]+step[groups]) & (x != h.FILL), minlength=count).astype(int)
    bits = np.where(v0 == v1, -1, (v1 > v0).astype(int))
    score = np.divide(v1-v0, v1+v0, out=np.zeros(count, float), where=(v1+v0)>0)
    return bits, score, v0, v1


def decoding(packed, meta, groups):
    bits, scores, v0, v1 = extract_fast(packed, meta, groups)
    if meta['ng'] == 240:
        dec = r.result(scores)
        # This is CRC evidence only; the calibrated floor is applied separately.
        dec['all_groups_have_votes'] = bool(np.all(v0+v1 > 0))
    else:
        raw = bits[:64]
        dec = dict(payload_hex=np.packbits(raw).tobytes().hex() if np.all(raw>=0) else None,
                   crc_pass=None, score=float(np.mean(abs(scores))),
                   all_groups_have_votes=bool(np.all(v0+v1>0)))
    dec.update(native_bits=bits.tolist(), votes0=v0.tolist(), votes1=v1.tolist())
    dec.pop('accept', None)
    return dec


def decode_meta(side):
    # Only information used in extract_fast, not diagnostics/restoration data.
    return dict(ng=side['ng'], predictor=side['predictor'],
                params={g: dict(peak=p['peak'], direction=p['direction']) for g,p in side['params'].items()})


def generate():
    cfg=b.read(REG)
    OUT.mkdir(exist_ok=True)
    if (OUT/'start.json').exists():
        raise RuntimeError('New experiment already started; do not overwrite')
    a.initialize()
    paths=[REG, r.Path(__file__), r.Path(h.__file__), r.Path(r.__file__),
           r.ROOT/'scripts/rp2_events/constraints.py', r.ROOT/'scripts/rp1/daily_mhw_dhw_v1.py',
           r.ROOT/cfg['case_source'], a.OUT/'completion.json', a.OUT/'results.csv',
           b.REF/'original_packed.npy', b.REF/'dates.npy', b.REF/'coordinates.npz',
           b.REF/'mhw_climatology.npz', b.REF/'dhw_climatology.npz', n.OUT/'err_packed.npy']
    b.dump(OUT/'start.json',dict(config=cfg,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_hashes={str(p.relative_to(r.ROOT)):b.sha(p) for p in paths},independent_confirmation=False))
    rows=[]
    for year in cfg['years']:
        selected=n.YEARS==year
        pk=n.m.pk_for(n.C,n.DATES[selected])
        raw=np.ascontiguousarray(n.PACK[selected].T).ravel()
        for case in a.CASES:
            key=n.m.yearkey(root_key(case),year)
            payload=bytes.fromhex(case['payload_hex'])
            framed=n.w.frame(payload)[1]
            proposals={}
            for method in cfg['methods']:
                name=method['id']; coded=method['coded_bits']
                folder=OUT/str(year)/case['id']/name
                start=time.monotonic()
                if coded not in proposals:
                    message=payload if coded==64 else payload*2 if coded==128 else np.packbits(framed).tobytes()
                    values,side,diag=h.embed(raw,pk,message,key,profile=cfg['hgw_profile'])
                    assert np.array_equal(h.restore(values,pk,side,key),raw)
                    proposals[coded]=(values.reshape(n.PACK[selected].T.shape).T.astype(np.int16),side,diag)
                proposal,side,diag=proposals[coded]
                output=n.PACK.copy();output[selected]=proposal
                if method['filter']!='none':
                    a.CONSTRAINTS.tasks=tuple(cfg['tasks'])
                    output,log=a.CONSTRAINTS.apply(output,method['filter'])
                else:
                    log=dict(strategy='original_HGW',diagnostics=diag)
                back=r.save_host(folder/'host.nc',output[selected],n.DATES[selected],n.C,n.Q)
                output[selected]=back
                if coded==128 and method['filter']=='none' and case['id']=='rp1_reference':
                    np.testing.assert_array_equal(back,n.read_packed(n.OUT/'candidates/hgw_128'/f'{year}.nc'))
                meta=decode_meta(side)
                folder.joinpath('decoder_aux.json').write_bytes(h.serialize(meta))
                folder.joinpath('reversible_aux.json').write_bytes(h.serialize(side))
                groups=h.group_ids(pk,key,coded)
                dec=decoding(back,meta,groups)
                slow=h.extract(np.ascontiguousarray(back.T).ravel(),pk,side,key)
                assert dec['native_bits']==[-1 if v is None else v for v in slow['bits']]
                original_dec=decoding(n.PACK[selected],meta,groups)
                restoration=bool(np.array_equal(h.restore(np.ascontiguousarray(back.T).ravel(),pk,side,key),raw))
                ev=r.evaluate(dec,payload) if coded==240 else dict(payload_recovered=dec['payload_hex']==case['payload_hex'],
                    payload_BER=float(np.mean(np.array(dec['native_bits'][:64])!=np.unpackbits(np.frombuffer(payload,np.uint8)))))
                expected=framed if coded==240 else np.tile(np.unpackbits(np.frombuffer(payload,np.uint8)),coded//64)
                delta=back.astype(np.int64)-n.PACK[selected].astype(np.int64); changed=delta!=0
                input_ok=bool(np.all(abs(delta[changed])<n.ERR[selected][changed]) and np.all((back>=-300)&(back<=4500)))
                science_start=time.monotonic()
                metrics,events=r.scientific(output,a.REFERENCE,a.CL,a.DC,n.DATES,a.TROP,n.Q)
                row=dict(year=year,case=case['id'],method=name,role=method['role'],payload_bits=64,coded_bits=coded,
                    changed=int(changed.sum()),RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*n.Q),
                    max_change_C=float(abs(delta).max()*n.Q),input_conditions_pass=input_ok,roundtrip_exact=True,
                    all_native_bits_recovered=bool(np.array_equal(dec['native_bits'],expected)),
                    decoder_aux_bytes=len(h.serialize(meta)),reversible_aux_bytes=len(h.serialize(side)),restoration_exact=restoration,
                    score=dec['score'],crc_pass=dec['crc_pass'],**ev,**metrics,
                    total_seconds=time.monotonic()-start,science_seconds=time.monotonic()-science_start,
                    host_path=str((folder/'host.nc').relative_to(r.ROOT)),host_sha256=b.sha(folder/'host.nc'),
                    decoder_aux_sha256=b.sha(folder/'decoder_aux.json'),reversible_aux_sha256=b.sha(folder/'reversible_aux.json'))
                for file,obj in [('summary',row),('detection',dec),('original_detection',original_dec),('embedding',log),('events',events)]:
                    b.dump(folder/f'{file}.json',obj)
                rows.append(row);b.savecsv(OUT/'hgw_results.csv',rows)
                print(year,case['id'],name,'recovered',ev['payload_recovered'],'changed',row['changed'],
                      'MHW/DHW',row['MHW_membership_changes'],row['DHW_daily_level_changes'],flush=True)
    b.dump(OUT/'generation.json',dict(status='COMPLETE',hosts=len(rows),results_sha256=b.sha(OUT/'hgw_results.csv')))


def init_nulls():
    global CFG, HOSTS
    CFG=b.read(REG);n.setup();HOSTS={}
    for year in CFG['years']:
        selected=n.YEARS==year;hosts=[]
        for row in b.rows(OUT/'hgw_results.csv'):
            if int(row['year'])!=year:continue
            path=r.ROOT/row['host_path'];assert b.sha(path)==row['host_sha256']
            assert b.sha(path.parent/'decoder_aux.json')==row['decoder_aux_sha256']
            meta=b.read(path.parent/'decoder_aux.json')
            hosts.append((row,meta,n.read_packed(path)))
        HOSTS[year]=(n.m.pk_for(n.C,n.DATES[selected]),n.PACK[selected],hosts)


def null_family(arg):
    stage,index=arg
    root=hmac.new(n.ROOTKEY,CFG['null_domain'].format(stage=stage,index=index).encode(),hashlib.sha256).digest()
    rows=[]
    cases={c['id']:c for c in b.read(r.ROOT/CFG['case_source'])['cases']}
    for year,(pk,original,hosts) in HOSTS.items():
        # lcm(64,128,240)=1920: one exact hash per point for all group counts.
        large=h.group_ids(pk,n.m.yearkey(root,year),1920)
        for row,meta,marked in hosts:
            case=cases[row['case']];payload=bytes.fromhex(case['payload_hex'])
            for label,x in [('Original',original),('marked',marked)]:
                dec=decoding(x,meta,large%meta['ng'])
                expected=np.tile(np.unpackbits(np.frombuffer(payload,np.uint8)),meta['ng']//64) if meta['ng']!=240 else None
                exact=bool(np.array_equal(dec['native_bits'],expected)) if expected is not None else dec['payload_hex']==case['payload_hex']
                rows.append(dict(stage=stage,family=index,year=year,case=case['id'],method=row['method'],host=label,
                    crc_pass=bool(dec['crc_pass']),score=dec['score'],all_groups_have_votes=dec['all_groups_have_votes'],
                    exact_registered_message=exact,coded_bits=meta['ng']))
    return rows


def collect(stage,count):
    rows=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init_nulls) as pool:
        for i,rr in enumerate(pool.map(null_family,[(stage,i) for i in range(count)])):
            rows.extend(rr)
            if (i+1)%10==0:print(stage,'HGW wrong-key families',i+1,'/',count,flush=True)
    b.savecsv(OUT/f'{stage}_nulls.csv',rows)
    return rows


def detect():
    cfg=b.read(REG)
    if (OUT/'detection.json').exists() or (OUT/'threshold.json').exists():
        raise RuntimeError('Detection already started; preserve results')
    assert b.sha(OUT/'hgw_results.csv')==b.read(OUT/'generation.json')['results_sha256']
    cal=collect('calibration',cfg['calibration_families'])
    originals=[b.read((r.ROOT/v['host_path']).parent/'original_detection.json') for v in b.rows(OUT/'hgw_results.csv') if int(v['coded_bits'])==240]
    floor=max([v['score'] for v in cal if v['coded_bits']==240]+[v['score'] for v in originals])+1e-12
    b.dump(OUT/'threshold.json',dict(threshold=floor,rule=cfg['hgw240_threshold_rule'],calibration_sha256=b.sha(OUT/'calibration_nulls.csv')))
    validation=collect('validation',cfg['validation_families'])
    positives=[]
    for row in b.rows(OUT/'hgw_results.csv'):
        for label,file in [('Original','original_detection.json'),('marked','detection.json')]:
            dec=b.read((r.ROOT/row['host_path']).parent/file)
            case=next(c for c in b.read(r.ROOT/cfg['case_source'])['cases'] if c['id']==row['case'])
            count=int(row['coded_bits'])
            unknown=bool(dec['crc_pass'] and dec['all_groups_have_votes'] and dec['score']>=floor) if count==240 else None
            exact=(dec['payload_hex']==case['payload_hex'])
            if count!=240:
                expected=np.tile(np.unpackbits(np.frombuffer(bytes.fromhex(case['payload_hex']),np.uint8)),count//64)
                exact=bool(np.array_equal(dec['native_bits'],expected))
            positives.append(dict(year=int(row['year']),case=row['case'],method=row['method'],host=label,
                 payload_recovered=dec['payload_hex']==case['payload_hex'],unknown_message_accept=unknown,
                 ownership_accept=bool(exact and (unknown if count==240 else True)),score=dec['score']))
    b.savecsv(OUT/'positive_detection.csv',positives)
    for row in validation:
        row['unknown_message_accept']=bool(row['crc_pass'] and row['all_groups_have_votes'] and row['score']>=floor) if row['coded_bits']==240 else None
        row['ownership_accept']=bool(row['exact_registered_message'] and (row['unknown_message_accept'] if row['coded_bits']==240 else True))
    b.savecsv(OUT/'validation_decisions.csv',validation)
    families=cfg['validation_families']
    unknown=sum(any(v['unknown_message_accept'] for v in validation if v['family']==i) for i in range(families))
    ownership=sum(any(v['ownership_accept'] for v in validation if v['family']==i) for i in range(families))
    b.dump(OUT/'detection.json',dict(status='COMPLETE',families=families,unknown_message_false_families=unknown,
        ownership_false_families=ownership,unknown_message_upper95=b.cp_upper(unknown,families),
        ownership_upper95=b.cp_upper(ownership,families),threshold=floor,rows=len(validation),
        correct_key_Original_false_accepts=sum(v['ownership_accept'] or bool(v['unknown_message_accept']) for v in positives if v['host']=='Original'),
        candidates_sha256=b.sha(OUT/'hgw_results.csv'),scope=cfg['null_family_unit']))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','detect'])
    args=parser.parse_args();generate() if args.stage=='generate' else detect()
