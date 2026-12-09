#!/usr/bin/env python3
"""Verify saved v2 artifacts and cross-check decoder wrappers via public APIs."""
import argparse
import json
from pathlib import Path
import numpy as np
import run_targeted_validation_v2 as v


def main():
    ap=argparse.ArgumentParser();ap.add_argument('output');a=ap.parse_args();out=Path(a.output).resolve()
    if (out/'validation.json').exists():raise FileExistsError('Preserve validation record')
    run=v.Run(out,'cuda:1');run.verify();checks=[]
    plans=v.read(out/'daily_controls/selection_before_scoring.json')['plans']
    for r in plans:
        data=np.load(out/'daily_controls'/f"{r['pair']}_{r['arm']}.npz")
        delta=data['candidate_C']-data['original_C'];ids=np.flatnonzero(delta)
        assert len(ids)==1 and ids[0]==r['time']
        assert np.sign(delta[ids[0]])==r['tick']
        dhw=data['candidate_DHW']-data['original_DHW'];affected=np.flatnonzero(np.isfinite(dhw)&(abs(dhw)>1e-10))
        assert not len(affected) or (affected.min()>=r['time'] and affected.max()<=r['time']+83)
    checks.append(dict(check='single_point_and_forward_DHW_support',arms=len(plans),PASS=True))
    rp=v.read(out/'reconstruction/selection_before_scoring.json')['plans']
    for r in rp:
        data=np.load(out/'reconstruction'/f"{r['pair']}.npz")
        left={k:data['observed_'+k] for k in ['time','cell','ticks']};right={k:data['hidden_'+k] for k in ['time','cell','ticks']}
        v.validate_pair(left,right)
        assert len(left['ticks'])==r['modified_values']
        assert int(np.sum(left['ticks'].astype(np.int64)**2))==r['integer_squared_sum']
    checks.append(dict(check='paired_signed_perturbation_multisets',pairs=len(rp),PASS=True))
    dates,packed,x,coords,scale,mean,threshold,mmm,err=v.load_daily();annual=dates.astype('datetime64[Y]').astype(int)+1970==2021
    dd=dates[annual];orig=packed[annual];metrics=v.rows(out/'repetitions/metrics.csv');assert len(metrics)==90
    expected=v.read(out/'repetitions/plan_before_scoring.json')['replicates']
    assert len({r['key_sha256'] for r in expected})==30 and len({r['payload_hex'] for r in expected})==30
    for r in metrics:
        sub=out/'repetitions'/r['point']/f"r{int(r['repeat']):03d}"
        meta=v.read(sub/'metadata.json');assert v.sha(sub/'host.nc')==meta['host_sha256']
        q,s=v.core.read_host(sub/'host.nc',dd,coords['indices']);assert s==scale
        delta=q.astype(np.int64)-orig.astype(np.int64);changed=delta!=0;e=err[annual]
        violations=int(np.sum(changed&((e<=0)|(abs(delta)>=e))))
        assert violations==int(r['err_violations']) and int(changed.sum())==int(r['changed_values'])
        assert meta['payload_hex']==expected[int(r['repeat'])]['payload_hex']
    checks.append(dict(check='saved_hosts_constraints_keys_messages',hosts=len(metrics),new_key_groups=30,paired_messages=30,PASS=True))
    # Separate API path: HGW extract() and QIM detect(), not the fast wrapper.
    root=v.water.read_hex_root(v.ROOT/'keys/watermark_v1.key');interfaces=[]
    for p in run.cfg['representatives']:
        for i in [0,29]:
            sub=out/'repetitions'/p['id']/f'r{i:03d}';meta=v.read(sub/'metadata.json');q,_=v.core.read_host(sub/'host.nc',dd,coords['indices'])
            key=run.hostkey(v.derive(root,f'embed/{i:03d}'),p);payload=bytes.fromhex(meta['payload_hex']);matrix=np.ascontiguousarray(q.T)
            saved=next(r for r in v.read(sub/'detection.json') if r['stage']=='correct_key' and r['host']=='marked')
            if p['method']=='HGW-OISST-adapted':
                decoded=v.remaining.hgw.extract(matrix.ravel(),v.remaining.pk_for(coords,dd),meta['side'],key)
                accepted=v.remaining.hgw.verify(decoded,payload*2)['accepted'];assert accepted==saved['message_exact']
            elif p['method']=='QIM':
                decoded=v.water.ScalarMethod('QIM').detect(matrix.astype(float)*scale,key,p)
                scored=v.score_decoded(p['method'],decoded,payload,p['detection_threshold']);assert scored['accepted']==saved['accepted']
                assert scored['coded_BER']==saved['coded_BER']
            else:
                start=int((dd[0]-np.datetime64('1982-01-01'))/np.timedelta64(1,'D'));cfg=v.water.akcfg(p,coords,start)
                decoded=v.water.AK().detect(matrix,key,cfg);assert decoded['score_z']==saved['score']
            interfaces.append(dict(point=p['id'],repeat=i,PASS=True))
    checks.append(dict(check='public_detector_API_crosscheck',cases=interfaces,independent_algorithm_reimplementation=False))
    # Check supplemental figures and conditional tables if present.
    fm=out/'figures/manifest.json'
    if fm.exists():
        manifest=v.read(fm)
        for path,h in manifest['source_sha256'].items():assert v.sha(path)==h
        for name,h in manifest['output_sha256'].items():assert v.sha(out/'figures'/name)==h
        checks.append(dict(check='figure_sources_and_outputs',outputs=len(manifest['output_sha256']),PASS=True))
    v.dump(out/'validation.json',dict(status='PASS',completed_utc=v.utc(),checks=checks,verification_script_sha256=v.sha(__file__),scope='hash verification, saved-artifact invariants, public-API crosscheck; not independent host validation or complete numerical replay'))
    print('PASS saved artifact invariants and public detector APIs; validation.json written')


if __name__=='__main__':main()
