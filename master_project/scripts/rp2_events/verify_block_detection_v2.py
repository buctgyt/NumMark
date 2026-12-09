"""Check V2 decisions/statistics and disjoint key derivation domains."""
import hashlib
import hmac
import numpy as np
import block_detection_v2 as d


def run():
    v,b,r,out=d.v,d.b,d.r,d.OUT
    if (out/'verification.json').exists():raise RuntimeError('Verification exists')
    cfg=b.read(d.REG);v1=b.read(v.REG);v.n.setup()
    for path,digest in b.read(out/'start.json')['hashes'].items():assert b.sha(r.ROOT/path)==digest
    for path,digest in b.read(out/'completion.json')['hashes'].items():assert b.sha(out/path)==digest
    # Compare actual HMAC-derived material internally, never export root keys.
    sets=[]
    for spec in [v1,cfg]:
        for stage in ['calibration','validation']:
            keys={hmac.new(v.n.ROOTKEY,spec['null_domain'].format(stage=stage,index=i).encode(),hashlib.sha256).digest()
                  for i in range(spec[stage+'_families'])}
            assert len(keys)==spec[stage+'_families'];sets.append(keys)
    for i,left in enumerate(sets):
        for right in sets[i+1:]:assert left.isdisjoint(right)
    floors=b.read(out/'thresholds.json')['thresholds'];cal=b.read(out/'calibration_families.json')
    raw=b.rows(v.OUT/'positive_raw.csv');positive=b.rows(out/'positive_detection.csv')
    assert len(raw)==len(positive)
    for method,floor in floors.items():
        evidence=[float(z['maxima'][method]) for z in cal if z['maxima'][method]>=0]
        evidence += [float(z['agreement']) for z in raw if z['method']==method and z['host']=='Original' and z['crc']=='True' and z['eligible']=='True']
        assert floor==max(cfg['minimum_agreement'],max(evidence)+1e-12 if evidence else 0.)
    for before,after in zip(raw,positive):
        assert all(before[k]==after[k] for k in before)
        good=before['crc']=='True' and before['eligible']=='True' and float(before['agreement'])>=floors[before['method']]
        assert after['detector_accept']==str(good)
        assert after['recovered_and_accepted']==str(good and before['payload_recovered']=='True')
    validation=b.read(out/'validation_families.json');det=b.read(out/'detection.json');false=[];joint=0
    for family in validation:
        active=False
        for method in floors:
            ee=[z['agreement'] for z in family['CRC_eligible'] if z['method']==method]
            assert family['maxima'][method]==(max(ee) if ee else -1.)
            active|=family['maxima'][method]>=floors[method]
        joint+=active;false.extend(z for z in family['CRC_eligible'] if z['agreement']>=floors[z['method']])
    assert false==b.read(out/'false_accepts.json')
    assert joint==det['joint_false_families'] and det['joint_upper95']==b.cp_upper(joint,len(validation))
    for z in det['summary']:
        k=sum(family['maxima'][z['method']]>=floors[z['method']] for family in validation)
        assert z['false_families']==k and z['upper95']==b.cp_upper(k,len(validation))
    # Check the claimed exact full-codeword lower bound on successful parity blocks.
    bounds=b.rows(v.OUT/'parity_block_bounds.csv');complete=[z for z in bounds if z['full_codeword_recovered']=='True']
    assert all(z['actual_changes']==z['fixed_full_codeword_unconstrained_lower_bound'] for z in complete)
    b.dump(out/'verification.json',dict(status='PASS',candidate_hosts_unchanged=True,
        all_four_calibration_validation_key_sets_disjoint=True,query_decisions_checked=len(positive),
        validation_families_checked=len(validation),complete_parity_blocks_at_fixed_codeword_lower_bound=len(complete),
        all_false_accept_counts_recomputed=True,source_hashes_unchanged=True,
        detection_sha256=b.sha(out/'detection.json'),completion_sha256=b.sha(out/'completion.json'),
        verifier_sha256=b.sha(r.Path(__file__))))
    print('V2 verification PASS',len(positive),'decisions',len(validation),'families',flush=True)


if __name__=='__main__':run()
