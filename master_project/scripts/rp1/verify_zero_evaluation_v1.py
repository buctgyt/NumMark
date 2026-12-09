"""Replay zero-watermark certificates, challenges and frozen credential trials."""
import sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import zero_evaluation_v1 as run
r=run.prior;z=run.zero

def main():
    protocol=r.read(run.CFG/'protocol.json')
    for p,h in protocol['hashes'].items():assert r.sha(ROOT/p)==h
    cases=r.read(run.OUT/'cases.json');nulls=r.read(run.OUT/'wrong_key_trials.json')
    count=0;timings=[]
    for source in sorted(set(x['source'] for x in cases)):
        folder=(ROOT/source).parent;record=r.read(ROOT/source)
        with np.load(folder/'inputs.npz',allow_pickle=False) as a:x,ids,other=a['values'],a['row_ids'],a['other']
        key=bytes.fromhex(record['key_hex']);cert=r.read(folder/'certificate.json');expected=r.read(folder/'registry_entry.json')['expected_certificate_hash']
        initial=x.copy();t=time.monotonic()
        rebuilt=z.register(record['method'],x,ids,key,cert['owner'],cert['registered_utc'])
        registration_seconds=time.monotonic()-t;assert rebuilt==cert
        q=r.old.training(record['dataset'])[0].quantum
        saved={row['case']:row for row in cases if row['source']==source}
        for label,data,rowids,evidence in run.cases(x,ids,key,other,q,cert):
            fresh=z.verify(data,rowids,key,evidence,expected)
            assert all(saved[label][k]==v for k,v in fresh.items())
            assert saved[label]['expected_accept']==run.CASES[label][1]
            changed=z.content_hash(data,rowids)!=z.content_hash(x,ids) or data.shape!=x.shape
            effective=changed if run.CASES[label][0] in ('content_tamper','precision_processing','feature_collision','structural_tamper') else True
            assert saved[label]['applicable']==effective
            assert saved[label]['passed']==(fresh['accepted']==run.CASES[label][1] if effective else None)
            count+=1
        for row in nulls:
            if row['source']!=source:continue
            badkey=r.seed('zero-v1-wrong-key',row['dataset'],row['phase'],row['repeat'],row['family'])
            assert z.verify(x,ids,badkey,cert,expected)['accepted']==row['accepted']
        np.testing.assert_array_equal(x,initial)
        timings.append(dict(source=source,method=record['method'],registration_replay_seconds=registration_seconds,
            certificate_bytes=(folder/'certificate.json').stat().st_size,
            registry_entry_bytes=(folder/'registry_entry.json').stat().st_size,
            scope='registration replay only; existing registration unchanged; excludes shared input/schema/infrastructure'))
    r.write(run.OUT/'cost_replay.json',timings)
    result=dict(status='verified_by_local_replay',certificates_rebuilt=len(timings),case_decisions_recomputed=count,
        wrong_key_decisions_recomputed=len(nulls),new_independent_registrations=0,
        zero_array_mutation_verified=True,source_hashes_verified=True,
        limits='shared implementation replay; no external certification or independent holdout')
    r.write(run.OUT/'verification.json',result);print(result)

if __name__=='__main__':main()
