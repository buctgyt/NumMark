"""Dedicated numerical zero-watermark protocol; reuses immutable registrations.
New challenges on exposed data are diagnostic, not a new independent holdout.
"""
from pathlib import Path
import argparse, csv, io, json, sys, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_adaptation_v8 as prior
from watermark.benchmark import zero_numeric_v8 as zero
from watermark.benchmark.detection_protocol import upper_binomial
OUT=ROOT/'results/rp1_zero_evaluation_v1'
CFG=ROOT/'configs/rp1/zero_evaluation_v1'
CASES={
 'self':('equivalent',True), 'row_reorder':('equivalent',True),
 'lossless_serialization':('equivalent',True),
 'single_cell_1q':('content_tamper',False), 'round_1q':('precision_processing',False),
 'float32':('precision_processing',False), 'delete_row':('structural_tamper',False),
 'insert_row':('structural_tamper',False), 'column_reverse':('structural_tamper',False),
 'other_data_same_ids':('false_accept',False), 'rename_ids':('identity_tamper',False),
 'transpose_whitebox':('feature_collision',False),
 'certificate_owner_tamper':('certificate_tamper',False),
 'certificate_rehashed_tamper':('registry_binding',False)}

def prepare():
    prior.check_frozen()
    paths=[Path(__file__),Path(zero.__file__),ROOT/'docs/RP1_Zero_Watermark_Protocol_v1.md']
    paths += sorted((prior.OUT/'zero').glob('*/*/*/*/*'))
    hashes={str(p.relative_to(ROOT)):prior.sha(p) for p in paths if p.is_file()}
    obj=dict(version='zero-evaluation-v1',source='Camara2014-adapted v8',
      source_url='https://onlinelibrary.wiley.com/doi/10.1155/2014/697165',
      methods=['Camara2014-adapted'],references=['CanonicalHash'],
      purpose='fragile_integrity', cases=CASES, wrong_key_families=59,
      decision='exact certificate match; no learned threshold',
      robust_track=dict(status='protocol_ready_no_eligible_implementation',threshold='development selects params; calibration freezes per-transform acceptance threshold; disjoint validation'),
      unchanged_transform='not an effective tamper trial; keep denominator separate',
      exposure='existing v8 calibration/validation registrations; new challenges are posthoc diagnostics, not independent validation',
      hashes=hashes)
    p=CFG/'protocol.json'
    if p.exists(): assert prior.read(p)==prior.clean(obj)
    else: prior.write(p,obj)
    return obj

def cases(x,ids,key,other,q,cert):
    altered=x.copy();altered[0,0]+=q[0]
    buf=io.BytesIO();np.save(buf,x,allow_pickle=False);buf.seek(0)
    forged=dict(cert,owner='forged-owner')
    rehashed=dict(forged);rehashed['certificate_sha256']=zero.hash_json({k:v for k,v in rehashed.items() if k!='certificate_sha256'})
    return [
      ('self',x,ids,cert),('row_reorder',x[::-1],ids[::-1],cert),
      ('lossless_serialization',np.load(buf,allow_pickle=False),ids,cert),
      ('single_cell_1q',altered,ids,cert),('round_1q',np.round(x/q)*q,ids,cert),
      ('float32',x.astype(np.float32).astype(float),ids,cert),
      ('delete_row',x[:-1],ids[:-1],cert),
      ('insert_row',np.vstack([x,x[:1]]),np.concatenate([ids, ['inserted-unique-row']]),cert),
      ('column_reverse',x[:,::-1],ids,cert),('other_data_same_ids',other,ids,cert),
      ('rename_ids',x,np.array(['changed-'+str(i) for i in ids]),cert),
      ('transpose_whitebox',zero.transpose_collision(x,ids,key),ids,cert),
      ('certificate_owner_tamper',x,ids,forged),('certificate_rehashed_tamper',x,ids,rehashed)]

def execute():
    protocol=prepare(); rows=[]; nulls=[]; timing=[]; checked=0
    for p in sorted((prior.OUT/'zero').glob('*/*/*/*/record.json')):
        r=prior.read(p);folder=p.parent
        for rel,h in r['artifacts'].items(): assert prior.sha(folder/rel)==h
        with np.load(folder/'inputs.npz',allow_pickle=False) as z:
            x,ids,other=z['values'],z['row_ids'],z['other']
        original=x.copy();key=bytes.fromhex(r['key_hex'])
        cert=prior.read(folder/'certificate.json');expected=prior.read(folder/'registry_entry.json')['expected_certificate_hash']
        q=prior.old.training(r['dataset'])[0].quantum
        common=dict(dataset=r['dataset'],method=r['method'],phase=r['phase'],repeat=r['repeat'],source=str(p.relative_to(ROOT)))
        for label,data,rowids,evidence in cases(x,ids,key,other,q,cert):
            category,accept_expected=CASES[label]
            # Canonical value hash permits row reorder; IDs/shape are evaluated separately.
            changed=zero.content_hash(data,rowids)!=zero.content_hash(x,ids) or data.shape!=x.shape
            effective=True
            if category in ('content_tamper','precision_processing','feature_collision','structural_tamper'):
                effective=changed
            t=time.monotonic();result=zero.verify(data,rowids,key,evidence,expected);seconds=time.monotonic()-t
            rows.append(dict(**common,case=label,category=category,expected_accept=accept_expected,
              applicable=effective,content_changed=changed,passed=(result['accepted']==accept_expected) if effective else None,
              seconds=seconds,**result))
        if r['method']=='Camara2014-adapted':
            n=59;false=0
            for k in range(n):
                badkey=prior.seed('zero-v1-wrong-key',r['dataset'],r['phase'],r['repeat'],k)
                accepted=zero.verify(x,ids,badkey,cert,expected)['accepted'];false+=accepted
                nulls.append(dict(**common,family=k,accepted=accepted))
            timing.append(dict(**common,wrong_keys=n,false_accepts=false,conditional_upper95=upper_binomial(false,n)))
        else:
            timing.append(dict(**common,wrong_keys=0,false_accepts=None,conditional_upper95=None,reason='keyless exact-hash reference; wrong-key testing not applicable'))
        np.testing.assert_array_equal(x,original);checked+=1
    prior.write(OUT/'cases.json',rows);prior.write(OUT/'wrong_key_trials.json',nulls)
    prior.write(OUT/'registration_results.json',timing)
    with (OUT/'cases.csv').open('w') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary=dict(registrations_reused=checked,new_registrations=0,case_evaluations=len(rows),
       validation_cases=sum(r['phase']=='validation' for r in rows),wrong_key_trials=len(nulls),
       zero_input_mutation_verified=True,robust_methods_executed=0,protocol_sha256=prior.sha(CFG/'protocol.json'),
       interpretation='Additional diagnostic scenarios on existing data; no new independent data or universal FPR claim')
    prior.write(OUT/'summary.json',summary);print(summary)

if __name__=='__main__': execute()
