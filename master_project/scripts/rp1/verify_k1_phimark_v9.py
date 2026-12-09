"""Read-only artifact verification using pinned Java native extraction.

Does not register a watermark, search parameters, fit a model or predict.
"""
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/rp1')]
from src.watermark.benchmark import phimark_source_v1 as phi
from benchmark_contract_v1 import score_information_bits, verify_files
from k1_phimark_adapter_v1 import keys
from k1_data_adapter import sha, write_json

read=lambda p:json.loads(Path(p).read_text())


def verify():
    c=read(ROOT/'configs/rp1/k1_phimark_v9.json');out=ROOT/c['output'];m=read(out/'run_manifest.json');verify_files(m)
    checks=[];rows=[]
    def check(name,condition):
        checks.append(name)
        if not condition:raise AssertionError(name)
    for p,h in read(out/'historical_protected.json').items():check('historical:'+p,sha(ROOT/p)==h)
    for identity in m['conditions']:
        dest=out/identity;r=read(dest/'result.json');d,s=r['dataset'],r['stage'];spec=c['datasets'][d]
        for p,h in read(dest/'artifacts.json').items():check(identity+'/'+p,sha(dest/p)==h)
        base=ROOT/c['original_results']/d;task=read(ROOT/spec['config'])
        host=base/'data'/('test.npz' if s=='S1' else 'train.npz');a=dict(np.load(host,allow_pickle=False));b=dict(np.load(dest/'carrier.npz',allow_pickle=False))
        for field in a:check(identity+':array:'+field,np.array_equal(a[field],b[field]))
        check(identity+':carrier byte identity',sha(host)==sha(dest/'carrier.npz'))
        side=read(dest/'receiver_certificate.json');phi.validate_certificate(side)
        indices=spec['mutable_indices'];columns=[task['data']['features'][j] for j in indices];candidate=b['x'][:,indices]
        strings=phi.canonical_table(candidate,columns)
        search=read(dest/'parameter_search.json')
        for j,row in enumerate(search['columns']):
            unique=len(set(strings[j]));objective=abs(unique-row['m']*row['e']*32*math.log(2))
            check(identity+':GA field '+str(j),row['column']==columns[j] and row['distinct_values']==unique)
            check(identity+':GA objective '+str(j),math.isclose(objective,row['objective'],rel_tol=1e-13,abs_tol=1e-12))
            check(identity+':GA bounds '+str(j),1<=row['m']<1000 and 1<=row['e']<100 and row['seed']==20261114+j)
            check(identity+':GA eligibility '+str(j),row['eligible']==(objective<=unique*.025))
        expected=[dict(column=r['column'],m=r['m'],e=r['e']) for r in search['columns'] if r['eligible']]
        check(identity+':selected parameters',expected==search['parameters'])
        check(identity+':side parameter mapping',[{k:p[k] for k in ('column','m','e')} for p in side['attributes']]==expected)
        creds=read(dest/'private_credentials.json');k1,k2=keys(hashlib.sha256(b'K1-utility-20261114/key').digest())
        check(identity+':keys',creds==dict(key1=k1,key2=k2))
        # This request has no original message. It calls the unchanged Java decoder.
        request=dict(operation='extract',columns=[strings[columns.index(p['column'])] for p in side['attributes']],
            parameters=[[p['m'],p['e']] for p in side['attributes']],key1=k1,key2=k2,length=32,
            codes=[''.join(map(str,np.unpackbits(np.frombuffer(bytes.fromhex(code),np.uint8)))) for p in side['attributes'] for code in p['codes_hex']])
        native=phi.java_bridge(request);bits=list(map(int,native['bits']))
        check(identity+':Java independent native bits',bits==read(dest/'native_extraction.json')['bits'])
        truth=hashlib.sha256(b'K1-utility-20261114/message').digest()[:4]
        check(identity+':message fixed',read(dest/'scorer_reference.json')['payload_hex']==truth.hex())
        check(identity+':BER independent score',score_information_bits(bits,truth)==r['recovery'])
        check(identity+':gate',r['utility_gate']['eligible']==(r['recovery']['errors']==0 and all(r['input_checks']['unchanged_arrays'].values())))
        check(identity+':no model execution',r['classification_fits']==r['prediction_calls']==0)
        check(identity+':aux bytes',r['auxiliary']['certificate_bytes']==(dest/'receiver_certificate.json').stat().st_size)
        check(identity+':aux code bits',r['auxiliary']['net_code_bytes']==sum(p['m'] for p in side['attributes'])*4)
        diag=read(dest/'registration_diagnostics.json')
        check(identity+':empty partitions',r['empty_partitions']==sum(sum(n==0 for n in p['partition_counts']) for p in diag['attributes']))
        if r['utility_gate']['eligible']:
            quality={v['family']:v for v in read(base/'raw_quality.json')['results']}
            check(identity+':three baseline references',len(r['utility_references'])==3)
            for ref in r['utility_references']:
                check(identity+':model '+ref['family'],sha(ROOT/ref['model_path'])==ref['model_sha256'])
                check(identity+':metrics '+ref['family'],ref['source_metrics']==quality[ref['family']]['metrics'])
                check(identity+':zero difference '+ref['family'],ref['macro_f1_drop']==ref['accuracy_drop']==ref['prediction_change_fraction']==0)
        else:check(identity+':no utility after nonzero BER',not r['utility_references'])
        rows.append(dict(condition=identity,ber=r['recovery']['ber'],java_bits_match=True,data_unchanged=True,empty_partitions=r['empty_partitions']))
    report=dict(status='PASS',checks=len(checks),condition_count=4,conditions=rows,
                historical_files_unchanged=len(read(out/'historical_protected.json')),native_verifier='pinned unmodified Java decodeWatermark',
                parameter_searches=0,new_registrations=0,classifier_fits=0,prediction_calls=0)
    write_json(out/'independent_verification.json',report);print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':verify()
