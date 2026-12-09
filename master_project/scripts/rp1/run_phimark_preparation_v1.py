"""One synthetic validation; default only verifies saved files/configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/rp1')]
from src.watermark.benchmark import phimark_source_v1 as phi
from benchmark_contract_v1 import score_information_bits

CONFIG=ROOT/'configs/rp1/phimark_preparation_v1.json'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def inputs():
    paths=[CONFIG,Path(__file__),ROOT/'src/watermark/benchmark/phimark_source_v1.py',
           ROOT/'scripts/rp1/k1_phimark_adapter_v1.py',ROOT/'scripts/rp1/phimark/SourceBridge.java',
           ROOT/'scripts/rp1/benchmark_contract_v1.py']
    paths += [p for p in phi.VENDOR.rglob('*') if p.is_file()]
    paths += [p for p in phi.CLASSES.rglob('*.class')]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def check(config):
    assert config['repeats']==1 and config['extra_ecc_crc'] is False
    assert config['source_commit']==phi.SOURCE_COMMIT and config['information_bits']==32
    assert config['k1_prepared_profile']['dataset_execution_enabled'] is False
    output=ROOT/config['output']
    protected=json.loads((output/'protected_inputs.json').read_text())
    for path,sha in protected.items():
        if digest(ROOT/path)!=sha:raise ValueError('Historical input changed: '+path)
    native=ROOT/'reports/rp1_zero_watermark_screening_20261115/evidence/phimark/src/main/java/PhiMark'
    for name in ('Data.java','Util.java','watermark.java','genetics.java'):
        assert digest(native/name)==digest(phi.VENDOR/'PhiMark'/name),name
    for name,row in json.loads((phi.VENDOR/'dependencies.json').read_text()).items():
        assert digest(phi.VENDOR/'lib'/name)==row['sha256'],name
    if (output/'synthetic/started.json').exists():
        for path,sha in json.loads((output/'synthetic/started.json').read_text())['inputs'].items():
            assert digest(ROOT/path)==sha,path
    if (output/'synthetic/artifacts.json').exists():
        for path,sha in json.loads((output/'synthetic/artifacts.json').read_text()).items():
            assert digest(output/'synthetic'/path)==sha,path
    return dict(protected_historical_files=len(protected),source_files_identical=4,dependencies_verified=4,
                synthetic_completed=(output/'synthetic/result.json').exists(),dataset_experiments=0)


def run(config):
    output=ROOT/config['output'];folder=output/'synthetic';folder.mkdir(exist_ok=True)
    # Cross-process exclusive claim, written before parameter search or registration.
    with (folder/'started.json').open('x') as f:
        json.dump(dict(started_utc=datetime.now(timezone.utc).isoformat(),inputs=inputs(),
                       condition='one synthetic fixture; no benchmark dataset',repeats=1),f,indent=2)
    start=time.perf_counter();cfg=config['synthetic']
    i=np.arange(cfg['rows'],dtype=np.float64)
    x=np.column_stack([i/8-128,((i*13)%1536)/4-100])
    columns=cfg['columns'];payload=bytes.fromhex(cfg['message_hex'])
    message=np.unpackbits(np.frombuffer(payload,np.uint8));key1,key2=cfg['key1'],cfg['key2']
    np.savetxt(folder/'carrier.csv',x,delimiter=',',fmt='%.17g')
    save(folder/'scorer_reference.json',dict(message_hex=payload.hex(),information_bits=32))
    save(folder/'private_credentials.json',dict(key1=key1,key2=key2))
    parameters,search=phi.select_parameters(x,columns,32,cfg['ga_seed'])
    save(folder/'parameter_search.json',dict(parameters=parameters,columns=search))
    if not parameters:raise RuntimeError('No eligible attribute; record kept; do not retry')
    side,diag=phi.register(x,columns,key1,key2,message,parameters)
    save(folder/'receiver_certificate.json',side);save(folder/'registration_diagnostics.json',diag)
    received=np.loadtxt(folder/'carrier.csv',delimiter=',',dtype=np.float64)
    saved_side=json.loads((folder/'receiver_certificate.json').read_text())
    native=phi.extract(received,columns,key1,key2,saved_side)
    save(folder/'native_extraction.json',native)
    # Independent native Java source cross-check, with the selected parameters
    # fixed. This is an implementation comparison, not another GA/BER trial.
    selected=[p['column'] for p in parameters]
    strings=phi.canonical_table(received,columns)
    common=dict(columns=[strings[columns.index(c)] for c in selected],
                parameters=[[p['m'],p['e']] for p in parameters],key1=key1,key2=key2)
    java_registration=phi.java_bridge(dict(common,operation='register',message=''.join(map(str,message))))
    codes=[''.join(map(str,np.unpackbits(np.frombuffer(bytes.fromhex(c),np.uint8))))
           for a in saved_side['attributes'] for c in a['codes_hex']]
    java_extraction=phi.java_bridge(dict(common,operation='extract',codes=codes,length=32))
    checks=dict(csv_roundtrip_exact=np.array_equal(x,received),carrier_values_unchanged=x.tobytes()==received.tobytes(),
                verification_codes_match_java=codes==java_registration['codes'],
                bits_match_java=''.join(map(str,native['bits']))==java_extraction['bits'],
                partition_counts_match_java=[d['partition_counts'] for d in diag['attributes']]==[[len(g) for g in gs] for gs in java_registration['groups']],
                no_truth_key_or_original_values_in_certificate=set(saved_side)=={'method','source_commit','encoding','information_bits','attributes'})
    score=score_information_bits(native['bits'],payload)
    result=dict(condition='synthetic 2048x2, 32 information bits, single registration',checks=checks,
                score=score,parameters=parameters,ga_columns=search,net_code_bytes=diag['net_code_bytes'],
                certificate_file_bytes=(folder/'receiver_certificate.json').stat().st_size,
                credentials_file_bytes=(folder/'private_credentials.json').stat().st_size,
                empty_partitions=sum(d['empty_partitions'] for d in diag['attributes']),
                classification_fits=0,dataset_experiments=0,seconds=time.perf_counter()-start)
    save(folder/'result.json',result)
    save(folder/'artifacts.json',{p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name!='artifacts.json'})
    if not all(checks.values()):raise AssertionError('Native implementation comparison failed; preserve result')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-synthetic',action='store_true')
    args=parser.parse_args();cfg=json.loads(CONFIG.read_text());print(json.dumps(check(cfg),ensure_ascii=False))
    if args.run_synthetic:run(cfg)
