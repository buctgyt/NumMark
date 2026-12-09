"""Single registered native-mechanism validation. Defaults to read-only validate."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.watermark.benchmark import scpw_paper_v1 as scpw
from src.watermark.benchmark import gadew_paper_v1 as gadew
from src.watermark.benchmark import paper_side_transport_v1 as transport
CONFIG = ROOT/'configs/rp1/scpw_gadew_paper_reproduction_v1.json'
SOURCES = [CONFIG, Path(__file__), *[ROOT/'src/watermark/benchmark'/name for name in
           ['scpw_paper_v1.py', 'gadew_paper_v1.py', 'paper_ga_v1.py', 'paper_side_transport_v1.py']]]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def score(found, truth):
    found, truth = np.asarray(found), np.asarray(truth)
    if found.shape != truth.shape or not len(truth) or not np.isin(found, [-1,0,1]).all():
        raise ValueError('unaligned native information bits')
    errors = int(np.sum(found != truth))
    return dict(errors=errors, information_bits=len(truth), ber=errors/len(truth),
                erasures_counted_as_errors=int(np.sum(found == -1)))


def limits(original, marked, cfg):
    delta = marked - original
    sd = original.std(axis=0)
    nrmse = float(np.sqrt(np.mean((delta[:,sd>0]/sd[sd>0])**2)))
    maximum = float(abs(delta).max())
    return dict(max_cell_delta=maximum, nrmse_synthetic_original_sd=nrmse,
                passed=maximum <= cfg['max_cell_delta'] and nrmse <= cfg['nrmse_trainless_synthetic_sd_max'])


def run():
    config = json.loads(CONFIG.read_text())
    output = ROOT/config['output']
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents retries and accidental overwrite of completed data.
    with (output/'started.json').open('x') as handle:
        json.dump(dict(started_at=time.time(), config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest()), handle)
    manifest = dict(input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
                    numpy=np.__version__, python=sys.version)
    save(output/'run_manifest.json', manifest)
    rng = np.random.default_rng(config['data_seed'])
    results = {}
    try:
        folder = output/'SCPW';folder.mkdir()
        data = np.column_stack([np.round(rng.uniform(60,70,96),4), np.round(rng.uniform(40,60,96),4)])
        pks = np.arange(1,len(data)+1)
        message = np.unpackbits(np.frombuffer(hashlib.sha256(b'SCPW-paper-core-v1/message').digest()[:2], np.uint8))
        np.savetxt(folder/'original.csv', data, delimiter=',', fmt='%.17g')
        save(folder/'owner_reference.json', dict(primary_keys=pks.tolist(), message=message.tolist()))
        start = time.perf_counter()
        marked, side, diag = scpw.embed(data[:,0],data[:,1],pks,message,scpw.Config(**config['SCPW']['config']))
        proposed = data.copy();proposed[:,0] = marked
        np.savetxt(folder/'watermarked.csv', proposed, delimiter=',', fmt='%.17g')
        save(folder/'side.json', side);save(folder/'embedding_diagnostic.json', diag)
        received = np.loadtxt(folder/'watermarked.csv', delimiter=',')
        if not np.array_equal(received, proposed):raise AssertionError('SCPW CSV round trip')
        native = scpw.extract(received[:,0], pks, json.loads((folder/'side.json').read_text()))
        save(folder/'native_extraction.json', native)
        checks = limits(data, received, config['SCPW']['validation_limits'])
        checks['y_unchanged'] = bool(np.array_equal(received[:,1],data[:,1]))
        checks['x_domain_passed'] = bool(np.all((received[:,0]>=0)&(received[:,0]<=100)))
        result = dict(score=score(native['bits'], message), limits=checks, embedding_complete=diag['complete'],
                      seconds=time.perf_counter()-start, ga_best_rgn=-diag['ga']['best_objective'],
                      failed_tuples=len(diag['failed_primary_keys']), modified_tuples=diag['changed_tuples'],
                      ga_population=80, ga_generations=200, classification_fits=0,
                      binary_completion=config['SCPW']['numeric_completion'])
        save(folder/'result.json', result);results['SCPW']=result
        print(json.dumps({'SCPW':result}, ensure_ascii=False), flush=True)
        folder = output/'GADEW';folder.mkdir()
        data = rng.integers(100,121,(64,6),dtype=np.int64)
        pks = np.arange(1,len(data)+1);names = ['A','B','C','D','E','F']
        key = hashlib.sha256(b'GADEW-paper-core-v1/key').digest()
        np.savetxt(folder/'original.csv',data,delimiter=',',fmt='%d')
        start = time.perf_counter()
        marked, side, diag = gadew.embed(data,pks,names,{c:config['GADEW']['attribute_bounds'] for c in names},key,gadew.Config(**config['GADEW']['config']))
        save(folder/'side.json',side);save(folder/'embedding_diagnostic.json',diag)
        np.savetxt(folder/'watermarked.csv',marked,delimiter=',',fmt='%d')
        private, public = folder/'synthetic_rsa_private.pem', folder/'synthetic_rsa_public.pem'
        # Synthetic validation key only; independent from the fixed message key.
        with private.open('x'):pass
        private.chmod(0o600)
        subprocess.run(['openssl','genpkey','-algorithm','RSA','-pkeyopt','rsa_keygen_bits:2048','-out',str(private)],check=True,capture_output=True)
        subprocess.run(['openssl','pkey','-in',str(private),'-pubout','-out',str(public)],check=True,capture_output=True)
        protected = transport.protect(side,public)
        (folder/'side.huffman.rsa').write_bytes(protected)
        decoded_side = transport.unprotect((folder/'side.huffman.rsa').read_bytes(),private)
        if decoded_side != side:raise AssertionError('GADEW Huffman/RSA round trip')
        received = np.loadtxt(folder/'watermarked.csv',delimiter=',',dtype=np.int64)
        if not np.array_equal(received,marked):raise AssertionError('GADEW CSV round trip')
        native = gadew.extract(received,pks,names,decoded_side)
        restored = native.pop('restored')
        np.savetxt(folder/'restored.csv',restored,delimiter=',',fmt='%d')
        save(folder/'native_extraction.json',native)
        truth = gadew.expected_bits(side['primary_keys'],key)
        save(folder/'owner_reference.json',dict(primary_keys=side['primary_keys'],message=truth.tolist()))
        result = dict(score=score(native['bits'],truth),limits=limits(data,received,config['GADEW']['validation_limits']),
                      restored_exactly=bool(np.array_equal(restored,data)), inserted_tuples=sum(diag['inserted']),
                      selected_tuples=len(truth), seconds=time.perf_counter()-start, ga_best_TC=diag['TC'],
                      ga_population=10,ga_generations=10,huffman_rsa_roundtrip=True,classification_fits=0)
        save(folder/'result.json',result);results['GADEW']=result
        print(json.dumps({'GADEW':result},ensure_ascii=False),flush=True)
        save(output/'summary.json',results)
        save(output/'artifact_sha256.json',{str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in sorted(output.rglob('*')) if p.is_file()})
    except Exception:
        save(output/'process_failure.json',dict(traceback=traceback.format_exc()))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:run()
    else:
        config=json.loads(CONFIG.read_text())
        scpw.Config(**config['SCPW']['config']);gadew.Config(**config['GADEW']['config'])
        print(json.dumps(dict(status='configuration_valid',dataset_experiments=False,output=config['output']),ensure_ascii=False))
