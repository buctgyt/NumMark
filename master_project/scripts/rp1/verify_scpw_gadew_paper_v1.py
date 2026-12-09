"""Read-only verification of saved native validation, no embedding or fitting."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.watermark.benchmark import scpw_paper_v1 as scpw
from src.watermark.benchmark import gadew_paper_v1 as gadew
from src.watermark.benchmark import paper_side_transport_v1 as transport
OUT=ROOT/'reports/rp1_scpw_gadew_reproduction_20261115'
RUN=OUT/'native_validation'
checks=0

def check(condition, label):
    global checks
    if not condition:raise AssertionError(label)
    checks+=1

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    for path, digest in read(RUN/'run_manifest.json')['input_sha256'].items():
        check(sha(ROOT/path)==digest,'Frozen native source '+path)
    for path, digest in read(RUN/'artifact_sha256.json').items():
        check(sha(RUN/path)==digest,'Saved native artifact '+path)
    stats={}
    for method in ('SCPW','GADEW'):
        folder=RUN/method
        original=np.loadtxt(folder/'original.csv',delimiter=',',dtype=float if method=='SCPW' else np.int64)
        marked=np.loadtxt(folder/'watermarked.csv',delimiter=',',dtype=original.dtype)
        side=read(folder/'side.json');reference=read(folder/'owner_reference.json')
        truth=np.array(reference['message']);pks=reference['primary_keys']
        recorded=read(folder/'native_extraction.json');result=read(folder/'result.json')
        diag=read(folder/'embedding_diagnostic.json')
        if method=='SCPW':
            extracted=scpw.extract(marked[:,0],pks,side)
            check(extracted==recorded,'SCPW independent re-extraction')
            check(np.array_equal(original[:,1],marked[:,1]),'SCPW Y unchanged')
            cfg=scpw.Config(**side['config']);key=bytes.fromhex(side['key_hex'])
            groups=scpw.grouping(pks,key,len(truth),cfg)
            for i,g in enumerate(groups):
                target=truth[g*cfg.bits_per_group:(g+1)*cfg.bits_per_group]
                check(np.array_equal(scpw.potential(marked[i,0],key,pks[i],len(target),cfg.binary_mode),target),'Every completed tuple native payload')
            check(not diag['failed_primary_keys'] and diag['complete'],'Complete native embedding')
            check(len(diag['ga']['history'])==201,'Paper GA iteration count')
            check(len(key)==32,'Registered GA key length')
            stats[method]=dict(mean_before=float(original[:,0].mean()),mean_after=float(marked[:,0].mean()),
                               variance_before=float(original[:,0].var()),variance_after=float(marked[:,0].var()),
                               covariance_before=float(np.cov(original.T,bias=True)[0,1]),
                               covariance_after=float(np.cov(marked.T,bias=True)[0,1]),
                               initial_best_rgn=-diag['ga']['history'][0],final_best_rgn=-diag['ga']['history'][-1])
        else:
            decoded=transport.unprotect((folder/'side.huffman.rsa').read_bytes(),folder/'synthetic_rsa_private.pem')
            check(decoded==side,'Huffman/RSA side reconstruction')
            extracted=gadew.extract(marked,pks,side['columns'],decoded)
            check(np.array_equal(extracted.pop('restored'),original),'Exact original integer restoration')
            check(extracted==recorded,'Independent GADEW re-extraction')
            check(all(diag['inserted']),'All registered rows actually embedded')
            check(len(diag['ga']['history'])==11,'Paper GA iteration count')
            check('inserted' not in side and 'bits' not in side,'Receiver does not use truth or success map')
            check((folder/'synthetic_rsa_private.pem').stat().st_mode & 0o777 == 0o600,'Private transport key permissions')
        bits=np.asarray(recorded['bits']);errors=int(np.sum(bits!=truth))
        check(len(bits)==len(truth),'Original denominator retained')
        check(errors==result['score']['errors'],'Mismatch count')
        check(errors/len(truth)==result['score']['ber'],'BER definition')
        check(result['classification_fits']==0,'No dataset model training')
        check(result['limits']['passed'],'Registered synthetic limits passed')
        history=diag['ga']['history']
        check(all(a>=b for a,b in zip(history,history[1:])),'GA elitism')
    protected=read(ROOT/'reports/rp1_benchmark_policy_20261114/protected_sha256.json')
    for path,digest in protected.items():check(sha(ROOT/path)==digest,'Protected history '+path)
    registry=read(ROOT/'configs/rp1/benchmark_registry_v1.json')
    batch_checks=0
    for batch in registry['completed_batches']:
        manifest=read(ROOT/batch['output']/'run_manifest.json')
        for path,digest in manifest['input_sha256'].items():
            check(sha(ROOT/path)==digest,'Prior frozen experiment input '+path);batch_checks+=1
    result=dict(status='passed',checks=checks,protected_history_files=len(protected),
                prior_batch_input_hashes=batch_checks,native_embeddings_rerun=0,classifier_fits=0,
                extraction_only=True,observed_statistics=stats)
    (OUT/'read_only_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
