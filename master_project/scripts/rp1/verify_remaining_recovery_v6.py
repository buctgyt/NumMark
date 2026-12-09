"""Read-only artifact extraction audit, then publish only verified configurations.
No embedding occurs in this program. Historical successful artifacts are hash checked.
"""
from pathlib import Path
import sys,hashlib,traceback,signal
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import remaining_recovery_v6 as v
A=v.audit

def check(path):
    s=A.read(path);row=s['source_row'];spec=s['selected_spec'];checks=[]
    signal.signal(signal.SIGALRM,v.v1.time_limit);signal.alarm(150)
    try:
        assert len(s['checks'])==3
        for i,r in enumerate(s['checks']):
            c,o=v.make(row,'validation',spec)
            assert r['repeat']==i and r['phase']=='validation'
            assert A.fingerprint(c['raw'])==r['original_sha256']
            f=ROOT/r['saved_product'];side=A.read(ROOT/r['side_file'])
            for name,sha in r['artifact_sha256'].items():assert A.sha(f.parent/name)==sha
            data=np.load(f,allow_pickle=False);saved=data['values'];assert np.array_equal(data['indices'],c.get('idx',np.arange(len(c['x']))))
            assert saved.shape==c['raw'].shape and saved.dtype==c['raw'].dtype
            key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex'])
            assert key==hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/validation/{i}/key'.encode()).digest()
            y=v.restore_input(c,saved,spec);d=v.decoded(o,c,y,side,key,payload)
            assert d['message_bits']==spec['bits']==o.information_bits
            assert d['ber']==0 and d.get('crc') is not False and d['decoded_bits']==r['decoded']['decoded_bits']
            # Expected bits must not create recovered bits. Claim checks may change their
            # scores, but their recovered message must remain the observed one.
            other=bytes(z^255 for z in payload);d_other=v.decoded(o,c,y,side,key,other)
            assert d_other['decoded_bits']==d['decoded_bits']
            metrics=v.b.distortion(c,saved,reference=c['raw']);assert metrics['field_constraints_pass']
            checkpoints={}
            if spec['mode']=='energy':
                model=Path(o.p['checkpoint']);checkpoints[str(model.relative_to(ROOT))]=A.sha(model)
            if spec.get('fit_file'):checkpoints[spec['fit_file']]=A.sha(ROOT/spec['fit_file'])
            checks.append(dict(repeat=i,ber=d['ber'],message_bits=d['message_bits'],total_nrmse=metrics['total_nrmse'],modified_fraction=metrics['total_modified_fraction'],max_abs_change_by_field=metrics['total_max_abs_change_by_field'],field_names=metrics['field_names'],input_shape=metrics['shape'],field_constraints_pass=True,artifact_sha256=r['artifact_sha256'],saved_product=r['saved_product'],side_file=r['side_file'],input_scope=r['input_scope'],model_sha256=checkpoints,expected_message_independent_extraction=True))
        result=dict(dataset=row['dataset'],method=row['method'],status='verified',checks=checks,new_embeddings=0,source_summary=str(path.relative_to(ROOT)))
        root=v.v1.output(row);old=A.read(root/'summary.json')
        if old['status']=='unresolved':A.write(path.parent/'superseded_root_summary.json',old)
        s['verification_pending']=False;s['recovery_validation']='fixed three credentials on saved artifacts; exploratory reused inputs, not held-out performance estimation'
        A.write(root/'summary.json',s);result['summary_sha256']=A.sha(root/'summary.json');A.write(root/'verification.json',result)
    except Exception as e:result=dict(dataset=s['dataset'],method=s['method'],status='verification_error',error=repr(e),traceback=traceback.format_exc(),checks=checks)
    finally:signal.alarm(0)
    A.write(path.parent/'verification.json',result);return result

def main():
    selected={}
    for path in sorted((v.OUT/'pairs').glob('*/*/*/summary.json')):
        s=A.read(path);k=(s['dataset'],s['method'])
        if s['status']=='zero_ber' and k not in selected:selected[k]=path
    results=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(check,path) for path in selected.values()]):
            r=f.result();results.append(r);print(r['dataset'],r['method'],r['status'],r.get('error',''),flush=True)
    baseline=A.read(v.OUT/'starting_matrix.json');rows={(r['dataset'],r['method']):r for r in v.b.rows()};oldchecks=0
    for entry in baseline:
        if entry['status']=='unresolved':continue
        root=v.v1.output(rows[(entry['dataset'],entry['method'])]);assert A.sha(root/'summary.json')==entry['sha256']
        if entry['status']=='zero_ber':
            summary=A.read(root/'summary.json');verified=A.read(root/'verification.json');assert verified['summary_sha256']==entry['sha256']
            for r in verified['checks']:
                path=ROOT/r['saved_product']
                for fn,h in r['artifact_sha256'].items():assert A.sha(path.parent/fn)==h
                oldchecks+=1
    allresults=[]
    for row in rows.values():
        root=v.v1.output(row);s=A.read(root/'summary.json')
        allresults.append(A.read(root/'verification.json') if s['status']=='zero_ber' else dict(dataset=row['dataset'],method=row['method'],status='not_qualified'))
    A.write(v.OUT/'verification.json',dict(results=results,verified=sum(r['status']=='verified' for r in results),errors=[r for r in results if r['status']=='verification_error'],unchanged_prior_artifacts=oldchecks,unchanged_incompatible=sum(r['status']=='requires_input_adaptation' for r in baseline),new_embeddings=0))
    A.write(v.v1.OUT/'verification.json',dict(results=allresults,verified=sum(r['status']=='verified' for r in allresults),errors=[r for r in results if r['status']=='verification_error'],new_embeddings=0))
if __name__=='__main__':main()
