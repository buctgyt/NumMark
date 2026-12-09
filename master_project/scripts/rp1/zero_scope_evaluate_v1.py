"""Frozen no-attack evaluation of a numerical RSD zero-watermark adaptation."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from watermark.benchmark import zero_rsd_v1 as z
from watermark.benchmark.detection_protocol import upper_binomial
OUT=ROOT/'results/rp1_zero_scope_v1'
REPORT=ROOT/'reports/rp1_zero_scope_v1'
CFG=ROOT/'configs/rp1/zero_scope_v1/protocol.json'
INDEX=ROOT/'reports/rp1_scientific_coverage_v1/use_impact_main_table.csv'


def seed(*parts):return hashlib.sha256('/'.join(map(str,('zero-scope-v1',)+parts)).encode()).digest()
def message(*parts):return np.unpackbits(np.frombuffer(seed(*parts)[:4],np.uint8))
def inputdir(d,p):return OUT/'inputs'/d/p
def recorddir(d,p,r):return OUT/'execution'/d/z.NAME/p/f'r{r}'


def prepare():
    assert not CFG.exists(),'Frozen protocol already exists'
    u.rows(INDEX)
    jobs=[]
    for d in u.quality():
        path=u.directory(d)/'prepared.npz';u.evidence(path)
        with np.load(path,allow_pickle=False) as a:
            values=a['values'];names=a['field_names'].astype(str).tolist()
            all_ids=a['row_ids'] if 'row_ids' in a else np.arange(len(values))
        for phase in ('calibration','validation'):
            base='rp1_covertype_expansion_v1' if d=='D24' else 'rp1_literature_comparison_v9'
            cp=ROOT/'results'/base/'controls'/d/phase/'record.json'
            cr,ca=u.control(cp);idx=ca['indices'];neg=ca['negative_indices']
            assert not set(idx)&set(neg)
            raw=values[idx];other=values[neg];shape=raw.shape
            x=raw.reshape(-1,shape[-1])[:64].copy();y=other.reshape(-1,shape[-1])[:len(x)].copy()
            coords=list(np.ndindex(shape[1:-1])) if len(shape)>2 else [()]
            ids=np.array([json.dumps([str(r),*coord],separators=(',',':')) for r in all_ids[idx] for coord in coords][:len(x)])
            assert x.shape==y.shape and len(set(ids))==len(ids)
            p=inputdir(d,phase);p.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(p/'arrays.npz',values=x,other=y,row_ids=ids,column_names=np.array(names))
            rec=dict(dataset=d,phase=phase,control_record=u.rel(cp),control_sha256=u.sha(cp),
                source_data=u.rel(path),source_sha256=u.sha(path),source_shape=list(shape),
                numeric_rows=len(x),fields=x.shape[1],original_task_metrics=cr.get('original_metrics',cr.get('original_task')),
                arrays_sha256=u.sha(p/'arrays.npz'),feature_characters=len(z.feature(x,ids,names)))
            u.write(p/'record.json',rec);u.evidence(p/'record.json');u.evidence(p/'arrays.npz')
            for r in range(3):jobs.append(dict(dataset=d,phase=phase,repeat=r))
        del values
        u.control.cache_clear()
        print('PREPARED',d,flush=True)
    for p in (Path(__file__),Path(z.__file__),ROOT/'tests/test_zero_rsd_v1.py',
              REPORT/'sources/Zhao2024.pdf',REPORT/'sources/Zhao2024.preflight.json'):
        u.evidence(p)
    u.write(CFG,dict(method=z.NAME,jobs=jobs,source_table=u.rel(INDEX),sources=u.SOURCES,
        origin='https://doi.org/10.3390/electronics13030655',new_embeddings=0,new_models=0,new_inference=0,zero_robustness=False,
        input_scope='First min(64,n) numerical rows of existing selected raw arrays, all selected numerical fields; public source IDs plus coordinates. Not entire source dataset.',
        parameters=dict(information_bits=32,block_bits=4,packet_bits=7,max_packets=128,c=.1,delta=.5),
        adaptations=['Canonical .17g float64 serialization; JSON-encoded path ordering to avoid underscore collisions.',
         'Packet count min(128,floor(feature_characters/8)), at least8; balanced segmentation, all characters retained.',
         'Use standard normalized robust soliton degree distribution; paper Eq3 bounds/indices overlap and Eq4 matrix indices are ambiguous.',
         'SHA256 keyed counter stream for neighbor choice and offsets; cyclic(7,4) generator1011; reject invalid packets; BP peeling only, no Gaussian fallback.',
         'Extraction XORs certificate and candidate character LSBs, as Fig5 indicates; literal Eq8 omits candidate XOR and cannot invert described registration.',
         'External immutable certificate digest simulates registration trust; no CA/network deployment or confidentiality claim.'],
        criteria='Threshold nextafter(max39 paired wrong-key/wrong-message calibration families and other-content score over3 registrations). Validation59 paired families; upper95<=.05 plus self accepted and other rejected. Full message recovery separate.',
        inputs='Unchanged numerical values; existing frozen task metrics reused, no inference.',
        runtime='Sequential datasets; candidate feature parsing cached for key trials; messages affect scoring only, never decoding.'))
    print('FROZEN',len(jobs),flush=True)


def lock():
    cfg=u.read(CFG)
    for p,h in cfg['sources'].items():assert u.sha(ROOT/p)==h,p
    return cfg


def run():
    cfg=lock();records=[]
    for d in u.quality():
        calibration=[]
        for phase in ('calibration','validation'):
            p=inputdir(d,phase);inp=u.read(p/'record.json');a=u.npload(p/'arrays.npz')
            x,y,ids,cols=[a[k] for k in ('values','other','row_ids','column_names')]
            q=z.feature(x,ids,cols);qother=z.feature(y,ids,cols)
            before=x.tobytes();threshold=None
            if phase=='validation':
                threshold=float(np.nextafter(max([r['other']['score'] for r in calibration]+[t['score'] for r in calibration for t in r['null_trials']]),np.inf))
            for repeat in range(3):
                dest=recorddir(d,phase,repeat);dest.mkdir(parents=True,exist_ok=True)
                if (dest/'record.json').exists():
                    r=u.read(dest/'record.json');assert r['protocol_sha256']==u.sha(CFG)
                    for f,h in r['artifacts'].items():assert u.sha(dest/f)==h
                    records.append(r)
                    if phase=='calibration':calibration.append(r)
                    continue
                key=seed(d,phase,repeat,'key');payload=message(d,phase,repeat,'payload')
                t=time.perf_counter();cert=z.register(x,ids,cols,key,payload);reg_seconds=time.perf_counter()-t
                u.write(dest/'certificate.json',cert)
                t=time.perf_counter()
                decoded=z.extract_sequence(q,key,cert,cert['certificate_sha256'])
                other_decoded=z.extract_sequence(qother,key,cert,cert['certificate_sha256'])
                same=dict(z.score(decoded,payload),**decoded);other=dict(z.score(other_decoded,payload),**other_decoded)
                nulls=[];count=39 if phase=='calibration' else 59
                for j in range(count):
                    wrongkey=z.extract_sequence(q,seed(d,phase,repeat,'wrong-key',j),cert,cert['certificate_sha256'])
                    ks=z.score(wrongkey,payload)['score'];ms=z.score(decoded,message(d,phase,repeat,'wrong-message',j))['score']
                    nulls.append(dict(family=j,wrong_key_score=ks,wrong_message_score=ms,score=max(ks,ms)))
                forged=dict(cert,owner='different-owner')
                forged['certificate_sha256']=z.digest({k:v for k,v in forged.items() if k!='certificate_sha256'})
                sealed=z.extract_sequence(q,key,forged,cert['certificate_sha256'])
                assert not sealed['certificate_valid'] and before==x.tobytes()
                rec=dict(dataset=d,method=z.NAME,phase=phase,repeat=repeat,status='evaluated_including_failures',
                    protocol_sha256=u.sha(CFG),input_record=u.rel(p/'record.json'),input_sha256=inp['arrays_sha256'],
                    numeric_rows=len(x),fields=x.shape[1],source_shape=inp['source_shape'],modified_cells=0,
                    information_bits=32,coded_bits=cert['coded_bits'],packet_count=cert['n'],feature_characters=len(q),
                    key_hex=key.hex(),payload_bits=payload.tolist(),same=same,other=other,null_trials=nulls,
                    tampered_certificate_rejected=True,certificate_bytes=(dest/'certificate.json').stat().st_size,
                    auxiliary_access='external character sequence discloses original-value information; no claimed-original-free comparison',
                    registration_seconds=reg_seconds,verification_seconds=time.perf_counter()-t,
                    original_task_metrics=inp['original_task_metrics'],task_change=0,
                    task_evidence='unchanged input and reused frozen original task metrics; no new task inference',zero_robustness=False,
                    artifacts={'certificate.json':u.sha(dest/'certificate.json')})
                if phase=='validation':
                    false=sum(r['score']>=threshold for r in nulls);upper=upper_binomial(false,count)
                    rec['validation']=dict(threshold=threshold,same_accepted=same['score']>=threshold,
                        other_accepted=other['score']>=threshold,false_families=false,total_families=count,conditional_upper95=upper,
                        detection_pass=bool(same['score']>=threshold and other['score']<threshold and upper<=.05))
                u.write(dest/'record.json',rec);records.append(rec)
                if phase=='calibration':calibration.append(rec)
            print('EVALUATED',d,phase,flush=True)
    assert len(records)==126
    u.write(OUT/'all_records.json',records)
    u.write(OUT/'execution_receipt.json',dict(registrations=126,calibration=63,validation=63,
        zero_robustness=False,new_embeddings=0,new_models=0,new_inference=0,protocol_sha256=u.sha(CFG)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);globals()[p.parse_args().command]()
