"""Recompute scoring and thresholds, replay decoders, preserve historical fields."""
from pathlib import Path
import sys,json,base64,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from scripts.rp1 import zero_scope_evaluate_v1 as e
from watermark.benchmark import zero_rsd_v1 as z
from scipy.stats import beta

def main():
    cfg=e.lock();rs=u.read(e.OUT/'all_records.json');assert len(rs)==126
    replayed=0;wrong_replayed=0;equations=0;miskey=0;mismsg=0
    for d in u.quality():
        cal=[r for r in rs if r['dataset']==d and r['phase']=='calibration']
        threshold=np.nextafter(max([r['other']['score'] for r in cal]+[t['score'] for r in cal for t in r['null_trials']]),np.inf)
        for phase in ('calibration','validation'):
            inp=u.npload(e.inputdir(d,phase)/'arrays.npz')
            x=inp['values'];q=z.feature(x,inp['row_ids'],inp['column_names'])
            for r in [r for r in rs if r['dataset']==d and r['phase']==phase]:
                dest=e.recorddir(d,phase,r['repeat']);cert=u.read(dest/'certificate.json')
                assert u.sha(dest/'certificate.json')==r['artifacts']['certificate.json']
                assert u.sha(e.inputdir(d,phase)/'arrays.npz')==r['input_sha256']
                key=bytes.fromhex(r['key_hex']);payload=np.array(r['payload_bits'])
                got=z.extract_sequence(q,key,cert,cert['certificate_sha256'])
                assert got['bits']==r['same']['bits'] and z.score(got,payload)['score']==r['same']['score']
                other=z.extract(inp['other'],inp['row_ids'],inp['column_names'],key,cert,cert['certificate_sha256'])
                assert other['bits']==r['other']['bits'] and other['reason']==r['other']['reason']
                replayed+=1
                count=39 if phase=='calibration' else 59
                assert len(r['null_trials'])==count and r['modified_cells']==0 and not r['zero_robustness']
                for j,t in enumerate(r['null_trials']):
                    m=e.message(d,phase,r['repeat'],'wrong-message',j)
                    assert float(np.mean(np.array(got['bits'])==m))==t['wrong_message_score']
                    assert max(t['wrong_key_score'],t['wrong_message_score'])==t['score']
                    if j in (0,count//2,count-1):
                        wk=z.extract_sequence(q,e.seed(d,phase,r['repeat'],'wrong-key',j),cert,cert['certificate_sha256'])
                        assert z.score(wk,payload)['score']==t['wrong_key_score'];wrong_replayed+=1
                # Independent codeword construction by XOR of shifted polynomial.
                codebook={}
                for a in range(16):
                    product=0
                    for bit in range(4):
                        if (a>>bit)&1:product^=0b1011<<bit
                    codebook[product]=product>>3
                assert len(codebook)==16 and set(codebook)=={z.encode(v) for v in range(16)}
                y=base64.b64decode(cert['y']);n=cert['n'];lengths=[len(q)//n+(i<len(q)%n) for i in range(n)]
                cursor=0
                for (neighbors,offset),length in zip(z.packet_plan(key,n,lengths),lengths):
                    code=0
                    for j in range(7):
                        index=cursor+(offset+j)%length
                        code=code*2+((q[index]^y[index])&1)
                    expected=0
                    for i in neighbors:
                        nibble=sum(int(payload[i*4+b])<<(3-b) for b in range(4));expected^=nibble
                    assert codebook[code]==expected
                    equations+=1;cursor+=length
                if phase=='validation':
                    v=r['validation'];assert v['threshold']==threshold
                    f=sum(t['score']>=threshold for t in r['null_trials'])
                    upper=float(beta.ppf(.95,f+1,count-f)) if f<count else 1.
                    assert f==v['false_families'] and abs(upper-v['conditional_upper95'])<1e-10
                    assert v['detection_pass']==(r['same']['score']>=threshold and r['other']['score']<threshold and upper<=.05)
                    miskey+=sum(t['wrong_key_score']>=threshold for t in r['null_trials'])
                    mismsg+=sum(t['wrong_message_score']>=threshold for t in r['null_trials'])
        print('VERIFIED',d,flush=True)
    old=u.rows(ROOT/'reports/rp1_scientific_coverage_v1/use_impact_main_table.csv');new=u.rows(e.REPORT/'use_impact_main_table.csv')
    for suffix in ('use_impact_main_table.csv','applicability_main_table.csv'):
        before=u.rows(ROOT/'reports/rp1_scientific_coverage_v1'/suffix);after=u.rows(e.REPORT/suffix)
        index={(r['dataset'],r['method']):r for r in after}
        for r in before:
            assert all(index[(r['dataset'],r['method'])][k]==v for k,v in r.items()),(suffix,r['dataset'],r['method'])
        assert len(before)==819 and len(after)==840 and len(index)==840
    assert len({r['method'] for r in new})==40
    v=[r for r in rs if r['phase']=='validation']
    checks=dict(status='passed',frozen_sources=len(cfg['sources']),registrations=126,correct_and_other_decoder_replays=replayed,wrong_key_decoder_replays=wrong_replayed,wrong_message_scores_recomputed=sum(len(r['null_trials']) for r in rs),independent_packet_equations=equations,historical_rows_preserved=819,total_rows=840,validation=63,detection_pass=sum(r['validation']['detection_pass'] for r in v),full_message_recovered=sum(r['same']['full_message'] for r in v),wrong_key_acceptances=miskey,wrong_message_acceptances=mismsg,other_content_length_rejections=sum(r['other']['reason']=='feature_length_mismatch' for r in v),robustness_runs=0,new_embeddings=0,new_models=0,new_inference=0,limitations=['Wrong key replays sample3/registration; all saved family scores and all wrong-message scores recomputed.','Packet polynomial verification independent; neighbor schedule shared with frozen adapter.','Numerical parity collision separately covered by adapter unit test; no universal integrity claim.'])
    u.write(e.OUT/'verification.json',checks);print(json.dumps(u.read(e.OUT/'verification.json'),ensure_ascii=False))

if __name__=='__main__':main()
