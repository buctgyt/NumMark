"""Correct score-vs-exact-message gating without repeating attacks/tasks.

The initial unpublished execution incorrectly gated calibrated scores on the
exact-message flag. Restore censored null scores only. Native scores, keys,
thresholds, inputs, positive decoded bits, tasks and predictions remain fixed.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_robustness_v1 as run
from scripts.rp1 import evaluation_revision_v1 as u

def prepare():
    audit=run.OUT/'correction_audit.json'
    if audit.exists(): return
    old=u.read(run.CFG); files=list((run.OUT/'execution').rglob('record.json'))
    assert len(files)==2106, len(files)
    u.write(run.OUT/'initial_protocol_superseded.json',old)
    for f,h in old['frozen_files'].items():
        if f!=u.rel(Path(run.__file__)): assert u.sha(ROOT/f)==h,f
    u.write(audit,dict(reason='calibrated presence score was incorrectly gated by exact-message claim_valid; not a change to data/threshold/method',
        old_protocol_sha256=u.sha(run.CFG),superseded_record_hashes={u.rel(p):u.sha(p) for p in files},
        preserved='source data, side information, keys, payloads, thresholds, positive decodes, predictions, tasks and attack masks',
        recalculated='censored wrong-key scores and decisions only; no new attack, embedding or model inference'))
    old['version']='covertype-robustness-v1.1'
    old['score_semantics']='calibrated continuous score, independent of exact payload/CRC flag; both reported'
    old['correction_audit']=u.rel(audit)
    old['frozen_files'][u.rel(Path(run.__file__))]=u.sha(run.__file__)
    old['frozen_files'][u.rel(Path(__file__))]=u.sha(__file__)
    u.write(run.CFG,old)

def repair(name):
    count=0
    for a,l in run.CASES:
        for j in range(3):
            p=run.OUT/'execution'/name/a/str(l)/f'r{j}'/'record.json';r=u.read(p)
            if r.get('score_semantics_corrected'): continue
            start=time.monotonic()
            if r['status']=='evaluated':
                sp=ROOT/r['source_record'];sr=u.read(sp);side=u.read(sp.parent/'side.json')
                c=run.context(r['support_rows']);z=dict(np.load((ROOT/r['control_record']).parent/'arrays.npz',allow_pickle=False))
                marked=np.load(sp.parent/'candidate.npz',allow_pickle=False)['values']
                values=run.transform(marked,a,z)
                matrices=[np.rint(v/c['rep'].quantum) for v in (z['unmarked'],values)]
                m=run.instance(name,c,ids=z['ids']);payload=bytes.fromhex(sr['payload_hex'])
                for item in r['null_trials']:
                    k=item['family'];key=run.seed(name,j,'wrong-key',k)
                    bad=run.seed(name,j,'wrong-message',k)[:len(payload)] if name=='SelfID' else payload
                    for index,f in enumerate(('wrong_key_clean','wrong_key_marked')):
                        if item[f] is None:
                            item[f]=run.decode(m,c['x'],matrices[index],side,key,bad)['score'];count+=1
                    item['score']=max(item[f] for f in ('wrong_key_clean','wrong_key_marked','wrong_message') if f in item)
                r['validation']=run.decision(r['positive'],r['unmarked'],r['other_data'],r['null_trials'],sr['validation']['threshold'])
                if 'paper_validation' in r:
                    r['paper_validation']=run.decision(r['positive'],r['unmarked'],r['other_data'],r['null_trials'],sr['paper_validation']['threshold'],'paper_score')
            r['protocol_sha256']=u.sha(run.CFG); r['score_semantics_corrected']=True
            r['coded_bits']=(len(r['positive']['coded_bits']) if 'coded_bits' in r.get('positive',{})
                             else run.panel()[name]['coded_bits'])
            r['correction_seconds']=time.monotonic()-start
            u.write(p,r)
    return dict(method=name,recomputed_null_decodes=count)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    prepare();run.lock();counts=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(repair,n) for n in run.panel()]):
            c=f.result();counts.append(c);print('CORRECTED',c,flush=True)
    u.write(run.OUT/'correction_receipt.json',dict(completed=True,methods=counts,new_embeddings=0,new_task_inferences=0))
