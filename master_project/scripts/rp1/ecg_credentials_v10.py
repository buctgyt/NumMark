"""Fresh randomization under three declared ECG credential null profiles."""
import argparse, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import literature_comparison_v9 as old
from scripts.rp1.precision_completion_v10 import rel, artifacts, verify_record, fields, decision
read,write,sha=old.read,old.write,old.sha
OUT=ROOT/'results/rp1_evidence_completion_v10/ecg'
CFG=ROOT/'configs/rp1/evidence_completion_v10/ecg_protocol.json'
PROFILES=('candidate_message','paired_same_original','foreign_credential')

def seed(*parts):return old.methods.digest('rp1-ecg-complete-credential-v10',*parts)
def registered_side(method,original,key,template):
    # Registration only: derive beta from the ORIGINAL, never the suspect input.
    return dict(template,beta=method.transform(original,key)[2].tolist())

def prepare():
    if CFG.exists():check();return
    old.check_frozen()
    files=[Path(__file__),Path(old.methods.__file__),ROOT/'scripts/rp1/precision_completion_v10.py',
      ROOT/'tests/test_ecg_credentials_v10.py',ROOT/'configs/rp1/literature_comparison_v9/protocol.json',
      ROOT/'reports/rp1_baseline_six_audit_v3/sources/C06.pdf',ROOT/'reports/rp1_baseline_six_audit_v3/sources/C06.txt']
    files+=list(old.old.directory('D20').glob('*.npz'))+list(old.old.directory('D20').glob('*.json'))
    jobs=[]
    for phase in ('calibration','validation'):
        files+=list((old.OUT/'controls/D20'/phase).glob('*'))
        for r in range(3):
            key=seed(phase,r,'key');payload=seed(phase,r,'message')[:4]
            historical=read(old.OUT/'execution/D20/ECGMetadata'/phase/f'r{r}/record.json')
            assert key.hex()!=historical['key_hex']
            jobs.append(dict(phase=phase,repeat=r,key_hex=key.hex(),payload_hex=payload.hex()))
    write(CFG,dict(version='ecg-credentials-v10',dataset='D20',method='ECGMetadata',new_embeddings=6,new_models=0,jobs=jobs,
      profiles={
        'candidate_message':'correct kappa,beta; independent alternative 32-bit message',
        'paired_same_original':'alternative kappa and its beta registered from SAME original; expected message held fixed',
        'foreign_credential':'alternative kappa and its beta registered from DISJOINT other original records; expected message held fixed'},
      primary_reference='https://www.ee.bilkent.edu.tr/~kozat/papers/5_1.pdf',
      source_basis='C06 section III: secret theta=[kappa,beta]; beta is computed on original ECG. Local primary PDF/text retained.',
      adaptation='robust layer only; 32 complete 1000-sample 12-lead records; fixed .5 tick magnitude strength, pooled decoding; keyed message mask and Hamming code retained',
      registration='original available at registration to derive beta; detector receives side beta only. Alternative credentials are offline experimental registrations.',
      calibration='39 families/profile/embedding,3 calibration embeddings; separate max-null thresholds plus joint max over all profiles; nextafter toward infinity',
      validation='59 families/profile/embedding,3 fresh keys on existing validation data. Family OR across marked/unmarked AND profiles for joint bound; do not treat profiles as independent replicates.',
      decision='correct positive above threshold; correct credential unmarked and other data below; conditional one-sided95 upper<=.05; payload recovery reported separately',
      budget='unchanged10 ticks and .01 training SD projection; no tuning after outcomes',
      limitations='Fresh keys/messages, same previously exposed data/model; not independent dataset replication or universal credential security. Fixed-beta wrong-kappa v8 results retained as partial-credential diagnostic.',
      files={rel(p):sha(p) for p in files if p.is_file()}))
    print('ECG_PROTOCOL_FROZEN',flush=True)

def check():
    cfg=read(CFG)
    for p,h in cfg['files'].items():assert sha(ROOT/p)==h,p
    return cfg

def one(job):
    phase,r=job['phase'],job['repeat'];folder=OUT/phase/f'r{r}';path=folder/'record.json'
    if path.exists():return verify_record(path)
    start=time.monotonic();a,m,rep,idx,neg,raw,ticks,represented,x,*_=old.context('D20',phase)
    method=old.instance('ECGMetadata','D20',phase);key=bytes.fromhex(job['key_hex']);payload=bytes.fromhex(job['payload_hex'])
    t=time.monotonic();proposal,side,diag=method.embed(x,key,payload);embed_sec=time.monotonic()-t
    assert np.array_equal(np.asarray(side['beta']),method.transform(x,key)[2])
    projected=rep.project(proposal.reshape(ticks.shape),ticks,10);candidate=rep.decode(projected).astype(raw.dtype)
    folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'candidate.npz',values=candidate,indices=idx);write(folder/'side.json',side)
    candidate=np.load(folder/'candidate.npz',allow_pickle=False)['values'];side=read(folder/'side.json')
    decoded=rep.encode(candidate).reshape(x.shape);otherx=rep.encode(a['values'][neg]).reshape(x.shape)
    t=time.monotonic();positive,unmarked,other=[method.detect(v,key,payload,side) for v in (decoded,x,otherx)];detect_sec=time.monotonic()-t
    n=39 if phase=='calibration' else 59;trials={p:[] for p in PROFILES}
    for k in range(n):
        badkey=seed(phase,r,'null-key',k);badpayload=seed(phase,r,'null-message',k)[:4]
        paired=registered_side(method,x,badkey,side);foreign=registered_side(method,otherx,badkey,side)
        for profile,kp,mp,sp in [('candidate_message',key,badpayload,side),('paired_same_original',badkey,payload,paired),('foreign_credential',badkey,payload,foreign)]:
            for label,v in [('marked',decoded),('unmarked',x)]:
                trials[profile].append(dict(family=k,input=label,score=method.detect(v,kp,mp,sp)['score']))
    full=a['values'].copy();full[idx]=candidate;t=time.monotonic();task=old.old.evaluate('D20',full,phase);task_sec=time.monotonic()-t
    pred=np.asarray(task['prediction']);np.savez_compressed(folder/'prediction.npz',prediction=pred)
    with np.load(old.OUT/'controls/D20'/phase/'arrays.npz',allow_pickle=False) as z:base=z['represented_prediction']
    score_idx=np.flatnonzero((a['split']==old.PHASES[phase])&a.get('eligible',np.ones(len(a['split']),bool)));affected=np.isin(score_idx,idx)
    assert len(affected)==len(pred) and np.array_equal(pred[~affected],base[~affected])
    diff=decoded-x;bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10))
    rec=dict(dataset='D20',method='ECGMetadata',phase=phase,repeat=r,key_hex=key.hex(),payload_hex=payload.hex(),
      protocol_sha256=sha(CFG),positive=positive,unmarked=unmarked,other_data=other,null_trials=trials,
      information_bits=32,side_bytes=(folder/'side.json').stat().st_size,diagnostics=diag,
      embed_seconds=embed_sec,detection_three_inputs_seconds=detect_sec,task_seconds=task_sec,
      task_metrics=task['metrics'],task_constraints=task.get('task_constraints',{}),
      affected_scored_samples=int(affected.sum()),total_scored_samples=len(pred),support_samples=len(idx),support_cells=raw.size,
      all_prediction_change_rmse=float(np.sqrt(np.mean((pred-base)**2))),affected_prediction_change_rmse=float(np.sqrt(np.mean((pred[affected]-base[affected])**2))),
      changed_label_samples=int(np.count_nonzero(np.any((pred>=.5)!=(base>=.5),axis=-1))) if pred.ndim>1 else int(np.count_nonzero((pred>=.5)!=(base>=.5))),
      watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/np.where(rep.std>0,rep.std,1))**2))),
      budget_pass=bool(np.all(abs(diff)<=bound+1e-9)),field_constraints_pass=fields(candidate,'D20'),
      max_tick_change=float(abs(diff).max()),projection_changed_cells=int(np.count_nonzero(projected.reshape(x.shape)!=proposal)),
      seconds=time.monotonic()-start,artifacts=artifacts(folder))
    if phase=='validation':
        thresholds=read(OUT/'thresholds.json');rec['validation']={}
        for profile in PROFILES:
            rec['validation'][profile]=decision(positive,unmarked,other,trials[profile],thresholds[profile])
        joint=[t for p in PROFILES for t in trials[p]]
        rec['validation']['joint']=decision(positive,unmarked,other,joint,thresholds['joint'])
    write(path,rec);print('ECG_DONE',phase,r,positive['score'],{p:v['detection_checks_pass'] for p,v in rec.get('validation',{}).items()},flush=True)
    return rec

def run():
    cfg=check()
    for job in cfg['jobs']:
        if job['phase']=='calibration':one(job)
    calibration=[verify_record(OUT/'calibration'/f'r{r}/record.json') for r in range(3)]
    thresholds={p:float(np.nextafter(max(s for c in calibration for s in [c['unmarked']['score'],c['other_data']['score']]+[t['score'] for t in c['null_trials'][p]]),np.inf)) for p in PROFILES}
    thresholds['joint']=max(thresholds.values());tp=OUT/'thresholds.json'
    if tp.exists():assert read(tp)==thresholds
    else:write(tp,thresholds)
    for job in cfg['jobs']:
        if job['phase']=='validation':one(job)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args()
    prepare() if args.action=='prepare' else run()
