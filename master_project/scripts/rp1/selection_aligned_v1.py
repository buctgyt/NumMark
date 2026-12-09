"""Align HGW message/key with existing Hydraulic QIM/NSHGW/SCPW r0.

Three calibration embeddings and one validation embedding; preserves native HGW
processing cap and auxiliary information. Task evaluation reuses a frozen model.
"""
from pathlib import Path
import hashlib,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import selection_study_common_v1 as u, scientific_expansion_v3 as sci
from watermark.benchmark.domain_methods_v5 import HGW
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import key_trials,freeze_threshold,summarize_validation

OUT=u.OUT/'aligned_hydraulic';CFG=u.CFG/'aligned_protocol.json'
def main():
    if not CFG.exists():
        paths=[Path(__file__),Path(sci.__file__),u.data_dir('D15')/'prepared.npz',u.data_dir('D15')/'model.npz',ROOT/'configs/rp1/scientific_expansion_v3/D15.json',ROOT/'src/watermark/benchmark/domain_methods_v5.py']
        u.write(CFG,dict(dataset='D15',method='HGW',message_rule='identical to scientific-expansion-v3 QIM/NSHGW/SCPW; calibration r0/r1/r2, validation r0',
            budget_ticks=10,calibration_negatives=99,validation_negatives=199,task='same frozen model and complete validation scoring positions',
            native_differences='HGW16384-scalar cap, auxiliary information, native redundancy retained; not a one-factor mechanism ablation',
            sources={u.rel(p):u.sha(p) for p in paths}))
    for p,h in u.read(CFG)['sources'].items():assert u.sha(ROOT/p)==h
    root=hashlib.sha256(b'rp1-scientific-expansion-v3').digest()
    for phase,reps in [('calibration',range(3)),('validation',[0])]:
        a,meta,rep,fit,idx,raw,ticks,represented,x,seq,ids,times,ints,lo,hi=sci.context('D15',phase)
        for r in reps:
            dest=OUT/phase/f'r{r}';path=dest/'record.json'
            if path.exists():continue
            label=f'D15/{phase}/r{r}';key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
            m=HGW(x,'D15/'+phase);t=time.monotonic();proposal,side,diag=m.embed(x,key,payload);embed_seconds=time.monotonic()-t
            projected=rep.project(proposal.reshape(ticks.shape),ticks,10);candidate=rep.decode(projected).astype(raw.dtype);dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/'candidate.npz',indices=idx,values=candidate);u.write(dest/'side.json',side)
            y=rep.encode(candidate).reshape(x.shape);positive=detect_case(m,x,y,side,key,payload);control=detect_case(m,x,x,side,key,payload)
            null=key_trials(m,x,y,side,payload,root,label+'/HGW/null',99 if phase=='calibration' else 199)
            bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));diff=candidate-represented
            d=dict(dataset='D15',method='HGW',phase=phase,credential=r,positive=positive,unmarked_control=control,null_trials=null,
                parameters=m.p,information_bits=64,payload_sha256=hashlib.sha256(payload).hexdigest(),
                input_indices_sha256=u.fingerprint(idx),input_sha256=u.fingerprint(represented),
                common_nrmse=float(np.sqrt(np.mean((diff/rep.std)**2))),changed_fraction=float(np.mean(diff!=0)),
                time_difference_nrmse=float(np.sqrt(np.mean((np.diff(diff,axis=1)/rep.std)**2))),
                budget_pass=bool((abs(y-x)<=bound+1e-9).all()),field_pass=bool(np.isfinite(candidate).all() and (candidate>=lo).all() and (candidate<=hi).all()),
                side_bytes=(dest/'side.json').stat().st_size,diagnostics=diag,embed_seconds=embed_seconds,
                protocol_sha256=u.sha(CFG),candidate_sha256=u.sha(dest/'candidate.npz'))
            if phase=='validation':
                cal=[u.read(OUT/'calibration'/f'r{i}'/'record.json') for i in range(3)]
                d['validation']=summarize_validation(positive,control,null,freeze_threshold(cal),.05)
                full=a['values'].copy();full[idx]=candidate;task=sci.evaluate('D15',full,phase)
                d['task_metrics']=task['metrics'];np.savez_compressed(dest/'prediction.npz',prediction=task['prediction'])
                with np.load(ROOT/'results/rp1_scientific_expansion_v3/baselines/D15/validation/controls.npz') as cp:
                    np.testing.assert_array_equal(cp['indices'],idx);baseline=cp['represented_prediction']
                d['prediction_changes']=int(np.count_nonzero(np.asarray(task['prediction'])!=baseline))
            u.write(path,d);print('ALIGNED',phase,r,positive['score'],flush=True)

if __name__=='__main__':main()
