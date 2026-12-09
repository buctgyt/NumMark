"""Independent saved-array, threshold and representative detector/task replays."""
from pathlib import Path
from collections import Counter
import argparse,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import domain_expansion_v5 as run
from scripts.rp1.report_domain_expansion_v5 import build
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
OUT=run.OUT/'review'

def main():
    OUT.mkdir(parents=True,exist_ok=True);started=time.monotonic();current,inc,summary=build()
    assert summary['status_counts'].get('pending',0)==0 and summary['status_counts'].get('execution_error',0)==0
    snapshot=run.read(run.OUT/'code_snapshot.json')
    for rel,h in snapshot.items():assert run.sha(ROOT/rel)==h,rel
    assert current[:306]==run.PRIOR
    checks=0;records=0;artifact_hashes=0;replayed=[];exposures=[];seals={}
    for name in ['manifest.json','dependency_addendum.json']:
        p=ROOT/'results/rp1_legacy_uniform_v4'/name;seals[name]=run.sha(p)
        for rel,value in run.read(p)['files'].items():
            # Prior seals may carry both byte count and SHA or a plain SHA.
            expected=value.get('sha256') if isinstance(value,dict) else value
            assert run.sha(ROOT/rel)==expected,('prior_dependency',rel);artifact_hashes+=1
    for did in run.IDS:
        cfg=run.read(run.CONFIG/f'{did}.json')
        for rel,h in cfg['files'].items():assert run.sha(ROOT/rel)==h,rel;artifact_hashes+=1
        print('INPUTS_VERIFIED',did,flush=True)
    for row in inc:
        did,name=row['dataset'],row['method'];cfg=run.read(run.CONFIG/f'{did}.json');digest=run.sha(run.CONFIG/f'{did}.json');rr=[run.read(ROOT/p) for p in row['records_paths']]
        for rec in rr:
            assert rec['configuration_sha256']==digest;checks+=1;records+=1
            for rel,h in {**rec.get('artifacts',{}),**rec.get('calibration_records',{})}.items():assert run.sha(ROOT/rel)==h,rel;artifact_hashes+=1
            if rec['status']=='incompatible':continue
            assert rec['code_snapshot_sha256']==run.sha(run.OUT/'code_snapshot.json');checks+=1
            a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context(did,rec['phase']);folder=run.OUT/'execution'/did/name/rec['phase']/f'r{rec["repeat"]}'
            with np.load(folder/'candidate.npz',allow_pickle=False) as f:saved=f['values'];np.testing.assert_array_equal(f['indices'],idx)
            savedticks=rep.encode(saved);delta=abs(savedticks-ticks);bound=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10));assert bool((delta<=bound).all())==rec['budget_pass'];assert rec['budget_pass']
            assert int(np.count_nonzero(saved!=represented))==rec['changed_scalar_cells'];checks+=3
            flat=saved.reshape(-1,saved.shape[-1]);controlflat=represented.reshape(-1,saved.shape[-1]);field_ok=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))));assert field_ok==rec['field_constraints_pass'];checks+=1
            if rec['phase']=='validation':
                oldviol=int(np.count_nonzero((controlflat<lo)|(controlflat>hi)));newviol=int(np.count_nonzero((flat<lo)|(flat>hi)))
                exposures.append(dict(dataset=did,method=name,repeat=rec['repeat'],support_samples=len(idx),full_task_samples=cfg['phases']['validation']['phase_eligible_samples'],changed_input_samples=rec['changed_input_samples'],represented_field_violations=oldviol,watermarked_field_violations=newviol,watermark_added_field_violations=newviol-oldviol))
                cal=[run.read(run.OUT/'execution'/did/name/'calibration'/f'r{i}'/'record.json') for i in range(3)]
                if name!='Physics-aware':
                    expected=summarize_validation(rec['positive'],rec['unmarked_control'],rec['null_trials'],freeze_threshold(cal),.05)
                    for k,v in expected.items():
                        if k!='scope':assert rec['detection_validation'][k]==v,(did,name,k)
                    checks+=len(expected)
                else:
                    threshold=float(np.nextafter(max(c['unmarked_control']['score'] for c in cal),np.inf));assert rec['detection_validation']['threshold']==threshold and not rec['detection_validation']['conditional_rate_supported'];checks+=2
        if row['status']!='complete':continue
        # Replay every complete added pair, at first formal repetition, including failures.
        rec=next(r for r in rr if r['phase']=='validation' and r['repeat']==0);folder=run.OUT/'execution'/did/name/'validation/r0'
        a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context(did,'validation');method=run.make(name,did,'validation')
        root=__import__('hashlib').sha256(cfg['seed'].encode()).digest();label=f'{did}/validation/r0';key=__import__('hashlib').sha256(root+label.encode()+b'/key').digest();payload=__import__('hashlib').sha256(root+label.encode()+b'/payload').digest()[:8]
        if method.information_bits:payload=payload[:method.information_bits//8]
        if name=='Physics-aware':
            from watermark.neural_v12 import FIXED_PAYLOAD
            payload=FIXED_PAYLOAD
        with np.load(folder/'candidate.npz',allow_pickle=False) as f:saved=f['values']
        savedticks=rep.encode(saved).reshape(matrix.shape);side=run.read(folder/'side.json')
        positive=run.detect_case(method,matrix,savedticks,side,key,payload);control=run.detect_case(method,matrix,matrix,side,key,payload)
        assert positive==rec['positive'] and control==rec['unmarked_control'],(did,name,'detector replay')
        if name!='Physics-aware':
            null=rec['null_trials'][0];wrong=bytes.fromhex('00'*32)
            # Keys themselves are derived from the same saved protocol, never from expected bits.
            from watermark.benchmark.runner import derive
            wrong=derive(root,label+'/'+name+'/null/0')
            assert __import__('hashlib').sha256(wrong).hexdigest()==null['key_sha256']
            result=run.detect_case(method,matrix,matrix,side,wrong,payload)
            assert all(result[k]==null[k] for k in result),(did,name,'null replay');checks+=1
        candidate=a['values'].copy();candidate[idx]=saved;task=run.evaluate(did,candidate,'validation')
        with np.load(folder/'prediction.npz',allow_pickle=False) as f:np.testing.assert_allclose(task['prediction'],f['prediction'],rtol=1e-10,atol=1e-10)
        for k,v in task['metrics'].items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):assert np.isclose(v,rec['task_metrics'][k],rtol=1e-10,atol=1e-10),(did,name,k)
        checks+=3;replayed.append(dict(dataset=did,method=name,repeat=0,positive_control_null_replayed=True,task_replayed=True));print('REPLAYED',did,name,flush=True)
    for path in (run.OUT/'training').glob('*/*/summary.json'):
        r=run.read(path);assert r['steps']>0 and r['checkpoint_sha256']==run.sha(path.parent/'checkpoint.pt');checks+=1
    run.write(OUT/'replays.json',replayed);run.write(OUT/'exposure.json',exposures)
    audit=dict(audit_pass=True,registered_pairs=480,new_pairs=174,complete_pairs=summary['status_counts']['complete'],incompatible_pairs=summary['status_counts']['incompatible'],new_records_verified=records,artifact_hashes_verified=artifact_hashes,checks=checks,complete_added_pair_replays=len(replayed),formal_repetitions=summary['incremental_validation_records'],prior306_rows_unchanged=True,prior_seals=seals,seconds=time.monotonic()-started,unresolved_execution_errors=0,scope='All saved new records, file hashes, budgets and thresholds; one actual positive/control/null detector and task replay per complete added pair; not all null detectors independently replayed')
    run.write(OUT/'audit.json',audit)
    (OUT/'report.md').write_text('# v5独立复核\n\n'+json.dumps(audit,ensure_ascii=False,indent=2)+'\n\n复核覆盖所有新增记录的文件/预算/阈值；每个完整新增组合实际重放一次正例、干净控制、负例（Physics无错误密钥负例）和任务。未声称重放所有负例检测。\n')
    print(json.dumps(audit,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
