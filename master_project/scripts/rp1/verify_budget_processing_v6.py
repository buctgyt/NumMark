"""Independent array, detector and fixed-task replay of new validation artifacts."""
from pathlib import Path
import json,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import budget_processing_v6 as b
from scripts.rp1.numerical_methods_v2 import read,write,sha
from scripts.rp1.report_budget_processing_v6 import equal
from watermark.benchmark.runner import detect_case
from watermark.benchmark.detection_protocol import summarize_validation,freeze_threshold
def check(path):
    r=b.verify_record(path);d,m=r['dataset'],r['method'];a,meta,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=b.context(d,'validation')
    _,_,key,payload=b.keys(d,m,'validation',r['repeat'])
    if 'budget_cap' in r:
        cap=r['budget_cap'];saved=b.readnp(path.parent/'candidate.npz');assert np.array_equal(idx,saved['indices'])
        val=saved['values'];decoded=rep.encode(val).reshape(matrix.shape);meth=b.method(d,m,'validation',cap);side=read(path.parent/'side.json')
        equal(r['positive'],detect_case(meth,matrix,decoded,side,key,payload))
        equal(r['unmarked_control'],detect_case(meth,matrix,matrix,side,key,payload))
        bound=np.minimum(cap,np.floor(.01*rep.std/rep.quantum+1e-10))
        assert np.array_equal(decoded,np.rint(decoded))
        equal(r['budget_pass'],bool((abs(decoded-matrix)<=bound).all()))
        sd=np.where(rep.std==0,1,rep.std)
        equal(r['watermark_normalized_rmse'],float(np.sqrt(np.mean(((val-represented)/sd)**2))))
        full=a['values'].copy();full[idx]=val;task=b.evaluate(d,full,'validation')
        equal(r['task_metrics'],task['metrics'])
        assert np.array_equal(task['prediction'],b.readnp(path.parent/'prediction.npz')['prediction'])
        cal=[read(ROOT/p) for p in r['calibration_records']]
        equal(r['detection_validation']['threshold'],freeze_threshold(cal))
        kind='budget'
    else:
        op=r['operation'];saved=b.readnp(path.parent/'processed.npz');pos=saved['positions'];ret=saved['indices']
        assert np.array_equal(ret,idx[pos]) and np.array_equal(saved['public_ids'],a['row_ids'][ret])
        source=ROOT/r['source_record'];old=read(source);marked=b.readnp(source.parent/'candidate.npz')['values'];side=read(source.parent/'side.json')
        if op.startswith('q'):
            factor=int(op[1:]);assert len(pos)==len(idx)
            cv=(np.rint(represented/rep.quantum/factor)*factor*rep.quantum).astype(a['values'].dtype)
            mv=(np.rint(marked/rep.quantum/factor)*factor*rep.quantum).astype(a['values'].dtype)
        else:
            import hashlib
            order=sorted(range(len(idx)),key=lambda j:hashlib.sha256(f'v6/retain/{d}/{a["row_ids"][idx[j]]}'.encode()).digest())
            expect=np.sort(order[:int(np.floor(int(op[4:])/100*len(idx)))]);assert np.array_equal(expect,pos)
            cv=represented[pos];mv=marked[pos]
        assert np.array_equal(cv,saved['unmarked']) and np.array_equal(mv,saved['marked'])
        assert mv.shape[1:]==marked.shape[1:] # whole records/windows, unchanged order
        sd=np.where(rep.std==0,1,rep.std)
        equal(r['processing_control_normalized_rmse'],float(np.sqrt(np.mean(((cv-represented[pos])/sd)**2))))
        equal(r['watermark_vs_processed_control_normalized_rmse'],float(np.sqrt(np.mean(((mv-cv)/sd)**2))))
        cc=np.rint(cv/rep.quantum).reshape(-1,matrix.shape[-1]);mc=np.rint(mv/rep.quantum).reshape(cc.shape)
        meth=b.method(d,m,'validation',10)
        if r['detection_validation']:
            equal(r['positive'],detect_case(meth,cc,mc,side,key,payload))
            equal(r['unmarked_control'],detect_case(meth,cc,cc,side,key,payload))
            equal(r['detection_validation']['threshold'],old['detection_validation']['threshold'])
        else:
            try:detect_case(meth,cc,mc,side,key,payload)
            except (IndexError,ValueError) as exc:assert type(exc).__name__==r['detector_limitation']['type']
            else:raise AssertionError('Unsupported claim did not reproduce')
        # Replay inference even for retained records, then select corresponding rows.
        fs=a['values'].copy();fs[ret]=mv;fc=a['values'].copy();fc[ret]=cv
        tm=b.evaluate(d,fs,'validation');tc=b.evaluate(d,fc,'validation')
        arrays=b.readnp(path.parent/'prediction.npz')
        if op.startswith('keep'):
            mp=tm['prediction'][pos];cp=tc['prediction'][pos]
            equal(r['task_metrics'],b.selected_metrics(d,a,tm['prediction'],pos,idx))
            equal(r['processed_control_task_metrics'],b.selected_metrics(d,a,tc['prediction'],pos,idx))
        else:
            mp=tm['prediction'];cp=tc['prediction'];equal(r['task_metrics'],tm['metrics']);equal(r['processed_control_task_metrics'],tc['metrics'])
        assert np.array_equal(mp,arrays['marked_prediction'])
        assert np.array_equal(cp,arrays['processed_control_prediction'])
        kind='processing'
    if r.get('detection_validation'):
        equal(r['detection_validation'],summarize_validation(r['positive'],r['unmarked_control'],r['null_trials'],r['detection_validation']['threshold']))
    return dict(path=b.rel(path),sha256=sha(path),kind=kind,status='pass')
def main():
    cfg=b.lock()
    paths=list((b.OUT/'budget').glob('*/*/cap*/validation/r*/record.json'))+list((b.OUT/'processing').glob('*/*/*/r*/record.json'))
    assert len(paths)==108,len(paths)
    rows=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        fs=[pool.submit(check,p) for p in paths]
        for f in as_completed(fs):rows.append(f.result())
    out=dict(status='pass',records=len(rows),new_budget_validation=48,processed_validation=60,
        source_files_rehashed=len(cfg['source_files']),checks=['artifact hashes','operation arrays and preserved IDs','whole retained windows',
        'positive and correct-key unmarked detector replay','unsupported receiver error replay','calibration-only or source threshold',
        'all conditional family summaries recomputed','fixed-model task inference replay including retained subset','saved predictions bitwise equal'],
        scope='existing 199 wrong-key results summarized and hashed; no second full negative simulation; independent checker replays positives/tasks',records_detail=rows)
    write(ROOT/'reports/rp1_budget_processing_v6/verification.json',out);print(json.dumps({k:v for k,v in out.items() if k!='records_detail'},ensure_ascii=False))
if __name__=='__main__':main()
