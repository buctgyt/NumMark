"""Task-output schema correction; frozen watermark experiment remains unchanged."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import coverage_scale_v1 as run
DATASETS=('D01','D11','D12','D14','D15')
CFG=run.CFG/'task_output_addendum.json'
original_task=run.task_result;original_write=run.write


def task_result(did,phase,candidate,size=0,processed=False):
    if did not in DATASETS:return original_task(did,phase,candidate,size,processed)
    t=time.monotonic();r=run.evaluate(did,phase,candidate,size)
    baseline=run.control(did,phase,size)[1]['represented_prediction']
    pred,affected=np.asarray(r.pop('prediction')),r.pop('affected')
    delta=pred-baseline
    assert pred.ndim==baseline.ndim==1
    # D01 fixed logistic returns probabilities; other four return model class labels.
    labels=pred>=.5 if did=='D01' else pred
    base_labels=baseline>=.5 if did=='D01' else baseline
    r.update(affected_scored_samples=int(affected.sum()),prediction_change_rmse=float(np.sqrt(np.mean(delta**2))),
        affected_prediction_change_rmse=float(np.sqrt(np.mean(delta[affected]**2))) if affected.any() else None,
        prediction_change_max=float(abs(delta).max()),seconds=time.monotonic()-t,
        class_flips=int(np.count_nonzero(labels!=base_labels)),
        task_output_kind='binary probability at frozen0.5' if did=='D01' else 'predicted class label; numeric label RMSE is descriptive only')
    return r,pred


def write(path,value):
    if path.name=='record.json' and value.get('method') and value.get('dataset') in DATASETS:
        value=dict(value,task_output_addendum_sha256=run.sha(CFG))
    original_write(path,value)


def execute(did):
    run.task_result=task_result;run.write=write
    result=run.combo(('direct',did,run.li.NAME,0))
    partial=run.read(CFG)['partial_artifacts_before_recovery']
    for f,h in partial.items():
        if f'/{did}/' in f:assert run.sha(ROOT/f)==h, 'Deterministic saved embedding changed during recovery'
    return result


if __name__=='__main__':
    run.check_frozen()
    partial={str(p.relative_to(ROOT)):run.sha(p) for d in DATASETS
        for p in (run.profile(d,run.li.NAME)/'development/r0').glob('*') if p.is_file()}
    config=dict(parent_protocol_sha256=run.sha(run.CFG/'protocol.json'),datasets=DATASETS,
        reason='five development task summaries assumed 2D probabilities; actual outputs are 1D probabilities or class labels',
        change='class flips use >=0.5 only for D01 fixed logistic; other four compare returned class labels',
        unchanged='data, support, model, embedding, projection, keys, payload, detector, null families, threshold protocol',
        code_sha256=run.sha(Path(__file__)),partial_artifacts_before_recovery=partial)
    if CFG.exists():assert run.read(CFG)==run.v9.clean(config)
    else:original_write(CFG,config)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(execute,d) for d in DATASETS]):print(f.result(),flush=True)
