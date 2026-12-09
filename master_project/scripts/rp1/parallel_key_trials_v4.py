"""Process-based execution of the unchanged per-family null experiment.

AK returns the exact detection_protocol.key_trials list using family processes.
Every other method calls the original serial function directly. This is a new
execution implementation, not a claim that the frozen serial implementation is
unchanged. Fork inherits each record's read-only arrays and detector; workers
return ordered two-input families. Optional provenance is a separate JSONL file.
"""
from pathlib import Path
import fcntl,hashlib,json,multiprocessing,os,sys,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from watermark.benchmark.runner import derive,detect_case
from watermark.benchmark.detection_protocol import key_trials as serial_key_trials
_STATE=None
_LAST_EXECUTION=None

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def implementation_metadata(count=None,max_workers=12):
    workers=min(int(max_workers),int(count)) if count is not None else int(max_workers)
    if not 1<=workers<=12:raise ValueError('Per-record process count must be between1and12')
    return {'implementation':'parallel-AK-key-family-v4','parallelized_methods':['AK'],'other_methods':'direct original serial key_trials fallback','source_path':str(Path(__file__).relative_to(ROOT)),
        'source_sha256':sha(__file__),'serial_reference_path':'src/watermark/benchmark/detection_protocol.py',
        'serial_reference_sha256':sha(ROOT/'src/watermark/benchmark/detection_protocol.py'),
        'detector_and_derivation_source_sha256':sha(ROOT/'src/watermark/benchmark/runner.py'),
        'start_method':'fork','worker_processes':workers,'family_count':count,
        'ordering':'family0unmarked, family0marked, family1unmarked, family1marked, ...',
        'contract':'same derive(root,label/family), same two detect_case calls, same finite-score validation and returned dictionaries; only independent-family execution differs'}

def _family(i):
    if _STATE is None:raise RuntimeError('Forked family worker missing immutable state')
    method,original,saved,side,payload,root,label=_STATE
    key=derive(root,f'{label}/{i}');rows=[]
    for source,values in (('unmarked',original),('marked',saved)):
        decoded=detect_case(method,original,values,side,key,payload)
        if not np.isfinite(decoded['score']):raise ValueError('Nonfinite null detection score')
        rows.append({'family':i,'input':source,'key_sha256':hashlib.sha256(key).hexdigest(),**decoded})
    return rows

def _log(metadata):
    path=os.environ.get('RP1_PARALLEL_KEY_TRIALS_LOG')
    if not path:return
    dest=Path(path);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps(metadata,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
        fcntl.flock(f,fcntl.LOCK_UN)

def key_trials(method,original,saved,side,payload,root,label,count,max_workers=12):
    global _STATE,_LAST_EXECUTION
    if count<1:raise ValueError('Positive number of key families required')
    if getattr(method,'name',None)!='AK':
        metadata=implementation_metadata(count,max_workers);started=time.monotonic()
        rows=serial_key_trials(method,original,saved,side,payload,root,label,count)
        metadata.update(implementation='original-serial-fallback-v4',start_method='serial-reference',worker_processes=0,parent_pid=os.getpid(),label=label,returned_rows=len(rows),seconds=time.monotonic()-started)
        _LAST_EXECUTION=metadata;_log(metadata)
        return rows
    if _STATE is not None:raise RuntimeError('Concurrent key_trials calls in one parent process are unsupported')
    if 'fork' not in multiprocessing.get_all_start_methods():raise RuntimeError('Exact registered fork execution required')
    metadata=implementation_metadata(count,max_workers);started=time.monotonic()
    _STATE=(method,original,saved,side,payload,root,label)
    try:
        with ProcessPoolExecutor(max_workers=metadata['worker_processes'],mp_context=multiprocessing.get_context('fork')) as pool:
            # map preserves family order, independent of worker completion order.
            groups=list(pool.map(_family,range(count),chunksize=1))
        rows=[r for group in groups for r in group]
    finally:_STATE=None
    metadata.update(parent_pid=os.getpid(),label=label,returned_rows=len(rows),seconds=time.monotonic()-started)
    _LAST_EXECUTION=metadata;_log(metadata)
    return rows

def last_execution():
    return None if _LAST_EXECUTION is None else dict(_LAST_EXECUTION)
