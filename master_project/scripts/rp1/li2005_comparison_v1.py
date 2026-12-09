"""Incremental full-text-verified Li2005 replacement of Li-T family proxy."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as run
from scripts.rp1.covertype_expansion_v1_execute import normalize
from watermark.benchmark import li2005_numeric_v1 as li
original_write=run.write;original_seed=run.seed
CFG=run.CFG/'li2005.json'

def seed(*parts):
    if len(parts)==4 and parts[-1]=='payload':
        did,phase,repeat,_=parts
        return li.buyer_code(original_seed(did,phase,repeat,'key'),f'benchmark-buyer-{repeat}')
    return original_seed(*parts)

def instance(name,did,phase,x=None,ids=None):
    assert name==li.NAME
    return li.Li2005(run.context(did,phase)['ids'] if ids is None else ids)

def write(path,value):
    value=normalize(value)
    if path.name=='record.json' and value.get('method'):
        value=dict(value,li2005_protocol_sha256=run.sha(CFG),buyer=f"benchmark-buyer-{value['repeat']}")
        value['recipient_identified']=bool(value['positive'].get('payload_match') and value.get('validation',{}).get('detection_checks_pass'))
    original_write(path,value)

def combo(did):
    run.seed=seed;run.instance=instance;run.write=write
    return run.run_combo((did,li.NAME))

if __name__=='__main__':
    # New module intentionally added after parent freeze; all old file digests remain checked.
    run.check_frozen()
    files=[Path(__file__),Path(li.__file__),ROOT/'tests/test_li2005_numeric_v1.py',ROOT/'Fingerprinting Relational Databases Schemes and Specialties.pdf',ROOT/'reports/rp1_covertype_expansion_v1/sources/li2005.preflight.json']
    record=dict(parent_protocol_sha256=run.sha(run.CFG/'protocol.json'),method=li.NAME,datasets=['D24','D08','D17'],
        scope='section2/Figs1-2 main fingerprint algorithm; section5 collusion codes excluded',
        adaptation='S1..S5 independent HMAC-SHA256 counter outputs; 64-bit SHA256(key||buyer); gamma1 xi1 tau0.5; same budgets/support/calibration/tasks',
        replacement='Li-T-fingerprint remains historical CCS2003 mechanism diagnostic, not a second current baseline',
        frozen_files={str(p.relative_to(ROOT)):run.sha(p) for p in files})
    if CFG.exists():assert run.read(CFG)==record
    else:original_write(CFG,record)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(combo,d) for d in record['datasets']]):print(f.result(),flush=True)
