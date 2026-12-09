"""Serialization-only execution addendum for frozen CoverType v1.

Legacy capability dictionaries contain Python sets. Normalize their JSON form;
do not alter embedding, detection, support, budgets or selected thresholds.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_expansion_v1 as run

def normalize(value):
    if isinstance(value,set):return [normalize(v) for v in sorted(value,key=str)]
    if isinstance(value,dict):return {k:normalize(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [normalize(v) for v in value]
    return value

original_write=run.write
ADDENDUM=run.CFG/'serialization_addendum.json'

def write(path,value):
    value=normalize(value)
    if path.name=='record.json' and isinstance(value,dict) and value.get('method'):
        value=dict(value,execution_addendum_sha256=run.sha(ADDENDUM))
    original_write(path,value)

if __name__=='__main__':
    record=dict(scope='JSON capability-set normalization only; no scientific or algorithmic changes',
                parent_protocol_sha256=run.sha(run.CFG/'protocol.json'),
                file=str(Path(__file__).relative_to(ROOT)),sha256=run.sha(Path(__file__)),
                existing_records='20 successful development records and all zero records reused; four development records lacked JSON due to serializer exception')
    if ADDENDUM.exists():assert run.read(ADDENDUM)==record
    else:original_write(ADDENDUM,record)
    run.write=write
    run.main()
