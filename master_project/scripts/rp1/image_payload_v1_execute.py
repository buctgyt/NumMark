"""Execution addendum: support both existing lattice representation classes.

Development exposed legacy Representation lacking tick_lower/tick_upper.
Derive the same bounds from frozen physical constraints/quantum. No algorithm,
data, parameter, threshold or saved successful result is changed.
"""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import image_payload_v1 as run

ADDENDUM = run.CFG/'representation_addendum.json'
base_write = run.write


def instance(name, c):
    rep = c['rep']
    lower = getattr(rep, 'tick_lower', np.ceil(c['lo']/rep.quantum))
    upper = getattr(rep, 'tick_upper', np.floor(c['hi']/rep.quantum))
    return run.methods.ImageMessage(name, c['ids'], fixed_column=c['fixed_column'],
        budget=c['budget'], lower=lower, upper=upper)


def write(path, value):
    if path.name == 'record.json' and 'execution' in path.parts:
        value = dict(value, execution_addendum_sha256=run.sha(ADDENDUM))
    base_write(path, value)


def install():
    if not ADDENDUM.exists():
        base_write(ADDENDUM, dict(version='representation-interface-v1',
            reason='Development-only AttributeError on legacy representation; physical bounds already frozen in mapping/metadata.',
            prior_successful_records_reused=12, algorithm_changed=False, validation_seen=False,
            underlying_protocol_sha256=run.sha(run.CFG/'protocol.json'),
            code_sha256=run.sha(Path(__file__))))
    assert run.read(ADDENDUM)['code_sha256'] == run.sha(Path(__file__))
    run.instance, run.write = instance, write


if __name__ == '__main__':
    install(); run.main()
