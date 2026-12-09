"""AK public-ID wrapper construction repair; no algorithm or decision changes."""
from pathlib import Path
import argparse, copy
import numpy as np
from scripts.rp1 import hydraulic_robustness_v1 as run
from watermark.benchmark.numerical_adapters_v2 import NumericalMethod

CFG=run.ROOT/'configs/rp1/hydraulic_robustness_v1/receiver_addendum.json'
original_receiver=run.receiver

def receiver(name,positions):
    c=run.context(name)
    if name!='AK' or len(positions)==len(c['idx']):return original_receiver(name,positions)
    meth=run.method(name);core=copy.copy(meth.method)
    rows=(positions[:,None]*c['raw'].shape[1]+np.arange(c['raw'].shape[1])[None,:]).ravel()
    core.rows=np.asarray(c['ids'])[rows]
    return NumericalMethod(core,meth.ds),'original AK receiver with retained public numeric row IDs'

def prepare():
    rec=dict(base_protocol_sha256=run.sha(run.CFG),code_path=run.rel(Path(__file__)),code_sha256=run.sha(Path(__file__)),
        reason='copy.copy(NumericalMethod) recurses through __getattr__; construct same wrapper around copied AK core instead',
        algorithm_changed=False,parameters_changed=False,threshold_changed=False,affected='AK keep75/keep50 only; precision results reused',
        no_result_selection=True)
    if CFG.exists():assert run.read(CFG)==rec
    else:run.write(CFG,rec)

def execute():
    run.lock();prepare();run.receiver=receiver
    for op in ('keep75','keep50'):
        for r in range(3):
            rec=run.one('AK',op,r);rec['receiver_addendum_sha256']=run.sha(CFG)
            run.write(run.OUT/'processing'/run.DID/'AK'/op/f'r{r}'/'record.json',rec)

if __name__=='__main__':execute()
