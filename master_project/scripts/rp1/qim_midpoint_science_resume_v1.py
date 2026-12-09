"""Adapt the nested HAR/RNA science evaluator to original/final views only.

Keep the frozen runner unchanged. Record and verify this adapter separately;
resume completed attack checkpoints rather than repeating attacks.
"""
from pathlib import Path
import argparse
import numpy as np
from qim_midpoint_joint_v1 import ROOT, CFG, OUT, A, u, m, build, run

ADDENDUM = CFG.parent/'science_adapter_addendum.json'


def prepare():
    assert not ADDENDUM.exists()
    checks=[]
    protocol=A.read(CFG)
    for did in ('D14','D21'):
        jobs=[j for j in protocol['jobs'] if j['dataset']==did]
        for job in jobs:
            c,o,policy,recs=build(job)
            c['did']=did
            control=m.export(c,c['x'],policy)
            for i,r in enumerate(recs):
                w=u.load(ROOT/r['saved_product'])['values']
                _,xs=u.views(c,control,w)
                derived=[u.se.derive(did,x,list(map(str,c['names']))) for x in xs]
                u.se.PAIRS=[('total',0,2)]
                historical=u.se.metrics(did,derived)['total']
                u.se.PAIRS=[('total',0,1)]
                current=u.se.metrics(did,[derived[0],derived[2]])['total']
                for key in historical:
                    np.testing.assert_allclose(current[key],historical[key],rtol=0,atol=0,equal_nan=True)
                checks.append(dict(config_id=job['config_id'],repeat=i,all_metrics_equal=True,
                                   identical_validity_mask=True))
            print('SCIENCE_ADAPTER_CHECK',did,job['parameter_value'],flush=True)
    sources={str(Path(__file__).resolve().relative_to(ROOT)):A.sha(Path(__file__))}
    u.write(ADDENDUM,dict(status='passed',parent_protocol_sha256=A.sha(CFG),sources=sources,checks=checks,
        reason='Nested scientific_existing_v1.metrics had a separate three-view PAIRS list. Select total original/final only. No scientific formula or fixed scoring scope changed.',
        no_attack_rerun=True,no_parameter_change=True,no_model_change=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','run']);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    if args.action=='prepare':prepare()
    else:
        a=A.read(ADDENDUM);assert a['status']=='passed' and a['parent_protocol_sha256']==A.sha(CFG)
        assert all(A.sha(ROOT/p)==h for p,h in a['sources'].items())
        u.se.PAIRS=[('total',0,1)]
        run(args.workers)
