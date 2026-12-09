"""TabularMark native supported partition-count adjustment, no new algorithm.

After detection-only diagnostics, before scientific evaluation, test bins on
the actual centidegree scale. k=500 creates bins far narrower than file precision.
"""
import native_precision_v9 as n
import numpy as np

def run():
    n.setup();cfg=n.registry();reg=n.ROOT/'configs/rp1/rp1_native_precision_tabular_v9.json'
    pts=[dict(id=f'ntm_p{p}_k{k}_n{nw}',method='TabularMark',p=p,k=k,nw=nw) for p,k in [(.01,2),(.02,2),(.02,4),(.05,10)] for nw in [100,300]]
    if not reg.exists():n.b.dump(reg,dict(points=pts,reason='Detection-only diagnosis: old k500 subintervals are narrower than .01C storage. Test native even partition counts tied to product step and two keyed sample sizes; no science outcomes used.',timing='after first extension correct-key detection began, before any v9 scientific outputs',new_algorithm=False))
    assert n.b.read(reg)['points']==pts
    if not any(r['origin']=='tabular_partition_extension' for r in cfg['points']):
        cfg['points'] += [dict(parameters=p,branch='rp1_native_precision_v9',origin='tabular_partition_extension') for p in pts];n.b.dump(n.REG,cfg)
    for yr in range(2013,2022):
        x=np.ascontiguousarray(n.X[n.YEARS==yr].T)
        for p in pts:
            if (n.OUT/'candidates'/p['id']/f'{yr}.json').exists():continue
            k=n.hostkey(n.KEY,p,yr);y=n.w.tm.embed(x,p['p'],p['nw'],k,f'daily/{yr}',p['k'])
            n.save_candidate(p,yr,y,{}, {},dict(branch='tabular_partition_extension',registry=str(reg.relative_to(n.ROOT)),registry_sha256=n.b.sha(reg)))
    n.refresh_manifest();print('native TabularMark coarse-bin extension COMPLETE',flush=True)

if __name__=='__main__':run()
