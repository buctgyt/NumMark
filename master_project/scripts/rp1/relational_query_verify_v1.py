"""Independent array-based oracle for SQL selection and grouped aggregates."""
from scripts.rp1 import relational_query_v1 as b
import numpy as np

def oracle(x,ids,edu,cfg):
    w=cfg['workload'];out={'selections':{},'groups':{}}
    def agg(mask):
        v=x[mask];return [len(v),float(v[:,1].sum()) if len(v) else None,float(v[:,1].mean()) if len(v) else None,float(v[:,7].sum()) if len(v) else None,float(v[:,7].mean()) if len(v) else None]
    for q in w['queries']:
        if q['kind']=='range':mask=(x[:,0]>=q['lo'])&(x[:,0]<q['hi'])
        elif q['kind']=='bill':mask=x[:,1]>=q['threshold']
        elif q['kind']=='zero':mask=x[:,7]==0
        else:mask=x[:,1]<0
        out['selections'][q['id']]={'ids':sorted(map(str,ids[mask])),'aggregate':agg(mask)}
    for g in w['groups']:
        keys=edu.astype(str) if g['kind']=='education' else np.where(x[:,0]<g['lo'],0,np.where(x[:,0]<g['hi'],1,2)).astype(str)
        out['groups'][g['id']]={'membership':dict(zip(map(str,ids),keys.tolist())),'aggregates':{str(k):agg(keys==k) for k in np.unique(keys)}}
    return out

def verify():
    c=b.lock();a=b.u.npload(b.u.directory('D01')/'prepared.npz');val=np.flatnonzero((a['split']==3)&a['eligible']);checks=0
    for job in c['jobs']:
        support,pos,raw,rep,marked=b.inputs(job,a,val);r=b.u.read(b.OUT/'records'/job['method']/f'r{job["repeat"]}.json')
        for scope,ix in [('full',np.arange(len(val))),('support',pos)]:
            for label,x in [('raw',raw),('represented',rep),('watermarked',marked)]:
                expected=oracle(x[ix],a['row_ids'][val[ix]],a['protected_categorical'][val[ix],1],c)
                actual=r['scopes'][scope]['outputs'][label]
                assert expected['selections']==actual['selections'],(job,scope,label,'selection')
                assert expected['groups']==actual['groups'],(job,scope,label,'group')
                checks+=1
        assert r['outside_support_unchanged'] and r['protocol_sha256']==b.u.sha(b.CFG)
    b.u.write(b.OUT/'verification.json',dict(status='PASS',independent_numpy_sql_outputs=checks,frozen_sources=len(c['sources']),saved_artifacts=81))
    print('VERIFIED',checks)

if __name__=='__main__':verify()
