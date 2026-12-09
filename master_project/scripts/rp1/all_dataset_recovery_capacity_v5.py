"""Final targeted capacity/field profiles; no new or duplicated observations."""
from pathlib import Path
import sys,json,numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_precision_v3 as ev
prev,v1,audit=ev.prev,ev.v1,ev.audit
old_context=prev.context

def context(row,phase,expand=False):
    c,o=old_context(row,phase,expand)
    if expand and 'a' in c and c['a']['values'].ndim==2 and len(c['x'])<8192:
        a=c['a'];idx=np.flatnonzero(a.get('eligible',np.ones(len(a['values']),bool)))[:32768]
        raw=a['values'][idx];ticks=c['rep'].encode(raw)
        from scripts.rp1.coverage_scale_v1 import mapping_ids
        c.update(idx=idx,raw=raw,ticks=ticks,represented=c['rep'].decode(ticks).astype(raw.dtype),x=ticks.reshape(-1,raw.shape[-1]),ids=mapping_ids(a,row['dataset'],idx,raw.shape),input_scope='full_real_dataset_capacity_check_up_to32768')
    return c,o

def make(row,phase,spec):
    prev.context=context
    if row['method']=='Gort2017-adapted':
        from watermark.benchmark.image_payload_v3 import CachedGort
        c,_=context(row,phase,True);cols=spec['columns'];q=c['rep'].quantum[cols]
        o=CachedGort(c['ids'],fixed_column=0,budget=np.full(len(cols),spec['budget_ticks']),lower=np.ceil(c['lo'][cols]/q),upper=np.floor(c['hi'][cols]/q))
        return c,prev.refine.FieldSubset(o,cols)
    return prev.make(row,phase,spec)

def profiles(row):
    name=row['method'];c,_=old_context(row,'development');q=c['rep'].quantum;x=c['x']
    eligible=np.flatnonzero(c['rep'].std>0);safe=np.flatnonzero((x.min(0)>=np.ceil(c['lo']/q)+8)&(x.max(0)<=np.floor(c['hi']/q)-8)&(c['rep'].std>0))
    best=int((safe if len(safe) else eligible)[np.argmax(c['rep'].std[safe if len(safe) else eligible]/q[safe if len(safe) else eligible])])
    if name=='Sion':return [dict(mode='fields',columns=eligible.tolist(),budget_ticks=10000,group_length=g,expand=True) for g in [8,16]]
    if name=='Ontology-guided':return [dict(mode='fields',columns=[best],budget_ticks=k,iterations=4096,expand=True) for k in [1000,5000]]
    if name=='DCT2010-relational-adapted':return [dict(mode='fields',columns=eligible.tolist(),budget_ticks=10,group_size=k,expand=True) for k in [16,8]]
    return [dict(mode='fields',columns=cols,budget_ticks=1000,expand=name not in ['SCPW','NSHGW','Farfoura-PEE','GAHSW']) for cols in [[best],(safe if len(safe) else eligible).tolist()]]

def work(row):
    root=v1.output(row);base=audit.read(root/'summary.json');dest=root/'capacity_v5'
    if base['status'] in ('zero_ber','requires_input_adaptation'):return base
    trials=[];checks=[];chosen=None;ev.make=make
    try:
        specs=profiles(row);audit.write(dest/'plan.json',dict(specs=specs,policy='real input capacity and fixed field selection; full dataset mode not independent input validation; exploratory reused-credential checks'))
        for k,spec in enumerate(specs):
            path=dest/'development'/f'p{k}';rs=[ev.evaluate(row,'development',i,spec,path/f'r{i}') for i in range(3)]
            trials.extend(dict(spec=spec,ber=r.get('decoded',{}).get('ber'),field_constraints_pass=r.get('field_constraints_pass'),error=r.get('error'),record=str((path/f'r{i}/record.json').relative_to(ROOT))) for i,r in enumerate(rs))
            if all(v1.qualified(r) for r in rs):chosen=spec;break
        if chosen:checks=[ev.evaluate(row,'validation',i,chosen,dest/'validation'/f'r{i}') for i in range(3)]
        r=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if checks and all(v1.qualified(z) for z in checks) else 'unresolved',configuration_source='capacity_v5',selected_spec=chosen,development=trials,checks=checks,source_row=row)
    except Exception as e:r=dict(dataset=row['dataset'],method=row['method'],status='unresolved',error=repr(e),development=trials)
    audit.write(dest/'summary.json',r)
    if r['status']=='zero_ber':audit.write(root/'summary.json',r)
    return r

if __name__=='__main__':
    names={'Sion','Ontology-guided','DCT2010-relational-adapted','Zhang2011-numeric-adapted','Sardroudi2010-adapted','Gort2017-adapted','SCPW','WATERMILL','HGW','Huang2009-cluster-adapted','Li2005-adapted'}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for f in as_completed([pool.submit(work,r) for r in v1.b.rows() if r['method'] in names]):
            try:r=f.result();print(json.dumps({k:r.get(k) for k in ('dataset','method','status','error')},ensure_ascii=False),flush=True)
            except Exception as e:print(repr(e),flush=True)
