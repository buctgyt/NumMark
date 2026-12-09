"""Frozen single-table SQL workload over existing D01 watermark artifacts."""
from pathlib import Path
import sys, sqlite3, argparse, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import evaluation_revision_v1 as u
OUT=ROOT/'results/rp1_relational_query_v1'; REPORT=ROOT/'reports/rp1_relational_query_v1'
CFG=ROOT/'configs/rp1/relational_query_v1/protocol.json'
INDEX=ROOT/'reports/rp1_zero_cluster_v1/use_impact_main_table.csv'

def design(a):
    x=a['values'][(a['split']==0)&a['eligible']]
    lo,hi=map(float,np.quantile(x[:,0],[.25,.75]));bill=float(np.median(x[:,1]))
    queries=[dict(id='limit_range',where=f'LIMIT_BAL >= {lo!r} AND LIMIT_BAL < {hi!r}',kind='range',lo=float(lo),hi=float(hi)),
             dict(id='bill_high',where=f'BILL_AMT1 >= {bill!r}',kind='bill',threshold=bill),
             dict(id='payment_zero',where='PAY_AMT1 = 0',kind='zero'),
             dict(id='bill_negative',where='BILL_AMT1 < 0',kind='negative')]
    for q in queries:
        q['selection_sql']='SELECT id FROM credit WHERE '+q['where']+' ORDER BY id'
        q['aggregate_sql']='SELECT COUNT(*), SUM(BILL_AMT1), AVG(BILL_AMT1), SUM(PAY_AMT1), AVG(PAY_AMT1) FROM credit WHERE '+q['where']
    groups=[dict(id='protected_education',expression='education',kind='education'),
            dict(id='mutable_limit_bin',expression=f'CASE WHEN LIMIT_BAL < {lo!r} THEN 0 WHEN LIMIT_BAL < {hi!r} THEN 1 ELSE 2 END',kind='limit_bin',lo=float(lo),hi=float(hi))]
    for g in groups:
        g['sql']='SELECT '+g['expression']+' AS g, COUNT(*), SUM(BILL_AMT1), AVG(BILL_AMT1), SUM(PAY_AMT1), AVG(PAY_AMT1) FROM credit GROUP BY g ORDER BY g'
        g['membership_sql']='SELECT id, '+g['expression']+' AS g FROM credit ORDER BY id'
    return dict(queries=queries,groups=groups,metrics=['count','bill_sum','bill_avg','payment_sum','payment_avg'])

def constraints(x,ids):
    finite=np.isfinite(x)
    return dict(nonfinite_cells=int((~finite).sum()),fractional_cells=int(np.count_nonzero(finite&(x!=np.rint(x)))),
                invalid_limit_rows=int(np.count_nonzero(x[:,0]<1)),negative_payment_cells=int(np.count_nonzero(x[:,7:]<0)),
                duplicate_ids=len(ids)-len(set(map(str,ids))),rows=len(ids))

def evaluate(x,ids,education,names,workload):
    assert np.isfinite(x).all(), 'Do not silently map nonfinite input to SQL NULL'
    conn=sqlite3.connect(':memory:')
    try:
        conn.execute('CREATE TABLE credit (id TEXT PRIMARY KEY, education TEXT, '+', '.join('"'+str(n)+'" REAL NOT NULL' for n in names)+')')
        conn.executemany('INSERT INTO credit VALUES ('+','.join(['?']*(len(names)+2))+')',
                         [(str(i),str(e),*map(float,v)) for i,e,v in zip(ids,education,x)])
        result={'selections':{},'groups':{},'constraints':constraints(x,ids)}
        for q in workload['queries']:
            result['selections'][q['id']]=dict(ids=[r[0] for r in conn.execute(q['selection_sql'])],aggregate=list(conn.execute(q['aggregate_sql']).fetchone()))
        for g in workload['groups']:
            result['groups'][g['id']]=dict(aggregates={str(r[0]):list(r[1:]) for r in conn.execute(g['sql'])},membership={r[0]:str(r[1]) for r in conn.execute(g['membership_sql'])})
        return result
    finally:conn.close()

def aggregate_delta(a,b):
    # Empty SQL SUM/AVG are NULL, not zero; relative errors at zero are undefined.
    result=[]
    for av,bv in zip(a,b):
        result.append(dict(reference=av,candidate=bv,delta=None if av is None or bv is None else bv-av,
                           relative_abs=None if av in (None,0) or bv is None else abs(bv-av)/abs(av),equal=av==bv))
    return result

def contrast(a,b):
    selections={};groups={}
    for name,old in a['selections'].items():
        new=b['selections'][name];aa=set(old['ids']);bb=set(new['ids']);intersection=len(aa&bb)
        selections[name]=dict(reference_count=len(aa),candidate_count=len(bb),removed=len(aa-bb),added=len(bb-aa),
            symmetric_difference=len(aa^bb),jaccard=intersection/len(aa|bb) if aa|bb else 1.,
            precision=intersection/len(bb) if bb else None,recall=intersection/len(aa) if aa else None,
            aggregate=aggregate_delta(old['aggregate'],new['aggregate']))
    for name,old in a['groups'].items():
        new=b['groups'][name];assert set(old['membership'])==set(new['membership'])
        groups[name]=dict(changed_memberships=sum(v!=new['membership'][k] for k,v in old['membership'].items()),
            aggregates={k:aggregate_delta(old['aggregates'].get(k,[0,None,None,None,None]),new['aggregates'].get(k,[0,None,None,None,None])) for k in sorted(set(old['aggregates'])|set(new['aggregates']))})
    values=[v for q in selections.values() for v in q['aggregate']]+[v for g in groups.values() for vs in g['aggregates'].values() for v in vs]
    return dict(selections=selections,groups=groups,selection_changes=sum(q['symmetric_difference'] for q in selections.values()),
                group_changes=sum(g['changed_memberships'] for g in groups.values()),aggregate_changed=sum(not v['equal'] for v in values),
                aggregate_values=len(values),constraints_reference=a['constraints'],constraints_candidate=b['constraints'])

def prepare():
    assert not CFG.exists(),'Protocol already frozen'
    index=u.rows(INDEX);a=u.npload(u.directory('D01')/'prepared.npz');u.read(u.directory('D01')/'metadata.json')
    val=np.flatnonzero((a['split']==3)&a['eligible']);jobs=[]
    assert len(val)==6005
    for row in index:
        if row['dataset']!='D01' or row['group']=='zero_watermark' or not row['normalized_records']:continue
        for p,r,n in u.triples(row):
            ca=u.npload((ROOT/p).parent/'candidate.npz',r);cr,ctrl=u.control(ROOT/n['control_record'])
            assert np.array_equal(ca['indices'],ctrl['indices']) and set(ca['indices'])<=set(val)
            assert len(np.unique(ca['indices']))==len(ca['indices'])
            jobs.append(dict(method=row['method'],repeat=r['repeat'],record=p,control=n['control_record'],detection_pass=n['detection_pass'],
                             full_message_recovered=n['full_message_recovered'],information_bits=n['information_bits'],original_required=n['original_required'],side_bytes=n['side_bytes']))
    assert len(jobs)==81 and len(set(j['method'] for j in jobs))==27
    for p in [Path(__file__),ROOT/'tests/test_relational_query_v1.py',ROOT/'scripts/rp1/relational_query_verify_v1.py']:u.evidence(p)
    u.write(CFG,dict(version='relational-query-v1',dataset='D01',jobs=jobs,workload=design(a),sources=u.SOURCES,
        definition_source='https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients',
        input='13 mutable integer money fields; ID, AGE, categorical fields, target, split and group IDs are immutable. SQL uses only education as a protected grouping field.',
        constraints='Finite; integer monetary units; LIMIT_BAL>=1; PAY_AMT1..6>=0; unique ID; saved support indices unique and from validation. Negative BILL_AMT allowed. No invented accounting or cross-field inequality.',
        thresholds='Training-only quartiles of LIMIT_BAL and median BILL_AMT1; natural sign and zero predicates. No validation-dependent query or tolerance selection.',
        scopes='Full6005 and actual support512/6005; do not rank different support sizes. Query input includes raw rows outside support.',
        controls='raw->represented; represented->watermarked; raw->watermarked; three saved repeats, no new embedding.',
        verdict='Exact preservation is an explicitly defined software-output scenario, not a general application tolerance. Report actual deltas without arbitrary usability thresholds.',
        limitations='Single-table range selection, filtered and grouped count/sum/avg only; no JOIN, foreign keys, transactions, or query-performance benchmark.',
        zero='Six methods leave the table unchanged; reuse the clean query output, no six-fold repeated SQL workload or zero-watermark robustness.',
        packages=dict(numpy=np.__version__,sqlite=sqlite3.sqlite_version),new_embeddings=0,new_models=0))
    print('FROZEN',len(jobs),len(u.SOURCES),flush=True)

def lock():
    c=u.read(CFG)
    for p,h in c['sources'].items():assert u.sha(ROOT/p)==h,p
    return c

def inputs(job,a,val):
    ca=u.npload((ROOT/job['record']).parent/'candidate.npz');_,ctrl=u.control(ROOT/job['control'])
    support=ca['indices'];raw=a['values'][val].copy();represented=raw.copy();marked=raw.copy()
    positions=np.searchsorted(val,support);assert np.array_equal(val[positions],support)
    represented[positions]=ctrl['represented'];marked[positions]=ca['values']
    return support,positions,raw,represented,marked

def run():
    cfg=lock();a=u.npload(u.directory('D01')/'prepared.npz');val=np.flatnonzero((a['split']==3)&a['eligible'])
    names=a['field_names'];ids=a['row_ids'][val];edu=a['protected_categorical'][val,1];rows=[];t=time.monotonic()
    clean=evaluate(a['values'][val],ids,edu,names,cfg['workload']);u.write(OUT/'clean_queries.json',clean)
    protected=['row_ids','protected_numeric','protected_categorical','target','group_ids','split']
    for job in cfg['jobs']:
        support,pos,raw,rep,marked=inputs(job,a,val)
        scopes={}
        for scope,ix in [('full',np.arange(len(val))),('support',pos)]:
            outputs={label:evaluate(x[ix],ids[ix],edu[ix],names,cfg['workload']) for label,x in [('raw',raw),('represented',rep),('watermarked',marked)]}
            scopes[scope]=dict(rows=len(ix),outputs=outputs,contrasts={label:contrast(outputs[aa],outputs[bb]) for label,aa,bb in [('representation','raw','represented'),('watermark','represented','watermarked'),('total','raw','watermarked')]})
        record=dict(**job,support_rows=len(support),full_rows=len(val),scopes=scopes,protocol_sha256=u.sha(CFG),
                    protected_fields=protected,protected_fields_status='reused unchanged from canonical prepared table; watermark artifact contains only numeric values and indices',
                    outside_support_unchanged=bool(np.array_equal(marked[np.setdiff1d(np.arange(len(val)),pos)],raw[np.setdiff1d(np.arange(len(val)),pos)])))
        p=OUT/'records'/job['method']/f'r{job["repeat"]}.json';u.write(p,record)
        for scope,v in scopes.items():
            for kind,c in v['contrasts'].items():
                cc=c['constraints_candidate'];rows.append(dict(method=job['method'],repeat=job['repeat'],scope=scope,contrast=kind,rows=v['rows'],support_rows=len(support),
                    detection_pass=job['detection_pass'],full_message_recovered=job['full_message_recovered'],information_bits=job['information_bits'],side_bytes=job['side_bytes'],original_required=job['original_required'],
                    selection_changes=c['selection_changes'],group_changes=c['group_changes'],aggregate_changed=c['aggregate_changed'],aggregate_values=c['aggregate_values'],
                    constraints_pass=not any(cc[k] for k in cc if k!='rows'),record=u.rel(p)))
    u.csvwrite(REPORT/'query_results.csv',rows)
    u.write(OUT/'execution_receipt.json',dict(saved_artifacts_reused=len(cfg['jobs']),compatible_methods=27,dataset='D01',query_contrasts=len(rows),new_embeddings=0,new_models=0,seconds=time.monotonic()-t,protocol_sha256=u.sha(CFG)))
    print('DONE',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args();globals()[args.action]()
