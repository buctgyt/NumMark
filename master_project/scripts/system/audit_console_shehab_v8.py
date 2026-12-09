"""Read-only audit of saved Shehab outputs; no embed, optimizer or attack execution.

Reconstruct partition statistics and votes independently. Private credentials are
read locally for identity verification and never written to audit outputs.
"""
import csv
import hashlib
import io
import json
import sqlite3
from decimal import Decimal
from pathlib import Path
import numpy as np
from scipy.special import expit, ndtr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/system_maintenance/console_method_audit_v8'
STORES = ['system_console_joint_v5', 'system_console_joint_v6']


def sha(b): return hashlib.sha256(b).hexdigest()
def dump(name, obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def write_csv(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(raw):
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'),newline='')))
    return rows[0],[r for r in rows[1:] if r and any(v.strip() for v in r)]
def state(c):
    return {t:sha(json.dumps(c.execute(f'SELECT * FROM {t} ORDER BY 1').fetchall(),default=lambda x:sha(x) if isinstance(x,bytes) else x,sort_keys=True).encode()) for t in ['plans','executions','execution_links','execution_assessments','execution_artifacts','robustness_plans','robustness_runs','robustness_artifacts','utility_runs','utility_artifacts','datasets']}
def get_artifact(c,r,name):
    raw,stored_hash=c.execute('SELECT data,sha256 FROM execution_artifacts WHERE execution_id=? AND name=?',(r['id'],name)).fetchone()
    assert sha(raw)==stored_hash==next(a['sha256'] for a in r['artifacts'] if a['name']==name)
    return raw

def group(rows,idcol,key,m):
    labels=[r[idcol].strip() for r in rows]
    assert all(labels) and len(set(labels))==len(labels)
    pk=[hashlib.sha256(b'DataMark/Shehab/ID/'+v.encode()).digest()[:12] for v in labels]
    assert len(set(pk))==len(pk)
    g=np.array([int.from_bytes(hashlib.sha256(key+hashlib.sha256(p+key).digest()).digest(),'big')%m for p in pk])
    return g,pk

def stats(x,c,alpha):
    ref=float(x.mean()+c*x.std(ddof=0));hard=float(np.count_nonzero(x>=ref)/len(x))
    return hard,float(np.mean(expit(alpha*(x-ref)))),ref

def gaussian_check(x0,x1,t):
    a,b=np.array(x0),np.array(x1);mu0,mu1=float(a.mean()),float(b.mean());s0,s1=max(float(a.std()),1e-12),max(float(b.std()),1e-12)
    p0=len(a)/(len(a)+len(b));p1=1-p0
    # Same mathematical stationary conditions, evaluated from saved partition values.
    coef=np.array([.5/s0**2-.5/s1**2,mu1/s1**2-mu0/s0**2,np.log(p1/s1)-np.log(p0/s0)-.5*mu1**2/s1**2+.5*mu0**2/s0**2])
    roots=np.roots(np.trim_zeros(coef,'f')) if np.any(coef) else []
    choices=[0.,1.]+[float(z.real) for z in roots if abs(z.imag)<1e-10 and 0<=z.real<=1]
    risk=lambda v:float(p1*ndtr((v-mu1)/s1)+p0*ndtr((mu0-v)/s0))
    gap=risk(t)-min(map(risk,choices))
    return dict(mu0=mu0,mu1=mu1,class_mean_gap=mu1-mu0,pooled_sd_separation=(mu1-mu0)/np.sqrt((s0*s0+s1*s1)/2),threshold_risk_excess=float(gap),threshold_stationary_check=gap<1e-10)


def main():
    OUT.mkdir(parents=True,exist_ok=True);summaries=[];partition_rows=[];bit_rows=[];preservation={};incomplete=[];method_sources={}
    for store in STORES:
        conn=sqlite3.connect(f'file:{ROOT}/results/{store}/console.sqlite3?mode=ro',uri=True)
        before=state(conn)
        for payload,private_json in conn.execute('SELECT payload,private_json FROM executions ORDER BY id'):
            r=json.loads(payload)
            if r['method']!='Shehab':continue
            if r['status']!='completed':
                incomplete.append(dict(store=store,execution_id=r['id'],status=r['status'],strength=r['parameters']['strength'],action='preserved; no retry'));continue
            secret=json.loads(private_json);message=secret['message'];key=secret['key'].encode()
            assert sha(key)==r['condition']['key_sha256'] and sha(message.encode())==r['condition']['message_sha256']
            original=conn.execute('SELECT raw FROM datasets WHERE id=?',(r['dataset']['id'],)).fetchone()[0]
            assert sha(original)==r['dataset']['sha256']
            marked=get_artifact(conn,r,'watermarked.csv');context=json.loads(get_artifact(conn,r,'extraction_context.json'));saved_bits=json.loads(get_artifact(conn,r,'extracted_bits.json'))['bits']
            assert context['core_sha256']==sha((ROOT/'SciWaterBench/shehab_v083/method.py').read_bytes())
            assert r['condition']['executor_sources']['shehab_codec.py']==sha((ROOT/'src/watermark/system/console_api/shehab_codec.py').read_bytes())
            h,old=table(original);hh,new=table(marked);assert h==hh and len(old)==len(new)
            col=h.index(r['field']);idcol=h.index(context['id_field']);assert context['headers']==h
            assert all(a[j]==b[j] for a,b in zip(old,new) for j in range(len(h)) if j!=col)
            radius=Decimal(str(r['parameters']['strength']));delta=[Decimal(b[col])-Decimal(a[col]) for a,b in zip(old,new)]
            assert max(map(abs,delta))<=radius
            x=np.array([float(a[col]) for a in old]);y=np.array([float(a[col]) for a in new]);s=context['sidecar'];alpha=context['solver']['alpha_f'];m=s['m'];minimum=s['minimum'];t=s['T_star'];c=s['c']
            g,pk=group(old,idcol,key,m);gg,pp=group(new,idcol,key,m);assert np.array_equal(g,gg) and pk==pp
            votes=np.zeros((len(message),2),int);local=[];classes=[[],[]]
            for k in range(m):
                ids=np.array(sorted(np.flatnonzero(g==k),key=lambda i:pk[i]));n=len(ids)
                bit=int(message[k%len(message)])
                row=dict(store=store,execution_id=r['id'],dataset=r['dataset']['name'],strength=float(radius),partition=k,message_position=k%len(message),rows=n,eligible=n>=minimum)
                if n>=minimum:
                    pre,spre,rpre=stats(x[ids],c,alpha);post,spost,rpost=stats(y[ids],c,alpha);decoded=int(post>=t);votes[k%len(message),decoded]+=1;classes[bit].append(post)
                    row.update(target_bit=bit,original_tail=pre,watermarked_tail=post,threshold=t,partition_correct=decoded==bit,signed_hard_change=(2*bit-1)*(post-pre),signed_smooth_change=(2*bit-1)*(spost-spre),original_sd=float(x[ids].std()),alpha_times_sd=float(alpha*x[ids].std()),alpha_times_radius=alpha*float(radius),original_ref_hits=int(sum(x[ids]==rpre)),watermarked_ref_hits=int(sum(y[ids]==rpost)),threshold_equal=post==t)
                local.append(row)
            recovered=[None if a==b else int(b>a) for a,b in votes];assert recovered==saved_bits
            errors=sum(a!=int(b) for a,b in zip(saved_bits,message));erasures=sum(a is None for a in saved_bits)
            assert errors==r['metrics']['recovery']['error_bits'] and erasures==r['metrics']['recovery']['erasure_bits'] and errors/len(message)==r['metrics']['recovery']['ber']
            for j,((a,b),v,truth) in enumerate(zip(votes,recovered,message)):
                bit_rows.append(dict(execution_id=r['id'],dataset=r['dataset']['name'],strength=float(radius),message_position=j,zero_votes=int(a),one_votes=int(b),vote_count=int(a+b),erasure=v is None,no_votes=a+b==0,conflicting_tie=a==b and a+b>0,explicit_error=v is not None and v!=int(truth)))
            eligible=[p for p in local if p['eligible']];fit=gaussian_check(*classes,t)
            assert fit['threshold_stationary_check']
            tr=context['solver_terminations'];whole_sd=float(x.std())
            summary=dict(store=store,execution_id=r['id'],dataset=r['dataset']['name'],strength=float(radius),rows=len(x),message_bits=len(message),partition_count=m,eligible_partitions=len(eligible),min_partition_rows=min(p['rows'] for p in local),max_partition_rows=max(p['rows'] for p in local),nominal_votes_per_bit=m/len(message),ber=errors/len(message),errors=errors,erasures=erasures,explicit_errors=errors-erasures,conflicting_ties=int(sum(a==b and a+b>0 for a,b in votes)),no_vote_bits=int(sum(a+b==0 for a,b in votes)),wrong_partition_votes=sum(not p['partition_correct'] for p in eligible),unchanged_hard_partitions=sum(p['signed_hard_change']==0 for p in eligible),hard_moved_opposite_target=sum(p['signed_hard_change']<0 for p in eligible),smooth_improved_but_hard_worsened=sum(p['signed_smooth_change']>1e-12 and p['signed_hard_change']<0 for p in eligible),smooth_objective_decreased=sum(p['signed_smooth_change']<-1e-12 for p in eligible),whole_column_sd=whole_sd,alpha_times_whole_sd=alpha*whole_sd,mean_alpha_times_partition_sd=float(np.mean([p['alpha_times_sd'] for p in eligible])),radius_over_whole_sd=float(radius)/whole_sd,threshold=t,serialization_clips=context['serialization_clips'],mesh_tolerance_groups=tr.get('mesh_tolerance',0),max_sweeps_groups=tr.get('max_sweeps',0),boundary_ref_hits=sum(p['watermarked_ref_hits'] for p in eligible),threshold_equal_groups=sum(p['threshold_equal'] for p in eligible),original_watermarked_id_same=True,field_budget_checks=True,saved_vote_match=True,**fit)
            summaries.append(summary);partition_rows+=local
            summary.update(original_min=float(x.min()),original_max=float(x.max()),watermarked_min=float(y.min()),watermarked_max=float(y.max()))
            if r['dataset']['name']=='bike_system_case.csv':
                summary.update(values_outside_reference_0_1=int(np.sum((y<0)|(y>1))),reference_range_was_registered=False)
            else:
                summary.update(values_outside_reference_0_1=None,reference_range_was_registered=None)
            method_sources[r['id']]=dict(data_sha256=r['dataset']['sha256'],execution_sha256=r['record_sha256'],executor_sources=r['condition']['executor_sources'],core_sha256=context['core_sha256'],message_sha256=r['condition']['message_sha256'],key_sha256=r['condition']['key_sha256'],artifacts=r['artifacts'])
        after=state(conn);assert before==after;preservation[store]=dict(before=before,after=after,unchanged=True);conn.close()
    write_csv('配置核查汇总.csv',summaries)
    # All audited partitions in this batch have adequate size. Keep schema fixed if future input has skipped groups.
    keys=list(dict.fromkeys(k for p in partition_rows for k in p));partition_rows=[{k:p.get(k) for k in keys} for p in partition_rows]
    write_csv('分组统计核查.csv',partition_rows);write_csv('逐位投票核查.csv',bit_rows)
    dump('audit_summary.json',dict(scope='saved evidence only; independent arithmetic, no optimizer/extractor calls, no new conditions',completed_executions=len(summaries),partition_count=len(partition_rows),summaries=summaries,incomplete=incomplete,new_embeddings=0,new_attacks=0,new_model_runs=0,original_results_changed=False))
    dump('source_manifest.json',dict(records=method_sources,audit_script_sha256=sha(Path(__file__).read_bytes())))
    dump('database_preservation.json',preservation)
    print(json.dumps([{k:s[k] for k in ['dataset','strength','ber','erasures','explicit_errors','eligible_partitions','wrong_partition_votes','smooth_improved_but_hard_worsened','class_mean_gap','mean_alpha_times_partition_sd']} for s in summaries],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
