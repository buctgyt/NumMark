"""Full 29-by-22 recovery matrix. No skipped combinations hidden from coverage.

Reuses saved successful outputs, then searches explicit configurations without
post-embedding budget clipping. Original data/labels and historical results stay
unchanged. Missing structural inputs are not fabricated.
"""
from pathlib import Path
import argparse,csv,hashlib,json,signal,sys,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import method_recovery_foundations_v1 as b
from scripts.rp1 import verify_method_foundations_v1 as verify
from scripts.rp1 import verify_no_attack_recovery_v1 as previous
audit,refine=b.audit,b.refine
OUT=ROOT/'results/rp1_all_dataset_recovery_v1'
original_cpu_construct=refine.cpu_construct
def matrix_construct(row,phase):
    c,obj,creds=original_cpu_construct(row,phase)
    if 'sdhsw_temporal' in row['source_records']:
        from scripts.rp1.sdhsw_temporal_adapter_v4b import SDHSWTemporal
        obj=SDHSWTemporal(c['x'],c['seq'])
        cfg=audit.read(ROOT/'configs/rp1/legacy_uniform_v4_sdhsw_temporal/D04.json')
        root=hashlib.sha256(cfg['seed'].encode()).digest()
        def creds(i):
            tag=f'D04/{phase}/r{i}'.encode()
            return hashlib.sha256(root+tag+b'/key').digest(),hashlib.sha256(root+tag+b'/payload').digest()[:8]
    return c,obj,creds
refine.cpu_construct=matrix_construct

def output(row):return OUT/'pairs'/row['dataset']/row['method']
def qualified(r):return r.get('decoded',{}).get('ber')==0 and r.get('field_constraints_pass',False) and r['decoded'].get('crc') is not False

def reuse(row):
    dest=output(row)
    if (dest/'summary.json').exists():return audit.read(dest/'summary.json')
    if not row['ber_max']:
        r=dict(dataset=row['dataset'],method=row['method'],status='requires_input_adaptation',
            reason=row['availability_reason'] or row['coverage_reason'],source_row=row)
        audit.write(dest/'summary.json',r);return r
    if float(row['ber_max'])==0:
        b.OUT=OUT/'reused'/row['dataset'];r=b.historical(row)
        r['configuration_source']='historical';r['summary_source']=str((b.OUT/'existing'/row['method']/'summary.json').relative_to(ROOT))
        audit.write(dest/'summary.json',r);return r
    entries=audit.read(ROOT/'configs/rp1/no_attack_recovery_v1/qualified_configurations.json')['configurations']
    found=next((e for e in entries if e['dataset']==row['dataset'] and e['method']==row['method']),None)
    if found:
        folder=ROOT/found['selection_folder'];selected=audit.read(folder/'summary.json');checks=[]
        for i in range(3):
            directory=folder/'validation'/f'r{i}';rec=audit.read(directory/'record.json')
            if '/refinement/' in str(folder):
                refine.ACTIVE=selected.get('selected_spec');c,obj,_=refine.construct(row,'validation');cols=None;refine.ACTIVE=None
            else:c,obj,cols=previous.rebuild_initial(row,rec)
            saved=np.load(directory/'candidate.npz',allow_pickle=False)['values'];side=audit.read(directory/'side.json')
            y=(saved if c.get('dem') else c['rep'].encode(saved)).reshape(-1,len(c['names']))
            if cols is not None:y=y[:,cols]
            dec=audit.decode(obj,c,y,side,bytes.fromhex(rec['key_hex']),bytes.fromhex(rec['payload_hex']))
            checks.append(dict(decoded=dec,field_constraints_pass=rec['field_constraints_pass'],nrmse=rec['nrmse'],
                changed_fraction=rec['changed_fraction'],max_abs_change_by_field=rec['max_abs_change_by_field'],
                key_hex=rec['key_hex'],payload_hex=rec['payload_hex'],parameters=rec['parameters'],
                source_record=str((directory/'record.json').relative_to(ROOT)),
                saved_product=str((directory/'candidate.npz').relative_to(ROOT)),side_file=str((directory/'side.json').relative_to(ROOT))))
        r=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if all(qualified(c) for c in checks) else 'needs_search',
            configuration_source='previous_recovery',checks=checks,previous_configuration=found)
        audit.write(dest/'summary.json',r);return r
    # Last turn's method-level foundations also contain four missing pairs.
    configs=audit.read(ROOT/'configs/rp1/method_foundations_v1/configurations.json')['methods']
    found=next((e for e in configs if e['dataset']==row['dataset'] and e['method']==row['method'] and e['group']=='message'),None)
    if found:
        r=audit.read(ROOT/found['summary_path']);verify.verify_message_or_pattern(r)
        r=dict(r,configuration_source='method_foundation',summary_source=found['summary_path'])
        audit.write(dest/'summary.json',r);return r
    r=dict(dataset=row['dataset'],method=row['method'],status='needs_search',historical_ber_max=float(row['ber_max']))
    audit.write(dest/'summary.json',r);return r

def time_limit(*_):raise TimeoutError('one candidate exceeded 180s; incomplete, not an incompatibility verdict')

def make(row,phase,spec):
    c,obj,_=refine.cpu_construct(row,phase);name=row['method'];mode=spec['mode']
    if mode=='continuous_rcv':
        obj=b.ContinuousRCV(obj);c=dict(c,x=c['raw'].reshape(c['x'].shape).astype(float)/c['rep'].quantum)
    elif mode=='continuous_shehab':
        obj=b.ConfigurableShehab(c['ids'],c['rep'].std,c['lo'],c['hi'],column=spec['column'],fraction=spec['fraction'],
            alpha=spec['alpha'],partitions=spec['partitions'],max_sweeps=64)
        c=dict(c,x=c['raw'].reshape(c['x'].shape).astype(float))
    elif mode=='field_profile':
        refine.ACTIVE=spec; c,obj,_=refine.construct(row,phase);refine.ACTIVE=None
        inner=obj.inner
        while hasattr(inner,'method') and not isinstance(inner.method,str):inner=inner.method
        if name=='Sion':inner.sion['search_iterations']=512;inner.p['search_iterations']=512
    return c,obj

def evaluate(row,phase,i,spec,dest):
    start=time.monotonic();signal.signal(signal.SIGALRM,time_limit);signal.alarm(180)
    rec=dict(dataset=row['dataset'],method=row['method'],phase=phase,repeat=i,spec=spec)
    try:
        c,obj=make(row,phase,spec);key=hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/key'.encode()).digest()
        length=int(obj.information_bits)//8
        payload=hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/payload'.encode()).digest()[:length]
        if row['method']=='Li2005-adapted':
            from watermark.benchmark.li2005_numeric_v1 import buyer_code
            payload=buyer_code(key,f'all-dataset-buyer-{i}')
        proposal,side,diag=obj.embed(c['x'],key,payload)
        native=None
        try:native=audit.decode(obj,c,proposal,side,key,payload)
        except Exception as e:native=dict(error=str(e))
        mode=spec['mode'];raw=c['raw'].reshape(c['x'].shape)
        if mode=='continuous_shehab':values=proposal
        elif mode=='continuous_rcv':
            values=raw.copy();mask=proposal!=c['x'];v=proposal*c['rep'].quantum;values[mask]=v[mask]
        else:values=np.rint(proposal)*c['rep'].quantum
        saved=values.reshape(c['raw'].shape).astype(c['raw'].dtype)
        dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'candidate.npz',values=saved,indices=c.get('idx',np.arange(len(c['x']))))
        audit.write(dest/'side.json',side);side=audit.read(dest/'side.json');saved=np.load(dest/'candidate.npz',allow_pickle=False)['values']
        if mode=='continuous_shehab':y=saved.reshape(c['x'].shape)
        elif mode=='continuous_rcv':y=saved.reshape(c['x'].shape)/c['rep'].quantum
        else:y=np.rint(saved.reshape(c['x'].shape)/c['rep'].quantum)
        dec=audit.decode(obj,c,y,side,key,payload)
        metrics=b.distortion(c,saved,reference=c['raw'] if mode.startswith('continuous_') else None)
        rec.update(status='evaluated',decoded=dec,native_decoded=native,**metrics,parameters=getattr(obj,'p',{}),
            capability=getattr(obj,'capability',{}),diagnostics=diag,key_hex=key.hex(),payload_hex=payload.hex(),
            saved_product=str((dest/'candidate.npz').relative_to(ROOT)),side_file=str((dest/'side.json').relative_to(ROOT)),
            artifact_sha256={f:audit.sha(dest/f) for f in ('candidate.npz','side.json')},side_bytes=(dest/'side.json').stat().st_size)
    except Exception as e:rec.update(status='error',error=repr(e),traceback=traceback.format_exc())
    finally:signal.alarm(0)
    rec['seconds']=time.monotonic()-start;audit.write(dest/'record.json',rec);return rec

def profiles(row):
    c,obj,_=refine.cpu_construct(row,'development');name=row['method'];x=c['x'];q=c['rep'].quantum
    if name=='RCV':return [dict(mode='continuous_rcv')]
    if name=='Shehab':
        col=int(np.argmax(c['rep'].std));n=min(8192,len(x));m=256 if n>=4096 else (128 if n>=2048 else 64)
        return [dict(mode='continuous_shehab',column=col,fraction=f,alpha=a,partitions=m) for f,a in [(0.5,8),(1.,8),(2.,8),(1.,32)]]
    specs=[dict(mode='native_unclipped')]
    allowed={'QIM','HGW','NSHGW','WATERMILL','Sion','SCPW','Ontology-guided','Farfoura-PEE','GAHSW',
             'Zhang2011-numeric-adapted','ATBaM-adapted','Huang2009-cluster-adapted','Hu2009-numeric-adapted',
             'Zhou2007-BCH-core-adapted','Sardroudi2010-adapted','DCT2010-relational-adapted','Li2005-adapted'}
    if name in allowed:
        lo=np.ceil(c['lo']/q);hi=np.floor(c['hi']/q)
        safe=np.flatnonzero((x.min(0)>=lo+1)&(x.max(0)<=hi-1)&(c['rep'].std>0))
        if len(safe):
            best=int(safe[np.argmax(c['rep'].std[safe]/q[safe])])
            specs += [dict(mode='field_profile',columns=cols,budget_ticks=k,label=f'fields{k}',fraction=.01)
                      for k,cols in [(10,safe.tolist()),(100,[best]),(1000,[best]),(1000,safe.tolist())]]
    return specs

def search(row):
    dest=output(row);base=audit.read(dest/'summary.json')
    if base['status'] in ('zero_ber','requires_input_adaptation'):return base
    if (dest/'search.json').exists():return audit.read(dest/'search.json')
    trials=[];checks=[];chosen=None
    try:
        specs=profiles(row);audit.write(dest/'search_plan.json',dict(specs=specs,policy='fixed development candidates; no label use or key search; no post-embedding budget clipping'))
        for k,spec in enumerate(specs):
            path=dest/'development'/f'p{k}'
            r=audit.read(path/'record.json') if (path/'record.json').exists() else evaluate(row,'development',0,spec,path)
            trials.append(dict(spec=spec,ber=r.get('decoded',{}).get('ber'),field_constraints_pass=r.get('field_constraints_pass'),error=r.get('error'),record=str((path/'record.json').relative_to(ROOT))))
            if qualified(r):chosen=spec;break
        if chosen:
            audit.write(dest/'selected.json',dict(spec=chosen,selection='first qualifying development candidate; fixed before validation'))
            checks=[evaluate(row,'validation',i,chosen,dest/'validation'/f'r{i}') for i in range(3)]
        r=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if checks and all(qualified(x) for x in checks) else 'unresolved',
            configuration_source='all_dataset_search',selected_spec=chosen,development=trials,checks=checks,source_row=row)
    except Exception as e:r=dict(dataset=row['dataset'],method=row['method'],status='unresolved',error=repr(e),traceback=traceback.format_exc(),development=trials)
    audit.write(dest/'search.json',r)
    if r['status']=='zero_ber':audit.write(dest/'summary.json',r)
    return r

def safe(action,row):
    try:return reuse(row) if action=='reuse' else search(row)
    except Exception as e:
        r=dict(dataset=row['dataset'],method=row['method'],status='error',error=repr(e),traceback=traceback.format_exc())
        audit.write(output(row)/(action+'_error.json'),r);return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['reuse','search']);p.add_argument('--workers',type=int,default=8);p.add_argument('--methods',nargs='+');a=p.parse_args()
    rows=b.rows()
    if a.methods:rows=[r for r in rows if r['method'] in a.methods]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(safe,a.action,r) for r in rows]):
            r=f.result();print(json.dumps({k:r.get(k) for k in ('dataset','method','status','error')},ensure_ascii=False),flush=True)
