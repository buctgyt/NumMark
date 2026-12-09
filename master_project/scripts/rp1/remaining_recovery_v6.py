"""Targeted remaining configurations; fixed keys, explicit message lengths, persisted BER.
Exploratory configuration search on reused inputs, not an independent generalization test.
"""
from pathlib import Path
import sys,json,hashlib,time,signal,traceback,argparse,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_precision_v3 as ev,all_dataset_recovery_capacity_v5 as v5,all_dataset_spatial_recovery_v4 as spatial
from scripts.rp1 import recovery_adapters_v6 as ad
v2,v1,audit,b=ev.prev,ev.v1,ev.audit,ev.b
BASE_CONTEXT=v5.old_context
OUT=ROOT/'results/rp1_remaining_recovery_v6'

def ctx(row,phase,spec):
    c,o=v5.context(row,phase,spec.get('expand',False));c=dict(c)
    if spec.get('expand_windows'):
        a=c['a'];ix=np.flatnonzero((a['split']=={'development':1,'validation':3}[phase]) & a.get('eligible',True))
        raw=a['values'][ix];ticks=c['rep'].encode(raw)
        if raw.ndim!=3:raise ValueError('Real complete temporal records required')
        c.update(raw=raw,x=ticks.reshape(-1,raw.shape[-1]),idx=ix,input_scope='all_existing_phase_complete_real_temporal_windows')
    if spec.get('safe_rows'):
        if c['raw'].ndim!=2:raise ValueError('Only real tabular rows can be selected')
        cols=np.asarray(spec['columns'],int);q=c['rep'].quantum
        x=c['x'];mask=np.all((x[:,cols]>=np.ceil(c['lo'][cols]/q[cols])+8)&(x[:,cols]<=np.floor(c['hi'][cols]/q[cols])-8),axis=1)
        if spec.get('central_range'):
            low,high=np.quantile(c['fit'][:,cols],[.25,.75],axis=0);mask&=np.all((x[:,cols]>=low)&(x[:,cols]<=high),axis=1)
        ix=np.flatnonzero(mask)
        if not len(ix):raise ValueError('No real records satisfy declared field margins')
        c.update(raw=c['raw'][ix],x=x[ix],idx=c['idx'][ix],ids=c['ids'][ix],input_scope=c['input_scope']+';actual_rows_with_8tick_domain_margin'+(';training_IQR' if spec.get('central_range') else ''))
    return c,o

def make(row,phase,spec):
    v2.context=BASE_CONTEXT
    mode=spec['mode'];n=spec.get('bits',64);c,o=ctx(row,phase,spec);name=row['method']
    if mode=='energy':
        o=ad.TrainedEnergy(o,c,OUT/'energy_training'/spec.get('checkpoint_dir',row['dataset']+('-bits'+str(n) if n<16 else ''))/'checkpoint.pt');c['custom_decoder']=False
    elif mode=='spatial':
        c,o=spatial.make(row,phase,spec);o=ad.clone(ad.VariableSpatial,o,n);c['custom_decoder']=False
    elif mode=='selfid':
        o=ad.clone(ad.VariableSelfID,ad.SelfIdentifying(),n)
        if 'columns' in spec:o=ad.ClaimFieldSubset(o,spec['columns'])
        c['custom_decoder']=True
    elif mode=='sensor':
        old=v2.core(o);o=ad.clone(ad.VariableSensor,old,n);o.width=spec['width'];o.trials=spec.get('trials',2048)
        if spec.get('expand_windows'):o.segments=[(i,i+c['raw'].shape[1]) for i in range(0,len(c['x']),c['raw'].shape[1])]
        o.lower=np.ceil(c['lo']/c['rep'].quantum);o.upper=np.floor(c['hi']/c['rep'].quantum)
        o.p.update(coarse_bin_ticks=o.width,search_trials=o.trials,active_subset_max=4);c['custom_decoder']=True
    elif mode=='dwt':
        o=ad.clone(ad.VariableCoverage,v2.core(o),n);o.p.update(ratio=spec['ratio'],information_bits=n)
        if 'columns' in spec:o.blocks=[(label,ix) for label,ix in o.blocks if int(np.ravel(ix)[0]%c['x'].shape[1]) in spec['columns']]
        if not o.blocks:raise ValueError('No genuine temporal blocks in selected fields')
        c.update(custom_decoder=False,x=c['raw'].reshape(c['x'].shape)/c['rep'].quantum)
    elif mode=='rcv':
        o=ad.clone(ad.SavedRCV,v2.core(o),n)
        if row['dataset']=='D09':
            # Same genuine time windows; measured Voltage is target, active power reference.
            o.blocks=[('reference-Global_active_power-target-Voltage',np.stack([ix[:,0]//c['x'].shape[1]*c['x'].shape[1],ix[:,1]//c['x'].shape[1]*c['x'].shape[1]+2],axis=1)) for _,ix in o.blocks]
        o.export_quantum=c['rep'].quantum;o.export_dtype=c['raw'].dtype;o.integer_columns=c['ints'];o.lower=c['lo'];o.upper=c['hi']
        c.update(custom_decoder=False,x=c['raw'].reshape(c['x'].shape)/c['rep'].quantum)
    elif mode=='dem_sdhsw':
        inner=v2.core(o);inner.information_bits=n;inner.p=dict(inner.p,information_bits=n,groups=spec['groups']);o.information_bits=n;o.p=dict(o.p,information_bits=n,groups=spec['groups']);c['custom_decoder']=False
    elif mode=='medical':
        inner=ad.clone(ad.VariableCoverage,v2.core(o),n)
        if spec.get('fit_file'):inner.fit=audit.read(ROOT/spec['fit_file'])
        seq=getattr(o,'seq',None)
        inner.shape=c['x'].shape if seq is None else (len(c['x'])//seq,seq*c['x'].shape[1])
        lower=np.ceil(c['lo']/c['rep'].quantum);upper=np.floor(c['hi']/c['rep'].quantum)
        if seq is not None:lower=np.tile(lower,seq);upper=np.tile(upper,seq)
        inner.bounds=np.stack([np.where(np.isfinite(lower),lower,-2**40),np.where(np.isfinite(upper),upper,2**40)],1).astype(np.int64)
        if hasattr(o,'inner'):o.inner=inner;o.shape=c['x'].shape;o.information_bits=n;o.p=inner.p
        else:o=inner
        c['custom_decoder']=False
    elif mode=='shehab':
        sp=dict(spec,mode='shehab_capacity',information_bits=n)
        v2.context=lambda r,p,e=False:ctx(r,p,spec)
        try:c,o=ev.make(row,phase,sp)
        finally:v2.context=BASE_CONTEXT
    else:
        sp=dict(spec,mode='fields',budget_ticks=spec.get('budget_ticks',1000))
        v2.context=lambda r,p,e=False:ctx(r,p,spec)
        try:c,o=v2.make(row,phase,sp)
        finally:v2.context=BASE_CONTEXT
        inner=v2.core(o)
        if name in ('DCT2010-relational-adapted','Huang2009-cluster-adapted'):
            inner=ad.clone(ad.VariableImage,inner,n);inner.p['average_group_size']=spec.get('group_size',16);inner._cluster_cache={};inner._positions_cache=None
            o=v2.refine.FieldSubset(inner,spec['columns'])
        elif name=='SCPW':
            inner=ad.clone(ad.BoundedSCPW,inner,n);o=v2.refine.FieldSubset(inner,spec['columns'])
        elif name=='HGW':
            inner=ad.clone(ad.ProfileHGW,inner,n);inner.p['profile']=spec.get('profile','B');o=v2.refine.FieldSubset(inner,spec['columns'])
        elif name=='Ontology-guided':
            inner=ad.clone(ad.VariableCoverage,inner,n);wrap=v2.OntologyIterations(inner,spec.get('iterations',4096));wrap.information_bits=n
            o=v2.refine.FieldSubset(wrap,spec['columns'])
        else:
            inner.information_bits=n;inner.p=dict(inner.p,information_bits=n,payload_bits=n)
            if hasattr(inner,'sion'):inner.sion['information_bits']=n
            if hasattr(o,'inner') and hasattr(o.inner,'sion'):o.inner.information_bits=n;o.inner.sion['information_bits']=n
            # Both SDHSW and WATERMILL already derive the map from message length.
            if name=='SDHSW':inner.p['groups']=spec.get('groups',4)
            o.information_bits=n
        c['custom_decoder']=False
    return c,o

def decoded(o,c,x,side,key,payload):
    if c['method'] in ('SelfID','SensorStream'):r=o.detect(x,key,payload,side)
    else:r=o.detect(x,key,side)
    got=np.asarray(r.get('bits',r.get('decoded_bits',[])));want=np.unpackbits(np.frombuffer(payload,np.uint8))[:o.information_bits]
    if len(got)!=len(want):raise ValueError(f'Decoded length {len(got)} != declared {len(want)}')
    return dict(ber=float(np.mean(got!=want)),erased_bits=int((got<0).sum()),wrong_bits=int(((got>=0)&(got!=want)).sum()),message_bits=len(want),decoded_bits=got.tolist(),crc=r.get('crc'))

def evaluate(row,phase,i,spec,dest):
    signal.signal(signal.SIGALRM,v1.time_limit);signal.alarm(150);start=time.monotonic();r=dict(dataset=row['dataset'],method=row['method'],phase=phase,repeat=i,spec=spec)
    try:
        c,o=make(row,phase,spec)
        key=hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/key'.encode()).digest()
        base=f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/payload';payload=hashlib.sha256(base.encode()).digest()[:(o.information_bits+7)//8]
        if row['method']=='Shehab' and len(set(np.unpackbits(np.frombuffer(payload,np.uint8))[:o.information_bits]))<2:
            for k in range(1,100):
                payload=hashlib.sha256((base+f'/both-symbols/{k}').encode()).digest()[:(o.information_bits+7)//8]
                if len(set(np.unpackbits(np.frombuffer(payload,np.uint8))[:o.information_bits]))==2:break
        proposal,side,diag=o.embed(c['x'],key,payload)
        try:native=decoded(o,c,proposal,side,key,payload)
        except Exception as e:native=dict(error=repr(e))
        raw=c['raw'].reshape(c['x'].shape);values=raw.astype(float).copy();mask=proposal!=c['x']
        if spec['mode']=='shehab':z=proposal.copy()
        elif spec['mode'] in ('dwt','rcv'):z=proposal*c['rep'].quantum
        else:z=np.rint(proposal)*c['rep'].quantum
        z[:,c['ints']]=np.rint(z[:,c['ints']]);values[mask]=z[mask];saved=values.reshape(c['raw'].shape).astype(c['raw'].dtype)
        dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'candidate.npz',values=saved,indices=c.get('idx',np.arange(len(c['x']))));audit.write(dest/'side.json',side)
        side=audit.read(dest/'side.json');saved=np.load(dest/'candidate.npz',allow_pickle=False)['values']
        y=restore_input(c,saved,spec)
        result=decoded(o,c,y,side,key,payload)
        r.update(status='evaluated',decoded=result,native_decoded=native,**b.distortion(c,saved,reference=c['raw']),parameters=getattr(o,'p',{}),capability=getattr(o,'capability',{}),diagnostics=diag,input_scope=c['input_scope'],input_shape=list(c['raw'].shape),original_sha256=audit.fingerprint(c['raw']),key_hex=key.hex(),payload_hex=payload.hex(),saved_product=str((dest/'candidate.npz').relative_to(ROOT)),side_file=str((dest/'side.json').relative_to(ROOT)),artifact_sha256={f:audit.sha(dest/f) for f in ('candidate.npz','side.json')},side_bytes=(dest/'side.json').stat().st_size)
    except Exception as e:r.update(status='error',error=repr(e),traceback=traceback.format_exc())
    finally:signal.alarm(0)
    r['seconds']=time.monotonic()-start;audit.write(dest/'record.json',r);return r

def restore_input(c,saved,spec):
    y=saved.reshape(c['x'].shape)
    if spec['mode']=='shehab':return y
    if spec['mode'] in ('dwt','rcv'):return y/c['rep'].quantum
    return np.rint(y/c['rep'].quantum)

def profiles(row):
    c,o=BASE_CONTEXT(row,'development');name=row['method'];x=c['x'];q=c['rep'].quantum
    eligible=np.flatnonzero(c['rep'].std>0);safe=[int(j) for j in eligible if x[:,j].min()>=np.ceil(c['lo'][j]/q[j])+8 and x[:,j].max()<=np.floor(c['hi'][j]/q[j])-8]
    order=sorted(eligible.tolist(),key=lambda j:-float(np.mean((x[:,j]>=np.ceil(c['lo'][j]/q[j])+8)&(x[:,j]<=np.floor(c['hi'][j]/q[j])-8))))
    best=safe[0] if safe else order[0]
    if name=='Energy-frequency-NN':return [dict(mode='energy',bits=n,checkpoint_dir=row['dataset']+suffix+str(n)) for suffix in ['-fullwind-bits'] for n in [8,4] if (OUT/'energy_training'/(row['dataset']+suffix+str(n))/'checkpoint.pt').exists()]
    if name=='RCV':return [dict(mode='rcv',bits=n) for n in [64,32,16,8,4]]
    if name=='ST-Mark':return [dict(mode='spatial',bits=n) for n in [64,32,16,8,4]]
    if name=='SelfID':return [dict(mode='selfid',bits=n,columns=[best],expand=True,safe_rows=not c.get('dem',False)) for n in [32,16,8]]
    if name=='SensorStream':return [dict(mode='sensor',bits=n,width=w,trials=2048,expand_windows=row['dataset']=='D15') for n in [16,8] for w in [64,32,16,8]]
    if name=='Dataset-DWT':
        cols=[j for j in safe if j not in c['ints']];cols=cols or [j for j in order if j not in c['ints']] or order
        return [dict(mode='dwt',bits=n,columns=[j],ratio=r) for n in [64,32,16,8] for j in cols[:3] for r in ([1.05,1.1,1.2] if row['dataset']=='D03' else [1.01,1.05])]
    if name=='Medical-CP':
        fit='results/rp1_remaining_recovery_v6/medical_training/D12/fit.json'
        return [dict(mode='medical',bits=n,expand=True,**(dict(fit_file=fit) if row['dataset']=='D12' and (ROOT/fit).exists() else {})) for n in [64,32,16,8]]
    if name=='Shehab':
        c,_=v5.context(row,'development',True);nonint=[j for j in eligible if j not in c['ints']];col=int(max(nonint or eligible.tolist(),key=lambda j:c['rep'].std[j]));msg=o.information_bits
        return [dict(mode='shehab',bits=n,column=col,expand=True,partitions=m,alpha=32,fraction=f) for n in dict.fromkeys([msg,16,8,2]) for m in [64,128,256] for f in [1.,2.]]
    if name in ('DCT2010-relational-adapted','Huang2009-cluster-adapted'):
        return [dict(mode='fields',bits=n,columns=[best],expand=True,safe_rows=not c.get('dem',False),budget_ticks=10,group_size=g) for n in [64,32,16,8] for g in ([16,8,32] if name.startswith('DCT') else [16])]
    if name=='HGW':return [dict(mode='fields',bits=n,columns=[best],expand=True,safe_rows=not c.get('dem',False),profile=p) for n in [64,32,16,8] for p in ['B','A']]
    if name=='SDHSW':
        if c.get('dem'):return [dict(mode='dem_sdhsw',bits=n,groups=g) for n in [64,32,16,8] for g in [1,4,8]]
        return [dict(mode='fields',bits=n,columns=order[:2],safe_rows=True,expand=True,groups=g) for n in [64,32,16,8] for g in [1,4,8]]
    if name=='Ontology-guided':return [dict(mode='fields',bits=n,columns=[j],safe_rows=True,central_range=True,expand=True,budget_ticks=10000,iterations=20000) for n in [64,32,16,8] for j in order[:3]]
    if name=='Sion':return [dict(mode='fields',bits=n,columns=eligible.tolist(),expand=True,group_length=8,budget_ticks=10000) for n in [64,32,16,8]]
    if name=='WATERMILL':return [dict(mode='fields',bits=n,columns=[best],expand=True,budget_ticks=1000) for n in [64,32,16,8]]
    if name=='SCPW':return [dict(mode='fields',bits=n,columns=[best],expand=True,safe_rows=True,budget_ticks=1000) for n in [64,32,16,8]]
    return []

def work(row,tag='pass1'):
    root=v1.output(row);prior=audit.read(root/'summary.json');dest=OUT/'pairs'/row['dataset']/row['method']/tag
    if prior['status']!='unresolved':return dict(dataset=row['dataset'],method=row['method'],status='already_resolved')
    if (dest/'summary.json').exists():return audit.read(dest/'summary.json')
    for priorfile in dest.parent.glob('*/summary.json'):
        past=audit.read(priorfile)
        if past['status']=='zero_ber':return past
    audit.write(dest/'previous_summary.json',prior);trials=[];checks=[];chosen=None
    try:
        specs=profiles(row);audit.write(dest/'plan.json',dict(specs=specs,policy='fixed credential sequence; shorter payloads explicitly authorized; no artificial input axes; reused validation inputs are exploratory'))
        for k,spec in enumerate(specs):
            path=dest/f'p{k}';rs=[]
            for phase in ['development','validation']:
                rs=[]
                for i in range(3):
                    f=path/phase/f'r{i}'/'record.json';r=audit.read(f) if f.exists() else evaluate(row,phase,i,spec,f.parent);rs.append(r)
                    trials.append(dict(spec=spec,phase=phase,repeat=i,ber=r.get('decoded',{}).get('ber'),field_constraints_pass=r.get('field_constraints_pass'),error=r.get('error'),record=str(f.relative_to(ROOT))))
                    if not v1.qualified(r):break
                if len(rs)!=3 or not all(v1.qualified(r) for r in rs):break
            else:chosen=spec;checks=rs;break
        result=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if chosen else 'unresolved',configuration_source='remaining_recovery_v6',selected_spec=chosen,development=trials,checks=checks,source_row=row,verification_pending=bool(chosen))
    except Exception as e:result=dict(dataset=row['dataset'],method=row['method'],status='unresolved',error=repr(e),traceback=traceback.format_exc(),development=trials,source_row=row)
    audit.write(dest/'summary.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--methods',nargs='+');p.add_argument('--tag',default='pass1');args=p.parse_args()
    rows=[r for r in b.rows() if audit.read(v1.output(r)/'summary.json')['status']=='unresolved' and (not args.methods or r['method'] in args.methods)]
    if not (OUT/'starting_matrix.json').exists():audit.write(OUT/'starting_matrix.json',[dict(dataset=r['dataset'],method=r['method'],status=audit.read(v1.output(r)/'summary.json')['status'],sha256=audit.sha(v1.output(r)/'summary.json')) for r in b.rows()])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(work,r,args.tag) for r in rows]):
            try:r=f.result();print(json.dumps({k:r.get(k) for k in ('dataset','method','status','selected_spec','error')},ensure_ascii=False),flush=True)
            except Exception as e:print(repr(e),flush=True)
