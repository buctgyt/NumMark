"""Versioned full-matrix refinement; preserve source mechanisms and real inputs.
No success-dependent credential search, no expected-message decoder, no output clipping.
"""
from pathlib import Path
import sys,json,hashlib,time,signal,traceback,argparse,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_v1 as v1
b,audit,refine=v1.b,v1.audit,v1.refine
OUT=v1.OUT

def core(obj):
    while True:
        if hasattr(obj,'method') and not isinstance(obj.method,str):obj=obj.method
        elif hasattr(obj,'inner'):obj=obj.inner
        else:return obj

class OntologyIterations:
    def __init__(self,original,iterations):
        self.inner=original;self.name=original.name;self.information_bits=64
        self.p=dict(original.p,max_iterations=iterations)
        self.capability=dict(original.capability,implementation='same circular +/-one-tick algorithm; configurable iteration cap')
    def embed(self,x,key,payload):
        from watermark.benchmark.coverage4_methods import state_intervals,constrained
        o=self.inner;q=o._packed(x);out=q.astype(float).copy();bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        lo,hi=state_intervals(q,o.bounds,o.b,o.cuts);side={'blocks':[]};diag=[]
        indices=[('SST',np.arange(q.size).reshape(q.shape))] if o.sst else [(str(col),np.arange(q.size).reshape(q.shape)[:,j:j+1]) for j,col in enumerate(o.columns)]
        for label,ix in indices:
            v=q.ravel()[ix];length=5001 if o.sst else max(101,int(v.max()-v.min())+2*o.b+1)
            p=dict(circle_ticks=length,rotation_ticks=o.b,max_iterations=self.p['max_iterations'])
            z,ss,dd=constrained.ontology_embed(v,o._groups(key,label,v.size),bits,lo.ravel()[ix],hi.ravel()[ix],p)
            out.ravel()[ix]=z;side['blocks'].append(dict(label=label,**ss));diag.append(dict(block=label,**dd))
        return out*o.q,side,dict(blocks=diag,relation_violations=int(np.count_nonzero((out<lo)|(out>hi))))
    def detect(self,*args,**kwargs):return self.inner.detect(*args,**kwargs)

class BoundedSion:
    def __init__(self,o,spec):
        self.inner=o;self.name='Sion';self.information_bits=o.information_bits
        self.sion=dict(o.sion,group_length=spec.get('group_length',8),max_groups=2048,search_iterations=512)
        self.p=dict(o.p,**self.sion,per_field_bounds=np.asarray(o.bounds).tolist())
        self.capability=dict(o.capability,implementation='original rank search and key mapping; field bounds supplied during proposals')
    def embed(self,x,key,payload):
        from watermark import literature_v12 as lit
        o=self.inner;q=o._packed(x);v=q.T if o.table else q;bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        p=self.sion;rr,tt=lit.selected_frames(v.shape,key,p['group_length'],p['max_groups'],'Sion/subsets')
        bids=lit.rng(key,'Sion/message-map').integers(0,len(bits),len(rr));masks=lit.rng(key,'Sion/development-whitening').integers(0,2,len(rr))
        y=v.copy();success=0
        for row,start,bid,mask in zip(rr,tt,bids,masks):
            pp=dict(p)
            if o.table:pp.update(valid_min_C=float(o.bounds[row][0]),valid_max_C=float(o.bounds[row][1]))
            z,ok=lit.sion_group_developed(v[row,start:start+p['group_length']],int(bits[bid]^mask),pp,1.)
            y[row,start:start+p['group_length']]=z;success+=int(ok)
        return (y.T if o.table else y)*o.quantum,{},dict(subsets=len(rr),successful_subsets=success)
    def detect(self,x,key,side,original=None):
        from watermark import literature_v12 as lit
        q=self.inner._packed(x);r=lit.sion_developed_decode(q.T if self.inner.table else q,key,self.sion)
        return dict(r,valid=True)

class DCTGroups:
    def __init__(self,o,size):
        self.inner=o;self.name=o.name;self.information_bits=64;self.p=dict(o.p,average_group_size=size)
        self.capability=dict(o.capability,implementation='same DCT-sign algorithm; group-size parameter now applied')
    def embed(self,x,key,payload):
        from watermark.benchmark.image_payload_v4 import dctn,idctn
        o=self.inner;a=o._array(x);y=a.copy();bits=np.unpackbits(np.frombuffer(payload,np.uint8));size=self.p['average_group_size']
        side=dict(groups=max(1,int(np.ceil(len(a)/size))),average_group_size=size)
        data,ii,jj,gg,ss,counts=o._dct_groups(a,key,side);coeff=dctn(data,axes=(-2,-1),norm='ortho');coords=np.array(o.p['medium_coefficients'])
        selected=coeff[:,coords[:,0],coords[:,1]];bb=bits[np.arange(len(data))%64]
        coeff[:,coords[:,0],coords[:,1]]=np.where(bb[:,None]==0,abs(selected),-abs(selected))
        rebuilt=idctn(coeff,axes=(-2,-1),norm='ortho').reshape(-1,64)*7
        low=np.clip(np.rint(rebuilt[gg,ss]),0,7).astype(np.int64);y[ii,jj]=(a[ii,jj]&~7)|low
        return y.astype(float),side,dict(groups=side['groups'],nonempty_groups=int((counts>0).sum()),changed_cells=int((y!=a).sum()))
    def detect(self,*args,**kw):return self.inner.detect(*args,**kw)


def context(row,phase,expand=False):
    c,obj,_=refine.cpu_construct(row,phase);c=dict(c)
    if expand and 'a' in c:
        a=c['a'];mask=a['split']=={'development':1,'validation':3}[phase]
        mask &= a.get('eligible',np.ones(len(mask),bool));idx=np.flatnonzero(mask)
        # Real available observations only. Small source datasets use full real data
        # for capacity diagnostics; not independent data validation or task evaluation.
        if a['values'].ndim==2 and len(idx)<768:
            idx=np.flatnonzero(a.get('eligible',np.ones(len(mask),bool)));scope='full_real_dataset_capacity_check'
        else:scope='expanded_existing_phase'
        cap=max(1,8192//max(1,int(np.prod(a['values'].shape[1:-1]))));idx=idx[:cap]
        raw=a['values'][idx];ticks=c['rep'].encode(raw);c.update(idx=idx,raw=raw,ticks=ticks,represented=c['rep'].decode(ticks).astype(raw.dtype),x=ticks.reshape(-1,raw.shape[-1]),input_scope=scope)
        # Expanded mode below is restricted to non-temporal algorithms.
        c.pop('ids',None)
    c.setdefault('input_scope','original_registered_subset')
    if 'ids' not in c:
        from scripts.rp1.coverage_scale_v1 import mapping_ids
        c['ids']=mapping_ids(c['a'],row['dataset'],c['idx'],c['raw'].shape)
    return c,obj


def make(row,phase,spec):
    from watermark.benchmark.legacy_adapters_v4 import make_method,NAMES
    from watermark.benchmark import image_payload_v2 as im2,image_payload_v4 as im4
    from watermark.benchmark.domain_methods_v5 import HGW
    from watermark.benchmark.classic_execution_v2 import CachedLi2005
    c,old=context(row,phase,spec.get('expand',False));name=row['method'];mode=spec['mode']
    if mode=='continuous_rcv':
        obj=b.ContinuousRCV(core(old));c.update(x=c['raw'].reshape(c['x'].shape).astype(float)/c['rep'].quantum,custom_decoder=False)
    elif mode=='continuous_shehab':
        obj=b.ConfigurableShehab(c['ids'],c['rep'].std,c['lo'],c['hi'],column=spec['columns'][0],fraction=spec['fraction'],alpha=8,partitions=spec['partitions'],max_sweeps=64)
        c.update(x=c['raw'].reshape(c['x'].shape).astype(float),custom_decoder=False)
    elif mode=='native_preserve':obj=old
    else:
        cols=np.asarray(spec['columns'],int);x=c['x'][:,cols];names=np.asarray(c['names'])[cols];budget=spec['budget_ticks']
        meta=dict(c.get('m',{}));meta.pop('rcv_reference_field',None);meta.pop('rcv_target_field',None)
        if name in NAMES:
            obj=make_method(name,x,c['ids'],names,row['dataset']+'/recovery-v2/'+phase,c['fit'][:,cols],meta,budget_ticks=budget,sequence_length=c.get('seq') if not spec.get('expand') else None,sample_index=c.get('times') if not spec.get('expand') else None)
            inner=core(obj)
            lower=np.ceil(c['lo'][cols]/c['rep'].quantum[cols]);upper=np.floor(c['hi'][cols]/c['rep'].quantum[cols])
            if hasattr(inner,'bounds'):inner.bounds=np.stack([np.where(np.isfinite(lower),lower,-2**40),np.where(np.isfinite(upper),upper,2**40)],axis=1).astype(np.int64)
            if name=='QIM':inner.p['strength']=1
            if name=='SCPW':inner.p['residual_fraction']=.01
            if name=='Ontology-guided':obj=OntologyIterations(inner,spec.get('iterations',4096))
            if name=='Sion':obj=BoundedSion(inner,spec)
        elif name=='HGW':obj=HGW(x,row['dataset']+'/recovery-v2/'+phase)
        elif name in im2.NAMES:obj=im2.ImageMessage(name,c['ids'],fixed_column=0,epsilon=1,group_multiplier=1,min_digits=1)
        elif name in im4.NAMES:
            obj=im4.NumericalImageAdaptation(name,c['ids'],budget=np.full(len(cols),budget),lower=np.ceil(c['lo'][cols]/c['rep'].quantum[cols]),upper=np.floor(c['hi'][cols]/c['rep'].quantum[cols]),tick_scales=c['rep'].std[cols]/c['rep'].quantum[cols]);obj.p['epsilon']=1
            if name==im4.SARD:obj.p['msb']=1
            if name==im4.DCT:obj=DCTGroups(obj,spec.get('group_size',16))
        elif name=='Li2005-adapted':obj=CachedLi2005(c['ids'])
        else:raise ValueError('No compatible parameter adapter: '+name)
        obj=refine.FieldSubset(obj,cols.tolist());c['custom_decoder']=False
    return c,obj


def evaluate(row,phase,i,spec,dest):
    start=time.monotonic();signal.signal(signal.SIGALRM,v1.time_limit);signal.alarm(180)
    rec=dict(dataset=row['dataset'],method=row['method'],phase=phase,repeat=i,spec=spec)
    try:
        c,obj=make(row,phase,spec);key=hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/key'.encode()).digest()
        payload=hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/payload'.encode()).digest()[:(int(obj.information_bits)+7)//8]
        if row['method']=='Li2005-adapted':
            from watermark.benchmark.li2005_numeric_v1 import buyer_code
            payload=buyer_code(key,f'all-dataset-buyer-{i}')
        proposal,side,diag=obj.embed(c['x'],key,payload)
        native=audit.decode(obj,c,proposal,side,key,payload)
        raw=c['raw'].reshape(c['x'].shape);values=raw.astype(float).copy();mode=spec['mode'];changed=proposal!=c['x']
        if mode=='continuous_shehab':converted=proposal.copy();converted[:,c['ints']]=np.rint(converted[:,c['ints']])
        elif mode=='continuous_rcv':converted=proposal*c['rep'].quantum
        else:converted=np.rint(proposal)*c['rep'].quantum
        values[changed]=converted[changed]
        saved=values.reshape(c['raw'].shape).astype(c['raw'].dtype)
        dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'candidate.npz',values=saved,indices=c.get('idx',np.arange(len(c['x']))))
        audit.write(dest/'side.json',side);side=audit.read(dest/'side.json');saved=np.load(dest/'candidate.npz',allow_pickle=False)['values']
        if mode=='continuous_shehab':y=saved.reshape(c['x'].shape)
        elif mode=='continuous_rcv':y=saved.reshape(c['x'].shape)/c['rep'].quantum
        else:y=np.rint(saved.reshape(c['x'].shape)/c['rep'].quantum)
        dec=audit.decode(obj,c,y,side,key,payload);metrics=b.distortion(c,saved,reference=c['raw'])
        rec.update(status='evaluated',decoded=dec,native_decoded=native,**metrics,parameters=getattr(obj,'p',{}),capability=getattr(obj,'capability',{}),diagnostics=diag,key_hex=key.hex(),payload_hex=payload.hex(),input_scope=c['input_scope'],
          saved_product=str((dest/'candidate.npz').relative_to(ROOT)),side_file=str((dest/'side.json').relative_to(ROOT)),artifact_sha256={f:audit.sha(dest/f) for f in ('candidate.npz','side.json')},side_bytes=(dest/'side.json').stat().st_size)
    except Exception as e:rec.update(status='error',error=repr(e),traceback=traceback.format_exc())
    finally:signal.alarm(0)
    rec['seconds']=time.monotonic()-start;audit.write(dest/'record.json',rec);return rec


def profiles(row):
    name=row['method'];c,obj=context(row,'development');x=c['x'];q=c['rep'].quantum
    if name=='RCV':return [dict(mode='continuous_rcv')]
    if name=='Shehab':
        c,_=context(row,'development',True);col=int(np.argmax(c['rep'].std));n=min(8192,len(c['x']));m=256 if n>=4096 else 128 if n>=2048 else 64
        return [dict(mode='continuous_shehab',expand=True,columns=[col],fraction=f,partitions=m) for f in [.5,1,2]]
    specs=[dict(mode='native_preserve')]
    allowed={'SDHSW','QIM','HGW','NSHGW','WATERMILL','Sion','SCPW','Ontology-guided','Farfoura-PEE','GAHSW',*__import__('watermark.benchmark.image_payload_v2',fromlist=['NAMES']).NAMES,*__import__('watermark.benchmark.image_payload_v4',fromlist=['NAMES']).NAMES,'Li2005-adapted'}
    if name not in allowed:return specs
    eligible=np.flatnonzero(c['rep'].std>0)
    if not len(eligible):return specs
    best=int(eligible[np.argmax(c['rep'].std[eligible]/q[eligible])]);safe=np.flatnonzero((x.min(0)>np.ceil(c['lo']/q))&(x.max(0)<np.floor(c['hi']/q))&(c['rep'].std>0))
    if len(safe):best=int(safe[np.argmax(c['rep'].std[safe]/q[safe])])
    expand=name not in {'SCPW','NSHGW','Farfoura-PEE','GAHSW'}
    for cols,k in [(eligible.tolist(),10),([best],100),([best],1000)]:
        specs.append(dict(mode='fields',columns=cols,budget_ticks=k,expand=expand))
    if name=='Sion':specs.append(dict(mode='fields',columns=eligible.tolist(),budget_ticks=10000,expand=True,group_length=8))
    if name=='Ontology-guided':
        specs=specs[:1]+[dict(mode='fields',columns=[best],budget_ticks=k,iterations=4096,expand=True) for k in [100,1000,5000]]
    if name=='DCT2010-relational-adapted':
        specs=specs[:1]+[dict(mode='fields',columns=eligible.tolist(),budget_ticks=10,expand=True,group_size=k) for k in [4,32,64]]
    return specs


def work(row):
    root=v1.output(row);base=audit.read(root/'summary.json');dest=root/'refinement_v2';report=dest/'summary.json'
    if base['status'] in ('zero_ber','requires_input_adaptation'):return base
    if report.exists():return audit.read(report)
    trials=[];checks=[];chosen=None
    try:
        specs=profiles(row);audit.write(dest/'plan.json',dict(specs=specs,policy='exploratory parameter repair; same fixed credentials; original data only; never select a single successful validation repeat'))
        for k,spec in enumerate(specs):
            path=dest/'development'/f'p{k}';r=evaluate(row,'development',0,spec,path)
            trials.append(dict(spec=spec,ber=r.get('decoded',{}).get('ber'),field_constraints_pass=r.get('field_constraints_pass'),error=r.get('error'),record=str((path/'record.json').relative_to(ROOT))))
            if v1.qualified(r):chosen=spec;break
        if chosen:checks=[evaluate(row,'validation',i,chosen,dest/'validation'/f'r{i}') for i in range(3)]
        r=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if checks and all(v1.qualified(z) for z in checks) else 'unresolved',configuration_source='all_dataset_refinement_v2',selected_spec=chosen,development=trials,checks=checks,source_row=row)
    except Exception as e:r=dict(dataset=row['dataset'],method=row['method'],status='unresolved',error=repr(e),traceback=traceback.format_exc(),development=trials)
    audit.write(report,r)
    if r['status']=='zero_ber':audit.write(root/'summary.json',r)
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=10);p.add_argument('--methods',nargs='+');args=p.parse_args()
    rows=b.rows()
    if args.methods:rows=[r for r in rows if r['method'] in args.methods]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(work,r) for r in rows]):
            try:r=f.result();print(json.dumps({k:r.get(k) for k in ('dataset','method','status','error')},ensure_ascii=False),flush=True)
            except Exception as e:print(repr(e),flush=True)
