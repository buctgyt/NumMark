"""Saved-output recovery: native precision, proper payload capacity, domain parameters.
Uses original decoding algorithms; expected payload only used for BER scoring.
"""
from pathlib import Path
import sys,json,hashlib,time,signal,traceback,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_refinement_v2 as prev
v1,b,audit,refine=prev.v1,prev.b,prev.audit,prev.refine

class ContinuousDWT:
    def __init__(self,o,ratio):
        from watermark.benchmark.coverage4_methods import Method
        class FloatWave(Method):
            def _packed(self,x):return np.asarray(x,float)/self.q
        self.inner=FloatWave.__new__(FloatWave);self.inner.__dict__.update(o.__dict__)
        self.inner.p=dict(o.p,ratio=ratio)
        self.name=o.name;self.information_bits=o.information_bits;self.p=dict(self.inner.p,precision='native floating, no intermediate integer projection')
        self.capability=dict(o.capability,implementation='unchanged Haar/geometric-quantization algorithm; native float output')
    def embed(self,*a):return self.inner.embed(*a)
    def detect(self,*a,**kw):return self.inner.detect(*a,**kw)

class EnergyBound:
    def __init__(self,o,bound):
        self.inner=o;self.name=o.name;self.information_bits=16;self.p=dict(o.p,scalar_bound_ticks=bound,precision='native floating output');self.capability=getattr(o,'capability',{})
    def embed(self,x,key,payload):
        import torch
        from watermark.benchmark.interface_expansion_v1 import lit,payload_bits
        from watermark.benchmark.domain_neural_v5 import rng,spectrum,time_domain,bits
        o=self.inner;maps=o.mapping(key);v=torch.as_tensor(x.ravel()[maps],dtype=torch.float32,device='cpu');mean,std=o.data['mean'],o.data['std']
        interface=hasattr(o,'length')
        mask=(lit.generator(key,'energy-interface-whitening') if interface else rng(key,'v5/Energy/whitening')).integers(0,2,(len(v),16))
        bb=np.logical_xor(bits(payload,16)[None],mask)
        with torch.no_grad():
            z=((o.spectrum(v) if interface else spectrum(v))-mean)/std
            enc,_=o.net.encode(z,torch.as_tensor(bb,dtype=torch.float32));raw=o.inverse(enc,mean,std,o.length) if interface else time_domain(enc,mean,std)
            bound=self.p['scalar_bound_ticks'];y=(raw if bound is None else v+bound*torch.tanh((raw-v)/bound)).cpu().numpy()
        out=x.copy();out.ravel()[maps]=y
        return out,{},dict(frames=len(maps),checkpoint=self.p['checkpoint'],training_steps=self.p['training_steps'],bound_ticks=bound)
    def detect(self,*a,**kw):return self.inner.detect(*a,**kw)

class CapacityShehab(b.ConfigurableShehab):
    def __init__(self,*a,information_bits=64,**kw):
        super().__init__(*a,**kw);self.information_bits=information_bits;self.p.update(message_bits=information_bits)
    def embed(self,x,key,payload):
        from watermark.benchmark.common import legacy
        v=x[self.indices,self.column];center=float(np.median(v));scale=self.sd;radius=self.p['budget_training_sd_fraction']*scale
        lo=np.maximum(-radius,self.lower-v)/scale;hi=np.minimum(radius,self.upper-v)/scale
        profile=dict(mesh_initial=1.,mesh_cap=1.,mesh_expand=2.,mesh_contract=.5,mesh_tolerance=.001,improvement_tolerance=1e-12,alpha_f=self.p['sigmoid_alpha'],max_sweeps=self.p['max_sweeps'])
        bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:self.information_bits]
        z,side,diag=legacy('shehab_v083.method').embed(self.pk,(v-center)/scale,bits,key,lo,hi,profile,m=self.p['partitions'],c=.75,minimum=10)
        y=x.copy();y[self.indices,self.column]=z*scale+center
        return y,side,dict(diag,center=center,scale=scale)

class ShapeSDHSW:
    def __init__(self,o,groups):
        self.o=o;self.groups=groups;self.name='SDHSW';self.information_bits=64;self.p=dict(o.p,groups=groups);self.capability=getattr(o,'capability',{})
        self.spatial=hasattr(o,'inner') and 'spatial_mapping' in self.p
        prev.core(o).p['groups']=groups
    def embed(self,*a):return self.o.embed(*a)
    def detect(self,*a,**kw):return self.o.detect(*a,**kw)


def make(row,phase,spec):
    mode=spec['mode'];c,o=prev.context(row,phase,spec.get('expand',False));c=dict(c)
    if mode=='dwt_float':
        o=ContinuousDWT(prev.core(o),spec['ratio']);c.update(custom_decoder=False,x=c['raw'].reshape(c['x'].shape)/c['rep'].quantum)
    elif mode=='energy_float':o=EnergyBound(o,spec['bound'])
    elif mode=='shehab_capacity':
        o=CapacityShehab(c['ids'],c['rep'].std,c['lo'],c['hi'],column=spec['column'],fraction=spec['fraction'],alpha=spec['alpha'],partitions=spec['partitions'],max_sweeps=96,information_bits=spec['information_bits'])
        c.update(custom_decoder=False,x=c['raw'].reshape(c['x'].shape).astype(float))
    elif mode=='sdhsw_groups':
        if not c.get('dem'):
            ss=dict(mode='fields',columns=spec['columns'],budget_ticks=10,expand=True)
            c,o=prev.make(row,phase,ss)
        o=ShapeSDHSW(o,spec['groups'])
    elif mode=='selfid_expanded':
        from watermark.benchmark.literature_adapters_v8 import SelfIdentifying
        o=SelfIdentifying()
    elif mode=='medical_expanded':
        # Keep training-only fitted CP/PSO; preserve window/field mapping.
        inner=prev.core(o);inner.shape=c['x'].shape
        if hasattr(o,'seq') and o.seq is not None:raise ValueError('No relabeling or artificial expansion of temporal records')
        if hasattr(o,'shape'):o.shape=c['x'].shape
    else:raise ValueError(mode)
    return c,o

def decode(o,c,y,side,key,payload):
    if c['method']=='Shehab':
        r=o.detect(y,key,side);bits=np.asarray(r['bits']);expected=np.unpackbits(np.frombuffer(payload,np.uint8))[:o.information_bits]
        assert len(bits)==len(expected)
        return dict(ber=float((bits!=expected).mean()),erased_bits=int((bits<0).sum()),wrong_bits=int(((bits>=0)&(bits!=expected)).sum()),crc=None,message_bits=len(expected),decoded_bits=bits.tolist())
    return audit.decode(o,c,y,side,key,payload)

def evaluate(row,phase,i,spec,dest):
    start=time.monotonic();signal.signal(signal.SIGALRM,v1.time_limit);signal.alarm(180);rec=dict(dataset=row['dataset'],method=row['method'],phase=phase,repeat=i,spec=spec)
    try:
        c,o=make(row,phase,spec);key=hashlib.sha256(f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/key'.encode()).digest()
        base=f'all-dataset-recovery-v1/{row["dataset"]}/{phase}/{i}/payload'
        payload=hashlib.sha256(base.encode()).digest()[:(o.information_bits+7)//8]
        if row['method']=='Shehab' and len(set(np.unpackbits(np.frombuffer(payload,np.uint8))[:o.information_bits]))<2:
            # Same documented source requirement: threshold fitting needs both symbols.
            for k in range(1,100):
                payload=hashlib.sha256((base+f'/both-symbols/{k}').encode()).digest()[:(o.information_bits+7)//8]
                if len(set(np.unpackbits(np.frombuffer(payload,np.uint8))[:o.information_bits]))==2:break
        proposal,side,diag=o.embed(c['x'],key,payload)
        try:native=decode(o,c,proposal,side,key,payload)
        except Exception as e:native=dict(error=repr(e))
        mode=spec['mode'];raw=c['raw'].reshape(c['x'].shape);values=raw.astype(float).copy();mask=proposal!=c['x']
        if mode=='shehab_capacity':z=proposal.copy()
        elif mode in ('dwt_float','energy_float'):z=proposal*c['rep'].quantum
        else:z=np.rint(proposal)*c['rep'].quantum
        z[:,c['ints']]=np.rint(z[:,c['ints']]);values[mask]=z[mask];saved=values.reshape(c['raw'].shape).astype(c['raw'].dtype)
        dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'candidate.npz',values=saved,indices=c.get('idx',np.arange(len(c['x']))));audit.write(dest/'side.json',side)
        side=audit.read(dest/'side.json');saved=np.load(dest/'candidate.npz',allow_pickle=False)['values']
        if mode=='shehab_capacity':y=saved.reshape(c['x'].shape)
        elif mode in ('dwt_float','energy_float'):y=saved.reshape(c['x'].shape)/c['rep'].quantum
        else:y=np.rint(saved.reshape(c['x'].shape)/c['rep'].quantum)
        result=decode(o,c,y,side,key,payload)
        rec.update(status='evaluated',decoded=result,native_decoded=native,**b.distortion(c,saved,reference=c['raw']),parameters=getattr(o,'p',{}),capability=getattr(o,'capability',{}),diagnostics=diag,input_scope=c['input_scope'],key_hex=key.hex(),payload_hex=payload.hex(),saved_product=str((dest/'candidate.npz').relative_to(ROOT)),side_file=str((dest/'side.json').relative_to(ROOT)),artifact_sha256={f:audit.sha(dest/f) for f in ('candidate.npz','side.json')},side_bytes=(dest/'side.json').stat().st_size)
    except Exception as e:rec.update(status='error',error=repr(e),traceback=traceback.format_exc())
    finally:signal.alarm(0)
    rec['seconds']=time.monotonic()-start;audit.write(dest/'record.json',rec);return rec

def profiles(row):
    name=row['method'];c,o=prev.context(row,'development')
    if name=='Dataset-DWT':return [dict(mode='dwt_float',ratio=r) for r in [1.001,1.01,1.05]]
    if name=='Energy-frequency-NN':return [dict(mode='energy_float',bound=r) for r in [100,1000,None]]
    if name=='Shehab':
        msg=o.information_bits;c,_=prev.context(row,'development',True);eligible=np.flatnonzero(c['rep'].std>0);noninteger=[i for i in eligible if i not in c['ints']];use=noninteger or eligible.tolist();col=int(use[np.argmax(c['rep'].std[use])]);n=min(8192,len(c['x']));m=min(256,max(msg,2**int(np.floor(np.log2(max(2,n//20))))))
        return [dict(mode='shehab_capacity',column=col,expand=True,information_bits=msg,partitions=m,alpha=a,fraction=f) for f,a in [(.5,8),(1.,32),(2.,32)]]
    if name=='SDHSW':
        cols=np.flatnonzero((c['x'].min(0)>np.ceil(c['lo']/c['rep'].quantum)+1)&(c['x'].max(0)<np.floor(c['hi']/c['rep'].quantum)-1)&(c['rep'].std>0))
        if not c.get('dem') and len(cols)<2:return []
        return [dict(mode='sdhsw_groups',columns=cols.tolist(),groups=g) for g in [1,8,16]]
    if name=='SelfID':return [dict(mode='selfid_expanded',expand=True)]
    if name=='Medical-CP':return [dict(mode='medical_expanded',expand=True)]
    return []

def work(row):
    root=v1.output(row);base=audit.read(root/'summary.json');dest=root/'precision_v3';f=dest/'summary.json'
    if base['status'] in ('zero_ber','requires_input_adaptation'):return base
    if f.exists():return audit.read(f)
    trials=[];checks=[];chosen=None
    try:
        specs=profiles(row);audit.write(dest/'plan.json',dict(specs=specs,policy='fixed ordered parameter list; fixed credentials; preserves original payload lengths; exploratory checks on reused validation inputs'))
        for k,spec in enumerate(specs):
            path=dest/'development'/f'p{k}';r=evaluate(row,'development',0,spec,path)
            trials.append(dict(spec=spec,ber=r.get('decoded',{}).get('ber'),field_constraints_pass=r.get('field_constraints_pass'),error=r.get('error'),record=str((path/'record.json').relative_to(ROOT))))
            if v1.qualified(r):chosen=spec;break
        if chosen:checks=[evaluate(row,'validation',i,chosen,dest/'validation'/f'r{i}') for i in range(3)]
        r=dict(dataset=row['dataset'],method=row['method'],status='zero_ber' if checks and all(v1.qualified(z) for z in checks) else 'unresolved',configuration_source='all_dataset_precision_v3',selected_spec=chosen,development=trials,checks=checks,source_row=row)
    except Exception as e:r=dict(dataset=row['dataset'],method=row['method'],status='unresolved',error=repr(e),traceback=traceback.format_exc(),development=trials)
    audit.write(f,r)
    if r['status']=='zero_ber':audit.write(root/'summary.json',r)
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    rows=[r for r in b.rows() if r['method'] in ['Dataset-DWT','Energy-frequency-NN','Shehab','SDHSW','SelfID','Medical-CP']]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(work,r) for r in rows]):
            try:r=f.result();print(json.dumps({k:r.get(k) for k in ('dataset','method','status','error')},ensure_ascii=False),flush=True)
            except Exception as e:print(repr(e),flush=True)
