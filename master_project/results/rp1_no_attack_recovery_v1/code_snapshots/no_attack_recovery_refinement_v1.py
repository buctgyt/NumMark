"""Follow-up: fixed eligible columns, unit-strength QIM and CPU checkpoint replay.

The column selection uses development inputs and training budgets, never labels,
messages or validation outcomes. Payload sizes and record supports stay fixed.
"""
from pathlib import Path
import csv,json,sys,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import no_attack_recovery_v1 as run
OUT=run.OUT/'refinement';original_construct=run.construct
ACTIVE=None

class FieldSubset:
    def __init__(self,inner,cols):
        self.inner=inner;self.cols=np.asarray(cols,int);self.name=inner.name
        self.information_bits=inner.information_bits
        self.p=dict(inner.p,selected_original_columns=cols)
        self.capability=dict(inner.capability,field_mapping='development-selected fixed columns; full output preserves all other fields')
    def embed(self,x,key,payload):
        z,s,d=self.inner.embed(x[:,self.cols],key,payload);y=x.copy();y[:,self.cols]=z
        return y,s,dict(d,selected_original_columns=self.cols.tolist())
    def detect(self,x,key,side,original=None):
        return self.inner.detect(x[:,self.cols],key,side,original=None if original is None else original[:,self.cols])

def cpu_construct(row,phase):
    name=row['method'];source=json.loads(row['source_records'])[0];family=source.split('/')[1][4:]
    if name=='Shehab' and 'Shehab-capacity2048' in source:
        mod=run.module('covertype_expansion_v1');cap=run.module('covertype_capacity_v1')
        c=dict(cap.context(row['dataset'],phase));c['ticks']=c['x']
        obj=mod.make_method(name,c['x'],c['ids'],c['names'],row['dataset']+'/covertype-v1/'+phase,c['fit'],c['m'],budget_ticks=10)
        def creds(r):return mod.seed(row['dataset'],phase,r,'key'),mod.seed(row['dataset'],phase,r,'payload')[:8]
        c.update(family=family,source=source,method=name,did=row['dataset'])
        return c,obj,creds
    if name=='Energy-frequency-NN':
        import torch
        torch.set_num_threads(1)
        if family=='interface_expansion_v1':
            mod=run.module(family);c=dict(mod.context(row['dataset'],phase));p=run.read(mod.CFG/row['dataset']/(name+'.json'))
            obj=mod.methods.Energy(c['a'],c['m'],c['idx'],p['length'],mod.OUT/'training'/row['dataset']/'checkpoint.pt',device='cpu')
            def creds(r):return mod.seed(row['dataset'],name,phase,r,'key'),mod.payload(row['dataset'],name,phase,r,p['information_bits'])
            c['custom_decoder']=True
        else:
            from watermark.benchmark import domain_neural_v5 as nn
            mod=run.module(family);did=row['dataset'];c=run.tuple_context(mod.context(did,phase))
            obj=nn.Neural.__new__(nn.Neural)
            obj.name=name;obj.shape=c['x'].shape;obj.maps=nn.layout(name,c['a'],c['m'],did,c['idx'],limit=128)
            obj.path=mod.OUT/'training'/did/name/'checkpoint.pt';obj.device='cpu'
            data=torch.load(obj.path,map_location='cpu',weights_only=True)
            assert data['training_steps']>0
            obj.net=nn.EnergyNet().to('cpu');obj.net.load_state_dict(data['model_state_dict']);obj.net.eval();obj.data=data;obj.information_bits=16
            obj.p=dict(checkpoint=str(obj.path),checkpoint_sha256=run.sha(obj.path),training_steps=data['training_steps'],scalar_bound_ticks=10,frame_limit=128,device='cpu')
            obj.capability=dict(function='message',original_access=False,identity='Energy-frequency-NN-frozen-checkpoint-CPU-replay')
            cfg=run.read(mod.CONFIG/f'{did}.json');root=hashlib.sha256(cfg['seed'].encode()).digest()
            def creds(r):
                label=f'{did}/{phase}/r{r}'.encode()
                return hashlib.sha256(root+label+b'/key').digest(),hashlib.sha256(root+label+b'/payload').digest()[:2]
        c.update(family=family,source=source,method=name,did=row['dataset'])
        c.setdefault('names',c['a']['field_names'])
        return c,obj,creds
    if name=='Li2005-adapted' and family=='covertype_expansion_v1':
        mod=run.module(family);c=dict(mod.context(row['dataset'],phase));c.setdefault('ticks',c['x'])
        from watermark.benchmark.classic_execution_v2 import CachedLi2005
        from watermark.benchmark.li2005_numeric_v1 import buyer_code
        obj=CachedLi2005(c['ids'])
        def creds(r):
            k=mod.seed(row['dataset'],phase,r,'key');return k,buyer_code(k,f'benchmark-buyer-{r}')
        c.update(family=family,source=source,method=name,did=row['dataset'])
        return c,obj,creds
    return original_construct(row,phase)

def construct(row,phase):
    c,obj,creds=cpu_construct(row,phase)
    if ACTIVE is None:return c,obj,creds
    from watermark.benchmark.legacy_adapters_v4 import make_method,NAMES
    from watermark.benchmark import image_payload_v2 as im2,image_payload_v4 as im4
    from watermark.benchmark.domain_methods_v5 import HGW
    from watermark.benchmark.classic_execution_v2 import CachedLi2005
    name=row['method'];cols=ACTIVE['columns'];x=c['x'][:,cols];names=np.asarray(c['names'])[cols];b=ACTIVE['budget_ticks']
    if name in NAMES:
        meta=dict(c.get('m',{}));meta.pop('rcv_reference_field',None);meta.pop('rcv_target_field',None)
        obj=make_method(name,x,c['ids'],names,row['dataset']+'/recovery-fields/'+phase,c['fit'][:,cols],meta,budget_ticks=b,
             sequence_length=c.get('seq'),sample_index=c.get('times'))
        inner=obj.method
        if name=='QIM':inner.p['strength']=1.
        elif name=='Shehab':inner.p.update(max_sweeps=64,normalize=True)
        elif name=='Sion':inner.sion['search_iterations']=128;inner.p['search_iterations']=128
        elif name=='SCPW':inner.p['residual_fraction']=ACTIVE.get('fraction',.001)
        if hasattr(inner,'bounds'):
            lower=np.ceil(c['lo'][cols]/c['rep'].quantum[cols]);upper=np.floor(c['hi'][cols]/c['rep'].quantum[cols])
            inner.bounds=np.stack([np.where(np.isfinite(lower),lower,-2**40),np.where(np.isfinite(upper),upper,2**40)],axis=1).astype(np.int64)
    elif name=='HGW':obj=HGW(x,row['dataset']+'/recovery-fields/'+phase)
    elif name in im2.NAMES:
        obj=im2.ImageMessage(name,c['ids'],fixed_column=0,epsilon=1,group_multiplier=1,min_digits=1)
    elif name in im4.NAMES:
        obj=im4.NumericalImageAdaptation(name,c['ids'],budget=run.budget(c)[cols],
            lower=np.ceil(c['lo'][cols]/c['rep'].quantum[cols]),upper=np.floor(c['hi'][cols]/c['rep'].quantum[cols]),
            tick_scales=c['rep'].std[cols]/c['rep'].quantum[cols])
        obj.p['epsilon']=1
        if name==im4.SARD:obj.p['msb']=1
        if name==im4.DCT:obj.p['average_group_size']=4
    elif name=='Li2005-adapted':obj=CachedLi2005(c['ids'])
    else:raise ValueError('No field-restricted adapter registered')
    obj=FieldSubset(obj,cols)
    return c,obj,creds

run.construct=construct

def work(row):
    global ACTIVE
    dest=OUT/row['dataset']/row['method'];sp=dest/'summary.json'
    if sp.exists():return run.read(sp)
    ACTIVE=None;initial=run.read(run.OUT/'execution'/row['dataset']/row['method']/'summary.json')
    result=dict(dataset=row['dataset'],method=row['method'],initial_status=initial['status'])
    if row['method']=='Energy-frequency-NN' or 'Method outside' in str(initial['audit'].get('error')):
        result['repaired_replay']=run.run_once(row,'validation',0,'native_default',dest/'historical_cpu',True)
        dev=run.run_once(row,'development',0,'native_default',dest/'development/native_cpu')
        if run.qualification(dev) and dev['wider_budget_pass']:
            result['validation']=[run.run_once(row,'validation',r,'native_default',dest/'validation'/f'r{r}') for r in range(3)]
        result['development']=[dict(profile='native_cpu',record=str(dest/'development/native_cpu/record.json'),qualified=run.qualification(dev))]
    else:
        try:
            c,_,_=cpu_construct(row,'development');b=run.budget(c)
            x=c['x'];q=c['rep'].quantum;lo=np.ceil(c['lo']/q);hi=np.floor(c['hi']/q)
            # Margin requirement uses development input, not the payload or result.
            safe=(x.min(0)>=lo+1)&(x.max(0)<=hi-1)&(b>=1)
            cols=np.flatnonzero(safe)
            if not len(cols):raise ValueError('No development field has one-step budget and boundary margin')
            # Prefer the largest allowance for the single-field profile; ties use schema order.
            best=int(cols[np.argmax(b[cols])]);specs=[dict(label='safe_columns',columns=cols.tolist(),budget_ticks=max(1,int(b[cols].min())))]
            if len(cols)>1:specs.append(dict(label='one_safe_field',columns=[best],budget_ticks=max(1,int(b[best]))))
            if row['method'] in ('Sion','Shehab','Ontology-guided','Farfoura-PEE'):
                specs.append(dict(label='wider_algorithm_budget',columns=[best],budget_ticks=min(50,max(1,int(.05*c['rep'].std[best]/q[best])))))
            result['frozen_search_specs']=specs
            run.write(dest/'search_specs.json',dict(specs=specs,input_sha256=run.fingerprint(x),policy='development geometry and training budget only; fixed columns across phases'))
            dev=[]
            for spec in specs:
                ACTIVE=spec;r=run.run_once(row,'development',0,'native_default',dest/'development'/spec['label']);r['spec']=spec;dev.append(r)
            choices=[r for r in dev if run.qualification(r) and r['wider_budget_pass']]
            chosen=min(choices,key=lambda r:(not r['original_budget_pass'],r['nrmse'])) if choices else None
            result['development']=[dict(spec=r['spec'],qualified=run.qualification(r),error=r.get('error'),
                ber=r.get('stages',{}).get('saved_unclipped',{}).get('ber'),record=str(dest/'development'/r['spec']['label']/'record.json')) for r in dev]
            result['selected_spec']=chosen['spec'] if chosen else None
            run.write(dest/'selection.json',dict(spec=result['selected_spec'],selection='development only; original budget first, then NRMSE'))
            if chosen:
                ACTIVE=chosen['spec']
                result['validation']=[run.run_once(row,'validation',r,'native_default',dest/'validation'/f'r{r}') for r in range(3)]
        except Exception as e:result['setup_error']=type(e).__name__+': '+str(e)
    vals=result.get('validation',[])
    if vals and all(run.qualification(r) for r in vals):
        if all(r['original_budget_pass'] for r in vals):result['status']='zero_ber_original_budget'
        elif all(r['wider_budget_pass'] for r in vals):result['status']='zero_ber_wider_budget'
        else:result['status']='validation_budget_failure'
    else:result['status']='not_resolved'
    run.write(sp,result);return result

def main():
    rows=list(csv.DictReader(run.INVENTORY.open(encoding='utf-8-sig')))
    allowed={'QIM','HGW','NSHGW','WATERMILL','Sion','Shehab','SCPW','Ontology-guided','Farfoura-PEE','GAHSW',
             'Zhang2011-numeric-adapted','ATBaM-adapted','Huang2009-cluster-adapted','Hu2009-numeric-adapted',
             'Zhou2007-BCH-core-adapted','Sardroudi2010-adapted','DCT2010-relational-adapted','Li2005-adapted','Energy-frequency-NN'}
    rows=[r for r in rows if r['method'] in allowed and run.read(run.OUT/'execution'/r['dataset']/r['method']/'summary.json')['status']!='zero_ber_original_budget']
    run.write(OUT/'protocol.json',dict(script_sha256=run.sha(__file__),parent_script_sha256=run.sha(run.__file__),
        count=len(rows),scope='follow-up exploratory refinements; original message lengths/record supports unchanged; no label use',
        no_new_independent_data=True,output='only no-attack recovery; original task and attack results cannot be reused for changed candidates'))
    with ProcessPoolExecutor(max_workers=6) as pool:
        fs={pool.submit(work,r):(r['dataset'],r['method']) for r in rows}
        for f in as_completed(fs):
            try:r=f.result();print(json.dumps({k:r.get(k) for k in ['dataset','method','status','setup_error']},ensure_ascii=False),flush=True)
            except Exception as e:print(json.dumps(dict(pair=fs[f],error=repr(e))),flush=True)

if __name__=='__main__':main()
