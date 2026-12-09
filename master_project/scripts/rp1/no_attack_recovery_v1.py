"""Read-only historical replay and development-selected clean-recovery audit.

Historical products, decoders and registries are never overwritten. A new output
is admissible only after native-dtype save/read, with field constraints checked.
No payload shortening, favorable-key search, or task-label selection is used.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib, io, json, os, signal, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
OUT=ROOT/'results/rp1_no_attack_recovery_v1'
INVENTORY=ROOT/'reports/rp1_empirical_figures_v2/unattacked_nonzero_ber_inventory.csv'

def read(p): return json.loads(Path(p).read_text())
def clean(x):
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)): return [clean(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x): return None
    return x
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fingerprint(x): return hashlib.sha256(str((x.shape,x.dtype.str)).encode()+np.ascontiguousarray(x).tobytes()).hexdigest()
def module(name): return importlib.import_module('scripts.rp1.'+name)
def timeout(*_): raise TimeoutError('Per-embedding audit time limit: 120 seconds')

def tuple_context(t):
    a,m,rep,fit,idx,raw,ticks,represented,x,seq,ids,times,ints,lo,hi=t
    return dict(a=a,m=m,rep=rep,fit=fit,idx=idx,raw=raw,ticks=ticks,represented=represented,x=x,
                seq=seq,ids=ids,times=times,ints=ints,lo=lo,hi=hi,names=a['field_names'])

def construct(row,phase):
    """Recover original input/method factory; do not execute old experiment runners."""
    did,name=row['dataset'],row['method'];source=json.loads(row['source_records'])[0]
    family=source.split('/')[1][4:]
    # v3/v4 runners import an obsolete task-quality CSV at module import time.
    # The unchanged input context is v2; import algorithm classes directly.
    mod=module('image_payload_v2' if family.startswith('image_payload_') else family)
    if family in ('numerical_methods_v2','scientific_expansion_v3','legacy_uniform_v4','domain_expansion_v5'):
        if family=='numerical_methods_v2':
            a,m,rep,idx,raw,ticks,represented,x,seq,ids,lo,hi,ints=mod.context(did,phase)
            train=(a['split']==0)&a.get('eligible',np.ones(len(a['split']),bool))
            flat=a['values'][train].reshape(-1,x.shape[1]);fit=rep.encode(np.stack([flat.min(0),flat.max(0)]))
            c=dict(a=a,m=m,rep=rep,fit=fit,idx=idx,raw=raw,ticks=ticks,represented=represented,x=x,seq=seq,ids=ids,times=None,ints=ints,lo=lo,hi=hi,names=a['field_names'])
            obj=mod.make_method(name,x,ids,c['names'],did+'/v2/'+phase,fit,budget_ticks=10,sequence_length=seq)
            cfg=read(mod.CONFIG)
        else:
            c=tuple_context(mod.context(did,phase));cfg=read(mod.CONFIG/f'{did}.json')
            if family=='domain_expansion_v5': obj=mod.make(name,did,phase)
            else:
                version='v3' if family=='scientific_expansion_v3' else 'v4'
                obj=mod.make_method(name,c['x'],c['ids'],c['names'],did+'/'+version+'/'+phase,c['fit'],c['m'],budget_ticks=10,sequence_length=c['seq'],sample_index=c['times'])
        root=hashlib.sha256(cfg['seed'].encode()).digest()
        def creds(r):
            label=f'{did}/{phase}/r{r}'.encode()
            return hashlib.sha256(root+label+b'/key').digest(),hashlib.sha256(root+label+b'/payload').digest()[:obj.information_bits//8]
    elif family.startswith('image_payload_'):
        c=dict(mod.context(did,phase))
        from watermark.benchmark import image_payload_v2 as im2,image_payload_v4 as im4
        from watermark.benchmark.image_payload_v3 import CachedGort
        rep=c['rep'];kw=dict(budget=c['budget'],lower=getattr(rep,'tick_lower',np.ceil(c['lo']/rep.quantum)),upper=getattr(rep,'tick_upper',np.floor(c['hi']/rep.quantum)))
        if name in im2.NAMES:obj=im2.ImageMessage(name,c['ids'],fixed_column=c['fixed_column'])
        elif name in im4.NAMES:obj=im4.NumericalImageAdaptation(name,c['ids'],tick_scales=rep.std/rep.quantum,**kw)
        else:obj=CachedGort(c['ids'],fixed_column=c['fixed_column'],**kw)
        creds=lambda r:(mod.seed(did,phase,r,'key'),mod.seed(did,phase,r,'payload')[:8])
    elif family=='covertype_expansion_v1':
        c=dict(mod.context(did,phase));obj=mod.instance(name,did,phase)
        creds=lambda r:(mod.seed(did,phase,r,'key'),mod.seed(did,phase,r,'payload')[:max(1,obj.information_bits//8)])
    elif family=='coverage_scale_v1':
        c=dict(mod.context(did,phase));obj=mod.instance(name,c,did,phase)
        from watermark.benchmark.li2005_numeric_v1 import buyer_code
        def creds(r):
            key=mod.seed(did,phase,r,'key')
            return key,buyer_code(key,f'benchmark-buyer-{r}') if name=='Li2005-adapted' else mod.seed(did,phase,r,'payload')[:8]
    elif family in ('literature_comparison_v9','literature_adaptation_v8'):
        a,m,rep,idx,neg,raw,ticks,represented,x,segments,center,scale=mod.context(did,phase)
        _,fit,ints,lo,hi=mod.old.training(did)
        c=dict(a=a,m=m,rep=rep,fit=fit,idx=idx,raw=raw,ticks=ticks,represented=represented,x=x,segments=segments,ints=ints,lo=lo,hi=hi,names=a['field_names'])
        obj=mod.instance(name,did,phase)
        creds=lambda r:(mod.seed(did,name,phase,r,'key'),mod.seed(did,name,phase,r,'message')[:obj.information_bits//8])
    elif family=='interface_expansion_v1':
        c=dict(mod.context(did,phase));p=read(mod.CFG/did/(name+'.json'));obj=mod.instance(did,name,phase,p)
        creds=lambda r:(mod.seed(did,name,phase,r,'key'),mod.payload(did,name,phase,r,p['information_bits']))
        c['custom_decoder']=True
    elif family=='dem_benchmark_v1':
        c=dict(mod.context(phase));obj=mod.instance(name,c,phase)
        from watermark.benchmark.numerical_adapters_v2 import Representation
        rep=Representation(['elevation_m'],np.ones(1),c['std'],np.ones(1,bool),np.zeros(1,bool))
        c.update(rep=rep,raw=c['grid'],ticks=c['x'],represented=c['x'],lo=np.array([-32767]),hi=np.array([32767]),ints=[0],names=['elevation_m'],dem=True)
        from watermark.benchmark.li2005_numeric_v1 import buyer_code
        def creds(r):
            key=mod.seed(phase,r,'key')
            return key,buyer_code(key,f'D25/{phase}/recipient{r}') if name=='Li2005-adapted' else mod.seed(phase,r,'payload')[:obj.information_bits//8]
    else: raise ValueError('Unregistered family '+family)
    c.setdefault('ticks',c['x']);c.setdefault('names',c.get('a',{}).get('field_names'))
    c['family']=family;c['source']=source;c['method']=name;c['did']=did
    return c,obj,creds

def decode(obj,c,y,side,key,payload):
    from watermark.benchmark.runner import detect_case
    if c.get('custom_decoder') or c['method'] in ('SelfID','SensorStream','ECGMetadata'):
        result=obj.detect(y,key,payload,side)
    else: result=detect_case(obj,c['x'],y,side,key,payload)
    expected=np.unpackbits(np.frombuffer(payload,np.uint8))
    bits=np.asarray(result.get('bits',result.get('decoded_bits',[])))
    ber=result.get('message_ber',result.get('ber'))
    if len(bits)==len(expected) and len(bits):
        ber=float(np.mean(bits!=expected));erased=int((bits<0).sum());wrong=int(((bits>=0)&(bits!=expected)).sum())
    else: erased=result.get('erased_bits');wrong=None
    if ber is None: raise ValueError('No message BER in '+str(result.keys()))
    native=result.get('paper_bits');native_ber=float(np.mean(np.asarray(native)!=expected)) if native is not None else None
    return dict(ber=ber,erased_bits=erased,wrong_bits=wrong,paper_ber=native_ber,
                crc=result.get('crc'),message_bits=len(expected),decoded_bits=bits.tolist())

def budget(c):
    return np.ones(1) if c.get('dem') else np.minimum(10,np.floor(.01*c['rep'].std/c['rep'].quantum+1e-10))

def output_array(c,proposal,project):
    if c.get('dem'):
        z=np.rint(proposal)
        if project:z=np.clip(np.clip(z,c['x']-1,c['x']+1),-32767,32767)
        return z
    rep=c['rep'];z=proposal.reshape(c['ticks'].shape)
    if project:z=rep.project(z,c['ticks'],10)
    else:z=np.rint(z)
    return rep.decode(z).astype(c['raw'].dtype)

def run_once(row,phase,r,profile,dest,historical=False):
    start=time.monotonic();signal.signal(signal.SIGALRM,timeout);signal.alarm(120)
    rec=dict(dataset=row['dataset'],method=row['method'],phase=phase,repeat=r,profile=profile)
    try:
        c,obj,creds=construct(row,phase);original=c['x'];key,payload=creds(r)
        if historical:
            source=ROOT/json.loads(row['source_records'])[r];prior=read(source)
            if 'key_hex' in prior:key=bytes.fromhex(prior['key_hex'])
            if 'payload_hex' in prior:payload=bytes.fromhex(prior['payload_hex'])
        else:
            # New fixed credentials, never search keys/messages for a successful result.
            key=hashlib.sha256(f'no-attack-v1/{row["dataset"]}/{phase}/{r}/key'.encode()).digest()
            payload=hashlib.sha256(f'no-attack-v1/{row["dataset"]}/{phase}/{r}/payload'.encode()).digest()[:len(payload)]
            if row['method']=='Li2005-adapted':
                from watermark.benchmark.li2005_numeric_v1 import buyer_code
                payload=buyer_code(key,f'benchmark-buyer-{r}')
        full=c['x'];cols=None;old_budget=budget(c)
        if profile.startswith('eligible'):
            from watermark.benchmark.legacy_adapters_v4 import make_method,NAMES
            if row['method'] not in NAMES: raise ValueError('Field-subset profile unavailable for this method')
            if row['method'] in ('RCV','Dataset-DWT','SDHSW'):raise ValueError('Do not change required pair/spatial structure')
            cols=np.flatnonzero(old_budget>=1)
            if not len(cols):raise ValueError('No field permits one integer-lattice step')
            x=full[:,cols];names=np.asarray(c['names'])[cols]
            seq=c.get('seq',c['raw'].shape[-2] if c['raw'].ndim>=3 else None)
            b=2 if row['method']=='QIM' else max(1,int(old_budget[cols].min()))
            obj=make_method(row['method'],x,c['ids'],names,row['dataset']+'/clean-v1/'+phase,
                c['fit'][:,cols],c.get('m',{}),budget_ticks=b,sequence_length=seq,sample_index=c.get('times'))
            c=dict(c,x=x)
        inner=obj.method if hasattr(obj,'method') and not isinstance(obj.method,str) else obj
        if profile in ('low_strength','eligible_low'):
            if row['method']=='QIM':inner.p['strength']=2.
            elif row['method']=='ATBaM-adapted':inner.p['epsilon']=1;inner.p['gamma']=1
            elif row['method']=='Zhang2011-numeric-adapted':inner.p['group_multiplier']=1;inner.p['min_decimal_tick_digits']=1
            elif row['method']=='SCPW':inner.p['residual_fraction']=.01
            elif row['method']=='Sion':inner.sion['search_iterations']=128;inner.p['search_iterations']=128
            elif row['method']=='Shehab':inner.p['max_sweeps']=64
            elif row['method']=='DCT2010-relational-adapted':inner.p['average_group_size']=4
        elif profile=='more_optimization':
            if row['method']=='Shehab':inner.p['max_sweeps']=256
            elif row['method']=='Sion':inner.sion['search_iterations']=512;inner.p['search_iterations']=512
        t=time.monotonic();proposal,side,diag=obj.embed(c['x'],key,payload);embed_seconds=time.monotonic()-t
        if not np.isfinite(proposal).all():raise ValueError('Nonfinite proposal')
        stages={}
        for label,array in [('native',proposal),('rounded',np.rint(proposal))]:
            try:stages[label]=decode(obj,c,array,side,key,payload)
            except Exception as e:stages[label]=dict(error=type(e).__name__+': '+str(e))
        if cols is not None:
            expanded=full.copy();expanded[:,cols]=proposal
            cfull=dict(c,x=full);proposal_full=expanded
        else:cfull=c;proposal_full=proposal
        projected=output_array(cfull,proposal_full,True)
        unprojected=output_array(cfull,proposal_full,False)
        # Real serialization, including side information round-trip. Strict final
        # BER uses exactly the exported native-dtype array, never the float proposal.
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'candidate.npz',values=unprojected,indices=c.get('idx',np.arange(len(full))))
        write(dest/'side.json',side);side=read(dest/'side.json')
        with np.load(dest/'candidate.npz',allow_pickle=False) as f:saved=f['values'].copy()
        y=(saved if c.get('dem') else c['rep'].encode(saved)).reshape(full.shape)
        yp=(projected if c.get('dem') else c['rep'].encode(projected)).reshape(full.shape)
        for label,array in [('projected',yp),('saved_unclipped',y)]:
            try:stages[label]=decode(obj,c,array if cols is None else array[:,cols],side,key,payload)
            except Exception as e:stages[label]=dict(error=type(e).__name__+': '+str(e))
        rounded=np.rint(proposal_full);delta=np.abs(y-full);flat=saved.reshape(full.shape)
        ref=full*c['rep'].quantum
        field_ok=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all()
                      and (not len(c['ints']) or np.array_equal(flat[:,c['ints']],np.rint(flat[:,c['ints']]))))
        old_ok=bool((delta<=old_budget+1e-9).all())
        # Wider regime explicitly separate: <=5% training SD, up to50 ticks,
        # minimum1 tick only for nonconstant fields. It is not the old1% regime.
        wide=np.where(c['rep'].std>0,np.maximum(1,np.minimum(50,np.floor(.05*c['rep'].std/c['rep'].quantum))),0)
        if c.get('dem'):wide=np.array([5.])
        wide_ok=bool((delta<=wide+1e-9).all())
        sd=np.where(c['rep'].std>0,c['rep'].std,1)
        rec.update(status='evaluated',stages=stages,diagnostics=diag,parameters=getattr(obj,'p',{}),
            capability=getattr(obj,'capability',{}),key_hex=key.hex(),payload_hex=payload.hex(),information_bits=len(payload)*8,
            input_sha256=fingerprint(full),input_shape=list(full.shape),selected_columns=None if cols is None else cols.tolist(),
            input_indices_sha256=fingerprint(np.asarray(c.get('idx',np.arange(len(full))))),
            embed_seconds=embed_seconds,field_constraints_pass=field_ok,original_budget_pass=old_ok,wider_budget_pass=wide_ok,
            original_budget_ticks=old_budget,wider_budget_ticks=wide,max_change_ticks_by_field=delta.max(0),
            max_abs_change_by_field=np.abs(flat-ref).max(0),nrmse=float(np.sqrt(np.mean(((flat-ref)/sd)**2))),
            changed_fraction=float(np.mean(y!=full)),projection_changed_cells=int(np.count_nonzero(yp!=rounded)),
            side_bytes=(dest/'side.json').stat().st_size,source=c['source'],historical_replay=historical)
        if historical:
            with np.load(source.parent/'candidate.npz',allow_pickle=False) as f:old=f['values']
            rec['saved_projected_matches_history']=bool(np.array_equal(old,projected.reshape(old.shape)))
            rec['historical_ber']=prior['positive'].get('message_ber',prior['positive'].get('ber'))
            rec['source_sha256']=sha(source)
            # A replay mismatch must never be attributed as an old failure cause.
            rec['replay_valid']=rec['saved_projected_matches_history'] and stages.get('projected',{}).get('ber')==rec['historical_ber']
        rec['artifacts']={p.name:sha(p) for p in (dest/'candidate.npz',dest/'side.json')}
    except Exception as e:rec.update(status='error',error=type(e).__name__+': '+str(e),traceback=traceback.format_exc())
    finally:signal.alarm(0)
    rec['seconds']=time.monotonic()-start;write(dest/'record.json',rec);return clean(rec)

def profiles(name):
    p=['native_default']
    if name in ('QIM','ATBaM-adapted','Zhang2011-numeric-adapted','SCPW','Sion','Shehab','DCT2010-relational-adapted'):p+=['low_strength']
    if name in ('QIM','NSHGW','HGW','WATERMILL','Shehab','Sion','SCPW','Ontology-guided','Farfoura-PEE','GAHSW','PKF') and name!='HGW':p+=['eligible_low']
    if name in ('Sion','Shehab'):p+=['more_optimization']
    return p

def qualification(r):
    d=r.get('stages',{}).get('saved_unclipped',{})
    return r.get('status')=='evaluated' and d.get('ber')==0 and d.get('crc') is not False and r.get('field_constraints_pass')

def combo(row,audit_only=False):
    dest=OUT/'execution'/row['dataset']/row['method']
    rp=dest/'summary.json'
    if rp.exists():return read(rp)
    audit=run_once(row,'validation',0,'native_default',dest/'historical',True)
    if audit_only:return dict(dataset=row['dataset'],method=row['method'],audit_status=audit['status'])
    dev=[]
    for p in profiles(row['method']):
        r=run_once(row,'development',0,p,dest/'development'/p);dev.append(r)
    choices=[r for r in dev if qualification(r) and r.get('wider_budget_pass')]
    chosen=min(choices,key=lambda r:(not r['original_budget_pass'],r['nrmse'],r['side_bytes'])) if choices else None
    result=dict(dataset=row['dataset'],method=row['method'],historical_mean_ber=float(row['ber_mean']),
                historical_max_ber=float(row['ber_max']),audit=audit,development_profiles=[dict(profile=r['profile'],status=r['status'],
                error=r.get('error'),ber=r.get('stages',{}).get('saved_unclipped',{}).get('ber'),qualified=qualification(r),
                original_budget_pass=r.get('original_budget_pass'),wider_budget_pass=r.get('wider_budget_pass')) for r in dev],
                selected_profile=chosen['profile'] if chosen else None)
    # Freeze before validation; validation never changes the selected profile.
    write(dest/'selection.json',dict(selected_profile=result['selected_profile'],selection='development0 only; old budget first, then minimum NRMSE',
                                   source_records=[str(dest/'development'/r['profile']/'record.json') for r in dev]))
    if chosen:
        val=[run_once(row,'validation',r,chosen['profile'],dest/'validation'/f'r{r}') for r in range(3)]
        result['validation']=val
        ok=all(qualification(r) for r in val)
        if ok and all(r['original_budget_pass'] for r in val) and chosen['original_budget_pass']:status='zero_ber_original_budget'
        elif ok and all(r['wider_budget_pass'] for r in val):status='zero_ber_wider_budget'
        else:status='development_success_validation_failure'
    else:status='no_qualified_development_configuration'
    result['status']=status;write(rp,result);return clean(result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--datasets',nargs='*');p.add_argument('--methods',nargs='*');p.add_argument('--audit-only',action='store_true');args=p.parse_args()
    rows=list(csv.DictReader(INVENTORY.open(encoding='utf-8-sig')))
    rows=[r for r in rows if (not args.datasets or r['dataset'] in args.datasets) and (not args.methods or r['method'] in args.methods)]
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=OUT/'protocol.json'
    if not protocol.exists():write(protocol,dict(version=1,inventory_sha256=sha(INVENTORY),script_sha256=sha(__file__),
        target='All251 previously nonzero-BER combinations; preserve existing message sizes/input supports',
        historical='one credential replay; exact saved-array equality required for causal attribution',
        search='predeclared method-specific profiles; development repeat0 only; do not change keys or shorten messages',
        validation='three new fixed credentials on historical validation input; not new unseen datasets',
        budget='original budget versus explicit wider5% SD/max50 ticks/min1 nonconstant tick; DEM1m versus5m',
        export='native dtype and side JSON save/read; no post-embedding clipping in candidate configurations',
        success='BER=0, no erasures, CRC if applicable, field constraints and declared budget',
        exclusions='presence-only and zero-watermark schemes do not receive invented message BER',
        limits='no new task or attack conclusions; no guarantee of zero BER outside checked inputs/credentials'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(combo,r,args.audit_only):(r['dataset'],r['method']) for r in rows}
        for f in as_completed(fs):
            try:r=f.result();print(json.dumps({k:r.get(k) for k in ('dataset','method','status','selected_profile','audit_status')},ensure_ascii=False),flush=True)
            except Exception as e:print(json.dumps(dict(pair=fs[f],worker_error=repr(e))),flush=True)

if __name__=='__main__':main()
