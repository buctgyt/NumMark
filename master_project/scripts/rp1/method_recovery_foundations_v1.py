"""One explicit saved-output recovery configuration per message method.

Reuse and independently decode existing successful products; run only the two
previously missing methods. No task labels, key search or payload shortening.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import no_attack_recovery_v1 as audit
from scripts.rp1 import no_attack_recovery_refinement_v1 as refine
from watermark.benchmark.recovery_foundations_v1 import ContinuousRCV,ConfigurableShehab
OUT=ROOT/'results/rp1_method_foundations_v1'

def rows():
    return list(csv.DictReader((ROOT/'reports/rp1_empirical_figures_v1/01a_overall_ber_data.csv').open(encoding='utf-8-sig')))

def choose():
    allrows=rows(); selected=[]
    preferred={'DEM-DCT':'D25','ECGMetadata':'D20','SensorStream':'D19','Medical-CP':'D01','ST-Mark':'D07'}
    for name in sorted({r['method'] for r in allrows}):
        if name in ('RCV','Shehab','Ontology-guided'):continue
        matches=[r for r in allrows if r['method']==name and r['ber_max'] and float(r['ber_max'])==0]
        chosen=next((r for r in matches if r['dataset']==preferred.get(name,'D15')),matches[0])
        selected.append(chosen)
    return selected

def distortion(c,saved,reference=None):
    flat=np.asarray(saved,float).reshape(c['x'].shape);raw=np.asarray(c['raw'],float).reshape(flat.shape)
    ref=np.asarray(c['represented'] if reference is None else reference,float).reshape(flat.shape)
    sd=np.asarray(c['rep'].std,float);denom=np.where(sd>0,sd,1)
    delta=flat-ref;total=flat-raw
    field_ok=bool(np.isfinite(flat).all() and (flat>=c['lo']).all() and (flat<=c['hi']).all()
                  and (not len(c['ints']) or np.array_equal(flat[:,c['ints']],np.rint(flat[:,c['ints']]))))
    return dict(nrmse=float(np.sqrt(np.mean((delta/denom)**2))),total_nrmse=float(np.sqrt(np.mean((total/denom)**2))),
        rmse_by_field=np.sqrt(np.mean(delta**2,axis=0)),max_abs_change_by_field=np.abs(delta).max(0),
        total_max_abs_change_by_field=np.abs(total).max(0),modified_fraction=float(np.mean(delta!=0)),
        total_modified_fraction=float(np.mean(total!=0)),field_constraints_pass=field_ok,
        field_names=c['names'],training_std=sd,quantum=c['rep'].quantum,output_dtype=str(saved.dtype),
        physical_input_sha256=audit.fingerprint(np.asarray(c['raw'])),represented_input_sha256=audit.fingerprint(ref),
        shape=list(c['raw'].shape),flat_shape=list(c['x'].shape),
        zero_variance_fields=np.flatnonzero(sd==0),zero_variance_field_changes=int(np.count_nonzero(delta[:,sd==0])))

def historical(row):
    dest=OUT/'existing'/row['method']; checks=[]
    c,obj,creds=refine.cpu_construct(row,'validation')
    # The v1 Gort output has its own historical algorithm; do not substitute v3.
    if c['family']=='image_payload_v1':
        from scripts.rp1 import image_payload_v1 as old
        obj=old.methods.ImageMessage(row['method'],c['ids'],fixed_column=c['fixed_column'],
            budget=c['budget'],lower=np.ceil(c['lo']/c['rep'].quantum),upper=np.floor(c['hi']/c['rep'].quantum))
    for i,p in enumerate(json.loads(row['source_records'])):
        p=ROOT/p;record=audit.read(p);key,payload=creds(i)
        key=bytes.fromhex(record['key_hex']) if 'key_hex' in record else key
        payload=bytes.fromhex(record['payload_hex']) if 'payload_hex' in record else payload
        with np.load(p.parent/'candidate.npz',allow_pickle=False) as f:saved=f['values'].copy()
        side=audit.read(p.parent/'side.json')
        y=(saved if c.get('dem') else c['rep'].encode(saved)).reshape(c['x'].shape)
        decoded=audit.decode(obj,c,y,side,key,payload)
        metrics=distortion(c,saved)
        check=dict(repeat=i,decoded=decoded,**metrics,key_hex=key.hex(),payload_hex=payload.hex(),
            source_record=str(p.relative_to(ROOT)),saved_product=str((p.parent/'candidate.npz').relative_to(ROOT)),
            side_file=str((p.parent/'side.json').relative_to(ROOT)),
            artifact_sha256={f:audit.sha(p.parent/f) for f in ('record.json','candidate.npz','side.json')},
            side_bytes=(p.parent/'side.json').stat().st_size,
            historical_ber=record['positive'].get('message_ber',record['positive'].get('ber')),
            parameters=record.get('parameters',record.get('method_parameters',getattr(obj,'p',{}))),
            capability=record.get('capability',record.get('method_capability',getattr(obj,'capability',{}))))
        audit.write(dest/f'r{i}.json',check);checks.append(check)
    result=dict(method=row['method'],dataset=row['dataset'],dataset_name=row['dataset_name'],
        evidence='historical saved products independently redecoded; retrospective configuration selection',
        export_rule='original registered integer representation and projection; unchanged historical pipeline',
        factory=dict(row=row,phase='validation',historical_family=c['family']),checks=checks,
        status='zero_ber' if all(x['decoded']['ber']==0 and x['decoded']['crc'] is not False and x['field_constraints_pass'] for x in checks) else 'needs_investigation')
    audit.write(dest/'summary.json',result);return result

def ontology():
    config=next(x for x in audit.read(ROOT/'configs/rp1/no_attack_recovery_v1/qualified_configurations.json')['configurations'] if x['method']=='Ontology-guided' and x['dataset']=='D20')
    row=next(x for x in rows() if x['method']==config['method'] and x['dataset']==config['dataset'])
    source=ROOT/config['selection_folder'];sel=audit.read(source/'summary.json');refine.ACTIVE=sel['selected_spec']
    c,obj,_=refine.construct(row,'validation');checks=[];dest=OUT/'existing'/'Ontology-guided'
    for i in range(3):
        p=source/'validation'/f'r{i}';rec=audit.read(p/'record.json')
        saved=np.load(p/'candidate.npz',allow_pickle=False)['values'];side=audit.read(p/'side.json')
        dec=audit.decode(obj,c,c['rep'].encode(saved).reshape(c['x'].shape),side,bytes.fromhex(rec['key_hex']),bytes.fromhex(rec['payload_hex']))
        check=dict(repeat=i,decoded=dec,**distortion(c,saved),parameters=rec['parameters'],capability=rec['capability'],
            key_hex=rec['key_hex'],payload_hex=rec['payload_hex'],source_record=str((p/'record.json').relative_to(ROOT)),
            saved_product=str((p/'candidate.npz').relative_to(ROOT)),side_file=str((p/'side.json').relative_to(ROOT)),
            artifact_sha256={f:audit.sha(p/f) for f in ('record.json','candidate.npz','side.json')},side_bytes=(p/'side.json').stat().st_size)
        checks.append(check);audit.write(dest/f'r{i}.json',check)
    result=dict(method=row['method'],dataset=row['dataset'],dataset_name=row['dataset_name'],
        evidence='previous development-selected profile; new saved-product redecoding',export_rule='unclipped integer representation; native dtype',
        factory=dict(row=row,phase='validation',selected_spec=sel['selected_spec']),checks=checks,
        status='zero_ber' if all(x['decoded']['ber']==0 and x['field_constraints_pass'] for x in checks) else 'needs_investigation')
    audit.write(dest/'summary.json',result);refine.ACTIVE=None;return result

def continuous(name,phase,repeat,*,fraction=.5,alpha=8.):
    row=next(x for x in rows() if x['method']==name and x['dataset']=='D15')
    c,old,_=refine.cpu_construct(row,phase)
    key=hashlib.sha256(f'foundation/{name}/{phase}/{repeat}/key'.encode()).digest()
    payload=hashlib.sha256(f'foundation/{name}/{phase}/{repeat}/message'.encode()).digest()[:8]
    raw=c['raw'].reshape(c['x'].shape).astype(float)
    if name=='RCV':obj=ContinuousRCV(old);x=raw/c['rep'].quantum
    else:obj=ConfigurableShehab(c['ids'],c['rep'].std,c['lo'],c['hi'],fraction=fraction,alpha=alpha);x=raw
    c=dict(c,x=x);start=time.monotonic();y,side,diag=obj.embed(x,key,payload)
    embed_seconds=time.monotonic()-start
    preexport=audit.decode(obj,c,y,side,key,payload)
    if name=='RCV':
        physical=raw.copy();changed=(y!=x)
        proposal_physical=y*c['rep'].quantum
        physical[changed]=proposal_physical[changed]
    else:physical=y
    native=physical.reshape(c['raw'].shape).astype(c['raw'].dtype)
    dest=OUT/'new'/name/f'f{fraction}_a{alpha}'/phase/f'r{repeat}';dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'candidate.npz',values=native,indices=c['idx']);audit.write(dest/'side.json',side)
    saved=np.load(dest/'candidate.npz',allow_pickle=False)['values'];side=audit.read(dest/'side.json')
    yz=saved.reshape(x.shape)/c['rep'].quantum if name=='RCV' else saved.reshape(x.shape)
    decoded=audit.decode(obj,c,yz,side,key,payload)
    metrics=distortion(c,saved,reference=c['raw'])
    # Counterfactual identifies rounding damage, not another acceptable export.
    rounded=c['rep'].decode(np.rint(saved/c['rep'].quantum)).astype(c['raw'].dtype)
    rz=rounded.reshape(x.shape)/c['rep'].quantum if name=='RCV' else rounded.reshape(x.shape)
    rounding_diagnostic=audit.decode(obj,c,rz,side,key,payload)
    rec=dict(method=name,dataset='D15',phase=phase,repeat=repeat,parameters=obj.p,capability=obj.capability,
        key_hex=key.hex(),payload_hex=payload.hex(),decoded=decoded,preexport_decoded=preexport,
        integer_rounding_diagnostic=rounding_diagnostic,diagnostics=diag,**metrics,
        embed_seconds=embed_seconds,side_bytes=(dest/'side.json').stat().st_size,
        saved_product=str((dest/'candidate.npz').relative_to(ROOT)),side_file=str((dest/'side.json').relative_to(ROOT)),
        artifact_sha256={f:audit.sha(dest/f) for f in ('candidate.npz','side.json')},factory_row=row)
    audit.write(dest/'record.json',rec);return rec

def new_method(name):
    checks=[continuous(name,'validation',i) for i in range(3)]
    result=dict(method=name,dataset='D15',dataset_name='Hydraulic',
        evidence='fixed configuration and three fixed new credentials on validation split',
        export_rule='continuous coordinates; original floating dtype; no integer rounding or budget projection',
        checks=checks,status='zero_ber' if all(x['decoded']['ber']==0 and x['field_constraints_pass'] for x in checks) else 'needs_investigation')
    audit.write(OUT/'new'/name/'summary.json',result);return result

def safe(kind,arg=None):
    try:
        if kind=='existing':return historical(arg)
        if kind=='ontology':return ontology()
        return new_method(arg)
    except Exception as e:
        r=dict(method=arg['method'] if isinstance(arg,dict) else (arg or 'Ontology-guided'),status='error',error=repr(e),traceback=traceback.format_exc())
        audit.write(OUT/'errors'/(r['method']+'.json'),r);return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['existing','new','all'],default='all');p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    tasks=[]
    if args.part in ('all','existing'):tasks=[('existing',r) for r in choose()]+[('ontology',None)]
    if args.part in ('all','new'):tasks += [('new',m) for m in ('RCV','Shehab')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(safe,*t) for t in tasks]):
            r=f.result();print(json.dumps({k:r.get(k) for k in ('method','dataset','status','error')},ensure_ascii=False),flush=True)
