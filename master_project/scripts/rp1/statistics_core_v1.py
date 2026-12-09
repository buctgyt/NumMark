"""Fieldwise descriptive statistics from frozen numerical watermark artifacts.

No embedding, detection, fitting, prediction or attacks are imported or run.
"""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import argparse, csv, gzip, hashlib, json, sys, time, zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'configs/rp1/statistics_core_v1/protocol.json'
OUT=ROOT/'results/rp1_statistics_core_v1'
REPORT=ROOT/'reports/rp1_statistics_core_v1'
INDEX=ROOT/'reports/rp1_use_unified_v1/use_impact_main_table.csv'
SOURCES={}

def rel(p): return str(Path(p).resolve().relative_to(ROOT))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def track(p):
    p=Path(p); p=p if p.is_absolute() else ROOT/p
    key=rel(p)
    if key not in SOURCES:SOURCES[key]=sha(p)
    return p
def read(p):return json.loads(track(p).read_text())
def parse(x):
    if x in ('',None):return None
    if not isinstance(x,str):return x
    if x=='True':return True
    if x=='False':return False
    try:return json.loads(x)
    except ValueError:return x
def rows(p):
    with track(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def js(x):return json.dumps(clean(x),ensure_ascii=False,allow_nan=False)
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rr):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rr:w.writerow({k:js(v) if isinstance(v,(dict,list,tuple)) else v for k,v in clean(r).items()})
def arrays(p,keys):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k] for k in keys}
def header(z,key):
    f=z.open(key+'.npy');v=np.lib.format.read_magic(f)
    shape,fortran,dtype=(np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(f)
    assert not dtype.hasobject
    if fortran:
        f.close();return None,shape,dtype
    return f,shape,dtype
def selected_values(p,indices):
    # Stream compressed NPY rows; avoids loading the entire PTB-XL dataset.
    with zipfile.ZipFile(track(p)) as z:
        f,shape,dtype=header(z,'values')
        if f is None:
            with np.load(p,allow_pickle=False) as native:return native['values'][indices]
        width=int(np.prod(shape[1:]));step=max(1,8*1024*1024//(width*dtype.itemsize))
        dest=np.empty((len(indices),*shape[1:]),dtype=dtype)
        for start in range(0,shape[0],step):
            stop=min(start+step,shape[0]);count=(stop-start)*width*dtype.itemsize
            buf=f.read(count);assert len(buf)==count
            lo,hi=np.searchsorted(indices,[start,stop])
            if hi>lo:
                block=np.frombuffer(buf,dtype=dtype).reshape(stop-start,*shape[1:])
                dest[lo:hi]=block[indices[lo:hi]-start]
        f.close()
    return dest
def moment(a,mask=None):
    a=np.asarray(a,dtype=np.float64).reshape(-1,a.shape[-1])
    valid=np.isfinite(a) if mask is None else mask.reshape(a.shape)&np.isfinite(a)
    n=valid.sum(0); assert np.all(n>0) or len(a)==0
    if len(a)==0:return dict(n=n,mean=np.zeros(a.shape[1]),m2=np.zeros(a.shape[1]),scale=np.zeros(a.shape[1]))
    safe=np.where(valid,a,0);mu=safe.sum(0)/n
    centered=np.where(valid,a-mu,0)
    return dict(n=n,mean=mu,m2=np.square(centered).sum(0),scale=np.max(np.abs(safe),axis=0))
def merge(a,b):
    n=a['n']+b['n'];delta=b['mean']-a['mean']
    mean=a['mean']+delta*b['n']/n
    # Empty outside subset is common for full-support methods.
    mean=np.where(a['n']==0,b['mean'],mean)
    return dict(n=n,mean=mean,m2=a['m2']+b['m2']+delta**2*a['n']*b['n']/n,
                scale=np.maximum(a['scale'],b['scale']))
def stat(m,i):return dict(n=int(m['n'][i]),mean=float(m['mean'][i]),variance=float(m['m2'][i]/m['n'][i]),scale=float(m['scale'][i]))
def comparison(a,b):
    dm=b['mean']-a['mean'];dv=b['variance']-a['variance']
    mean_ok=abs(a['mean'])>1e-12*a['scale']
    var_ok=a['variance']>(1e-12*a['scale'])**2
    return dict(mean_delta=dm,mean_abs_delta=abs(dm),variance_delta=dv,variance_abs_delta=abs(dv),
        mean_relative_delta=dm/abs(a['mean']) if mean_ok else None,
        variance_relative_delta=dv/a['variance'] if var_ok else None,
        mean_relative_status='defined' if mean_ok else 'zero_or_near_zero_reference',
        variance_relative_status='defined' if var_ok else 'constant_or_numerically_small_reference')
def test_math():
    a=np.array([[1.,2.],[3.,4.],[5.,6.]])
    m=merge(moment(a[:1]),moment(a[1:]))
    np.testing.assert_allclose(m['mean'],a.mean(0));np.testing.assert_allclose(m['m2']/m['n'],a.var(0))
    np.testing.assert_allclose(merge(moment(a[:0]),moment(a))['m2'],moment(a)['m2'])
    # constant offset changes the mean but not variance; permutation keeps both.
    np.testing.assert_allclose(moment(a+7)['m2'],moment(a)['m2'])
    np.testing.assert_allclose(moment(a[::-1])['m2'],moment(a)['m2'])
    x=comparison(stat(moment(np.zeros((3,1))),0),stat(moment(np.ones((3,1))),0))
    assert x['mean_relative_delta'] is None and x['variance_relative_delta'] is None
    mask=np.array([[True,True],[False,True],[True,True]])
    np.testing.assert_allclose(moment(a,mask)['mean'],[3.,4.])
    return 6

def prepare():
    assert not CFG.exists(),'Already frozen; use run'
    index=rows(INDEX);quality={q['dataset']:q for q in rows(ROOT/'reports/rp1_task_quality_audit_v1/task_baseline_quality.csv')}
    datasets={};jobs=[]
    for did in sorted({r['dataset'] for r in index}):
        if did=='D25':
            prep=ROOT/'data/derived/dem_v1/D25/prepared.npz'
            datasets[did]=dict(prepared=rel(prep),metadata=None,dem=True)
        else:
            meta=track(quality[did]['metadata']);prep=meta.parent/'prepared.npz'
            datasets[did]=dict(prepared=rel(prep),metadata=rel(meta),dem=False)
        track(prep)
    for row in index:
        if row['group']=='zero_watermark' or not row['records']:continue
        records=parse(row['records']);norms=parse(row['normalized_records'])
        assert len(records)==len(norms)==3
        for rp,npth in zip(records,norms):
            r=read(rp);n=read(npth)
            assert n['record']==rp and n['record_sha256']==sha(ROOT/rp)
            cp=track(Path(rp).parent/'candidate.npz')
            hashes=r.get('artifacts',{});expected=hashes.get(rel(cp),hashes.get(cp.name))
            assert expected and expected==sha(cp),(rp,expected)
            control=track(n['control_record']);cr=read(control)
            if row['dataset']=='D25':ca=None
            else:
                ca=control.parent/('arrays.npz' if (control.parent/'arrays.npz').exists() else 'controls.npz')
                track(ca);expected=cr.get('arrays_sha256',cr.get('controls_sha256'))
                assert not expected or expected==sha(ca)
            jobs.append(dict(dataset=row['dataset'],method=row['method'],repeat=r['repeat'],record=rp,normalized=npth,
                candidate=rel(cp),control=rel(control),control_arrays=rel(ca) if ca else None,
                information_bits=parse(row['information_bits']),original_required=parse(row['original_required']),
                comparison_group=row.get('current_condition_key',row.get('current_comparison_group')),
                task_full_scored=n.get('full_scored_samples'),candidate_sha256=sha(cp)))
    assert len(jobs)==1854 and len(datasets)==22
    track(__file__)
    write(CFG,dict(version='statistics-core-v1',jobs=jobs,datasets=datasets,sources=SOURCES,
       statistic='population variance ddof=0 in float64; fieldwise; paired common finite mask; no units pooled',
       full_scope='entire existing eligible validation numerical input; outside saved support raw values unchanged; not whole source data or task scoring denominator',
       support_scope='indices actually supplied to historical embedder; all values in that support, not just changed cells',
       multidimensional='reduce all axes except last numeric field/channel; DEM explicitly one elevation field',
       relative_rule='abs(mean)>1e-12*max_abs; variance>(1e-12*max_abs)^2, otherwise NA; numerical conditioning not usability tolerance',
       zero='unchanged input, reuse clean field statistics; content verification remains separate; no new zero task executions',
       experiments_excluded=['SQL','new embeddings','model fitting','inference','attacks','detector reruns'],
       formula_checks=test_math()))
    print('FROZEN',len(jobs),'candidates',len(SOURCES),'source files',flush=True)

def load_dataset(did,cfg):
    ds=cfg['datasets'][did];p=ROOT/ds['prepared']
    if ds['dem']:
        a=arrays(p,['validation']);raw=a['validation'].reshape(-1,1);idx=np.arange(len(raw))
        return raw,idx,['elevation'],['m'],dict(layout='64x64 grid flattened to4096 cells,1field',source=ds['prepared'])
    with np.load(p,allow_pickle=False) as z:
        split=z['split'];eligible=z['eligible'] if 'eligible' in z.files else np.ones(len(split),bool)
        idx=np.flatnonzero(split==3);fields=z['field_names'].tolist()
    raw=selected_values(p,idx);meta=read(ds['metadata']);units=meta.get('units')
    if isinstance(units,dict):units=[units.get(f,'not supplied') for f in fields]
    elif not isinstance(units,list):units=['not supplied; see metadata']*len(fields)
    assert len(fields)==raw.shape[-1]==len(units)
    return raw,idx,fields,units,dict(layout=meta.get('layout',meta.get('structure','record,field')),
                                  source=ds['prepared'],metadata=ds['metadata'],selected_feature_scope='as prepared; not all fields of original source')

def get_triplet(job,raw,idx):
    ca=arrays(job['candidate'],['values'] if job['dataset']=='D25' else ['indices','values'])
    if job['dataset']=='D25':return np.arange(len(raw)),raw.copy(),ca['values'].reshape(-1,1),np.arange(len(raw))
    si=ca['indices'];pos=np.searchsorted(idx,si)
    assert len(np.unique(si))==len(si) and np.all(pos<len(idx)) and np.array_equal(idx[pos],si),job
    control=arrays(job['control_arrays'],['indices','represented'])
    ci=control['indices'];lookup={int(v):i for i,v in enumerate(ci)}
    ri=np.array([lookup[int(v)] for v in si]);rep=control['represented'][ri]
    assert rep.shape==ca['values'].shape==raw[pos].shape
    return pos,rep,ca['values'],si

def calculate(job,raw,idx,fields,units,cache=None):
    pos,rep,wm,si=get_triplet(job,raw,idx);r=raw[pos]
    common=np.isfinite(r)&np.isfinite(rep)&np.isfinite(wm)
    mask_out=np.ones(len(raw),bool);mask_out[pos]=False
    cache={} if cache is None else cache
    sig=hashlib.sha256(si.tobytes()).hexdigest()
    if sig not in cache:cache[sig]=moment(raw[mask_out])
    outside=cache[sig]
    mm=[moment(x,common) for x in (r,rep,wm)]
    full=[merge(outside,x) for x in mm]
    changed=((wm!=rep)&common).reshape(-1,len(fields)).sum(0)
    repchanged=((rep!=r)&common).reshape(-1,len(fields)).sum(0)
    result=[]
    for scope,ms in [('embedding_support',mm),('full_validation_numeric',full)]:
        for i,field in enumerate(fields):
            ss=[stat(x,i) for x in ms];n=ss[0]['n'];assert all(x['n']==n for x in ss)
            row=dict(dataset=job['dataset'],method=job['method'],repeat=job['repeat'],scope=scope,field=field,field_index=i,
                unit=units[i],variance_unit='('+units[i]+')^2',n=n,
                raw_mean=ss[0]['mean'],raw_variance=ss[0]['variance'],represented_mean=ss[1]['mean'],represented_variance=ss[1]['variance'],
                watermarked_mean=ss[2]['mean'],watermarked_variance=ss[2]['variance'],
                watermark_changed_cells=int(changed[i]),representation_changed_cells=int(repchanged[i]),watermark_changed_fraction=float(changed[i]/n),
                support_input_records=len(pos),full_numeric_records=len(raw),historical_task_scored=job['task_full_scored'],
                invalid_support_cells=int((~common).reshape(-1,len(fields)).sum(0)[i]),
                record=job['record'],control=job['control'],candidate_sha256=job['candidate_sha256'])
            for name,a,b in [('representation',ss[0],ss[1]),('watermark',ss[1],ss[2]),('total',ss[0],ss[2])]:
                row.update({name+'_'+k:v for k,v in comparison(a,b).items()})
            result.append(row)
    return result

def run():
    cfg=read(CFG);t=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    # Freeze validation before running descriptive computations.
    for p,h in cfg['sources'].items():assert sha(ROOT/p)==h,p
    summary=[];manifest=[];baseline=[];jobs_done=0
    for did in sorted(cfg['datasets']):
        dt=time.monotonic();raw,idx,fields,units,meta=load_dataset(did,cfg)
        mm=moment(raw)
        for i,f in enumerate(fields):baseline.append(dict(dataset=did,field=f,unit=units[i],**stat(mm,i),numeric_records=len(raw),source=meta['source']))
        jobs=[j for j in cfg['jobs'] if j['dataset']==did];cache={};counts=0
        target=REPORT/'statistics'/f'{did}.csv.gz';target.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(target,'wt',encoding='utf-8',newline='') as out:
            writer=None
            for job in jobs:
                rr=calculate(job,raw,idx,fields,units,cache)
                if writer is None:writer=csv.DictWriter(out,fieldnames=list(rr[0]));writer.writeheader()
                writer.writerows(clean(rr));counts+=len(rr);jobs_done+=1
                support=[r for r in rr if r['scope']=='embedding_support']
                summary.append(dict(dataset=did,method=job['method'],repeat=job['repeat'],fields=len(fields),
                    support_records=support[0]['support_input_records'],full_numeric_records=len(raw),task_scored=job['task_full_scored'],
                    watermark_changed_cells=sum(r['watermark_changed_cells'] for r in support),
                    support_scalar_cells=sum(r['n'] for r in support),
                    fields_with_actual_modification=sum(r['watermark_changed_cells']>0 for r in support),
                    invalid_support_cells=sum(r['invalid_support_cells'] for r in support),statistics_file=rel(target),record=job['record']))
                if jobs_done%15==0:
                    write(OUT/'progress.json',dict(status='running',dataset=did,completed_candidates=jobs_done,total=1854))
        manifest.append(dict(dataset=did,methods=len(jobs)//3,candidates=len(jobs),field_channels=len(fields),detail_rows=counts,
                            full_numeric_records=len(raw),shape=list(raw.shape),statistics_file=rel(target),sha256=sha(target),**meta))
        print(did,len(jobs),'saved candidates;',counts,'field/scope rows;',round(time.monotonic()-dt,2),'s',flush=True)
    csvwrite(REPORT/'statistics_candidate_summary.csv',summary);csvwrite(REPORT/'clean_statistics.csv',baseline)
    write(OUT/'execution.json',dict(status='complete',candidates=len(summary),combinations=len(summary)//3,datasets=manifest,
        field_scope_rows=sum(m['detail_rows'] for m in manifest),seconds=time.monotonic()-t,
        protocol_sha256=sha(CFG),new_embeddings=0,new_training=0,new_inference=0,new_attacks=0,new_detection=0))
    write(OUT/'progress.json',dict(status='complete',completed_candidates=1854,total=1854))

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='run':run()
    elif mode=='test':print(test_math(),'numerical checks passed')
    else:raise ValueError(mode)
