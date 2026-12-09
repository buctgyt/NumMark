"""Prepare D17 superconductivity descriptors; grouped, fixed clean-input baseline."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/numerical_expansion_v1/superconductivity'
DATA = ROOT / 'data/derived/numerical_expansion_v1/D17'
OUT = ROOT / 'results/rp1_numerical_expansion_v1/materials'
URL = 'https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip'
PAGE = 'https://archive.ics.uci.edu/dataset/464/superconductivty%2Bdata'

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def metrics(y, p):
    return dict(rmse=float(np.sqrt(np.mean((p-y)**2))), mae=float(np.mean(abs(p-y))),
                r2=float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)))

def descriptor_checks(x,names):
    # Standard deviation cannot exceed the range of the same finite population.
    pairs=[(i,names.index(n.replace('std_','range_',1))) for i,n in enumerate(names) if n.startswith('std_')]
    return dict(nonnegative_violations=int((x<0).sum()),std_above_range=sum(int((x[:,i]>x[:,j]+1e-10).sum()) for i,j in pairs),
                checked_property_pairs=len(pairs),scope='necessary descriptor inequalities, not chemical realizability')

def fit(x,y):
    mean=x.mean(0); scale=x.std(0); scale[scale==0]=1
    z=(x-mean)/scale; intercept=float(y.mean())
    weight=np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@(y-intercept))
    return dict(mean=mean,scale=scale,weight=weight,intercept=np.array(intercept))

def evaluate(dataset_dir, candidate_values, phase='validation'):
    folder=Path(dataset_dir)
    with np.load(folder/'prepared.npz',allow_pickle=False) as f:
        x=f['values']; y=f['target']; split=f['split']; protected=f['protected']; names=f['field_names'].tolist()
    v=np.asarray(candidate_values)
    if v.shape!=x.shape or not np.isfinite(v).all(): raise ValueError('Invalid numerical candidate')
    with np.load(folder/'model.npz',allow_pickle=False) as f: model=dict(f)
    phase_id={'train':0,'development':1,'calibration':2,'validation':3}[phase] if isinstance(phase,str) else phase
    mask=split==phase_id
    a=np.column_stack([protected[mask],v[mask]])
    p=((a-model['mean'])/model['scale'])@model['weight']+model['intercept']
    return dict(prediction=p,metrics=metrics(y[mask],p),evaluation_mask=mask,
                task_mode='fixed_model_inference', modified_task_inputs=int(np.count_nonzero(v[mask]!=x[mask])),
                domain_diagnostics=descriptor_checks(v[mask],names))

def main():
    for d in (RAW,DATA,OUT): d.mkdir(parents=True,exist_ok=True)
    archive=RAW/'source.zip'
    if not archive.exists():
        tmp=RAW/'source.zip.part'
        with urllib.request.urlopen(URL,timeout=120) as src,tmp.open('wb') as dst:
            while block:=src.read(1024*1024): dst.write(block)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise ValueError('Corrupt archive')
        tmp.replace(archive)
    with zipfile.ZipFile(archive) as z:
        def member(name): return next(n for n in z.namelist() if n.split('/')[-1]==name)
        text=z.read(member('train.csv')).decode('utf-8-sig')
        rows=list(csv.DictReader(io.StringIO(z.read(member('unique_m.csv')).decode('utf-8-sig'))))
    header=next(csv.reader(io.StringIO(text)))
    a=np.loadtxt(io.StringIO(text),delimiter=',',skiprows=1)
    assert a.shape==(21263,82) and len(rows)==len(a)
    y=a[:,-1]; full=a[:,:-1]
    assert np.isfinite(a).all()
    assert np.array_equal(y,np.array([float(r['critical_temp']) for r in rows]))
    # Union equal composition vectors and identical descriptors. Neither split
    # selection nor grouping uses target values or validation performance.
    parent=np.arange(len(a))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return int(i)
    seen={}
    composition_columns=[k for k in rows[0] if k not in ('critical_temp','material')]
    keys=[]
    for i,r in enumerate(rows):
        comp=np.array([float(r[k]) for k in composition_columns],dtype='<f8')
        # Normalize stoichiometry to combine equivalent scaled formulas.
        comp=np.round(comp/comp.sum(),12)
        kk=('comp:'+hashlib.sha256(comp.tobytes()).hexdigest(),
            'features:'+hashlib.sha256(full[i].astype('<f8').tobytes()).hexdigest(),
            'formula:'+r['material'].strip())
        keys.append(kk)
        for k in kk:
            if k in seen: parent[root(i)]=root(seen[k])
            else: seen[k]=i
    groups={}
    for i in range(len(a)): groups.setdefault(root(i),[]).append(i)
    group_ids=np.empty(len(a),dtype='U64'); split=np.empty(len(a),np.int8)
    for members in groups.values():
        label=min(k for i in members for k in keys[i]); gid=hashlib.sha256(label.encode()).hexdigest()
        u=int(hashlib.sha256(('D17-split-v1/'+gid).encode()).hexdigest()[:16],16)/2**64
        phase=0 if u<.6 else 1 if u<.75 else 2 if u<.85 else 3
        group_ids[members]=gid;split[members]=phase
    assert all((split==s).any() for s in range(4))
    for i in range(4):
        for j in range(i): assert not set(group_ids[split==i])&set(group_ids[split==j])
    # Number of elements is protected rather than relaxed into a continuous attribute.
    x=full[:,1:]; protected=full[:,:1]
    model=fit(full[split==0],y[split==0])
    np.savez_compressed(DATA/'prepared.npz',values=x,target=y,split=split,
        row_ids=np.array([f'D17/{i}' for i in range(len(x))]),field_names=np.array(header[1:-1]),
        protected=protected,group_ids=group_ids,formula=np.array([r['material'] for r in rows]))
    np.savez_compressed(DATA/'model.npz',**model)
    result=evaluate(DATA,x); mask=split==3
    constant=np.full(mask.sum(),y[split==0].mean())
    np.savez_compressed(OUT/'D17_baseline_arrays.npz',prediction=result['prediction'],target=y[mask],
                        row_ids=np.flatnonzero(mask),constant_prediction=constant)
    meta=dict(id='D17',name='Superconductivity',uci_id=464,domain='materials_science',structure='numeric_table',
        source_url=URL,metadata_url=PAGE,doi='10.24432/C53P47',license='CC BY 4.0',
        rows=len(x),modifiable_columns=x.shape[1],field_names=header[1:-1],
        protected_fields=['number_of_elements','critical_temp','material','element_composition','row_ids','split'],
        source_representation='UCI derived elemental-property descriptors; not raw synthesis experiments',
        encoding='float64 parsed from original decimal CSV; no artificial integer grid',
        measurement_precision='unknown; not inferred from CSV decimals',
        units='target critical temperature K; descriptor unit metadata incomplete; report fieldwise and training-scale normalized errors',
        constraints=dict(finite=True,constant_fields='freeze using training-only variance',
                         descriptor_consistency='check std <= range for each elemental-property block; diagnostic, not full composition realizability'),
        split_rule='SHA256 group 60/15/10/15; union normalized compositions, formula strings and identical descriptors; no label selection',
        split_counts={n:int((split==i).sum()) for i,n in enumerate(['train','development','calibration','validation'])},
        independent_groups=len(groups),split_group_overlap=0,
        task='critical_temperature_regression',task_mode='fixed_model_inference',model='standardized ridge alpha=1; training only',
        task_metrics=result['metrics'],constant_metrics=metrics(y[mask],constant),domain_diagnostics=result['domain_diagnostics'],
        scientific_tolerance='not supplied; report changes without usable/unusable label',
        scope='numeric descriptor ownership and predictive utility; no guarantee of chemically realizable edited descriptors',
        ready='baseline_and_candidate_evaluator',watermark_comparison='not_run',
        source_sha256=sha(archive),prepared_sha256=sha(DATA/'prepared.npz'),model_sha256=sha(DATA/'model.npz'))
    write(DATA/'metadata.json',meta);write(OUT/'D17_baseline.json',meta)
    write(RAW/'download.json',dict(url=URL,metadata_url=PAGE,sha256=sha(archive),bytes=archive.stat().st_size,license='CC BY 4.0'))
    write(ROOT/'configs/rp1/numerical_expansion_v1/materials.json',dict(version='numerical-expansion-v1',datasets=[dict(id='D17',
        directory=str(DATA.relative_to(ROOT)),evaluator='scripts.rp1.prepare_numerical_materials_v1:evaluate',
        baseline_path=str((OUT/'D17_baseline.json').relative_to(ROOT)),source_url=PAGE)]))
    print(json.dumps(dict(id='D17',rows=len(x),groups=len(groups),split_counts=meta['split_counts'],metrics=result['metrics'],
                         constant=meta['constant_metrics']),ensure_ascii=False),flush=True)

if __name__=='__main__': main()
