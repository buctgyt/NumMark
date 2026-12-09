"""Data-only adapters for K1. Does not train models or embed watermarks."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import hashlib
import io
import json
import zipfile

import numpy as np
from audit_supplemental_classification_files import group_key, split_groups

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def check_input(dataset, x):
    """Hard field constraints; never clip, impute, or silently drop records."""
    x = np.asarray(x)
    expected = {'dry_bean':16,'htru2':8,'gas_drift':128}[dataset]
    if x.ndim != 2 or x.shape[1] != expected or not np.isfinite(x).all():
        raise ValueError('Wrong shape, missing or non-finite feature')
    if dataset == 'dry_bean':
        positive = [i for i in range(16) if i != 5]
        conditions = [(x[:,positive]>0).all(axis=1), (x[:,[0,6]]==np.floor(x[:,[0,6]])).all(axis=1),
                      x[:,6]>=x[:,0], x[:,2]>=x[:,3], x[:,4]>=1,
                      (x[:,5]>=0)&(x[:,5]<1), (x[:,8]>0)&(x[:,8]<=1),
                      (x[:,9]>0)&(x[:,9]<=1)]
    elif dataset == 'htru2':
        conditions = [(x[:,[1,5]]>=0).all(axis=1)]
    else:
        conditions = [np.ones(len(x),dtype=bool)]
    valid = np.logical_and.reduce(conditions)
    if not valid.all():
        raise ValueError(f'{dataset}: input constraint violations at zero-based rows {np.flatnonzero(~valid)[:30].tolist()}')
    return {'passed':True,'rows':len(x),'features':expected,'nonfinite':0}


def write_carrier(path, features, x, integer_indices=()):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(features)
        for row in x:
            w.writerow([str(int(v)) if i in integer_indices else format(v,'.17g') for i,v in enumerate(row)])


def read_carrier(path, features):
    with Path(path).open(encoding='utf-8',newline='') as f:
        r=csv.reader(f)
        if next(r)!=features:
            raise ValueError('Carrier feature names/order changed')
        rows=list(r)
    if any(len(row)!=len(features) for row in rows):
        raise ValueError('Carrier column count changed')
    return np.ascontiguousarray(np.array(rows,dtype=np.float64))


def validate_watermark_input(dataset, carrier, features, original_ids, supplied_ids, original_x, mutable_indices):
    """Future S1/S2 boundary: metadata is separate; reject changes outside carrier scope."""
    if list(original_ids)!=list(supplied_ids):
        raise ValueError('Record identity/order changed')
    x=read_carrier(carrier,features)
    if x.shape!=original_x.shape:
        raise ValueError('Carrier row/column count changed')
    immutable=[i for i in range(x.shape[1]) if i not in mutable_indices]
    if not np.array_equal(x[:,immutable],original_x[:,immutable]):
        raise ValueError('Unregistered feature changed')
    check_input(dataset,x)
    return x


def prepare(dataset, config_path, output):
    config_path=Path(config_path); c=json.loads(config_path.read_text());output=Path(output)
    stamp=output/'preparation.json'
    if stamp.exists():
        saved=json.loads(stamp.read_text())
        assert saved['config_sha256']==sha(config_path), 'Configuration changed after preparation'
        for name,digest in saved['artifacts'].items():
            assert sha(output/name)==digest, name
        return saved
    output.mkdir(parents=True,exist_ok=True)
    features=c['data']['features']; classes=c['data']['classes']
    source_members={}
    if dataset=='dry_bean':
        import openpyxl
        source=ROOT/'data/rp1_k1_sources/dry_bean.zip'
        download=json.loads((source.parent/'dry_bean_download.json').read_text())
        assert sha(source)==download['sha256']
        with zipfile.ZipFile(source) as z:
            raw=z.read(c['data']['member'])
        source_members[c['data']['member']]=hashlib.sha256(raw).hexdigest()
        workbook=openpyxl.load_workbook(io.BytesIO(raw),read_only=True,data_only=True)
        it=workbook.worksheets[0].iter_rows(values_only=True)
        header=list(next(it))
        normalized=[c['data'].get('source_feature_aliases',{}).get(v,v) for v in header]
        assert normalized==features+['Class'], header
        rows=list(it);workbook.close()
        assert all(len(r)==17 and r[-1] in classes for r in rows)
        x=np.ascontiguousarray(np.array([r[:-1] for r in rows],dtype=np.float64))
        raw_y=[r[-1] for r in rows];ids=[str(i) for i in range(2,len(rows)+2)]
        batch=np.zeros(len(rows),dtype=int)
        groups=defaultdict(list);label_sets=defaultdict(set)
        for i,(row,label) in enumerate(zip(x,raw_y)):
            g=group_key(row);groups[g].append(i);label_sets[g].add(label)
        assert all(len(v)==1 for v in label_sets.values()), 'Conflicting duplicate labels'
        assignment={}
        for label in classes:
            assignment.update(split_groups({g:v for g,v in groups.items() if label_sets[g]=={label}},label))
        parts=[assignment[group_key(row)] for row in x]
    else:
        source=ROOT/c['data']['archive'];assert sha(source)==c['data']['archive_sha256']
        with zipfile.ZipFile(source) as z:
            if dataset=='htru2':
                raw=z.read('HTRU_2.csv');rows=list(csv.reader(io.StringIO(raw.decode(),newline='')))
                source_members['HTRU_2.csv']=hashlib.sha256(raw).hexdigest()
                assert all(len(r)==9 for r in rows)
                x=np.ascontiguousarray(np.array([r[:-1] for r in rows],dtype=np.float64))
                raw_y=[r[-1] for r in rows];ids=[str(i) for i in range(1,len(rows)+1)]
                batch=np.zeros(len(rows),dtype=int)
            else:
                rows=[];raw_y=[];ids=[];batches=[]
                for b in range(1,11):
                    name=f'Dataset/batch{b}.dat';raw=z.read(name)
                    source_members[name]=hashlib.sha256(raw).hexdigest()
                    for i,line in enumerate(raw.decode().splitlines(),1):
                        tok=line.split();pairs=[s.split(':') for s in tok[1:]]
                        assert [int(k) for k,v in pairs]==list(range(1,129))
                        rows.append([float(v) for k,v in pairs]);raw_y.append(tok[0]);ids.append(f'{b}:{i}');batches.append(b)
                x=np.ascontiguousarray(np.array(rows,dtype=np.float64));batch=np.array(batches,dtype=int)
        manifest=ROOT/c['split']['manifest'];assert sha(manifest)==c['split']['sha256']
        with manifest.open(newline='') as f: registered=list(csv.DictReader(f))
        assert len(registered)==len(x)
        for i,r in enumerate(registered):
            expected=r['source_row'] if dataset=='htru2' else r['batch']+':'+r['source_row']
            assert ids[i]==expected and raw_y[i]==r['label'] and group_key(x[i])==r['group_key']
        parts=[r['split'] for r in registered]
    assert len(x)==c['data']['expected_rows'] and len(set(ids))==len(ids)
    assert set(raw_y)==set(classes)
    y=np.array([classes.index(v) for v in raw_y],dtype=int)
    checks=check_input(dataset,x)
    ids=np.array(ids);parts=np.array(parts)
    group_partition=defaultdict(set)
    for row,p in zip(x,parts):group_partition[group_key(row)].add(p)
    assert all(len(v)==1 for v in group_partition.values()), 'Duplicate group crosses partitions'
    integer_indices=[features.index(f) for f in c['data']['integer_features']]
    write_carrier(output/'original_carrier.csv',features,x,integer_indices)
    restored=read_carrier(output/'original_carrier.csv',features)
    assert np.array_equal(restored,x), 'CSV float64 round trip changed values'
    counts={}
    for part in ['train','dev','test']:
        mask=parts==part
        assert set(y[mask])==set(range(len(classes))), 'Missing class in partition'
        counts[part]={label:int(np.sum(y[mask]==i)) for i,label in enumerate(classes)}
        np.savez(output/(part+'.npz'),x=restored[mask],y=y[mask],row_id=ids[mask],batch=batch[mask])
    with (output/'split_manifest.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['row_id','label','group_key','split','batch'])
        w.writerows((rid,label,group_key(row),p,int(b)) for rid,label,row,p,b in zip(ids,raw_y,x,parts,batch))
    if dataset=='dry_bean':
        formulas=[x[:,2]/x[:,3],np.sqrt(1-(x[:,3]/x[:,2])**2),np.sqrt(4*x[:,0]/np.pi),
                  x[:,0]/x[:,6],4*np.pi*x[:,0]/x[:,1]**2,x[:,7]/x[:,2]]
        residuals=np.column_stack([x[:,j]-f for j,f in zip([4,5,7,9,10,11],formulas)])
        np.savez(output/'formula_residuals.npz',row_id=ids,residuals=residuals,
                 fields=np.array(['AspectRatio','Eccentricity','EquivDiameter','Solidity','roundness','Compactness']))
    artifacts={p.name:sha(p) for p in output.iterdir() if p.is_file() and p.name!='preparation.json'}
    record={'dataset':dataset,'config_sha256':sha(config_path),'source':str(source.relative_to(ROOT)),
            'source_sha256':sha(source),'source_members':source_members,'input_checks':checks,
            'duplicate_extra_rows':len(x)-len(group_partition),'classes':classes,'features':features,
            'counts':counts,'csv_roundtrip_exact':True,'artifacts':artifacts,
            'feature_min':x.min(axis=0).tolist(),'feature_max':x.max(axis=0).tolist()}
    write_json(stamp,record)
    return record
