"""Small-sample pipeline checks, not published dataset benchmark scores."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'artifacts/scientific_precheck_deps')]
from watermark.benchmark.common import dump,sha256
OUT=ROOT/'results/rp1_scientific_precheck_v1'
def eurosat():
    j=json.loads((OUT/'eurosat_sample.json').read_text());rows=j['samples']
    x=np.array([r['band_means'] for r in rows]);labels=np.array([r['name'].split('/')[-2] for r in rows]);groups=[]
    for r in rows:
        geo=r['geospatial'];tie=geo['ModelTiepoint'];crs=geo['ProjectedCSTypeGeoKey']
        groups.append(f"{crs}/{int(tie[3]//50000)}/{int(tie[4]//50000)}")
    folds=np.array([int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%5 for g in groups])
    predictions=np.full(len(rows),'',dtype=object);logs=[]
    for fold in sorted(set(folds.tolist())):
        train=folds!=fold;test=~train
        assert not set(np.array(groups)[train])&set(np.array(groups)[test])
        mean=x[train].mean(0);sd=x[train].std(0);sd[sd==0]=1
        vocabulary=np.unique(labels[train]);centroids=np.array([((x[train]-mean)/sd)[labels[train]==c].mean(0) for c in vocabulary])
        distance=np.sum((((x[test]-mean)/sd)[:,None]-centroids[None])**2,axis=-1)
        predictions[test]=vocabulary[np.argmin(distance,axis=1)]
        logs.append(dict(fold=int(fold),train=int(train.sum()),test=int(test.sum()),training_classes=vocabulary.tolist()))
    f1=[]
    for c in sorted(set(labels)):
        tp=((labels==c)&(predictions==c)).sum();fp=((labels!=c)&(predictions==c)).sum();fn=((labels==c)&(predictions!=c)).sum()
        f1.append(float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
    duplicate_hashes=len(rows)-len(set(r['sha256'] for r in rows))
    result=dict(samples=len(rows),features='13 raw band means, no RGB conversion or assumed reflectance scale',
        model='train-fold standardized nearest-centroid',geographic_groups_50km=len(set(groups)),folds=logs,
        accuracy=float(np.mean(predictions==labels)),macro_f1=float(np.mean(f1)),duplicate_file_hashes=duplicate_hashes,
        min_sample_value=min(r['minimum'] for r in rows),max_sample_value=max(r['maximum'] for r in rows),
        all_finite=all(r['finite'] for r in rows),all_13_band_uint16=all(r['shape']==[64,64,13] and r['dtype']=='uint16' for r in rows),
        units='stored digital numbers; absolute reflectance scale/band names need authoritative mapping before physical index claims',
        scope='deterministic 6-files-per-class precheck; geographic group split sanity only, not a representative full-dataset accuracy estimate',
        formal_dataset_adapter_ready=False)
    dump(OUT/'eurosat_baseline.json',result);print(json.dumps(result),flush=True)
def pde():
    j=json.loads((OUT/'pde_sample.json').read_text())
    with np.load(ROOT/'data/raw/pdebench_precheck/sample.npz') as z:
        arrays={k:z[k] for k in z.files}
    results=[]
    for name,a in arrays.items():
        if name in ['velocity','particles'] and a.ndim==5 and a.shape[1]>=2:
            delta=np.asarray(a[:,1],float)-a[:,0]
            results.append(dict(name=name,shape=list(a.shape),persistence_next_frame_rmse=float(np.sqrt(np.mean(delta**2))),
                                reference_rms=float(np.sqrt(np.mean(np.asarray(a[:,1],float)**2)))))
    dump(OUT/'pde_baseline.json',dict(model='frame persistence only',results=results,
         numerical_units='as stored; no physical SI interpretation until generator attributes verified',
         full_trajectory_split_ready=False,trained_rollout_ready=False,
         scope='two-frame schema/task smoke test, not learned scientific forecasting benchmark'))
    print(json.dumps(dict(pde_persistence=results)),flush=True)
if __name__=='__main__':
    eurosat()
    if (OUT/'pde_sample.json').exists():pde()
