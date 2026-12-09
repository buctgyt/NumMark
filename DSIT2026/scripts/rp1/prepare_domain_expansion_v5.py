"""Prepare registered numerical subsets from official UCI bytes; train-only tasks."""
from pathlib import Path
import argparse, csv, hashlib, io, json, sys, tarfile, zipfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1.numerical_methods_v2 import write,read,sha
RAW=ROOT/'data/raw/domain_expansion_v5';DATA=ROOT/'data/derived/domain_expansion_v5'
IDS={'D21':'rnaseq','D22':'gas_drift','D23':'higgs'}

def evaluate(folder,values,phase='validation'):
    folder=Path(folder)
    with np.load(folder/'prepared.npz',allow_pickle=False) as f:
        shape=f['values'].shape;split=f['split'];y=f['target'];protected=f['protected']
    x=np.asarray(values)
    if x.shape!=shape or not np.isfinite(x).all():raise ValueError('Candidate shape/finite contract')
    with np.load(folder/'model.npz',allow_pickle=False) as f:model=dict(f)
    mask=split[...]=={'train':0,'development':1,'calibration':2,'validation':3}[phase]
    v=np.column_stack([x[mask],protected[mask]])
    z=(v-model['mean'])/model['std'];prob=softmax(z@model['weight']+model['intercept'],axis=1);classes=model['classes'];pred=classes[prob.argmax(1)]
    yy=y[mask];f1=[]
    for c in classes:
        tp=np.sum((pred==c)&(yy==c));den=np.sum(pred==c)+np.sum(yy==c);f1.append(2*tp/den if den else 0.)
    metrics=dict(accuracy=float(np.mean(pred==yy)),macro_f1=float(np.mean(f1)),log_loss=float(-np.log(np.maximum(prob[np.arange(len(yy)),yy],1e-300)).mean()))
    if len(classes)==2:
        pos=yy==1;n=pos.sum();m=len(pos)-n
        metrics['auroc']=float((rankdata(prob[:,1])[pos].sum()-n*(n+1)/2)/(n*m))
    diagnostics=dict(finite=bool(np.isfinite(x).all()),scope='numerical input diagnostics; task accuracy is not a universal scientific usability threshold')
    if folder.name=='D21':
        before=np.load(folder/'prepared.npz',allow_pickle=False)['values'][mask]
        top=np.argsort(before,axis=1)[:,-20:];after=np.argsort(x[mask],axis=1)[:,-20:]
        diagnostics['top20_expression_overlap']=float(np.mean([len(set(a)&set(b))/20 for a,b in zip(top,after)]))
        diagnostics['negative_expression_count']=int((x[mask]<0).sum())
        diagnostics['scope']='selected gene expression ranking and classification; no pathway/clinical claim, gene_XX annotations are anonymized'
    return dict(prediction=prob,metrics=metrics,domain_diagnostics=diagnostics)

def stratified(y):
    out=np.empty(len(y),np.int8);rng=np.random.default_rng(5231)
    for c in np.unique(y):
        ix=rng.permutation(np.flatnonzero(y==c));cuts=np.rint(np.array([0,.6,.75,.85,1])*len(ix)).astype(int)
        for k in range(4):out[ix[cuts[k]:cuts[k+1]]]=k
    return out

def prepare(did):
    folder=DATA/did;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metadata.json').exists():print('REUSE_PREPARED',did,flush=True);return
    raw=RAW/IDS[did];source_files={};extra={};protected=None
    if did=='D21':
        z=zipfile.ZipFile(raw/'source.zip');member=next(n for n in z.namelist() if n.endswith('.tar.gz'))
        with tarfile.open(fileobj=io.BytesIO(z.read(member)),mode='r:gz') as t:
            def get(s):return t.extractfile(next(m for m in t.getmembers() if m.name.endswith('/'+s))).read().decode()
            rows=list(csv.reader(io.StringIO(get('data.csv'))));names=np.array(rows[0][1:]);ids=np.array([r[0] for r in rows[1:]])
            full=np.array([r[1:] for r in rows[1:]],float);lab=list(csv.reader(io.StringIO(get('labels.csv'))))
        assert full.shape==(801,20531) and [r[0] for r in lab[1:]]==ids.tolist()
        classes,y=np.unique([r[1] for r in lab[1:]],return_inverse=True);split=stratified(y)
        # Freeze a tractable high-dimensional panel without consulting task scores.
        chosen=np.sort(np.argsort(full[split==0].var(0),kind='stable')[-512:]);x=full[:,chosen];names=names[chosen]
        extra=dict(original_numeric_shape=list(full.shape),selected_gene_indices=chosen.tolist(),feature_selection='512 greatest training-only variances; no calibration/validation feature selection',label_names=classes.tolist(),scientific_scope='selected numerical gene expression table, not raw counts or full transcriptome')
        name='UCI cancer RNA-Seq selected512';page='https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq'
    elif did=='D22':
        rows=[];labels=[];batch=[]
        with zipfile.ZipFile(raw/'source.zip') as z:
            for b in range(1,11):
                n=next(n for n in z.namelist() if n.endswith(f'/batch{b}.dat') or n==f'batch{b}.dat')
                for line in z.read(n).decode().splitlines():
                    tokens=line.split();labels.append(int(tokens[0])-1);values=np.zeros(128)
                    for v in tokens[1:]:
                        j,a=v.split(':');values[int(j)-1]=float(a)
                    rows.append(values);batch.append(b)
        x=np.array(rows);y=np.array(labels);batch=np.array(batch);assert x.shape==(13910,128)
        split=np.where(batch<=5,0,np.where(batch==6,1,np.where(batch==7,2,3))).astype(np.int8)
        names=np.array([f'sensor{j//8+1}_feature{j%8+1}' for j in range(128)]);ids=np.array([f'batch{b}/row{i}' for i,b in enumerate(batch)])
        extra=dict(batch=batch.tolist(),split_rule='batches1-5 train;6 development;7 calibration;8-10 validation; preserve collection shift',scientific_scope='128 derived chemical sensor responses, not raw time-series or gas concentration targets')
        name='UCI Gas Sensor Drift';page='https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset'
    else:
        a=np.loadtxt(raw/'first100000.csv',delimiter=',');assert a.shape==(100000,29)
        y=a[:,0].astype(int);low=a[:,1:22];keep=[j for j in range(21) if j not in (8,12,16,20)]
        x=low[:,keep];protected=low[:,[8,12,16,20]];names=np.array([f'low_level_{j}' for j in keep]);split=stratified(y);ids=np.array([f'original_row{i}' for i in range(len(x))])
        extra=dict(source_row_range=[0,100000],original_source_rows=11000000,omitted_high_level_features=7,protected_b_tag_columns=[8,12,16,20],source_normalization='published normalized features; do not infer SI units or measurement resolution',scientific_scope='official prefix100000 numerical events, 17 low-level continuous fields plus four protected b-tag fields; no derived feature inconsistency introduced',source_manifest='data/raw/domain_expansion_v5/higgs/source_manifest.json')
        name='UCI HIGGS prefix100000 low-level';page='https://archive.ics.uci.edu/dataset/280/higgs'
    if protected is None:protected=np.empty((len(x),0))
    assert np.isfinite(x).all() and np.isfinite(protected).all()
    # Identical input records must not occur in different phases.
    signatures=np.array([hashlib.sha256(np.r_[v,p].astype('<f8').tobytes()).hexdigest() for v,p in zip(x,protected)])
    grouped={}
    for i,sig in enumerate(signatures):grouped.setdefault(sig,[]).append(i)
    for members in grouped.values():
        ix=np.asarray(members)
        if len(np.unique(y[ix]))!=1:raise ValueError('Duplicate input has conflicting labels')
        if len(ix)>1:split[ix]=split[ix[0]]
    train=np.column_stack([x[split==0],protected[split==0]]);mean=train.mean(0);std=train.std(0);std[std==0]=1
    z=np.column_stack([(train-mean)/std,np.ones(len(train))]);classes=np.unique(y);yy=y[split==0];eye=np.eye(len(classes))[yy]
    def objective(flat):
        w=flat.reshape(z.shape[1],len(classes));scores=z@w
        loss=(logsumexp(scores,axis=1)-scores[np.arange(len(z)),yy]).sum()+.5*np.sum(w[:-1]**2)
        grad=z.T@(softmax(scores,axis=1)-eye);grad[:-1]+=w[:-1]
        return float(loss),grad.ravel()
    opt=minimize(objective,np.zeros(z.shape[1]*len(classes)),method='L-BFGS-B',jac=True,options=dict(maxiter=1500,ftol=1e-10))
    w=opt.x.reshape(z.shape[1],len(classes))
    np.savez_compressed(folder/'prepared.npz',values=x,target=y,split=split,eligible=np.ones(len(x),bool),row_ids=ids,field_names=names,protected=protected,group_ids=signatures)
    np.savez_compressed(folder/'model.npz',mean=mean,std=std,weight=w[:-1],intercept=w[-1],classes=classes)
    for p in raw.iterdir():
        if did=='D23' and p.name not in ('first100000.csv','source_manifest.json'):continue
        if p.is_file() and p.name!='download_transition.json':source_files[str(p.relative_to(ROOT))]=sha(p)
    meta=dict(id=did,name=name,domain={'D21':'molecular_biology','D22':'chemical_sensing','D23':'particle_physics'}[did],structure='numeric_table',task_kind='classification',task_mode='fixed_clean_model_inference',values_shape=list(x.shape),field_names=names.tolist(),protected_fields=['target','row_ids','group_ids','split','protected'],constraints=dict(bounds={n:[0,None] for n in names} if did=='D21' else {},integer_columns=[]),split_counts={n:int((split==j).sum()) for j,n in enumerate(['train','development','calibration','validation'])},split_group_overlap=0,baseline='train-only standardization and multinomial logistic sumNLL+0.5L2, L-BFGS-B max1500iterations',optimizer=dict(converged=bool(opt.success),message=str(opt.message),iterations=int(opt.nit)),source_page=page,source_files=source_files,measurement_precision='unknown; engineering representation is not scientific tolerance',scientific_tolerance='not supplied; report measured changes',**extra)
    write(folder/'metadata.json',meta)
    results={phase:evaluate(folder,x,phase)['metrics'] for phase in ['development','calibration','validation']}
    write(folder/'baseline.json',dict(task_metrics=results,majority_class=int(np.bincount(y[split==0]).argmax()),source_hashes=source_files))
    print('PREPARED',did,list(x.shape),results,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=list(IDS));args=p.parse_args()
    for did in args.datasets:prepare(did)
