"""Official CoverType: immutable categorical fields, grouped splits, fixed task."""
from pathlib import Path
import argparse, gzip, hashlib, io, json, sys, time, zipfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1.literature_comparison_v9 import write,read,sha
RAW=ROOT/'data/raw/covertype_31'
DATA=ROOT/'data/derived/covertype_v1/D24'
NAMES=['Elevation','Aspect','Slope','Horizontal_Distance_To_Hydrology',
       'Vertical_Distance_To_Hydrology','Horizontal_Distance_To_Roadways',
       'Hillshade_9am','Hillshade_Noon','Hillshade_3pm','Horizontal_Distance_To_Fire_Points']

def metrics(y,prob):
    pred=np.argmax(prob,axis=1);cm=np.zeros((7,7),dtype=int)
    np.add.at(cm,(y,pred),1);tp=np.diag(cm);den=cm.sum(0)+cm.sum(1)
    return dict(accuracy=float(np.mean(pred==y)),macro_f1=float(np.mean(np.divide(2*tp,den,out=np.zeros(7,float),where=den>0))),
        recall_per_class=np.divide(tp,cm.sum(1),out=np.zeros(7,float),where=cm.sum(1)>0).tolist(),
        class_counts=cm.sum(1).tolist(),confusion_matrix=cm.tolist(),
        log_loss=float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-300)).mean()))

def predict(values,protected,model):
    z=(np.column_stack([values,protected])-model['mean'])/model['std']
    return softmax(z@model['weight']+model['intercept'],axis=1)

def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    if (DATA/'baseline.json').exists():
        print('REUSE_COVERTYPE',flush=True);return
    start=time.monotonic()
    with zipfile.ZipFile(RAW/'source.zip') as z:
        names=z.namelist();member=next(n for n in names if n.endswith('covtype.data.gz'))
        for name in names:
            if Path(name).name in ('covtype.info','old_covtype.info'):
                (RAW/Path(name).name).write_bytes(z.read(name))
        with gzip.GzipFile(fileobj=io.BytesIO(z.read(member))) as f:
            raw=np.loadtxt(f,delimiter=',',dtype=np.int32)
    assert raw.shape==(581012,55)
    x=raw[:,:10].astype(float);protected=raw[:,10:54].astype(np.uint8);y=raw[:,-1]-1
    assert set(np.unique(y))==set(range(7)) and np.isfinite(x).all()
    assert np.isin(protected,[0,1]).all()
    assert (protected[:,:4].sum(1)==1).all() and (protected[:,4:].sum(1)==1).all()
    unique,inverse=np.unique(raw[:,:54],axis=0,return_inverse=True)
    counts=np.bincount(inverse);labels=np.full(len(unique),7,int);maxlabels=np.zeros(len(unique),int)
    np.minimum.at(labels,inverse,y);np.maximum.at(maxlabels,inverse,y)
    split_group=np.empty(len(unique),np.int8);rng=np.random.default_rng(2026102301)
    for c in range(7):
        ids=rng.permutation(np.flatnonzero(labels==c));cuts=np.rint(np.array([0,.60,.75,.85,1])*len(ids)).astype(int)
        for phase in range(4):split_group[ids[cuts[phase]:cuts[phase+1]]]=phase
    split=split_group[inverse];ids=np.array([f'uci31/row/{i}' for i in range(len(x))])
    train=np.column_stack([x[split==0],protected[split==0]])
    mean=train.mean(0);std=train.std(0);std[std==0]=1
    z=np.column_stack([(train-mean)/std,np.ones(len(train))]);yy=y[split==0]
    calls=[0]
    def objective(flat):
        w=flat.reshape(55,7);scores=z@w;p=softmax(scores,axis=1);p[np.arange(len(yy)),yy]-=1
        loss=(logsumexp(scores,axis=1)-scores[np.arange(len(yy)),yy]).sum()+.5*np.sum(w[:-1]**2)
        grad=z.T@p;grad[:-1]+=w[:-1];calls[0]+=1
        if calls[0]%50==0:print('TRAIN',calls[0],float(loss),flush=True)
        return float(loss),grad.ravel()
    opt=minimize(objective,np.zeros(55*7),method='L-BFGS-B',jac=True,options=dict(maxiter=800,ftol=1e-9))
    w=opt.x.reshape(55,7);model=dict(mean=mean,std=std,weight=w[:-1],intercept=w[-1],classes=np.arange(7))
    np.savez_compressed(DATA/'prepared.npz',values=x,protected=protected,target=y,split=split,
        eligible=np.ones(len(x),bool),row_ids=ids,field_names=np.array(NAMES),group_ids=inverse)
    np.savez_compressed(DATA/'model.npz',**model)
    bounds={name:[None,None] for name in NAMES}
    for n in ['Slope','Horizontal_Distance_To_Hydrology','Horizontal_Distance_To_Roadways','Horizontal_Distance_To_Fire_Points']:bounds[n]=[0,90 if n=='Slope' else None]
    bounds['Aspect']=[0,360]
    for n in NAMES[6:9]:bounds[n]=[0,255]
    for j,n in enumerate(NAMES):
        lo,hi=bounds[n];assert lo is None or x[:,j].min()>=lo;assert hi is None or x[:,j].max()<=hi
    meta=dict(id='D24',name='UCI Forest CoverType',domain='forest_ecology',structure='numeric_table',
        task_kind='classification',task_mode='fixed_clean_model_inference',values_shape=list(x.shape),
        field_names=NAMES,protected_fields=['44 categorical indicators','target','row_ids','group_ids','split'],
        task_feature_count=54,editable_feature_count=10,target_classes=7,source_rows=len(raw),source_features=54,
        source_page='https://archive.ics.uci.edu/dataset/31/covertype',source_doi='10.24432/C50K5N',
        source_sha256=sha(RAW/'source.zip'),source_member=member,license='CC BY 4.0',
        units=['m','degree azimuth','degree','m','m','m','index 0-255','index 0-255','index 0-255','m'],
        constraints=dict(bounds=bounds,integer_columns=NAMES),quantum=[1.]*10,
        split_policy='60/15/10/15 percent of identical-full-feature groups, class-stratified by minimum label; conflicting labels retained within same group',
        split_counts={p:int((split==j).sum()) for j,p in enumerate(['train','development','calibration','validation'])},
        split_class_counts={p:np.bincount(y[split==j],minlength=7).tolist() for j,p in enumerate(['train','development','calibration','validation'])},
        unique_feature_groups=len(unique),duplicate_groups=int((counts>1).sum()),conflicting_label_groups=int((labels!=maxlabels).sum()),
        split_group_overlap=0,source_integer_ranges=np.column_stack([x.min(0),x.max(0)]).tolist(),
        baseline='train-only standardization, multinomial logistic sumNLL+0.5L2; all54 features; no watermark-dependent model selection',
        optimizer=dict(converged=bool(opt.success),message=str(opt.message),iterations=int(opt.nit)),
        generalization_scope='within frozen split; no unseen-region or independent spatial generalization claim',
        scientific_tolerance='not supplied; report changes, not universal usable/unusable judgments',
        data_source_count=1,preparation_seconds=time.monotonic()-start)
    write(DATA/'metadata.json',meta)
    outputs={};majority=int(np.bincount(yy).argmax())
    for phase,j in [('development',1),('calibration',2),('validation',3)]:
        idx=np.flatnonzero(split==j);prob=predict(x[idx],protected[idx],model)
        np.savez_compressed(DATA/f'{phase}_prediction.npz',indices=idx,probability=prob)
        outputs[phase]=dict(metrics=metrics(y[idx],prob),majority_accuracy=float(np.mean(y[idx]==majority)))
    write(DATA/'baseline.json',dict(tasks=outputs,prepared_sha256=sha(DATA/'prepared.npz'),model_sha256=sha(DATA/'model.npz')))
    print('PREPARED',json.dumps(dict(optimizer=meta['optimizer'],splits=meta['split_counts'],tasks=outputs)),flush=True)

def refine():
    """Continue the same training-only objective before freezing evaluation."""
    a=dict(np.load(DATA/'prepared.npz',allow_pickle=False));model=dict(np.load(DATA/'model.npz',allow_pickle=False))
    meta=read(DATA/'metadata.json')
    if meta['optimizer']['converged']:return
    train=a['split']==0;yy=a['target'][train]
    z=np.column_stack([(np.column_stack([a['values'][train],a['protected'][train]])-model['mean'])/model['std'],np.ones(train.sum())])
    def objective(flat):
        w=flat.reshape(55,7);s=z@w;p=softmax(s,axis=1);p[np.arange(len(yy)),yy]-=1
        loss=(logsumexp(s,axis=1)-s[np.arange(len(yy)),yy]).sum()+.5*np.sum(w[:-1]**2)
        g=z.T@p;g[:-1]+=w[:-1]
        return float(loss),g.ravel()
    opt=minimize(objective,np.vstack([model['weight'],model['intercept']]).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=4000,ftol=1e-9,maxcor=30))
    w=opt.x.reshape(55,7);model.update(weight=w[:-1],intercept=w[-1]);np.savez_compressed(DATA/'model.npz',**model)
    meta['initial_optimizer']=meta['optimizer'];meta['optimizer']=dict(converged=bool(opt.success),message=str(opt.message),additional_iterations=int(opt.nit),training_objective=float(opt.fun),selection='continued same training objective; no validation-based selection')
    write(DATA/'metadata.json',meta);outputs={};majority=int(np.bincount(yy).argmax())
    for phase,j in [('development',1),('calibration',2),('validation',3)]:
        idx=np.flatnonzero(a['split']==j);prob=predict(a['values'][idx],a['protected'][idx],model)
        np.savez_compressed(DATA/f'{phase}_prediction.npz',indices=idx,probability=prob)
        outputs[phase]=dict(metrics=metrics(a['target'][idx],prob),majority_accuracy=float(np.mean(a['target'][idx]==majority)))
    write(DATA/'baseline.json',dict(tasks=outputs,prepared_sha256=sha(DATA/'prepared.npz'),model_sha256=sha(DATA/'model.npz')))
    print('REFINED',meta['optimizer'],flush=True)

if __name__=='__main__':
    if '--refine' in sys.argv:refine()
    else:prepare()
