"""Saved-certificate negatives and one frozen unsupervised RNA-Seq grouping model."""
from pathlib import Path
from functools import lru_cache
import sys,json,hashlib,argparse,time
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from watermark.benchmark import zero_numeric_v8 as za,zero_numeric_v2 as zb,zero_rsd_v1 as zr
from watermark.benchmark import classic_numeric_v1 as zc
from watermark.benchmark.classic_execution_v2 import zero_features
zc.zero_features=zero_features
OUT=ROOT/'results/rp1_zero_cluster_v1';REPORT=ROOT/'reports/rp1_zero_cluster_v1'
CFG=ROOT/'configs/rp1/zero_cluster_v1/protocol.json'
INDEX=ROOT/'reports/rp1_zero_scope_v1/use_impact_main_table.csv'

def fp(x):
    x=np.asarray(x)
    return hashlib.sha256(str((x.shape,x.dtype.str)).encode()+x.tobytes()).hexdigest()

def agreement(a,b):
    a=np.asarray(a);b=np.asarray(b);assert len(a)==len(b) and len(a)>1
    _,ia=np.unique(a,return_inverse=True);_,ib=np.unique(b,return_inverse=True)
    table=np.zeros((ia.max()+1,ib.max()+1),np.int64);np.add.at(table,(ia,ib),1)
    row=table.sum(1);col=table.sum(0);n=len(a)
    pair=lambda x:float(np.sum(x*(x-1)/2))
    total=n*(n-1)/2;expected=pair(row)*pair(col)/total;den=(pair(row)+pair(col))/2-expected
    ari=(pair(table)-expected)/den if den else 1.
    i,j=np.nonzero(table);prob=table[i,j]/n
    mi=float(np.sum(prob*np.log(table[i,j]*n/(row[i]*col[j]))))
    entropy=lambda q:float(-np.sum((q/n)*np.log(q/n)))
    denom=(entropy(row)+entropy(col))/2
    return dict(ari=float(ari),nmi=float(mi/denom) if denom else 1.)

def silhouette(x,labels):
    labels=np.asarray(labels);clusters=np.unique(labels)
    if not 1<len(clusters)<len(labels):return None
    distances=cdist(x,x);scores=[]
    for i,label in enumerate(labels):
        own=labels==label;n=own.sum()
        if n==1:scores.append(0.);continue
        a=distances[i,own].sum()/(n-1)
        b=min(distances[i,labels==c].mean() for c in clusters if c!=label)
        scores.append((b-a)/max(a,b) if max(a,b)>0 else 0.)
    return float(np.mean(scores))

def predict(model,x):
    standardized=(np.asarray(x,dtype=float)-model['mean'])/model['scale']
    distance=cdist(standardized,model['centroids'],metric='sqeuclidean')
    return standardized,np.argmin(distance,axis=1),distance

def metrics(model,x,truth):
    standardized,labels,dist=predict(model,x)
    return dict(samples=len(x),clusters=int(len(np.unique(labels))),cluster_counts=np.bincount(labels,minlength=5).tolist(),
        **agreement(truth,labels),silhouette=silhouette(standardized,labels),
        mean_squared_center_distance=float(dist.min(1).mean()),
        median_assignment_margin=float(np.median(np.sort(dist,axis=1)[:,1]-dist.min(1))))

def contrast(model,a,b,truth):
    _,la,da=predict(model,a);_,lb,db=predict(model,b)
    ma,mb=metrics(model,a,truth),metrics(model,b,truth)
    delta=db-da
    return dict(reference=ma,candidate=mb,partition_agreement=agreement(la,lb),changed_assignments=int(np.count_nonzero(la!=lb)),
        delta={k:mb[k]-ma[k] if ma[k] is not None and mb[k] is not None else None for k in ('ari','nmi','silhouette','mean_squared_center_distance','median_assignment_margin')},
        squared_distance_delta_rmse=float(np.sqrt(np.mean(delta**2))),squared_distance_delta_abs_max=float(abs(delta).max()))

def matched_donors(x,other,seed):
    """Key-independent donor draw; equal .17g token length at every coordinate.

    Real values are drawn from disjoint-source rows, same numerical field. No
    detector feedback, rounding, intensity sweep, or new watermark registration.
    Unmatched cells retain the original value and are explicitly counted.
    """
    rng=np.random.default_rng(seed);y=x.copy();donors=np.full(x.shape,-1,dtype=np.int64)
    for j in range(x.shape[1]):
        pools={}
        for i,v in enumerate(other[:,j]):pools.setdefault(len(format(float(v),'.17g')),[]).append(i)
        for i,v in enumerate(x[:,j]):
            pool=np.asarray(pools.get(len(format(float(v),'.17g')),[]),dtype=int)
            if len(pool):pool=pool[other[pool,j]!=v]
            if len(pool):
                k=int(pool[rng.integers(len(pool))]);y[i,j]=other[k,j];donors[i,j]=k
    assert np.isfinite(y).all() and np.any(y!=x)
    assert all(len(format(float(a),'.17g'))==len(format(float(b),'.17g')) for a,b in zip(x.flat,y.flat))
    return y,donors

@lru_cache(None)
def legacy_context():
    from scripts.rp1 import coverage_scale_v1 as base
    return base.context('D14','validation')

def zero_input(method,record_path):
    r=u.read(record_path)
    if method==zr.NAME:
        p=ROOT/r['input_record'];inp=u.read(p);a=u.npload(p.parent/'arrays.npz')
        return a['values'],a['other'],a['row_ids'],a['column_names']
    c=legacy_context();x=c['raw'].reshape(c['x'].shape);y=c['a']['values'][c['neg']].reshape(x.shape)
    n=r.get('numeric_rows',r.get('records',len(x)))
    return x[:n].copy(),y[:n].copy(),c['ids'][:n].copy(),np.array(c['names'])

def zero_verify(method,x,ids,columns,r,cert,threshold):
    key=bytes.fromhex(r['key_hex']);seal=cert['certificate_sha256'];payload=np.array(r.get('payload_bits') or [],dtype=np.uint8)
    if method==zr.NAME:
        d=zr.extract(x,ids,columns,key,cert,seal);s=zr.score(d,payload)
        return dict(**s,accepted=bool(s['score']>=threshold),reason=d['reason'],certificate_valid=d['certificate_valid'])
    if method=='Camara2014-adapted':
        d=za.verify(x,ids,key,cert,seal);return dict(d,score=d['match_fraction'],full_message=None)
    if method in (zb.KH,zb.CX):
        d=zb.verify(x,ids,key,cert,seal,columns.tolist(),payload,threshold)
        return dict(d,full_message=d.get('payload_match'))
    d=zc.verify(x,ids,key,cert,seal,columns.tolist());return dict(d,full_message=None)

def prepare():
    assert not CFG.exists(),'Protocol is frozen; use downstream commands'
    index=u.rows(INDEX);jobs=[]
    # Freeze clustering evidence and select data before looking at model outputs.
    u.read(u.directory('D21')/'metadata.json');a=u.npload(u.directory('D21')/'prepared.npz')
    train=np.flatnonzero((a['split']==0)&a['eligible']);dev=np.flatnonzero((a['split']==1)&a['eligible']);val=np.flatnonzero((a['split']==3)&a['eligible'])
    assert (len(train),len(dev),len(val))==(482,119,120)
    assert not set(a['group_ids'][train])&set(a['group_ids'][val])
    for row in index:
        if row['dataset']=='D21' and row['group']!='zero_watermark' and row['normalized_records']:
            for p,r,n in u.triples(row):
                source=ROOT/p;ar=u.npload(source.parent/'candidate.npz',r);cr,ca=u.control(ROOT/n['control_record'])
                assert set(ar['indices'])<=set(val);assert np.array_equal(ar['indices'],ca['indices'])
                jobs.append(dict(method=row['method'],repeat=r['repeat'],record=p,normalized_record=u.parse(row['normalized_records'])[r['repeat']],control=n['control_record']))
    assert len(jobs)==78
    zjobs=[]
    for row in index:
        if row['dataset']!='D14' or row['group']!='zero_watermark':continue
        for p in u.parse(row['records']):
            path=ROOT/p;r=u.read(path);cert=u.read(path.parent/'certificate.json')
            x,other,ids,columns=zero_input(row['method'],path)
            if 'data_hash' in r:assert za.content_hash(x,ids)==r['data_hash']
            h=hashlib.sha256((fp(x)+fp(ids)+fp(other)).encode()).hexdigest()[:20]
            folder=OUT/'zero_inputs'/h;folder.mkdir(parents=True,exist_ok=True)
            if not (folder/'arrays.npz').exists():
                negatives=[];donor_indices=[]
                for j in range(3):
                    neg,donor=matched_donors(x,other,202610250+j);negatives.append(neg);donor_indices.append(donor)
                np.savez_compressed(folder/'arrays.npz',values=x,other=other,row_ids=ids,columns=columns,negatives=np.array(negatives),donor_indices=np.array(donor_indices))
            u.evidence(folder/'arrays.npz')
            threshold=r.get('validation',{}).get('threshold',1.)
            zjobs.append(dict(method=row['method'],repeat=r['repeat'],record=p,certificate=u.rel(path.parent/'certificate.json'),input=u.rel(folder/'arrays.npz'),threshold=threshold))
    assert len(zjobs)==18
    # Existing negative evidence is read and indexed, not rerun on21 datasets.
    for row in index:
        if row['group']=='zero_watermark':
            for p in u.parse(row['records'],[]):u.read(ROOT/p)
    for p in [Path(__file__),Path(za.__file__),Path(zb.__file__),Path(zc.__file__),Path(zr.__file__),ROOT/'src/watermark/benchmark/classic_execution_v2.py',ROOT/'tests/test_zero_cluster_v1.py']:
        u.evidence(p)
    import scipy
    u.write(CFG,dict(version='zero-cluster-v1',sources=u.SOURCES,cluster_jobs=jobs,zero_jobs=zjobs,
        packages=dict(numpy=np.__version__,scipy=scipy.__version__),
        clustering=dict(dataset='D21',selection='Existing numeric512 view; modest cost and disjoint sample IDs. Selected before fitting, not selected by validation performance.',
            model='training-only standardized K-means, k=5 from catalogued task granularity; no labels in fit or initialization selection; no PCA',
            training='482 clean training rows; scipy kmeans2 ++;20 predetermined seeds0..19,100 iterations; retain smallest training SSE',
            baseline='119 development rows: external-label ARI/NMI, silhouette,199 label-permutation reference. No hyperparameter tuning. Flag weak evidence if degenerate or dev ARI not above95th percentile; do not silently replace data/model.',
            use='Frozen clean centroids assign120 held-out validation rows. This is inductive clustering assignment, not reclustering or retraining on watermarked training data.',
            controls='Raw, matching saved numerical representation, saved watermarked values; replace only saved support. Full120 and affected32/64 scored separately.',
            scope='Selected512 genes, existing stratified split, known k, one fixed clustering algorithm; no full-transcriptome or all-clustering claim.',
            metrics='External ARI, arithmetic NMI; silhouette; mean squared center distance; watermark-vs-control partition ARI/NMI and assignment changes; distance margins.',
            model_randomness='20 training starts summarized; no cross product of training seeds with watermark repeats; one selected fixed model.'),
        zero=dict(dataset='D14',certificates_reused=18,new_registrations=0,negatives_per_input=3,
            generator='Sample values from same column of disjoint original donor rows with exactly matched .17g token length; retain original cell if no different match. Seeds202610250..252; same negatives across certificates with identical inputs.',
            conditioned_on='same shape, schema, claimed IDs, and per-cell token lengths; donor-matched constructed negatives, not independent real full sequences',
            purpose='Content discrimination diagnostic; no robustness attacks/curves, no intensity parameter, no new population FPR claim.',
            comparisons='Per saved certificate and unchanged threshold. Support counts64/512/8192 differ; no cross-method ranking. Existing collisions and key/message negatives reused.',
            selection='D14 has saved registrations for all6 methods, including nondegenerate BC signed inputs; one dataset sufficient to close this diagnostic gap.'),
        new_embeddings=0,zero_robustness=False,validation_parameter_selection=False))
    print('FROZEN',len(jobs),len(zjobs),len(u.SOURCES),flush=True)

def lock():
    cfg=u.read(CFG)
    for p,h in cfg['sources'].items():assert u.sha(ROOT/p)==h,p
    return cfg

def baseline():
    cfg=lock();folder=OUT/'cluster_model';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'record.json').exists():
        rec=u.read(folder/'record.json');assert rec['protocol_sha256']==u.sha(CFG);return rec
    a=u.npload(u.directory('D21')/'prepared.npz');ti=np.flatnonzero((a['split']==0)&a['eligible'])
    x=a['values'][ti].astype(float);mean=x.mean(0);scale=x.std(0);scale[scale==0]=1.;xx=(x-mean)/scale
    runs=[];centers=[];labelings=[];t=time.monotonic()
    for seed in range(20):
        center,unused=kmeans2(xx,5,iter=100,minit='++',missing='raise',rng=seed)
        distance=cdist(xx,center,metric='sqeuclidean');labels=distance.argmin(1)
        sse=float(distance.min(1).sum());centers.append(center);labelings.append(labels)
        runs.append(dict(seed=seed,sse=sse,clusters=int(len(np.unique(labels)))))
    chosen=int(np.argmin([r['sse'] for r in runs]));model=dict(mean=mean,scale=scale,centroids=centers[chosen],training_indices=ti)
    for run,labs in zip(runs,labelings):run['ari_to_selected']=agreement(labelings[chosen],labs)['ari']
    np.savez_compressed(folder/'model.npz',**model)
    baselines=[];outputs={};quality=None
    for phase,code in [('development',1),('validation',3)]:
        idx=np.flatnonzero((a['split']==code)&a['eligible']);values=a['values'][idx];truth=a['target'][idx]
        z,labels,dist=predict(model,values);m=metrics(model,values,truth)
        outputs[phase+'_indices']=idx;outputs[phase+'_labels']=labels;outputs[phase+'_distances']=dist
        if phase=='development':
            rng=np.random.default_rng(20261025);null=[agreement(rng.permutation(truth),labels)['ari'] for _ in range(199)]
            quality=dict(permutation_ari_q95=float(np.quantile(null,.95)),conditional_permutation_p=(1+sum(v>=m['ari'] for v in null))/200,
                nondegenerate=bool(m['clusters']>1),above_permutation_reference=bool(m['ari']>np.quantile(null,.95)),
                note='External development-only adequacy diagnostic, not parameter tuning or application standard')
            u.write(folder/'development_permutation.json',null)
        baselines.append(dict(phase=phase,**m))
    np.savez_compressed(folder/'baseline.npz',**outputs)
    rec=dict(dataset='D21',protocol_sha256=u.sha(CFG),model_sha256=u.sha(folder/'model.npz'),baseline_sha256=u.sha(folder/'baseline.npz'),selected_seed=chosen,initializations=runs,quality=quality,baselines=baselines,training_seconds=time.monotonic()-t,new_fixed_models=1,watermarked_training=False)
    u.write(folder/'record.json',rec);u.csvwrite(REPORT/'cluster_clean_baseline.csv',baselines)
    print('BASELINE',json.dumps(baselines),quality,flush=True);return rec

def cluster():
    cfg=lock();br=baseline();model=u.npload(OUT/'cluster_model/model.npz');a=u.npload(u.directory('D21')/'prepared.npz')
    ids=np.flatnonzero((a['split']==3)&a['eligible']);raw=a['values'][ids];truth=a['target'][ids];results=[]
    for job in cfg['cluster_jobs']:
        dest=OUT/'clustering'/job['method']/f"r{job['repeat']}";dest.mkdir(parents=True,exist_ok=True)
        if (dest/'record.json').exists():
            r=u.read(dest/'record.json');assert r['protocol_sha256']==u.sha(CFG);results.append(r);continue
        source=ROOT/job['record'];sr=u.read(source);candidate=u.npload(source.parent/'candidate.npz',sr)
        norm=u.read(ROOT/job['normalized_record']);cr,ca=u.control(ROOT/job['control'])
        support=candidate['indices'];pos=np.searchsorted(ids,support);assert np.array_equal(ids[pos],support)
        assert np.array_equal(support,ca['indices'])
        represented=raw.copy();represented[pos]=ca['represented'];marked=raw.copy();marked[pos]=candidate['values']
        contrasts={}
        for scope,where in [('full',np.arange(len(ids))),('affected',pos)]:
            contrasts[scope]={}
            for name,ref,can in [('representation',raw,represented),('watermark',represented,marked),('total',raw,marked)]:
                contrasts[scope][name]=contrast(model,ref[where],can[where],truth[where])
        arrays=dict(indices=ids,support_positions=pos,truth=truth)
        for name,values in [('raw',raw),('represented',represented),('watermarked',marked)]:
            _,labs,ds=predict(model,values);arrays[name+'_labels']=labs;arrays[name+'_distances']=ds
        np.savez_compressed(dest/'outputs.npz',**arrays)
        r=dict(**job,dataset='D21',protocol_sha256=u.sha(CFG),source_sha256=u.sha(source),candidate_sha256=u.sha(source.parent/'candidate.npz'),
            model_sha256=br['model_sha256'],support_samples=len(pos),full_samples=len(ids),contrasts=contrasts,
            baseline_quality=br['quality'],detection_pass=norm['detection_pass'],full_message_recovered=norm['full_message_recovered'],
            information_bits=norm['information_bits'],side_bytes=norm['side_bytes'],field_pass=norm['declared_field_check'],budget_pass=norm['declared_embedding_budget_check'],
            outputs_sha256=u.sha(dest/'outputs.npz'),new_embedding=False,condition='fixed clean centers; selected512 features; conditional input effect, no re-clustering claim')
        u.write(dest/'record.json',r);results.append(r)
        print('CLUSTER',job['method'],job['repeat'],contrasts['full']['watermark']['changed_assignments'],flush=True)
    u.write(OUT/'clustering_records.json',results)

def zero():
    cfg=lock();results=[]
    for job in cfg['zero_jobs']:
        dest=OUT/'zero'/job['method']/f"r{job['repeat']}";dest.mkdir(parents=True,exist_ok=True)
        if (dest/'record.json').exists():
            r=u.read(dest/'record.json');assert r['protocol_sha256']==u.sha(CFG);results.append(r);continue
        a=u.npload(ROOT/job['input']);x=a['values'];ids=a['row_ids'];columns=a['columns'];before=fp(x)
        sr=u.read(ROOT/job['record']);cert=u.read(ROOT/job['certificate']);name=job['method'];threshold=job['threshold']
        same=zero_verify(name,x,ids,columns,sr,cert,threshold);out=[]
        for i,y in enumerate(a['negatives']):
            got=zero_verify(name,y,ids,columns,sr,cert,threshold)
            changed=int(np.count_nonzero(x!=y))
            out.append(dict(negative=i,changed_cells=changed,total_cells=x.size,changed_fraction=changed/x.size,
                retained_no_donor_cells=int(np.count_nonzero(a['donor_indices'][i]<0)),length_matched=True,candidate_hash=fp(y),**got))
        assert before==fp(x)
        r=dict(**job,dataset='D14',protocol_sha256=u.sha(CFG),same=same,negatives=out,negative_acceptances=sum(x['accepted'] for x in out),
            numeric_rows=len(x),fields=x.shape[1],certificate_bytes=(ROOT/job['certificate']).stat().st_size,new_registration=False,zero_robustness=False,
            original_credential_evidence=sr.get('validation',{}),scope='three fixed donor negatives per input; reused certificates, not independent populations; different supports not rank comparable')
        u.write(dest/'record.json',r);results.append(r)
        print('ZERO',name,job['repeat'],r['negative_acceptances'],flush=True)
    u.write(OUT/'zero_records.json',results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','baseline','cluster','zero']);args=p.parse_args();globals()[args.command]()
