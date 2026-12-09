"""Source-derived MUSE and TableMark mechanisms on complete SST sequences.

PCA and a conditional Gaussian mixture explicitly replace the papers' tabular
generators. No claim of author-model reproduction or formal attack guarantees.
"""
import hashlib,hmac,itertools
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.cluster.vq import kmeans2
import boundary_validation_v14 as b
g=b.g
OUT=b.OUT/'generation'
DATES=np.arange('2024-10-09','2026-02-01',dtype='datetime64[D]')
SCORE=(DATES>=np.datetime64('2025-01-01'))&(DATES<np.datetime64('2026-01-01'))
assert len(DATES)==480 and SCORE.sum()==365 and np.flatnonzero(SCORE)[0]==84


def secret(domain,index=0):
    root=g.base.read_hex_root(g.ROOT/'keys/watermark_v1.key')
    return hmac.new(root,f'RP1-v14/generation/{domain}/{index}'.encode(),hashlib.sha256).digest()


def seed(key):return int.from_bytes(hashlib.sha256(key).digest()[:8],'little')


def native(x,scale):
    a=np.rint(x/scale)
    if not np.isfinite(a).all() or a.min()<=-32768 or a.max()>=32767:raise ValueError('native overflow; no evaluator clipping')
    return a.astype(np.int16)


def site_ids():
    c=dict(np.load(g.core.REF/'coordinates.npz'));ids=[]
    for r in range(4):
        ix=np.flatnonzero(c['region_id']==r);dist=(c['lat'][ix]-np.median(c['lat'][ix]))**2+(c['lon'][ix]-np.median(c['lon'][ix]))**2
        ids.append(int(ix[np.argmin(dist)]))
    return ids


def fit():
    dates=np.load(g.core.REF/'dates.npy');q=np.load(g.core.REF/'original_packed.npy',mmap_mode='r');scale=g.read(g.core.REF/'extraction.json')['scale_factor'];_,_,doy=g.science.calendar(dates)
    train=dates<np.datetime64('2007-01-01');valid=(dates>=np.datetime64('2007-01-01'))&(dates<np.datetime64('2011-01-01'));target_doy=g.science.calendar(DATES)[2]
    meta=[]
    for region,cell in enumerate(site_ids()):
        folder=OUT/'models'/f'site{region}';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'model.npz').exists():continue
        x=np.array(q[:,cell],float)*scale;seasonal=np.array([x[train&(doy==j)].mean() for j in range(366)])
        seasonal=uniform_filter1d(seasonal,31,mode='wrap');residual=x-seasonal[doy]
        def windows(mask):
            ix=np.flatnonzero(mask);starts=np.arange(ix[0],ix[-1]-479,14);return np.stack([residual[i:i+480] for i in starts]),starts
        raw,starts=windows(train);validation,vs=windows(valid);center=raw.mean(0);cov=np.cov(raw,rowvar=False)
        val,vec=np.linalg.eigh(cov);ix=np.argsort(val)[-16:][::-1];basis=vec[:,ix].T;std=np.sqrt(np.maximum(val[ix],1e-6));lat=(raw-center)@basis.T/std
        candidates=[]
        for attempt in range(10):
            centers,labels=kmeans2(lat,48,iter=100,minit='++',seed=14000+region*10+attempt)
            counts=np.bincount(labels,minlength=48)
            if np.all(counts>0):candidates.append((float(np.sum((lat-centers[labels])**2)),centers,labels,counts))
        if not candidates:raise RuntimeError('all registered Kmeans starts have empty clusters')
        _,centers,labels,counts=min(candidates,key=lambda x:x[0])
        covs=[]
        for j in range(48):
            a=lat[labels==j];cv=np.cov(a,rowvar=False) if len(a)>1 else np.eye(16)*.01
            cv=.8*cv+.2*np.diag(np.diag(cv))+np.eye(16)*1e-4;covs.append(cv)
        np.savez_compressed(folder/'model.npz',basis=basis,latent_std=std,residual_center=center,seasonal_C=seasonal,target_mean_C=seasonal[target_doy],centers=centers,covariances=np.array(covs),counts=counts,cell=cell,scale=scale)
        np.savez_compressed(folder/'training.npz',latent=lat,validation_latent=(validation-center)@basis.T/std,training_native=native(raw+seasonal[target_doy],scale),train_starts=dates[starts].astype(str),validation_starts=dates[vs].astype(str))
        info=dict(site=region,cell=cell,train_rows=len(raw),validation_rows=len(validation),training_last_date=str(dates[np.flatnonzero(train)[-1]]),validation_last_date=str(dates[np.flatnonzero(valid)[-1]]),
            model_sha256=g.sha(folder/'model.npz'),training_sha256=g.sha(folder/'training.npz'),PCA_reconstruction_RMS_C=float(np.sqrt(np.mean((lat*std@basis+center-raw)**2))),
            clustering='48means;16-dimensional standardized PCA;conditional covariance shrinkage. No test data used in fitting.',complete_sequences=True)
        g.dump(folder/'fit.json',info);meta.append(info);print('fit',region,len(raw),info['PCA_reconstruction_RMS_C'],flush=True)
    return meta


def model(site):return dict(np.load(OUT/'models'/f'site{site}'/'model.npz'))


def decode_latent(q,m):return ((q.astype(float)*float(m['scale'])-m['target_mean_C']-m['residual_center'])@m['basis'].T)/m['latent_std']


def encode_latent(z,m):return native((z*m['latent_std'])@m['basis']+m['residual_center']+m['target_mean_C'],float(m['scale']))


def assign(q,m):
    z=decode_latent(q,m);return np.argmin(((z[:,None,:]-m['centers'][None,:,:])**2).sum(2),axis=1)


def draw(m,n,rng,labels=None):
    if labels is None:labels=rng.choice(len(m['counts']),n,p=m['counts']/m['counts'].sum())
    z=np.empty((n,16));chol=np.linalg.cholesky(m['covariances'])
    for j in np.unique(labels):
        ix=np.flatnonzero(labels==j);z[ix]=rng.standard_normal((len(ix),16))@chol[j].T+m['centers'][j]
    return encode_latent(z,m)


def muse_scores(q,key):
    # Fixed-column source variant; all three positions lie in the scoring year.
    selected=np.asarray(q[:,[84,266,448]],dtype='<i2')
    return np.array([hmac.new(key,row.tobytes(),hashlib.sha256).digest()[0]&1 for row in selected],float)


def muse(pool,key,rng):
    n,k,_=pool.shape;scores=muse_scores(pool.reshape(-1,480),key).reshape(n,k)
    selected=np.array([rng.choice(np.flatnonzero(row==row.max())) for row in scores])
    return pool[np.arange(n),selected],selected


def template(m,key,bits=16):
    counts=m['counts'];order=np.argsort(counts,kind='stable');windows=[order[i:i+2*bits] for i in range(len(order)-2*bits+1)]
    ix=min(windows,key=lambda ix:float(np.var(counts[ix])))
    pairs=np.random.default_rng(seed(key)).permutation(ix).reshape(bits,2)
    optimum=(counts[pairs[:,0]]<counts[pairs[:,1]]).astype(np.uint8)
    # Low-Hamming-weight greedy codebook, distance>=3,16 registered identities.
    code=[]
    for weight in range(bits+1):
        for positions in itertools.combinations(range(bits),weight):
            word=np.zeros(bits,np.uint8);word[list(positions)]=1
            if all(np.count_nonzero(word!=old)>=3 for old in code):code.append(word)
            if len(code)==16:return pairs,np.array(code)^optimum
    raise RuntimeError('codebook construction failed')


def histogram(counts,n):
    if n<len(counts):raise ValueError('at least one output row per fitted cluster required')
    ideal=counts/counts.sum()*n;result=np.maximum(1,np.floor(ideal).astype(int))
    while result.sum()<n:result[np.argmax(ideal-result)]+=1
    while result.sum()>n:
        distance=np.where(result>1,result-ideal,-np.inf);result[np.argmax(distance)]-=1
    return result


def marked_histogram(original,pairs,bits,gap):
    result=original.copy()
    for (left,right),bit in zip(pairs,bits):
        total=int(original[left]+original[right])
        if total<gap:raise ValueError('pair cannot meet registered count gap')
        lo=0 if bit else (total+gap+1)//2;hi=(total-gap)//2 if bit else total
        # Exact integer L2 projection with fixed pair total. Unlike the paper's
        # attack-probability optimizer, this variant uses an explicit fixed gap.
        result[left]=np.clip(original[left],lo,hi);result[right]=total-result[left]
    assert result.sum()==original.sum() and np.all(result>=0)
    return result


def table_decode(q,m,pairs):
    counts=np.bincount(assign(q,m),minlength=48);return (counts[pairs[:,0]]<counts[pairs[:,1]]).astype(np.uint8),counts


def conditional_table(m,counts,rng):
    blocks=[];proposals=0;cluster_seeds=rng.integers(0,2**63-1,len(counts))
    for cluster,n in enumerate(counts):
        accepted=[];total=0;attempts=0;cluster_rng=np.random.default_rng(cluster_seeds[cluster])
        while total<n and attempts<100:
            size=max(16,2*(n-total));q=draw(m,size,cluster_rng,np.full(size,cluster));keep=q[assign(q,m)==cluster]
            accepted.append(keep[:n-total]);total+=min(len(keep),n-total);proposals+=size;attempts+=1
        if total!=n:raise RuntimeError(f'conditional generator failed cluster{cluster};no forced membership')
        if accepted:blocks.append(np.concatenate(accepted))
    table=np.concatenate(blocks);return table[rng.permutation(len(table))],proposals


def science(q,m):
    x=q.T.astype(float)*float(m['scale']);n=x.shape[1];cell=int(m['cell']);cl=np.load(g.core.REF/'mhw_climatology.npz');mmm=np.load(g.core.REF/'dhw_climatology.npz')['mmm'][cell]
    mean=np.repeat(cl['seasonal'][:,cell,None],n,axis=1);threshold=np.repeat(cl['threshold'][:,cell,None],n,axis=1)
    member,category,events=g.science.mhw_events(DATES,x,mean,threshold);_,dhw,_,_=g.science.dhw_metrics(x,np.full(n,mmm))
    relevant=[e for e in events if e['start']<='2025-12-31' and e['end']>='2025-01-01'];complete=[e for e in relevant if not e['censored']]
    metrics=dict(MHW_member_days_per_sequence=float(member[SCORE].sum()/n),MHW_complete_events_per_sequence=len(complete)/n,MHW_censored_events=len(relevant)-len(complete),
        MHW_duration_mean_days=float(np.mean([e['duration_days'] for e in complete])) if complete else None,MHW_category_mean=float(np.mean([e['category'] for e in complete])) if complete else None,
        DHW_ge4_days_per_sequence=float(np.count_nonzero(dhw[SCORE]>=4)/n),DHW_ge8_days_per_sequence=float(np.count_nonzero(dhw[SCORE]>=8)/n),DHW_annual_max_mean_C_weeks=float(np.max(dhw[SCORE],axis=0).mean()))
    return metrics,member[SCORE],dhw[SCORE]


def quality(q,m):
    x=q.astype(float)*float(m['scale']);diff=np.diff(x,axis=1);_,months,_=g.science.calendar(DATES)
    return dict(temperature_mean_C=float(x[:,SCORE].mean()),temperature_std_C=float(x[:,SCORE].std()),daily_difference_RMS_C=float(np.sqrt(np.mean(diff**2))),
        daily_difference_abs_q99_C=float(np.quantile(abs(diff),.99)),invalid_temperature_values=int(np.count_nonzero((x<-3)|(x>45))),
        monthly_means_C=[float(x[:,SCORE&(months==j)].mean()) for j in range(1,13)])
