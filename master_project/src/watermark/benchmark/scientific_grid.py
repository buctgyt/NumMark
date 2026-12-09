"""Native-grid pilot: explicit adapters and training-only scientific tasks.

Two existing mechanisms are reused, with a common public 64-tile support per
image/frame. One dataset message/carrier is repeated across those units. This
is dataset-level verification, not an assertion that each file is detectable.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
from .common import ROOT, legacy, quality
from .methods import evaluate_claim


def seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def tile_positions(ids, shape, count=64):
    """Disjoint 8x8 blocks, never across channels, frames, or image borders."""
    height,width,channels=shape
    assert height%8==0 and width%8==0
    total=(height//8)*(width//8)*channels
    if count>total:raise ValueError('Insufficient complete spatial tiles')
    result=[]
    for identity in ids:
        flat=np.random.default_rng(seed('grid-support-v1/'+str(identity))).choice(total,count,replace=False)
        c=flat%channels;cell=flat//channels
        result.append(np.stack([8*(cell//(width//8)),8*(cell%(width//8)),c],axis=1))
    return np.array(result)


def gather(values, positions):
    n=values.shape[0]
    rows=positions[:,:,0,None,None]+np.arange(8)[None,None,:,None]
    cols=positions[:,:,1,None,None]+np.arange(8)[None,None,None,:]
    return values[np.arange(n)[:,None,None,None],rows,cols,positions[:,:,2,None,None]]


def scatter(values, positions, tiles):
    out=values.copy();n=values.shape[0]
    rows=positions[:,:,0,None,None]+np.arange(8)[None,None,:,None]
    cols=positions[:,:,1,None,None]+np.arange(8)[None,None,None,:]
    out[np.arange(n)[:,None,None,None],rows,cols,positions[:,:,2,None,None]]=tiles
    return out


def native_project(original, proposal, budget):
    """Round then bound to representable values within the registered budget."""
    x=original.astype(float)
    lower=x-budget;upper=x+budget
    if original.dtype==np.uint16:
        y=np.rint(proposal)
        y=np.clip(y,np.maximum(0,np.ceil(lower)),np.minimum(65535,np.floor(upper)))
    elif original.dtype==np.float32:
        lo=lower.astype(np.float32);hi=upper.astype(np.float32)
        lo=np.where(lo.astype(float)<lower,np.nextafter(lo,np.float32(np.inf)),lo)
        hi=np.where(hi.astype(float)>upper,np.nextafter(hi,np.float32(-np.inf)),hi)
        y=np.clip(np.asarray(proposal,np.float32),lo,hi)
    else:raise ValueError('Only registered uint16 and float32 are supported')
    y=y.astype(original.dtype)
    if not np.isfinite(y).all() or np.max(np.abs(y.astype(float)-x))>budget+1e-12:
        raise ValueError('Saved native values exceed budget')
    return y


@lru_cache(maxsize=2048)
def qim_map(key, size):
    mod=legacy('owb.methods')
    return mod.ScalarMethod('QIM').prepare(size,key)._maps


def embed(tiles, name, key, payload, budget):
    x=tiles.astype(float);n=x.shape[0];q=x.reshape(n,-1)
    if name=='QIM':
        mod=legacy('owb.methods');bits,dither=qim_map(key,q.shape[1])
        coded=mod.frame(payload)[1]
        proposal=mod.quantize(q,coded[bits],budget,2*budget*dither).reshape(x.shape)
    elif name=='NearLossless-DWT':
        mod=legacy('watermark.literature_v20')
        low,detail=mod.haar(x)
        code=mod.wavelet_carrier(key,detail.shape[1:])
        # Same companion-based formula as the historical implementation.
        amplitude=1.1*(budget/2)/np.sqrt(.75)
        proposal=mod.inverse_haar(low,detail+amplitude*code)
        proposal=x+np.clip(proposal-x,-budget,budget)
    else:raise ValueError(name)
    saved=native_project(tiles,proposal,budget)
    return saved,dict(proposal_quality=quality(x,proposal),saved_quality=quality(x,saved),
        changed_by_native_projection=int(np.count_nonzero(saved.astype(float)!=proposal)))


def prepare_detection(tiles,name):
    if name=='NearLossless-DWT':
        detail=legacy('watermark.literature_v20').haar(tiles.astype(float))[1]
        return (detail.sum(axis=0),float(np.linalg.norm(detail)))
    return tiles.astype(float).reshape(len(tiles),-1)


def detect(prepared,name,key,budget,payload):
    # Expected message is used ONLY by evaluate_claim after the decoder returns.
    return evaluate_claim(decode(prepared,name,key,budget),payload)


def decode(prepared,name,key,budget):
    if name=='NearLossless-DWT':
        total,norm=prepared
        code=legacy('watermark.literature_v20').wavelet_carrier(key,total.shape)
        return dict(score=float(np.sum(total*code)/norm) if norm else 0.,valid=norm>0)
    mod=legacy('owb.methods');bits,dither=qim_map(key,prepared.shape[1])
    scores=mod.lattice_scores(prepared,budget,2*budget*dither).mean(axis=0)
    pooled=np.bincount(bits,weights=scores,minlength=240)/np.bincount(bits,minlength=240)
    answer=mod.result(pooled)
    return dict(bits=answer['decoded_frame_bits'][:64],crc=answer['crc_pass'],valid=True)


def load_grid(did,phase):
    folder=ROOT/'data/processed/benchmark/scientific_grid_v1'
    if did=='D06':
        with np.load(folder/'D06.npz',allow_pickle=False) as f:
            select=f['split']==phase
            return f['values'][select],f['ids'][select],f['labels'][select]
    with np.load(folder/f'D07_{phase}.npz',allow_pickle=False) as f:
        a=f['values'];ids=np.array([f'{i}/frame{t}' for i in f['ids'] for t in f['frame_indices']])
        return a.reshape(-1,*a.shape[2:]),ids,None


def features(values):
    x=values.astype(float);flat=x.reshape(len(x),-1,x.shape[-1])
    h,w=x.shape[1:3]
    parts=[flat.mean(1),flat.std(1),*np.quantile(flat,[.1,.5,.9],axis=1)]
    parts.extend(x[:,i:i+h//2,j:j+w//2].mean((1,2)) for i in (0,h//2) for j in (0,w//2))
    return np.concatenate(parts,axis=1)


def classification_metrics(labels,pred):
    f1=[]
    for c in range(10):
        tp=np.count_nonzero((labels==c)&(pred==c));fp=np.count_nonzero((labels!=c)&(pred==c));fn=np.count_nonzero((labels==c)&(pred!=c))
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return dict(accuracy=float(np.mean(labels==pred)),macro_f1=float(np.mean(f1)))


def fit_eurosat(values,labels):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    x=features(values);mean=x.mean(0);sd=x.std(0);sd[sd==0]=1
    z=(x-mean)/sd;n,d=z.shape;target=np.eye(10)[labels]
    def objective(p):
        w=p[:10*d].reshape(10,d);bias=p[10*d:];scores=z@w.T+bias
        normalizer=logsumexp(scores,axis=1)
        prob=np.exp(scores-normalizer[:,None]);err=(prob-target)/n
        loss=np.mean(normalizer-scores[np.arange(n),labels])+np.sum(w*w)/(2*n)
        grad=np.concatenate([(err.T@z+w/n).ravel(),err.sum(0)])
        return loss,grad
    fit=minimize(objective,np.zeros(10*d+10),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-11,gtol=1e-7))
    if not fit.success:raise ValueError('Classifier did not converge: '+str(fit.message))
    return dict(mean=mean,scale=sd,coef=fit.x[:10*d].reshape(10,d),intercept=fit.x[10*d:],classes=np.arange(10),
        iterations=np.array(fit.nit),objective=np.array(fit.fun),gradient_max=np.array(np.max(np.abs(fit.jac))))


def evaluate_eurosat(values,labels,model):
    from scipy.special import logsumexp
    x=(features(values)-model['mean'])/model['scale']
    logits=x@model['coef'].T+model['intercept'];pred=model['classes'][logits.argmax(1)]
    logprob=logits-logsumexp(logits,axis=1)[:,None];prob=np.exp(logprob)
    metrics=classification_metrics(labels,pred)
    metrics.update(log_loss=float(-logprob[np.arange(len(labels)),labels].mean()),
        multiclass_brier=float(np.mean(np.sum((prob-np.eye(10)[labels])**2,axis=1))))
    return metrics,dict(predictions=pred,logits=logits,probabilities=prob)


def observation_indices(shape):
    # A known 25% regular sampling grid, identical for clean/marked evaluations.
    h,w,c=shape
    return np.arange(h*w*c).reshape(h,w,c)[::2,::2].ravel()


def fit_pod(values,rank=8):
    x=values.reshape(len(values),-1).astype(float);mean=x.mean(0);centered=x-mean
    ev,vec=np.linalg.eigh(centered@centered.T);order=np.argsort(ev)[::-1][:rank]
    if np.min(ev[order])<=1e-12:raise ValueError('Insufficient training rank')
    basis=(centered.T@vec[:,order])/np.sqrt(ev[order])
    obs=observation_indices(values.shape[1:]);ob=basis[obs]
    inverse=np.linalg.solve(ob.T@ob+1e-10*np.eye(rank),ob.T)
    return dict(mean=mean,basis=basis,observed=obs,inverse=inverse,eigenvalues=ev[order],training_rms=np.array(np.sqrt(np.mean(x*x))))


def evaluate_pod(values,reference,model):
    x=values.reshape(len(values),-1);truth=reference.reshape(len(reference),-1)
    obs=model['observed'];score=np.ones(x.shape[1],bool);score[obs]=False
    coeff=(x[:,obs]-model['mean'][obs])@model['inverse'].T
    per_sample=[];prediction_rmse=[]
    for i in range(len(x)):
        pred=model['mean']+model['basis']@coeff[i]
        diff=pred[score]-truth[i,score]
        per_sample.append(float(np.sqrt(np.mean(diff*diff))))
        prediction_rmse.append(float(np.mean((pred[score]-model['mean'][score])**2)))
    rms=float(np.sqrt(np.mean(np.asarray(per_sample)**2)))
    ref_rms=float(np.sqrt(np.mean(truth[:,score].astype(float)**2)))
    mean_rmse=float(np.sqrt(np.mean((truth[:,score]-model['mean'][score])**2)))
    return dict(rmse=rms,nrmse=rms/ref_rms,reference_rms=ref_rms,mean_predictor_rmse=mean_rmse,
        observed_fraction=len(obs)/x.shape[1],scoring_values_per_frame=int(score.sum())),dict(coefficients=coeff,per_frame_rmse=np.array(per_sample))


def grid_quality(original,candidate,did):
    q=quality(original,candidate);x=original.astype(float);y=candidate.astype(float);delta=y-x
    q['per_channel_rmse']=np.sqrt(np.mean(delta*delta,axis=(0,1,2))).tolist()
    q['per_channel_mean_change']=delta.mean((0,1,2)).tolist()
    g0=np.diff(delta,axis=1);g1=np.diff(delta,axis=2)
    q['grid_gradient_change_rms']=float(np.sqrt((np.mean(g0*g0)+np.mean(g1*g1))/2))
    if did=='D06':
        denom=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1);valid=denom>0
        cosine=np.divide(np.sum(x*y,axis=-1),denom,out=np.ones_like(denom),where=valid)
        angle=np.arccos(np.clip(cosine,-1,1))
        q.update(spectral_angle_mean_rad=float(angle[valid].mean()),spectral_angle_max_rad=float(angle[valid].max()),
            spectral_angle_valid_pixels=int(valid.sum()))
    else:
        def div(a):
            return (a[:,2:,1:-1,0]-a[:,:-2,1:-1,0]+a[:,1:-1,2:,1]-a[:,1:-1,:-2,1])/2
        before=div(x);after=div(y)
        q.update(divergence_change_rms_per_grid_index=float(np.sqrt(np.mean((after-before)**2))),
            original_divergence_rms_per_grid_index=float(np.sqrt(np.mean(before**2))),
            marked_divergence_rms_per_grid_index=float(np.sqrt(np.mean(after**2))),
            mean_kinetic_energy_change=float(np.mean(np.sum(y*y-x*x,axis=-1)/2)),
            derivative_scope='centered interior differences on stored components, no boundary wrap; not solver residual or SI divergence')
    return q
