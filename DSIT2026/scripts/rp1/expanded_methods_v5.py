"""Explicit B2Mark numerical-presence and PKF paired-SST adaptations.

Author code and deviations are recorded in the v5 experiment configuration.
No Original SST is supplied to either detector.
"""
import hashlib
import numpy as np


def seed(key, tag):
    return int.from_bytes(hashlib.sha256(key+tag.encode()).digest()[:4], 'big')


def b2_domains(key, k, bounds):
    edges=np.linspace(*bounds,k+1)
    order=np.random.RandomState(seed(key,'B2/domains')).permutation(k)
    return edges,order[:k//2]


def b2_selected(coordinates, key, g):
    # Author numeric code's first-two-character numeric feature representation.
    def digits(x):
        if x==0:return '00'
        s=str(float(x)).replace('.','');return (s+'00')[:2]
    strings=[digits(a)+digits(b) for a,b in coordinates]
    flags={s:int(hashlib.sha256((key.hex()+s).encode()).hexdigest(),16)%g==0 for s in set(strings)}
    return np.array([flags[s] for s in strings])


def b2_embed(x,coordinates,key,k,g,bounds):
    edges,green=b2_domains(key,k,bounds);sel=b2_selected(coordinates,key,g)
    y=x.copy();v=x[sel].ravel();lo=edges[green];hi=np.nextafter(edges[green+1],lo)
    mids=(lo+hi)/2;order=np.argsort(mids);mids=mids[order];lo=lo[order];hi=hi[order]
    right=np.searchsorted(mids,v);a=np.clip(right-1,0,len(mids)-1);b=np.clip(right,0,len(mids)-1)
    i=np.where(abs(v-mids[a])<=abs(v-mids[b]),a,b)
    change=(v<lo[i])|(v>hi[i]);r=np.random.RandomState(seed(key,'B2/replacement'))
    v[change]=r.uniform(lo[i[change]],hi[i[change]])
    y[sel]=v.reshape(y[sel].shape)
    return y


def b2_score(x,coordinates,key,k,g,bounds):
    edges,green=b2_domains(key,k,bounds);v=x[b2_selected(coordinates,key,g)]
    if not v.size:return dict(score=0.,samples=0,z_score=None)
    bins=np.searchsorted(edges,v,side='right')-1
    hit=np.isin(bins,green)&(v>=bounds[0])&(v<bounds[1]);f=float(hit.mean())
    return dict(score=f,samples=int(v.size),z_score=float((hit.sum()-v.size/2)/np.sqrt(v.size/4)))


def pkf_parameters(key,width):
    r=np.random.RandomState(seed(key,'PKF/geometry'));angle=r.uniform(.2,1.3)
    return dict(px=np.array([np.cos(angle),np.sin(angle)]),py=np.array([-np.sin(angle),np.cos(angle)]),
        theta=float(r.uniform(15,45)),resolution=1000.,width=width)


def pkf_embed(x,key,amplitude,width):
    assert x.shape[1]%2==0
    p=pkf_parameters(key,width);v=x.reshape(-1,2)
    bins=np.floor((v@p['px'])/width)
    delta=amplitude*np.sin(2*np.pi*p['theta']*bins/p['resolution'])
    y=(v+delta[:,None]*p['py']).reshape(x.shape)
    after=np.floor((y.reshape(-1,2)@p['px'])/width)
    return y,dict(projection_bin_changes=int(np.count_nonzero(after!=bins)),records=len(v))


def pkf_score(x,key,width):
    p=pkf_parameters(key,width);v=x.reshape(-1,2)
    bins,inv=np.unique(np.floor((v@p['px'])/width),return_inverse=True)
    mean=np.bincount(inv,weights=v@p['py'])/np.bincount(inv)
    t=bins/p['resolution'];t=t-t.min()
    design=np.column_stack([np.ones(len(t)),np.sin(2*np.pi*p['theta']*t),np.cos(2*np.pi*p['theta']*t)])
    residual=mean-design@np.linalg.lstsq(design,mean,rcond=None)[0]
    # Floating-mean Lomb–Scargle PSD at the specified frequency, unweighted bins.
    power=max(0.,float((np.sum((mean-mean.mean())**2)-np.sum(residual**2))/2))
    return dict(score=power,unique_bins=len(bins),records=len(v))
