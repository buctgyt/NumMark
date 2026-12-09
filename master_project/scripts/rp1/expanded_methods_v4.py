"""Explicit OISST adaptations of RCV and WGTD; original papers cited in registry."""
import hashlib
import hmac
import numpy as np


def digest(key, text):
    return hmac.new(key,str(text).encode(),hashlib.sha256).digest()


def rng(key, context):
    return np.random.default_rng(int.from_bytes(digest(key,context)[:8],'big'))


def green_bits(key,m):
    return np.array([digest(key,f'WGTD/green/{j}')[0]&1 for j in range(m)])


def wgtd_membership(x,key,m):
    fraction=x-np.floor(x)
    bins=np.clip(np.floor(fraction*(2*m)).astype(int),0,2*m-1)
    return bins%2==green_bits(key,m)[bins//2]


def wgtd_embed(x,key,m,context):
    """Physical fractional interval mapping; no normalization or added null jitter."""
    y=x.copy();f=x-np.floor(x);hit=wgtd_membership(x,key,m)
    centers=(2*np.arange(m)+green_bits(key,m)+.5)/(2*m)
    red=f[~hit];right=np.searchsorted(centers,red);a=np.clip(right-1,0,m-1);b=np.clip(right,0,m-1)
    chosen=np.where(abs(red-centers[a])<=abs(red-centers[b]),a,b)
    lo=(2*chosen+green_bits(key,m)[chosen])/(2*m)
    # Keep strictly inside a selected interval, away from float64 endpoints.
    u=rng(key,context).uniform(1e-8,1-1e-8,size=len(red))
    y[~hit]=np.floor(x[~hit])+lo+u/(2*m)
    assert wgtd_membership(y,key,m).all()
    return y


def pairs(indices,key,count):
    """Disjoint genuine neighboring SST cells: even lon reference, odd lon target."""
    lookup={int(i):j for j,i in enumerate(indices)}
    pairs=[(lookup[int(i)],lookup[int(i)+1]) for i in indices if i%360%2==0 and int(i)+1 in lookup]
    order=rng(key,'RCV/spatial-pair-selection').permutation(len(pairs))[:count]
    return np.array(pairs,dtype=int)[order]


def bit_id(key,cell,times,length):
    return int.from_bytes(digest(key,f'RCV/map/{cell}/{int(np.sum(times))}'),'big')%length


def group_bit(x,key):
    return digest(key,f'RCV/verify/{int(np.floor(x).sum())}')[0]&1


def rcv_generate_group(x,s,key,context,bit,attempts=64):
    """RCV regression and orthogonal noise compensation, population moments."""
    d=np.column_stack([np.ones(len(x)),s-s.mean()])
    fit=d@np.linalg.lstsq(d,x,rcond=None)[0]
    residual=x-fit;norm=np.linalg.norm(residual)
    if norm<1e-10:
        return x.copy(),dict(success=bool(group_bit(x,key)==bit),attempts=0,degenerate=True)
    design=np.column_stack([d,residual])
    u,singular,_=np.linalg.svd(design,full_matrices=False)
    rank=int(np.sum(singular>singular[0]*1e-12));basis=u[:,:rank]
    generator=rng(key,context)
    for i in range(attempts):
        a=generator.normal(size=len(x));b=a-basis@(basis.T@a);bn=np.linalg.norm(b)
        if bn<1e-12:continue
        y=fit+b*(norm/bn)
        if group_bit(y,key)==bit:
            return y,dict(success=True,attempts=i+1,degenerate=False)
    return x.copy(),dict(success=False,attempts=attempts,degenerate=False)


def rcv_embed(x,indices,times,key,claim,n_pairs,group_weeks,context):
    y=x.copy();logs=[]
    for ref,target in pairs(indices,key,n_pairs):
        for start in range(0,x.shape[1]-group_weeks+1,group_weeks):
            stop=start+group_weeks;s=x[ref,start:stop];v=x[target,start:stop]
            bid=bit_id(key,int(indices[target]),times[start:stop],len(claim))
            z,log=rcv_generate_group(v,s,key,f'{context}/{indices[target]}/{start}',int(claim[bid]))
            y[target,start:stop]=z
            cov=lambda a:float(np.mean((a-a.mean())*(s-s.mean())))
            logs.append(dict(reference=int(indices[ref]),target=int(indices[target]),start=start,stop=stop,bit_index=bid,
                mean_error=float(abs(z.mean()-v.mean())),variance_error=float(abs(z.var()-v.var())),
                covariance_error=abs(cov(z)-cov(v)),**log))
    return y,logs


def rcv_detect(x,indices,times,key,length,n_pairs,group_weeks):
    votes=np.zeros((length,2),int)
    for _,target in pairs(indices,key,n_pairs):
        for start in range(0,x.shape[1]-group_weeks+1,group_weeks):
            stop=start+group_weeks;bid=bit_id(key,int(indices[target]),times[start:stop],length)
            votes[bid,group_bit(x[target,start:stop],key)]+=1
    bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
    return bits,votes
