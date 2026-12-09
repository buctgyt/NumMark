"""Explicit OISST structural adaptations, NOT exact published implementations.

SCPW: good-number grouping/GA/corrected correlated Gaussian proposals/rejection.
GAHSW: actual adjacent-time attributes, GA grouping, signed histogram shifts+inverse.
Farfoura: fractional PEE, bounded hash predictor, bit-independent eligibility map.
No detector consumes Original or the expected message; matching is done externally.
"""
import ctypes,hashlib,hmac
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
LIB=ctypes.CDLL(str(ROOT/'results/rp1_three_adapted_v4/adapted_hash_v4.so'))
LIB.hash_ids_v4.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p]
PAYLOAD=np.unpackbits(np.frombuffer(bytes.fromhex('4f49535354563231'),np.uint8))

def keyed(key,tag):return hmac.new(key,tag.encode(),hashlib.sha256).digest()
def hashes(key,context,ids,twice=False):
    ids=np.ascontiguousarray(ids,dtype=np.uint64);out=np.empty((len(ids),32),np.uint8);dom=context.encode();LIB.hash_ids_v4(key,dom,len(dom),ids.ctypes.data,len(ids),int(twice),out.ctypes.data);return out

def mod_hash(h,n):
    words=h.copy().view('>u8').reshape(-1,4);z=np.zeros(len(h),np.uint64)
    for i in range(4):z+=(words[:,i]%np.uint64(n))*np.uint64(pow(2,64*(3-i),n))
    return (z%np.uint64(n)).astype(int)

def rng(key,context):return np.random.default_rng(int.from_bytes(keyed(key,context)[:8],'big'))
def bits_of(x,scale):return np.rint(np.asarray(x)/scale).astype(np.int64)&1

def ga_search(fitness,key,context):
    # Fixed computational profile, explicitly not paper's30x100 profile.
    rr=rng(key,context+'/GA');pop=rr.integers(0,65536,12).astype(int);cache={};history=[]
    for generation in range(8):
        for salt in pop:
            if int(salt) not in cache:cache[int(salt)]=float(fitness(int(salt)))
        ordered=sorted(set(int(v) for v in pop),key=lambda v:(cache[v],v));best=ordered[0];history.append(dict(generation=generation,best_cost=cache[best],salt=best))
        costs=np.array([cache[int(v)] for v in pop]);weights=1/(1+costs-costs.min());weights/=weights.sum();new=[best]
        while len(new)<12:
            a,b=rr.choice(pop,2,p=weights);cut=int(rr.integers(1,16));mask=(1<<cut)-1;child=(int(a)&mask)|(int(b)&(65535^mask))
            for j in range(16):
                if rr.random()<1/16:child^=1<<j
            new.append(child)
        if generation<7:pop=np.array(new)
    best=min(cache,key=lambda v:(cache[v],v));return best,dict(population=12,generations=8,chromosome_bits=16,evaluated=len(cache),best_cost=cache[best],history=history)

def decode_votes(groups,bits,length):
    groups=np.asarray(groups,int);bits=np.asarray(bits,int);zero=np.bincount(groups[bits==0],minlength=length);one=np.bincount(groups[bits==1],minlength=length);out=np.where(zero==one,-1,(one>zero).astype(int))
    return dict(bits=out.tolist(),minimum_votes=int((zero+one).min()),erasures=int(np.sum(zero==one)))

def scpw_embed(x,key,p,scale,context):
    length=p['payload_bits'];n=x.shape[1]//2;xx=x[:,1:2*n:2].copy();yy=x[:,:2*n:2];ids=np.arange(xx.size,dtype=np.uint64);sample=np.linspace(0,len(ids)-1,min(8192,len(ids))).astype(int);original_bits=bits_of(xx,scale).ravel();claim=PAYLOAD[:length]
    def groups(salt,ix):return mod_hash(hashes(keyed(key,f'SCPW/group/{salt}'),context,ix),length)
    def fitness(salt):return float(np.mean(original_bits[sample]!=claim[groups(salt,ids[sample])]))
    salt,ga=ga_search(fitness,key,context+'/SCPW');g=groups(salt,ids);target=claim[g];mx=xx.mean(axis=1);my=yy.mean(axis=1);dx=xx-mx[:,None];dy=yy-my[:,None];vy=np.mean(dy*dy,axis=1);cov=np.mean(dx*dy,axis=1);beta=np.divide(cov,vy,out=np.zeros_like(cov),where=vy>1e-25);res=dx-beta[:,None]*dy;ve=np.mean(res*res,axis=1)
    a=p['residual_fraction'];kx=-a*a/2;ky=-kx*beta;k1=np.sqrt(ve*(a*a-a**4/4));rr=rng(key,context+'/SCPW/noise');z=xx.copy().ravel();pending=np.flatnonzero(original_bits!=target);initial=len(pending);active=k1>1e-14
    pending=pending[active[pending//n]];trials=0
    for trials in range(1,257):
        if not len(pending):break
        row=pending//n;col=pending%n;proposal=xx[row,col]+kx*dx[row,col]+ky[row]*dy[row,col]+k1[row]*rr.normal(size=len(pending));good=bits_of(proposal,scale)==target[pending];z[pending[good]]=proposal[good];pending=pending[~good]
    out=x.copy();out[:,1:2*n:2]=z.reshape(xx.shape);modified=z.reshape(xx.shape);dm=modified-modified.mean(axis=1)[:,None]
    statistics=dict(max_mean_change_C=float(abs(modified.mean(axis=1)-mx).max()),max_variance_change_C2=float(abs(np.mean(dm*dm,axis=1)-np.mean(dx*dx,axis=1)).max()),max_covariance_change_C2=float(abs(np.mean(dm*dy,axis=1)-cov).max()))
    side=dict(salt=salt,payload_bits=length,scale=scale,context=context,target_columns='odd member of real adjacent-time pair',method=p['method'])
    diag=dict(ga=ga,initial_non_good=initial,remaining_non_good=int(np.sum(bits_of(z,scale)!=target)),already_good_unchanged=bool(np.array_equal(z[original_bits==target],xx.ravel()[original_bits==target])),iterations=trials,unmarked_tail=x.shape[1]%2,
       moment_scope='Gaussian proposal has moment-preserving population construction; keeping good values and rejecting other proposals is NOT a finite-sample equality guarantee. Measured after embedding.',**statistics)
    return out,side,{},diag

def scpw_detect(x,key,side):
    n=x.shape[1]//2;v=x[:,1:2*n:2].ravel();g=mod_hash(hashes(keyed(key,f'SCPW/group/{side["salt"]}'),side['context'],np.arange(len(v),dtype=np.uint64)),side['payload_bits']);return decode_votes(g,bits_of(v,side['scale']),side['payload_bits'])

def ga_layout(q,key,salt,context,ids,minimum,maximum):
    h=hashes(keyed(key,f'GAHSW/group/{salt}'),context,ids,True);h1=hashes(keyed(key,f'GAHSW/group/{salt}'),context,ids,False);col=mod_hash(h1,2);rows=np.arange(len(q));ext=(q[rows,col]==minimum[col])|(q[rows,col]==maximum[col]);col=np.where(ext,1-col,col);skip=(q[rows,col]==minimum[col])|(q[rows,col]==maximum[col]);return h,col,skip

def ga_histogram(q,col,skip,h,length,predictor,claim):
    rows=np.arange(len(q));e=q[rows,col]-predictor[col];v=abs(e);groups=mod_hash(h,length);span=int(v.max())+1;count=np.bincount((groups[~skip]*span+v[~skip]),minlength=length*span).reshape(length,span);peak=count.argmax(axis=1);hpeak=peak[groups];carrier=(~skip)&(v==hpeak);tail=(~skip)&(v>hpeak);move=tail|(carrier&(claim[groups]==1));sign=np.where(e>=0,1,-1);return groups,peak,carrier,move,sign

def gahsw_embed(x,key,p,scale,context):
    n=x.shape[1]//2;q=np.rint(x[:,:2*n]/scale).astype(np.int64).reshape(-1,2);minimum=q.min(axis=0);maximum=q.max(axis=0);predictor=(minimum+maximum)//2;ids=np.arange(len(q),dtype=np.uint64);sample=np.linspace(0,len(ids)-1,min(8192,len(ids))).astype(int);claim=PAYLOAD[:p['payload_bits']]
    def fitness(salt):
        h,col,skip=ga_layout(q[sample],key,salt,context,ids[sample],minimum,maximum);_,_,carrier,move,_=ga_histogram(q[sample],col,skip,h,len(claim),predictor,claim);return .6*(len(sample)-carrier.sum())+.4*move.sum()
    salt,ga=ga_search(fitness,key,context+'/GAHSW');h,col,skip=ga_layout(q,key,salt,context,ids,minimum,maximum);g,peak,carrier,move,sign=ga_histogram(q,col,skip,h,len(claim),predictor,claim);z=q.copy();rows=np.flatnonzero(move);z[rows,col[rows]]+=sign[rows];out=x.copy();out[:,:2*n]=z.reshape(x.shape[0],2*n)*scale
    # Explicit selection/skip information supports original extrema and alternative attribute.
    aux=dict(column=col.astype(np.uint8),skip=skip.astype(np.uint8));side=dict(salt=salt,payload_bits=len(claim),predictor=predictor.tolist(),peak=peak.tolist(),minimum=minimum.tolist(),maximum=maximum.tolist(),scale=scale,context=context,method=p['method'])
    diag=dict(ga=ga,integer_reversible=True,changed_values=len(rows),peak_carriers=int(carrier.sum()),skipped_extreme_records=int(skip.sum()),selected_real_attributes=2,unmarked_tail=x.shape[1]%2)
    return out,side,aux,diag

def gahsw_detect(x,key,side,aux):
    n=x.shape[1]//2;q=np.rint(x[:,:2*n]/side['scale']).astype(np.int64).reshape(-1,2);ids=np.arange(len(q),dtype=np.uint64);h=hashes(keyed(key,f'GAHSW/group/{side["salt"]}'),side['context'],ids,True);groups=mod_hash(h,side['payload_bits']);col=aux['column'].astype(int);e=q[np.arange(len(q)),col]-np.array(side['predictor'])[col];peak=np.array(side['peak'])[groups];valid=~aux['skip'].astype(bool);bits=np.where(abs(e)==peak,0,np.where(abs(e)==peak+1,1,-1));valid&=bits>=0;return decode_votes(groups[valid],bits[valid],side['payload_bits'])

def gahsw_restore(x,key,side,aux):
    n=x.shape[1]//2;q=np.rint(x[:,:2*n]/side['scale']).astype(np.int64).reshape(-1,2);h=hashes(keyed(key,f'GAHSW/group/{side["salt"]}'),side['context'],np.arange(len(q),dtype=np.uint64),True);groups=mod_hash(h,side['payload_bits']);col=aux['column'].astype(int);e=q[np.arange(len(q)),col]-np.array(side['predictor'])[col];peak=np.array(side['peak'])[groups];restore=(~aux['skip'].astype(bool))&(abs(e)>peak);rows=np.flatnonzero(restore);q[rows,col[rows]]-=np.where(e[rows]>=0,1,-1);out=x.copy();out[:,:2*n]=q.reshape(x.shape[0],2*n)*side['scale'];return out

def farfoura_embed(x,key,p,scale,context):
    q=np.rint(x/scale).astype(np.int64);flat=q.ravel();ids=np.arange(q.size,dtype=np.uint64);h=hashes(keyed(key,'Farfoura'),context,ids);pred=mod_hash(h,100);group=mod_hash(h,p['payload_bits']);frac=flat%100;expanded=2*frac-pred
    # Eligibility independent of message: both possible embedded bits fit same integer part.
    active=(mod_hash(h,p['gamma'])==0)&(frac>0)&(expanded>=1)&(expanded+1<=99);out=flat.copy();out[active]=(flat[active]//100)*100+expanded[active]+PAYLOAD[group[active]]
    side=dict(payload_bits=p['payload_bits'],gamma=p['gamma'],scale=scale,context=context,method=p['method']);aux=dict(eligible=np.flatnonzero(active).astype(np.uint64));diag=dict(carriers=int(active.sum()),hash_selected=int(np.sum(mod_hash(h,p['gamma'])==0)),signed_floor_fraction=True,integer_part_preserved=True,eligibility_bit_independent=True)
    return out.reshape(q.shape)*scale,side,aux,diag

def farfoura_detect(x,key,side,aux):
    ids=aux['eligible'];h=hashes(keyed(key,'Farfoura'),side['context'],ids);valid=mod_hash(h,side['gamma'])==0;q=np.rint(x/side['scale']).astype(np.int64).ravel()[ids];bits=(q%100-mod_hash(h,100))%2;return decode_votes(mod_hash(h,side['payload_bits'])[valid],bits[valid],side['payload_bits'])

def farfoura_restore(x,key,side,aux):
    ids=aux['eligible'];h=hashes(keyed(key,'Farfoura'),side['context'],ids);pred=mod_hash(h,100);q=np.rint(x/side['scale']).astype(np.int64);z=q.ravel();f=z[ids]%100;original_fraction=pred+(f-pred)//2;z[ids]=(z[ids]//100)*100+original_fraction;return q*side['scale']

def embed(x,key,p,scale,context):return {'SCPW-OISST-adapted':scpw_embed,'GAHSW-OISST-adapted':gahsw_embed,'Farfoura-PEE-OISST-adapted':farfoura_embed}[p['method']](x,key,p,scale,context)
def detect(x,key,side,aux):
    if side['method']=='SCPW-OISST-adapted':return scpw_detect(x,key,side)
    return {'GAHSW-OISST-adapted':gahsw_detect,'Farfoura-PEE-OISST-adapted':farfoura_detect}[side['method']](x,key,side,aux)
def restore(x,key,side,aux):return {'GAHSW-OISST-adapted':gahsw_restore,'Farfoura-PEE-OISST-adapted':farfoura_restore}[side['method']](x,key,side,aux)
def points():return [dict(id=f'scpw_a{a}',method='SCPW-OISST-adapted',payload_bits=48,residual_fraction=a) for a in [.1,.3,.7]]+[dict(id=f'gahsw_b{n}',method='GAHSW-OISST-adapted',payload_bits=n) for n in [32,48,64]]+[dict(id=f'farfoura_g{g}',method='Farfoura-PEE-OISST-adapted',payload_bits=48,gamma=g) for g in [5,11,23]]
