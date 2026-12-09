"""Second grid batch: integer spatial and genuine eight-frame mechanisms.

All adaptations retain source mechanisms with explicitly registered interface
changes. No decoder consumes the expected payload or task labels.
"""
from functools import lru_cache
import hashlib,hmac,json
import numpy as np
from .common import legacy
from .methods import evaluate_claim
from . import scientific_grid as g
from . import scientific_grid_extension as old
from .coverage3_methods import sparse_histogram

IDENTITIES={
 'AK':dict(literature_id='N01',information_bits=0,coded_bits=0,original_access=False,
   group='presence / no Original',identity='AK-local-grid-record-LSB-v2',
   adaptation='Existing AK HMAC primary-record selection; gamma16, one scalar field, permitted low bits from budget; 4096 public local positions repeated across image units'),
 'NSHGW':dict(literature_id='N10',information_bits=64,coded_bits=64,original_access=False,
   group='64-bit message / histogram side information',identity='NSHGW-channel-native-lattice-v2',
   adaptation='Source occupied/empty adjacent-bin mechanism per channel; key-permuted64 local pixel groups; floor(x/budget) lattice with original integer remainder retained; no cross-channel histogram'),
 'GAHSW':dict(literature_id='N08',information_bits=64,coded_bits=64,original_access=False,
   group='64-bit message / GA-histogram side information',identity='GAHSW-spatial-pairs-native-lattice-v2',
   adaptation='Adjacent horizontal same-channel pairs; source12x8 GA and sparse exact histogram, fixed1024 fitness sample; local pair IDs repeated across images; native lattice remainder retained'),
 'PKF':dict(literature_id='N17',information_bits=0,coded_bits=0,original_access=False,
   group='presence / no Original',identity='PKF-spatial-pairs-channel-PSD-v2',
   adaptation='Source paired projection/sinusoid and floating-mean PSD; same-channel horizontal pairs, width32DN, amplitude=budget, native uint16 save; average eligible channel scores'),
 'RCV':dict(literature_id='N12',information_bits=64,coded_bits=64,original_access=False,
   group='64-bit message / no Original',identity='RCV-eight-frame-fixed-grid-float32-v2',
   adaptation='Source regression/orthogonal compensation on adjacent same-component spatial reference/target series;128 public pairs per trajectory,8 real time samples; training-scaled analysis coordinates; native budget projection'),
 'Dataset-DWT':dict(literature_id='S04',information_bits=64,coded_bits=64,original_access=False,
   group='64-bit message / no Original',identity='DatasetDWT-eight-frame-native-float32-v2',
   adaptation='Source temporal Haar geometric parity,8 real frames,4 approximation coefficients per bit,ratio1.001, training-derived base; no input integer rounding; native budget projection'),
}


def positions(ids,shape,mode):
    if mode=='spatial':return g.tile_positions(ids,shape,64)
    # Equal coordinates across all eight actual frames of each trajectory.
    trajectory=np.array([s.rsplit('/frame',1)[0] for s in ids])
    p=g.tile_positions(trajectory,shape,64)
    assert len(ids)%8==0 and all(len(set(trajectory[i:i+8]))==1 for i in range(0,len(ids),8))
    return p


@lru_cache(maxsize=1024)
def ak_raw(key):
    found=[]
    for i in range(4096):
        msg=json.dumps(['grid2-AK',str(i)],ensure_ascii=False).encode()
        digest=hmac.new(key,b'AK-table-v1/record/'+msg,hashlib.sha256).digest()
        if int.from_bytes(digest[:8],'big')%16:continue
        f=hmac.new(key,b'AK-table-v1/field/'+msg+b'/native_scalar',hashlib.sha256).digest()
        found.append((i,f[0],f[1]&1))
    return np.array(found,int).T


@lru_cache(maxsize=2048)
def groups(key):return legacy('watermark.literature_v11').rng(key,'grid2/NSHGW/groups').permutation(64)


@lru_cache(maxsize=2048)
def ga_hash(key,salt,context):
    ad=legacy('three_adapted_methods_v4');ids=np.arange(2048,dtype=np.uint64)
    k=ad.keyed(key,f'GAHSW/group/{salt}')
    return ad.hashes(k,context,ids,True),ad.mod_hash(ad.hashes(k,context,ids,False),2)


@lru_cache(maxsize=4096)
def ga_groups(key,salt,context):
    ad=legacy('three_adapted_methods_v4')
    return ad.mod_hash(ad.hashes(ad.keyed(key,f'GAHSW/group/{salt}'),context,np.arange(2048,dtype=np.uint64),True),64)


def nshgw_parameters_fast(values,predictor,lo,hi):
    """Vectorized exact source candidate enumeration, including tie breaking."""
    e=values-predictor;h=abs(e);counts=np.bincount(h);peaks=np.flatnonzero(counts)
    negative=np.bincount(h[e<0],minlength=len(counts));positive=np.bincount(h[e>=0],minlength=len(counts))
    candidates=[]
    for step in (-1,1):
        gap=peaks+step;valid=gap>=0
        if step==-1:valid &= peaks!=1
        safe=np.clip(gap,0,len(counts)-1)
        valid &= (gap>=len(counts))|(counts[safe]==0)
        valid &= (negative[peaks]==0)|(predictor-gap>=lo)
        valid &= (positive[peaks]==0)|(predictor+gap<=hi)
        candidates.extend((-int(counts[p]),int(p),step) for p in peaks[valid])
    if not candidates:return None
    _,peak,step=min(candidates);return dict(peak=peak,step=step)


def nshgw_embed_fast(q,gg,bits):
    flat=q.ravel().astype(np.int64);lo,hi=int(flat.min()),int(flat.max());pred=(lo+hi)//2
    out=flat.copy();params={}
    for bit,want in enumerate(bits):
        ix=np.flatnonzero(gg==bit)
        if not len(ix):continue
        p=nshgw_parameters_fast(flat[ix],pred,lo,hi)
        if p is None:continue
        err=flat[ix]-pred;mag=abs(err)
        out[ix]=pred+np.where(err<0,-1,1)*(mag+(mag==p['peak'])*p['step']*int(want));params[str(bit)]=p
    return out.reshape(q.shape),dict(predictor=pred,params=params,original_range=[lo,hi]),dict(eligible_groups=len(params),
        rejected_groups=len(bits)-len(params),modified_values=int(np.count_nonzero(out!=flat)))


def channel_blocks(x,positions):
    tiles=x.reshape(-1,64);channels=positions[:,:,2].ravel()
    for c in np.unique(channels):yield int(c),channels==c,tiles[channels==c]


def integer_embed(x,name,key,payload,budget,positions):
    if x.dtype!=np.uint16:raise ValueError('This batch registers these four adapters only for native uint16')
    b=int(budget);assert b==budget and b in (1,2,4,8)
    bits=np.unpackbits(np.frombuffer(payload,np.uint8));side={};diag={}
    if name=='AK':
        ix,raw,want=ak_raw(key);pos=raw%(int(np.log2(b))+1)
        out=x.astype(np.int64).reshape(len(x),4096)
        out[:,ix]=(out[:,ix]&~(1<<pos))|(want<<pos)
        return out.reshape(x.shape).astype(x.dtype),{},dict(key_cells_per_image=len(ix),gamma=16)
    out=x.astype(float).reshape(-1,64);diags=[];blocks=[]
    for c,use,v in channel_blocks(x,positions):
        if name=='PKF':
            z,dd=legacy('expanded_methods_v5').pkf_embed(v.astype(float),key,b,32.)
            out[use]=z;diags.append(dict(channel=c,**dd));continue
        q=(v//b).astype(np.int64);remainder=v.astype(np.int64)%b
        if name=='NSHGW':
            gg=np.tile(groups(key),len(q))
            z,ss,dd=nshgw_embed_fast(q,gg,bits)
            blocks.append(dict(channel=c,**ss));out[use]=z*b+remainder
            diags.append(dict(channel=c,**dd));continue
        ad=legacy('three_adapted_methods_v4');pairs=q.reshape(-1,2)
        # Local pair coordinates do not depend on original values or payload.
        local=np.broadcast_to(np.arange(2048).reshape(64,32),(len(x),64,32)).reshape(-1,32)[use].ravel()
        minimum=pairs.min(0);maximum=pairs.max(0);predictor=(minimum+maximum)//2
        context=f'grid2/GAHSW/channel{c}'
        sample=np.linspace(0,len(pairs)-1,min(1024,len(pairs))).astype(int)
        def layout(ids):
            h,col=ga_hash(key,ids,context);h=h[local];col=col[local].copy();rr=np.arange(len(pairs))
            extreme=(pairs[rr,col]==minimum[col])|(pairs[rr,col]==maximum[col]);col=np.where(extreme,1-col,col)
            skip=(pairs[rr,col]==minimum[col])|(pairs[rr,col]==maximum[col])
            return h,col,skip
        def fitness(salt):
            h,col,skip=layout(salt)
            _,_,carrier,move,_=sparse_histogram(pairs[sample],col[sample],skip[sample],h[sample],64,predictor,bits)
            return .6*(len(sample)-carrier.sum())+.4*move.sum()
        salt,ga=ad.ga_search(fitness,key,context+'/GAHSW');h,col,skip=layout(salt)
        _,peak,carrier,move,sign=sparse_histogram(pairs,col,skip,h,64,predictor,bits)
        z=pairs.copy();rr=np.flatnonzero(move);z[rr,col[rr]]+=sign[rr]
        out[use]=z.reshape(v.shape)*b+remainder
        blocks.append(dict(channel=c,salt=salt,context=context,predictor=predictor.tolist(),peak=peak.tolist(),
            column=col.tolist(),skip=skip.tolist()))
        diags.append(dict(channel=c,ga=ga,peak_carriers=int(carrier.sum()),changed_values=len(rr)))
    saved=g.native_project(x,out.reshape(x.shape),budget)
    if name!='PKF':assert np.array_equal(saved.astype(float),out.reshape(x.shape))
    return saved,dict(blocks=blocks,lattice=b) if blocks else {},dict(channels=diags,native_projection_changed=int(np.count_nonzero(saved.astype(float)!=out.reshape(x.shape))))


def temporal_series(x):
    assert len(x)%8==0
    return x.reshape(-1,8,64,8,8).transpose(0,2,3,4,1).reshape(-1,4096,8)


def from_series(v,shape):return v.reshape(-1,64,8,8,8).transpose(0,4,1,2,3).reshape(shape)


def rcv_indices():
    # Fixed evenly spaced spatial pairs; no task/data-dependent selection.
    pairs=np.arange(4096).reshape(-1,2)
    return pairs[np.linspace(0,len(pairs)-1,128).astype(int)]


def temporal_embed(x,name,key,payload,budget,settings):
    if x.dtype!=np.float32:raise ValueError('Temporal registration requires float32')
    bits=np.unpackbits(np.frombuffer(payload,np.uint8));scale=settings['analysis_scale']
    series=temporal_series(x).astype(float);diag={}
    if name=='Dataset-DWT':
        v=series.reshape(-1,8)
        p=dict(information_bits=64,max_cells=len(v),coefficient_frame=4,ratio=1.001,reference_base=scale)
        y,_,_,diag=legacy('watermark.literature_v11').dwt_embed(v,key,bits,p)
        proposal=from_series(y.reshape(series.shape),x.shape)
    else:
        ad=legacy('expanded_methods_v4');pairs=rcv_indices();work=series/scale;y=work.copy()
        mapping=legacy('watermark.literature_v11').rng(key,'grid2/RCV/message-map').integers(0,64,len(work)*len(pairs))
        success=0;errors=[]
        for n in range(len(work)):
            for j,(a,b) in enumerate(pairs):
                ref,target=work[n,a],work[n,b]
                z,dd=ad.rcv_generate_group(target,ref,key,f'grid2/RCV/{n}/{j}',int(bits[mapping[n*len(pairs)+j]]))
                y[n,b]=z;success+=dd['success']
                cov=lambda t:np.mean((t-t.mean())*(ref-ref.mean()))
                errors.append([abs(z.mean()-target.mean())*scale,abs(z.var()-target.var())*scale**2,abs(cov(z)-cov(target))*scale**2])
        proposal=from_series(y*scale,x.shape)
        diag=dict(successful_proposal_groups=int(success),groups=len(mapping),proposal_max_moment_errors=np.max(errors,0).tolist())
    saved=g.native_project(x,proposal,budget)
    if name=='RCV':
        after=temporal_series(saved).astype(float);pairs=rcv_indices();errors=[]
        for n in range(len(series)):
            ref=series[n,pairs[:,0]];before=series[n,pairs[:,1]];marked=after[n,pairs[:,1]]
            cov=lambda t:np.mean((t-t.mean(1,keepdims=True))*(ref-ref.mean(1,keepdims=True)),axis=1)
            errors.append([float(abs(marked.mean(1)-before.mean(1)).max()),float(abs(marked.var(1)-before.var(1)).max()),float(abs(cov(marked)-cov(before)).max())])
        diag['saved_max_moment_errors']=np.max(errors,0).tolist()
    diag['native_projection_changed']=int(np.count_nonzero(saved.astype(float)!=proposal))
    return saved,{},diag


def embed(x,name,key,payload,budget,positions,settings):
    if name in ('AK','NSHGW','GAHSW','PKF'):return integer_embed(x,name,key,payload,budget,positions)
    if name in ('RCV','Dataset-DWT'):return temporal_embed(x,name,key,payload,budget,settings)
    strength=settings.get('strengths',{}).get(name,budget)
    if name in ('QIM','NearLossless-DWT'):
        y,d=g.embed(x,name,key,payload,strength);return y,{},d
    return old.embed(x,name,key,payload,strength,positions,settings)


def prepare(x,original,name,side,positions,settings):
    if name=='AK':return x.astype(np.int64).reshape(len(x),4096)
    if name=='PKF':return [v.astype(float) for _,_,v in channel_blocks(x,positions)]
    if name=='NSHGW':
        result=[];flat=(x//side['lattice']).reshape(-1,64);channels=positions[:,:,2].ravel()
        for ss in side['blocks']:
            q=flat[channels==ss['channel']].astype(np.int64);mag=abs(q-ss['predictor']);span=max(int(mag.max())+2,65538)
            packed=mag+np.arange(64)[None,:]*span
            keys,counts=np.unique(packed,return_counts=True)
            result.append((ss,keys,counts,span))
        return result
    if name=='GAHSW':
        result=[];flat=(x//side['lattice']).reshape(-1,64);channels=positions[:,:,2].ravel()
        all_local=np.broadcast_to(np.arange(2048).reshape(64,32),(len(x),64,32)).reshape(-1,32)
        for ss in side['blocks']:
            use=channels==ss['channel'];v=flat[use].reshape(-1,2).astype(np.int64);col=np.array(ss['column'])
            mag=abs(v[np.arange(len(v)),col]-np.array(ss['predictor'])[col]);valid=~np.array(ss['skip'],bool)
            # Aggregate equal local IDs/magnitudes. Exact count-preserving reduction.
            packed=all_local[use].ravel()[valid]*65538+mag[valid]
            unique,counts=np.unique(packed,return_counts=True)
            result.append((ss,unique//65538,unique%65538,counts))
        return result
    if name=='RCV':return temporal_series(x)[:,rcv_indices()[:,1]].astype(float)/settings['analysis_scale']
    if name=='Dataset-DWT':return temporal_series(x).reshape(-1,8).astype(float)
    if name in ('QIM','NearLossless-DWT'):return g.prepare_detection(x,name)
    return old.prepare(x,original,name,side,positions)


def decode(prepared,name,key,budget,settings):
    if name=='AK':
        ix,raw,want=ak_raw(key);pos=raw%(int(np.log2(budget))+1)
        hits=((prepared[:,ix]>>pos)&1)==want
        return dict(score=float(hits.mean()),valid=bool(hits.size),samples=int(hits.size))
    if name=='PKF':
        results=[legacy('expanded_methods_v5').pkf_score(v,key,32.) for v in prepared]
        valid=[r for r in results if r['unique_bins']>=3]
        return dict(score=float(np.mean([r['score'] for r in valid])) if valid else 0.,valid=bool(valid))
    if name=='NSHGW':
        votes=np.zeros((64,2),int);inv=np.argsort(groups(key))
        for ss,keys,counts,span in prepared:
            for gs,par in ss['params'].items():
                bit=int(gs);queries=inv[bit]*span+np.array([par['peak'],par['peak']+par['step']])
                loc=np.searchsorted(keys,queries);safe=np.minimum(loc,len(keys)-1)
                votes[bit]+=np.where((loc<len(keys))&(keys[safe]==queries),counts[safe],0)
        return dict(bits=legacy('watermark.literature_v11').votes_to_bits(votes))
    if name=='GAHSW':
        ad=legacy('three_adapted_methods_v4');votes=np.zeros((64,2),int)
        for ss,local,mag,counts in prepared:
            gg=ga_groups(key,ss['salt'],ss['context'])[local];peak=np.array(ss['peak'])[gg]
            for bit in (0,1):
                valid=mag==peak+bit;votes[:,bit]+=np.bincount(gg[valid],weights=counts[valid],minlength=64).astype(int)
        return dict(bits=legacy('watermark.literature_v11').votes_to_bits(votes))
    if name=='RCV':
        ad=legacy('expanded_methods_v4');v=prepared.reshape(-1,8)
        bids=legacy('watermark.literature_v11').rng(key,'grid2/RCV/message-map').integers(0,64,len(v))
        bits=np.array([ad.group_bit(row,key) for row in v]);votes=np.zeros((64,2),int)
        np.add.at(votes,(bids,bits),1)
        return dict(bits=legacy('watermark.literature_v11').votes_to_bits(votes))
    if name=='Dataset-DWT':
        p=dict(information_bits=64,max_cells=len(prepared),coefficient_frame=4,ratio=1.001,reference_base=settings['analysis_scale'])
        return legacy('watermark.literature_v11').dwt_decode(prepared,key,p)
    return g.decode(prepared,name,key,settings.get('strengths',{}).get(name,budget)) if name in ('QIM','NearLossless-DWT') else old.decode(prepared,name,key,budget)


def detect(prepared,name,key,budget,payload,settings):return evaluate_claim(decode(prepared,name,key,budget,settings),payload)
