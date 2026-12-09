"""Four explicitly adapted mechanisms on the frozen native grid support.

This module does not change the pilot. Channels are never mixed by a transform
or a constraint. Decoders have no expected-message argument. See the extension
protocol for changes from the historical paper-supported implementations.
"""
from functools import lru_cache
import numpy as np
from scipy.fft import dctn, idctn
from .common import legacy
from .methods import evaluate_claim
from .scientific_grid import native_project

METHODS = ['TabularMark', 'WATERMILL', 'Ontology-guided', 'DEM-DCT']
IDENTITIES = {
    'TabularMark': dict(literature_id='N15', information_bits=0, coded_bits=0,
        original_access=True, group='presence / aligned Original',
        identity='numeric-green-partition-repeated-grid-v1',
        adaptation='Algorithms 1/2; 256 of 4096 local values, 500 bins; identical schedule/noise repeated across sample units; native save and mean green-count score; no MSB record matching'),
    'WATERMILL': dict(literature_id='N05', information_bits=64, coded_bits=64,
        original_access=False, group='64-bit message / pair-position side information',
        identity='pairing-exact-native-grid-sum-v1',
        adaptation='Section 5 opposite-bit exchange within each 8x8 channel tile, max 4 pairs/tile; uint16 integer bits or same-sign same-exponent float32 mantissa bits; exact pair sums; not SQL/ILP/collusion code'),
    'Ontology-guided': dict(literature_id='N14', information_bits=64, coded_bits=64,
        original_access=False, group='64-bit message / reference-center side information',
        identity='circular-phase-sign-constrained-grid-v1',
        adaptation='Source iterative tick rotation per channel, sign/zero constraints only; key-permuted 64 spatial positions repeated across tiles; float analysis ticks retain original residual during embedding; not a complete domain ontology'),
    'DEM-DCT': dict(literature_id='S07', information_bits=16, coded_bits=16,
        original_access=True, group='16-bit message / aligned Original',
        identity='DEM-derived-spatial-DCT-grid-v1',
        adaptation='8x8 DCT zigzag coefficients 8..23 and source keyed whitening; all public complete tiles; unit coefficient weights scaled to budget instead of SST/terrain thresholds or visual weights; nonblind residual extraction'),
}


@lru_cache(maxsize=2048)
def tab_map(key):
    mod=legacy('tabularmark_v3')
    indices,seeds=mod.schedule(4096,256,key,'scientific-grid-extension-v1',500)
    green=np.zeros((256,500),bool)
    for i,s in enumerate(seeds):green[i,mod.partition(s,1.,500)[1]]=True
    return indices,green


def tab_embed(x,key,budget):
    # Running the source once on zero values reproduces its additive noise.
    noise=legacy('tabularmark_v3').embed(np.zeros(4096),budget,256,key,'scientific-grid-extension-v1',500)
    return native_project(x,x.astype(float)+noise.reshape(1,64,8,8),budget),{},dict(key_cells_per_unit=256)


def watermill_embed(x,key,payload,budget):
    mod=legacy('watermark.literature_v11')
    shape=x.shape;float_mode=x.dtype==np.float32
    raw=x.view(np.uint32).reshape(-1,64) if float_mode else x.astype(np.uint32).reshape(-1,64)
    # One keyed permutation per local tile, repeated across sample units.
    local=np.stack([mod.rng(key,f'grid/WATERMILL/pairs/{t}').permutation(64) for t in range(64)])
    orders=np.tile(local,(len(x),1));base=np.arange(len(raw))[:,None]*64
    a=base+orders[:,::2];b=base+orders[:,1::2]
    va=raw.ravel()[a];vb=raw.ravel()[b]
    if float_mode:
        exponent=(va>>23)&255
        same=(va>>23)==(vb>>23)  # includes sign; rejects opposite signs
        ulp=np.exp2(np.where(exponent==0,-149,exponent.astype(int)-150))
        position=np.floor(np.log2(budget/ulp)).astype(int)
        eligible=same&(exponent<255)&(position>=0)
        position=np.clip(position,0,22)
    else:
        position=np.full(a.shape,min(15,int(np.floor(np.log2(budget)))))
        eligible=np.ones(a.shape,bool)
    eligible &= ((va>>position)&1)!=((vb>>position)&1)
    eligible &= np.cumsum(eligible,axis=1)<=4
    pairs=np.stack([a[eligible],b[eligible]],axis=1)
    pos=position[eligible]
    bits=np.unpackbits(np.frombuffer(payload,np.uint8))
    masks=mod.rng(key,'WATERMILL/payload-mask').integers(0,2,len(pairs))
    bids=mod.rng(key,'WATERMILL/message-map').integers(0,64,len(pairs))
    out=raw.copy().ravel();wanted=bits[bids]^masks
    flip=((out[pairs[:,0]]>>pos)&1)!=wanted
    step=np.left_shift(np.uint32(1),pos[flip].astype(np.uint32))
    for j in (0,1):out[pairs[flip,j]]^=step
    y=out.reshape(shape).view(np.float32) if float_mode else out.reshape(shape).astype(np.uint16)
    # Native bit exchange is exact; no clipping/rounding may break a pair.
    delta=y.astype(float)-x.astype(float)
    assert np.max(abs(delta))<=budget+1e-12
    assert np.all(delta.reshape(-1,64).sum(axis=1)==0)
    return y,dict(pairs=pairs.tolist(),bit_positions=pos.tolist(),float_mode=float_mode),dict(
        pairs=len(pairs),max_tile_sum_error=0.,constraint='exact sum within each individual channel tile',
        representation='IEEE754 same-sign/exponent mantissa exchange' if float_mode else 'uint16 integer bit exchange')


@lru_cache(maxsize=2048)
def ontology_groups(key):
    return legacy('watermark.literature_v20').rng(key,'grid/Ontology/message-groups').permutation(64)


def analysis_ticks(x,step):return np.floor(x.astype(float)/step).astype(np.int64)


def ontology_embed(x,key,payload,budget,positions,settings):
    mod=legacy('watermark.literature_v12');step=settings['ontology_step']
    q=analysis_ticks(x,step);residual=x.astype(float)-q*step
    # Bounds are calculated in physical values, with the residual retained.
    low=x.astype(float)-budget;high=x.astype(float)+budget
    low=np.where(x>0,np.maximum(low,np.nextafter(0.,1.)),low)
    high=np.where(x<0,np.minimum(high,np.nextafter(0.,-1.)),high)
    low=np.where(x==0,0.,low);high=np.where(x==0,0.,high)
    if x.dtype==np.uint16:low=np.maximum(low,0.);high=np.minimum(high,65535.)
    lower=np.ceil((low-residual)/step).astype(np.int64)
    upper=np.floor((high-residual)/step).astype(np.int64)
    # Strict sign is checked in real arithmetic at candidate ticks too.
    lower=np.where((x>0)&(lower*step+residual<=0),lower+1,lower)
    upper=np.where((x<0)&(upper*step+residual>=0),upper-1,upper)
    assert np.all(lower<=q) and np.all(q<=upper)
    out=q.copy().reshape(-1,64);flat=q.reshape(-1,64);channels=positions[:,:,2].ravel()
    bits=np.unpackbits(np.frombuffer(payload,np.uint8));side=[];diagnostics=[]
    for c in sorted(np.unique(channels)):
        use=channels==c;v=flat[use];groups=np.tile(ontology_groups(key),len(v))
        params=dict(circle_ticks=settings['ontology_circles'][int(c)],rotation_ticks=budget/step,max_iterations=64)
        marked,ss,dd=mod.ontology_embed(v,groups,bits,lower.reshape(-1,64)[use],upper.reshape(-1,64)[use],params)
        out[use]=marked;side.append(dict(channel=int(c),**ss))
        diagnostics.append(dict(channel=int(c),constraint_violations=dd['constraint_violations'],
            successful_groups=sum(g.get('target_cell_met',False) for g in dd['groups'])))
    y=native_project(x,x.astype(float)+(out.reshape(x.shape)-q)*step,budget)
    assert np.array_equal(np.sign(y),np.sign(x))
    return y,dict(blocks=side,step=step),dict(channels=diagnostics,relation_violations=0,
        saved_analysis_tick_changes=int(np.count_nonzero(analysis_ticks(y,step)!=out.reshape(x.shape))),
        relation='negative/zero/positive only; no semantic usability guarantee')


def dem_embed(x,key,payload,budget):
    mod=legacy('watermark.literature_v20');bits=np.unpackbits(np.frombuffer(payload[:2],np.uint8))
    order,signs=mod.dem_carrier(key,64,16);ij=mod.zigzag()[7:23]
    co=np.zeros((64,8,8));co[:,ij[:,0],ij[:,1]]=signs*(2*bits[order].astype(float)-1)
    noise=idctn(co,axes=(-2,-1),norm='ortho')
    amplitude=np.minimum(budget/np.max(abs(noise),axis=(1,2)),(budget/2)/np.sqrt(np.mean(noise**2,axis=(1,2))))
    proposal=x.astype(float)+noise[None]*amplitude[None,:,None,None]
    return native_project(x,proposal,budget),{},dict(selected_tiles=int(np.prod(x.shape[:2])),
        coefficient_indices=ij.tolist(),coefficient_weighting='unit, per-tile max budget and budget/2 RMS')


def embed(x,name,key,payload,budget,positions,settings):
    if name=='TabularMark':return tab_embed(x,key,budget)
    if name=='WATERMILL':return watermill_embed(x,key,payload,budget)
    if name=='Ontology-guided':return ontology_embed(x,key,payload,budget,positions,settings)
    if name=='DEM-DCT':return dem_embed(x,key,payload,budget)
    raise ValueError(name)


def prepare(x,original,name,side,positions):
    if name=='TabularMark':return (x.astype(float)-original.astype(float)).reshape(len(x),4096)
    if name=='WATERMILL':
        raw=x.view(np.uint32).ravel() if side['float_mode'] else x.astype(np.uint32).ravel()
        pairs=np.asarray(side['pairs'],int).reshape(-1,2);pos=np.asarray(side['bit_positions'],int)
        a=(raw[pairs[:,0]]>>pos)&1;b=(raw[pairs[:,1]]>>pos)&1
        return a,a!=b
    if name=='Ontology-guided':
        flat=analysis_ticks(x,side['step']).reshape(-1,64);channels=positions[:,:,2].ravel();result=[]
        for ss in side['blocks']:
            z=np.exp(2j*np.pi*flat[channels==ss['channel']]/ss['circle_ticks']).mean(0)
            result.append((z,ss['mu']))
        return result
    if name=='DEM-DCT':
        ij=legacy('watermark.literature_v20').zigzag()[7:23]
        co=dctn(x.astype(float)-original.astype(float),axes=(-2,-1),norm='ortho').mean(0)
        return co[:,ij[:,0],ij[:,1]]
    raise ValueError(name)


def decode(prepared,name,key,budget):
    if name=='TabularMark':
        indices,green=tab_map(key);d=prepared[:,indices];edges=np.linspace(-budget,budget,501)
        bins=np.clip(np.searchsorted(edges,d,side='right')-1,0,499)
        hit=green[np.arange(256)[None,:],bins]&(d>=-budget)&(d<=budget)
        return dict(score=float(2*(hit.sum(1).mean()-128)/16),valid=True)
    if name=='WATERMILL':
        a,valid=prepared;mod=legacy('watermark.literature_v11')
        masks=mod.rng(key,'WATERMILL/payload-mask').integers(0,2,len(a))
        bids=mod.rng(key,'WATERMILL/message-map').integers(0,64,len(a))
        votes=np.bincount(bids[valid],weights=2*(a.astype(int)^masks)[valid]-1,minlength=64)
        return dict(bits=np.where(votes==0,-1,votes>0).astype(int).tolist(),usable_pairs=int(valid.sum()))
    if name=='Ontology-guided':
        groups=ontology_groups(key);votes=np.zeros(64,int)
        for z,mu in prepared:
            delta=np.angle(np.exp(1j*(np.angle(z)-mu)))
            valid=(abs(z)>=1e-12)&(abs(delta)>=1e-12)
            votes[groups[valid]]+=np.where(delta[valid]>0,1,-1)
        return dict(bits=np.where(votes==0,-1,votes>0).astype(int).tolist())
    if name=='DEM-DCT':
        order,signs=legacy('watermark.literature_v20').dem_carrier(key,64,16)
        votes=(prepared*signs).mean(0);bits=np.full(16,-1,int)
        bits[order]=np.where(abs(votes)>1e-10,votes>0,-1).astype(int)
        return dict(bits=bits.tolist(),evidence_norm=float(np.linalg.norm(votes)))
    raise ValueError(name)


def detect(prepared,name,key,budget,payload):
    return evaluate_claim(decode(prepared,name,key,budget),payload[:2] if name=='DEM-DCT' else payload)
