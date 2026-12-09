"""Six declared numerical adapters; no modifications to frozen prior modules."""
from pathlib import Path
from types import ModuleType
import hashlib, inspect
import numpy as np
from scipy.fft import dctn,idctn
from .common import Incompatible,ROOT
from . import coverage4_methods as cp
from .. import literature_v11 as wave
EXTRA=('HGW','Medical-CP','ST-Mark','DEM-DCT','Physics-aware','Energy-frequency-NN')

def bits(payload,n):return np.unpackbits(np.frombuffer(payload,np.uint8))[:n].astype(np.int64)

def hgw_module():
    from ..hgw_adapter import core
    m=ModuleType('hgw_numeric_v5');exec(compile(Path(core.__file__).read_text(),core.__file__,'exec'),m.__dict__)
    m.VMIN=-2**45;m.VMAX=2**45;m.FILL=2**50
    def sparse_parameters(values,predictor):
        h=np.abs(values-predictor);u,counts=np.unique(h,return_counts=True);p=int(u[np.argmax(counts)]);hist=dict(zip(u.tolist(),counts.tolist()))
        left=p-1
        while left>=0 and left in hist:left-=1
        right=p+1
        while right in hist:right+=1
        lc=sum(v for k,v in hist.items() if left<k<p) if left>=0 else None
        rc=sum(v for k,v in hist.items() if p<k<right)
        direction='left' if p>=2 and lc is not None and lc<rc else 'right'
        return dict(peak=p,direction=direction,gap=left if direction=='left' else right,left_cost=lc,right_cost=rc)
    m.parameters=sparse_parameters
    return m

class HGW:
    name='HGW';information_bits=64
    capability=dict(literature_id='N09',function='message',original_access=False,identity='HGW-histogram-reversible-general-integer-v5',secret_key=True,adaptation='Declared generic integer range; sparse histogram equivalent to dense histogram; up to16384 public scalar positions')
    def __init__(self,x,context):
        self.core=hgw_module();self.shape=x.shape;self.ix=np.linspace(0,x.size-1,min(x.size,16384),dtype=int)
        self.pk=np.array([int.from_bytes(hashlib.sha256(f'{context}/scalar/{i}'.encode()).digest()[:8],'big') for i in self.ix],np.uint64)
        self.p=dict(profile='A',range_ticks=[-2**45,2**45],support_scalars=len(self.ix),information_bits=64)
    def embed(self,x,key,payload):
        y,side,diag=self.core.embed(np.rint(x.ravel()[self.ix]).astype(np.int64),self.pk,payload,key,profile='A')
        out=x.copy();out.ravel()[self.ix]=y
        side['range_role']='generic engineered ticks, not Celsius';side.pop('scale_celsius',None)
        return out,side,dict(diag,range_adaptation='core shift/extract/restore unchanged; range metadata generalized')
    def detect(self,x,key,side,original=None):
        d=self.core.extract(np.rint(x.ravel()[self.ix]).astype(np.int64),self.pk,side,key)
        return dict(bits=[-1 if v is None else v for v in d['bits']],valid=True)

def raw_gains(x,y,edges):
    k=int(y.max())+1;counts=np.bincount(y,minlength=k);p=counts[counts>0]/len(y);entropy=-np.sum(p*np.log2(p));out=[]
    for j,e in enumerate(edges):
        codes=np.searchsorted(e,x[:,j],side='right');table=np.bincount(codes*k+y,minlength=(len(e)+1)*k).reshape(-1,k)
        total=table.sum(1);valid=table>0;ratio=table/np.maximum(total[:,None],1)
        cond=-np.sum(np.where(valid,ratio*np.log2(np.maximum(ratio,1e-300)),0)*total[:,None])/len(y)
        out.append(max(0.,entropy-cond))
    return np.asarray(out)

def medical_fit(x,labels,budget=10):
    _,y=np.unique(labels,return_inverse=True);x=np.asarray(x,float)
    if len(np.unique(y))<2:raise Incompatible('At least two training classes required')
    edges=[np.unique(np.quantile(x[:,j],np.arange(1,16)/16)) for j in range(x.shape[1])]
    gain=raw_gains(x,y,edges);potential=gain/max(gain.sum(),1e-14)*100
    features=np.argsort(potential,kind='stable')[:max(1,min(8,x.shape[1]//3))]
    offset=np.maximum(0.,-x.min(0))+1;gen=np.random.default_rng(1791);ix=np.sort(gen.choice(len(x),min(512,len(x)),replace=False));sample=x[ix];target=y[ix]
    base=raw_gains(sample,target,edges);reference=base/max(base.sum(),1e-14)*100
    signs=gen.choice([-1,1],(len(sample),1));bound=np.minimum(1/(1+potential[features]),budget/np.max(abs(sample[:,features]+offset[features]),axis=0));selected_edges=[edges[j] for j in features]
    def score(beta):
        changed=np.rint(sample[:,features]+signs*(sample[:,features]+offset[features])*beta)
        gains=base.copy();gains[features]=raw_gains(changed,target,selected_edges);current=gains/max(gains.sum(),1e-14)*100
        error=float(abs(current-reference).max());mean=float(abs(changed.mean(0)-sample[:,features].mean(0)).max());std=float(abs(changed.std(0)-sample[:,features].std(0)).max())
        excess=max(0,error-.5)+100*max(0,mean-.02)+100*max(0,std-.02)
        return float(np.mean(beta/np.maximum(bound,1e-300))-1000*excess)
    positions=gen.uniform(0,1,(16,len(features)))*bound;positions[0]=0;velocity=np.zeros_like(positions);personal=positions.copy();scores=np.array([score(b) for b in positions]);best=personal[scores.argmax()].copy();history=[]
    for iteration in range(24):
        velocity+=1.2*gen.random(positions.shape)*(personal-positions)+1.2*gen.random(positions.shape)*(best-positions)
        velocity=np.clip(velocity,-bound/4,bound/4);positions=np.clip(positions+velocity,0,bound)
        current=np.array([score(b) for b in positions]);better=current>scores;personal[better]=positions[better];scores[better]=current[better];best=personal[scores.argmax()].copy();history.append(float(scores.max()))
    beta=np.zeros(x.shape[1]);beta[features]=best
    return dict(CP_percent=potential.tolist(),selected_features=features.tolist(),beta=beta.tolist(),offset=offset.tolist(),history=history,PSO_particles=16,PSO_iterations=24,source='training labels only',classes=len(np.unique(y)),sample_indices=ix.tolist(),fit_constraint_role='engineering PSO constraints, not scientific tolerances',adaptation='Multiclass normalized IG; weakest up to8 attributes; cached unchanged gains are mathematically identical to full recomputation')

class Medical(cp.Method):
    def __init__(self,x,names,context,fit):
        self.name='Medical-CP';self.p=dict(quantum=1.,budget_ticks=10,bounds_ticks=[[-2**45,2**45]]*len(names),information_bits=64)
        self.capability=dict(cp.CAPABILITIES[self.name],identity='MedicalCP-training-IG-PSO-multiclass-numeric-v5',secret_key=True)
        self.information_bits=64;self.q=1.;self.b=10;self.shape=x.shape;self.bounds=np.asarray(self.p['bounds_ticks'],np.int64);self.context=context+'/medical-v5';self.columns=names;self.fit=fit;self.cuts=None;self.blocks=[];self.sst=False
        self._packed(x)
    def embed(self,x,key,payload):
        y,side,d=super().embed(x,key,payload);d['fit_access']='training numeric fields and class labels; no evaluation labels';return y,side,d

class WindowMedical:
    def __init__(self,x,names,context,fit,seq):
        self.shape=x.shape;self.seq=seq
        cols=list(names) if seq is None else [f't{t}/{n}' for t in range(seq) for n in names]
        mapped=x if seq is None else x.reshape(-1,seq*x.shape[1]);self.inner=Medical(mapped,cols,context,fit)
        self.name=self.inner.name;self.p=self.inner.p;self.capability=dict(self.inner.capability,temporal_mapping='One complete real window per labeled record; distinct physical time/field attributes');self.information_bits=64
    def matrix(self,x):return x if self.seq is None else x.reshape(-1,self.seq*self.shape[1])
    def embed(self,x,key,payload):
        y,s,d=self.inner.embed(self.matrix(x),key,payload);return y.reshape(self.shape),s,d
    def detect(self,x,key,side,original=None):return self.inner.detect(self.matrix(x),key,side,original)


def grid_coordinates(a,m,did):
    if did=='D04':
        lat=np.asarray(a['latitude']);lon=np.asarray(a['longitude']);regions=np.asarray(a['region_id']);ij=[]
        for region in np.unique(regions):
            ids=np.flatnonzero(regions==region);ll=np.unique(lat[ids]);oo=np.unique(lon[ids]);ij.extend((int(i),int(np.searchsorted(ll,lat[i])),int(np.searchsorted(oo,lon[i])),int(region)) for i in ids)
        coords=np.column_stack([lon,lat]);return coords,ij
    if did=='D07':
        xx,yy=np.meshgrid(a['grid_x'],a['grid_y'],indexing='ij');coords=np.column_stack([xx.ravel(),yy.ravel()]);ij=[(i,i//64,i%64,0) for i in range(4096)];return coords,ij
    if did=='D18':
        lon,lat=np.meshgrid(a['longitude'],a['latitude'],indexing='ij');coords=np.column_stack([lon.ravel(),lat.ravel()]);ij=[(i,i//4,i%4,0) for i in range(16)];return coords,ij
    raise Incompatible('Real two-dimensional physical coordinates required')

def spatial_layout(a,m,did,idx,size=8,max_patches=128,allow_mask=True):
    coords,ij=grid_coordinates(a,m,did);raw_shape=a['values'][idx].shape;p=raw_shape[-1];maps=[];groups=[]
    # First measured field only, with real coordinates and independent samples.
    lookup={(reg,r,c):i for i,r,c,reg in ij}
    regions=sorted({reg for _,_,_,reg in ij});blocks=[]
    for reg in regions:
        rr=[r for _,r,_,g in ij if g==reg];cc=[c for _,_,c,g in ij if g==reg]
        for r in range(min(rr),max(rr)+1,size):
            for c in range(min(cc),max(cc)+1,size):
                b=np.array([[lookup.get((reg,r+i,c+j),-1) for j in range(size)] for i in range(size)])
                if (np.count_nonzero(b>=0)>=16 if allow_mask else np.all(b>=0)):blocks.append(b)
    if not blocks:raise Incompatible(f'No native {size}x{size} spatial block satisfying mask requirement')
    if did=='D04':
        local={int(a['cell_index'][v]):i for i,v in enumerate(idx)};nt=raw_shape[1]
        for b in blocks:
            mapped=np.array([[local.get(int(a['cell_index'][i]),-1) if i>=0 else -1 for i in row] for row in b])
            for t in range(nt):maps.append(np.where(mapped>=0,(mapped*nt+t)*p,-1))
    else:
        nt=raw_shape[2];ng=raw_shape[1]
        for sample in range(len(idx)):
            for b in blocks:
                for t in range(nt):maps.append(np.where(b>=0,((sample*ng+b)*nt+t)*p,-1))
    maps=np.asarray(maps,np.int64)
    if len(maps)>max_patches:maps=maps[np.linspace(0,len(maps)-1,max_patches,dtype=int)]
    return maps

class Spatial:
    def __init__(self,name,x,a,m,did,idx):
        self.name=name;self.shape=x.shape;self.did=did;self.a=a;self.m=m;self.idx=idx
        self.information_bits=64 if name=='ST-Mark' else 16
        self.capability=dict(literature_id='S01' if name=='ST-Mark' else 'S07',function='message',original_access=name=='DEM-DCT',identity=name+'-native-coordinate-numeric-v5',secret_key=name!='ST-Mark',null_identity='alternative-public-reference' if name=='ST-Mark' else 'wrong-secret-key')
        self.p=dict(information_bits=self.information_bits,field_index=0,delta_ticks=20,common_projection='10ticks after embedding',terrain_HVS_replaced=name=='DEM-DCT')
        if name=='DEM-DCT':self.maps=spatial_layout(a,m,did,idx,allow_mask=False,max_patches=128)
        else:
            # Reuse published stable point extraction on genuine native spatial blocks.
            self.maps=spatial_layout(a,m,did,idx,size=2,allow_mask=False,max_patches=8192)
            # Four values per real2x2 block; candidate maximum defines a stable point.
            chosen=np.argmax(x.ravel()[self.maps].reshape(len(self.maps),-1),axis=1)
            raw_shape=a['values'][idx].shape;nt=raw_shape[-2];p=raw_shape[-1]
            block_keys=self.maps.reshape(len(self.maps),4)//(nt*p)
            _,inverse=np.unique(block_keys,axis=0,return_inverse=True)
            for group in np.unique(inverse):
                use=np.flatnonzero(inverse==group);modal=np.bincount(chosen[use],minlength=4).argmax();chosen[use]=modal
            self.carriers=self.maps.reshape(len(self.maps),4)[np.arange(len(self.maps)),chosen]
            coords,_=grid_coordinates(a,m,did);raw=a['values'][idx].shape
            if did=='D04':cell=a['cell_index'][idx[self.carriers//raw[1]]];cell=np.array([int(v) for v in cell])
            else:cell=(self.carriers//raw[-1]//raw[-2])%raw[1]
            self.coords=coords[cell]
            if len(np.unique(self.coords,axis=0))<2:raise Incompatible('At least two distinct stable spatial points required')
    def groups(self,pa,pb,coords=None):
        a=np.round(np.asarray(pa),2);b=np.round(np.asarray(pb),2);v=np.round(self.coords if coords is None else coords,2)-a;w=b-a
        den=np.linalg.norm(w);norm=np.linalg.norm(v,axis=1);good=(norm>1e-12)&(den>1e-12);out=np.full(len(v),-1,int)
        for i in np.flatnonzero(good):
            angle=np.arccos(np.clip(v[i]@w/(norm[i]*den),-1,1));ratio=norm[i]/den
            out[i]=int(hashlib.md5(f'{angle:.6f},{ratio:.6f}'.encode()).hexdigest(),16)%64
        return out
    def embed(self,x,key,payload):
        out=x.copy();bb=bits(payload,self.information_bits)
        if self.name=='ST-Mark':
            coords=np.unique(self.coords,axis=0);from scipy.spatial.distance import pdist,squareform
            ia,ib=np.unravel_index(np.argmax(squareform(pdist(coords))), (len(coords),len(coords)));pa,pb=coords[ia],coords[ib];g=self.groups(pa,pb);good=g>=0;ix=self.carriers[good]
            out.ravel()[ix]=20*(np.round(x.ravel()[ix]/20)+.5*bb[g[good]])
            return out,dict(Pa=pa,Pb=pb,public_reference_seed=key.hex(),public_carrier_indices=self.carriers,public_carrier_coordinates=self.coords),dict(stable_points=len(ix),covered_groups=len(np.unique(g[good])),adaptation='native2x2 modal stable point, rounded geometric MD5 signatures, spatial QIM; 64-bit payload; public frozen feature map and reference challenge')
        from ..literature_v20 import zigzag,dem_carrier
        tiles=x.ravel()[self.maps];iy=zigzag()[7:23];order,sign=dem_carrier(key,len(tiles),16);co=np.zeros_like(tiles)
        co[:,iy[:,0],iy[:,1]]=20*sign*(2*bb[order]-1);delta=idctn(co,axes=(-2,-1),norm='ortho');peak=np.max(abs(delta),axis=(1,2));delta*=np.minimum(1,10/np.maximum(peak,1e-15))[:,None,None];out.ravel()[self.maps]=tiles+delta
        return out,{},dict(native_blocks=len(tiles),adaptation='16midfrequency coefficients/zigzag/keyed signs/nonblind residual DCT; all complete physical blocks, unit coefficient weights replace terrain/HVS; not complete DEM original')
    def detect(self,x,key,side,original=None):
        if self.name=='ST-Mark':
            pa,pb=side['Pa'],side['Pb'];carrier=np.asarray(side['public_carrier_indices'],int);coords=np.asarray(side['public_carrier_coordinates'],float)
            if key.hex()!=side['public_reference_seed']:
                rr=wave.rng(key,'ST-Mark/alternative-public-reference');unique=np.unique(coords,axis=0);a,b=rr.choice(len(unique),2,replace=False);pa,pb=unique[a],unique[b]
            g=self.groups(pa,pb,coords);good=g>=0;rem=np.remainder(x.ravel()[carrier[good]],20);bit=((rem>=5)&(rem<=15)).astype(int);votes=np.zeros((64,2),int);np.add.at(votes,(g[good],bit),1)
            return dict(bits=wave.votes_to_bits(votes),valid=True)
        from ..literature_v20 import zigzag,dem_carrier
        co=dctn((x-original).ravel()[self.maps],axes=(-2,-1),norm='ortho');iy=zigzag()[7:23];order,sign=dem_carrier(key,len(co),16);v=(co[:,iy[:,0],iy[:,1]]*sign).mean(0);bb=np.full(16,-1,int);bb[order]=np.where(abs(v)>1e-10,v>0,-1)
        return dict(bits=bb.tolist(),valid=True)
