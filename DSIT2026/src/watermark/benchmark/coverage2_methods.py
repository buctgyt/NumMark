"""Second coverage batch and explicitly named diagnostic variants."""
import hashlib
import numpy as np
from scipy.stats import yeojohnson
from .common import Incompatible,legacy
from .coverage_methods import make_method as old_factory,CoverageMethod
from .methods import Method

CAPABILITIES={
 'NSHGW':dict(literature_id='N10',function='message',original_access=False,identity='NSHGW-keyed-balanced-value-groups-v2'),
 'SDHSW':dict(literature_id='N11',function='message',original_access=False,identity='SDHSW-two-layer-numeric-table-v2'),
 'B2Mark':dict(literature_id='N16',function='presence',original_access=False,identity='B2Mark-per-field-development-domains-presence-v2'),
 'WGTD':dict(literature_id='G01',function='presence',original_access=False,identity='WGTD-32tick-period-green-interval-postedit-v2'),
}

def make_method(name,p,dataset,payload_bytes):
    base=p.get('base_method',name)
    params={k:v for k,v in p.items() if k!='base_method'}
    if base in CAPABILITIES:return NewMethod(base,params,dataset,payload_bytes)
    if base=='TAB-DRW-stable':return StableTAB(params,dataset,payload_bytes)
    if base=='WATERMILL-balanced':return BalancedWATERMILL(params,dataset,payload_bytes)
    if base in ['Sion-control','Shehab-control']:
        return Controlled(base.split('-')[0],params,dataset,payload_bytes)
    return old_factory(base,params,dataset,payload_bytes)

class NewMethod:
    def __init__(self,name,p,dataset,payload_bytes):
        self.name,self.p,self.capability=name,p,CAPABILITIES[name]
        self.q=float(p['quantum']);self.information_bits=payload_bytes*8 if self.capability['function']=='message' else 0
        self.shape=dataset.values.shape
        self._packed(dataset.values)
        self.coords=np.array([[int.from_bytes(hashlib.sha256(str(r).encode()).digest()[j:j+4],'big') for j in [0,4]]
                              for r in dataset.metadata['row_ids']])
        self.context=dataset.config['id']
        self.cache={}
        def digits(v):return (str(float(v)).replace('.','')+'00')[:2] if v else '00'
        self.tags,self.tag_inverse=np.unique([digits(a)+digits(b) for a,b in self.coords],return_inverse=True)
    def _packed(self,x):
        v=x/self.q
        if not np.allclose(v,np.rint(v),rtol=0,atol=1e-6):raise Incompatible('Exact declared integer quantum required')
        return np.rint(v).astype(np.int64)
    def groups(self,key,n):
        return legacy('watermark.literature_v11').rng(key,'coverage2/NSHGW/groups').permutation(np.arange(n)%self.information_bits)
    def embed(self,x,key,payload):
        q=self._packed(x);bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        if self.name=='NSHGW':
            y,side,diag=legacy('watermark.literature_v12').nshgw_embed(q,self.groups(key,q.size),bits)
            return y*self.q,side,diag
        if self.name=='SDHSW':
            y,side,diag=legacy('watermark.literature_v9').sdhsw_embed(q,key,bits,self.p.get('groups',4),2)
            return y*self.q,side,diag
        if self.name=='B2Mark':
            mod=legacy('expanded_methods_v5');out=q.astype(float)
            for j,bounds in enumerate(self.p['domains_ticks']):
                k=hashlib.sha256(key+str(j).encode()).digest()
                out[:,j:j+1]=mod.b2_embed(q[:,j:j+1].astype(float),self.coords,k,64,4,bounds)
            return out*self.q,{},dict(fields=q.shape[1],domains_source='development only',buyer_tracing=False)
        mod=legacy('expanded_methods_v4');z=q.ravel()/32.
        y=mod.wgtd_embed(z,key,8,self.context)
        return y.reshape(x.shape)*32*self.q,{},dict(period_ticks=32,green_pairs=8,operation='numeric_post_edit')
    def detect(self,x,key,side,original=None):
        q=self._packed(x)
        if self.name=='NSHGW':
            r=legacy('watermark.literature_v12').nshgw_decode(q,self.groups(key,q.size),side,self.information_bits)
            return dict(bits=r['bits'],valid=True)
        if self.name=='SDHSW':
            bits,_,_=legacy('watermark.literature_v9').sdhsw_decode_restore(q,key,side)
            return dict(bits=bits.tolist(),valid=True)
        if self.name=='WGTD':
            hits=legacy('expanded_methods_v4').wgtd_membership(q.ravel()/32.,key,8)
            return dict(score=float(hits.mean()),samples=int(hits.size),valid=True)
        hits=total=0
        mod=legacy('expanded_methods_v5')
        for j,bounds in enumerate(self.p['domains_ticks']):
            k=hashlib.sha256(key+str(j).encode()).digest()
            selected=np.array([int(hashlib.sha256((k.hex()+s).encode()).hexdigest(),16)%4==0 for s in self.tags])[self.tag_inverse]
            values=q[selected,j];edges,green=mod.b2_domains(k,64,bounds)
            bins=np.searchsorted(edges,values,side='right')-1
            hits+=int((np.isin(bins,green)&(values>=bounds[0])&(values<bounds[1])).sum());total+=len(values)
        return dict(score=hits/total if total else 0.,samples=total,valid=total>0)

class BalancedWATERMILL(CoverageMethod):
    def __init__(self,p,dataset,payload_bytes):
        super().__init__('WATERMILL',p,dataset,payload_bytes)
        self.capability=dict(self.capability,identity='WATERMILL-balanced-message-coverage-v2')
    def mapping(self,key,n):
        return legacy('watermark.literature_v11').rng(key,'coverage2/WATERMILL/balanced-map').permutation(np.arange(n)%self.information_bits)
    def embed(self,x,key,payload):
        _,side,diag=super().embed(x,key,payload)
        q=self._packed(x);y=q.copy();pairs=np.array(side['pairs'],int).reshape(-1,2);pos=np.array(side['bit_positions'],int)
        mod=legacy('watermark.literature_v11');bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        masks=mod.rng(key,'WATERMILL/payload-mask').integers(0,2,len(pairs));bids=self.mapping(key,len(pairs))
        for ix,(a,b) in enumerate(pairs):
            bit=int(pos[ix]);step=1<<bit
            if ((int(y.ravel()[a])>>bit)&1)!=(int(bits[bids[ix]])^int(masks[ix])):
                va,vb=int(y.ravel()[a])^step,int(y.ravel()[b])^step
                lo,hi=self.bounds[int(a)%self.shape[1]]
                if min(va,vb)>=lo and max(va,vb)<=hi:y.ravel()[a],y.ravel()[b]=va,vb
        diag.update(message_map='balanced key-permuted assignment, no payload or success map',uncovered_message_positions=int(self.information_bits-len(set(bids.tolist()))))
        return y*self.quantum,side,diag
    def detect(self,x,key,side,original=None):
        q=self._packed(x).ravel();pairs=np.array(side['pairs'],int).reshape(-1,2);pos=np.array(side['bit_positions'],int)
        mod=legacy('watermark.literature_v11');n=len(pairs);votes=np.zeros((self.information_bits,2),int)
        masks=mod.rng(key,'WATERMILL/payload-mask').integers(0,2,n);bids=self.mapping(key,n)
        if n:
            a=(q[pairs[:,0]]>>pos)&1;b=(q[pairs[:,1]]>>pos)&1;valid=a!=b
            np.add.at(votes,(bids[valid],(a^masks)[valid]),1)
        return dict(bits=mod.votes_to_bits(votes),valid=True)

class Controlled(CoverageMethod):
    def __init__(self,name,p,dataset,payload_bytes):
        super().__init__(name,p,dataset,payload_bytes)
        self.capability=dict(self.capability,identity=self.capability['identity']+'-registered-control-v2')
        if name=='Sion':
            self.sion['search_iterations']=p.get('search_iterations',16)
    def embed(self,x,key,payload):
        if self.name=='Sion':return super().embed(x,key,payload)
        q=self._packed(x);i,j=self.ij.T;v=q[i,j].astype(float);limits=np.array(self.bounds)[j];b=self.p['budget_ticks']
        lower,upper=np.maximum(-b,limits[:,0]-v),np.minimum(b,limits[:,1]-v)
        center,scale=(float(np.median(v)),max(float(v.std()),1.)) if self.p.get('normalize') else (0.,1.)
        profile=dict(mesh_initial=1.,mesh_cap=1.,mesh_expand=2.,mesh_contract=.5,mesh_tolerance=.01,
                     improvement_tolerance=1e-12,alpha_f=1.,max_sweeps=self.p.get('max_sweeps',2))
        out,side,diag=legacy('shehab_v083.method').embed(self.pk,(v-center)/scale,np.unpackbits(np.frombuffer(payload,np.uint8)),
                           key,lower/scale,upper/scale,profile,m=128,minimum=10)
        y=q.astype(float);y[i,j]=out*scale+center
        diag.update(normalized=self.p.get('normalize',False),normalization_center=center,normalization_scale=scale,
                    max_sweeps=profile['max_sweeps'],selected_values=len(v))
        return y*self.quantum,side,diag

def stable_fit(x):
    z=np.zeros_like(x,dtype=float);params=[]
    for j in range(x.shape[1]):
        v=x[:,j];center=float(np.mean(v));scale=float(np.std(v))
        if not np.isfinite(scale) or scale==0:params.append((1.,0.,1.,center,1.));continue
        a,lam=yeojohnson((v-center)/scale);mu,sd=float(a.mean()),float(a.std())
        if not sd>0 or not np.isfinite(a).all():raise ValueError('Stable affine-preconditioned power fit failed')
        z[:,j]=(a-mu)/sd;params.append((lam,mu,sd,center,scale))
    return z,params

class StableTAB(Method):
    def __init__(self,p,dataset,payload_bytes):
        super().__init__('TAB-DRW',dict(fraction=.1,attenuation=.1),dataset,payload_bytes)
        self.capability=dict(self.capability,identity='TAB-DRW-affine-preconditioned-power-fit-v2')
        self.cache={}
    def embed(self,x,key,payload):
        mod=legacy('watermark.literature_v9');y=x.copy();blocks=[]
        for start,stop in self._blocks():
            z,par=stable_fit(x[:,start:stop]);k=hashlib.sha256(key+str(start).encode()).digest()
            pattern=mod.spectral_pattern(z,k);f=np.fft.fft(z,axis=1);m=pattern.shape[1];v=f[:,1:m+1].imag
            ranks=np.argsort(np.argsort(abs(v),axis=1),axis=1);scores=ranks/max(m-1,1)
            change=((v>0)!=pattern.astype(bool))&(v!=0)&(scores<.1)
            f[:,1:m+1]=f[:,1:m+1].real+1j*np.where(change,-.1*v,v)
            for j in range(1,m+1):f[:,-j]=np.conjugate(f[:,j])
            inner=mod.power_inverse(np.fft.ifft(f,axis=1).real,[p[:3] for p in par])
            y[:,start:stop]=inner*np.array([p[4] for p in par])+np.array([p[3] for p in par])
            blocks.append(dict(start=start,stop=stop,modified_coefficients=int(change.sum())))
        return y,{},dict(blocks=blocks,precondition='per-column affine centering/scaling before Yeo-Johnson')
    def detect(self,x,key,side,original=None):
        mod=legacy('watermark.literature_v9');digest=hashlib.sha256(x.tobytes()).hexdigest()
        if digest not in self.cache:self.cache[digest]=[(a,stable_fit(x[:,a:b])[0]) for a,b in self._blocks()]
        hits=total=0
        for start,z in self.cache[digest]:
            p=mod.spectral_pattern(z,hashlib.sha256(key+str(start).encode()).digest());v=np.fft.fft(z,axis=1).imag[:,1:p.shape[1]+1]
            hits+=int(((v!=0)&((v>0)==p)).sum());total+=v.size
        return dict(score=hits/total,samples=total,valid=total>0)
