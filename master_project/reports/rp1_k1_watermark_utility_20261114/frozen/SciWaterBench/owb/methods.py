"""Locked reference watermarks and adapters; no detector receives truth payload."""
import numpy as np
from .keys import hash_records,hash_order,uniforms
from .payload import frame,result
from .common import ROOT
from watermark.carrier import carrier_vector,pair_sign
from watermark.data import temporal_blocks,week_pairs
from watermark.detect import detect_file
from srpwm.core import (area_weight_vector,build_spatial_basis,build_temporal_basis,
                        generate_raw_carrier,project_carrier)

def dct(t):
    return np.sqrt(2/t)*np.cos(np.pi*(np.arange(t)[:,None]+.5)*np.arange(1,16)[None,:]/t)

def quantize(c,b,q,d): return d+q*(2*np.rint(((c-d)/q-b)/2)+b)

def lattice_scores(c,q,d):
    a=quantize(c,0,q,d); b=quantize(c,1,q,d)
    return ((c-a)**2-(c-b)**2)/q**2

class WatermarkMethod:
    def embed(self,data,payload,key,config): raise NotImplementedError
    def detect(self,candidate,key,config): raise NotImplementedError

class ScalarMethod(WatermarkMethod):
    def __init__(self,name): self.name=name;self.detection_class='blind';self._maps=None
    def prepare(self,n,key):
        dom=('OWB-'+self.name+'-v1').encode()
        order=hash_order(hash_records(key,dom+b'/perm/',n))
        bits=np.empty(n,dtype=np.uint8)
        groups=np.array_split(order,240)
        for j,g in enumerate(groups): bits[g]=j
        del order
        aux=np.empty(n,dtype=np.float64 if self.name=='QIM' else np.int8)
        if self.name=='QIM':
            # No group dependence: exact independent scalar HMAC dither.
            aux[:]=uniforms(hash_records(key,dom+b'/dither/',n))
        else:
            records=hash_records(key,dom+b'/pn/',n)
            for g in groups:
                local=hash_order(records[g]); locations=g[local]
                aux[locations]=np.where(np.arange(len(g))%2==0,-1,1)
                if len(g)%2: aux[locations[-1]]=1 if records[locations[-1],-1]&1 else -1
        self._maps=(bits,aux)
        return self
    def embed(self,data,payload,key,config):
        if self._maps is None:self.prepare(data.size,key)
        bit,aux=self._maps; coded=frame(payload)[1];x=data.ravel();a=config['strength']
        if self.name=='SS': y=x+a*(2*coded[bit].astype(np.int8)-1)*aux
        else: y=quantize(x,coded[bit],a,2*a*aux)
        return y.reshape(data.shape)
    def detect(self,candidate,key,config):
        self.prepare(candidate.size,key)
        bits,aux=self._maps;x=candidate.ravel();counts=np.bincount(bits,minlength=240)
        if self.name=='SS':
            means=np.bincount(bits,weights=x,minlength=240)/counts
            centered=x-means[bits]
            num=np.bincount(bits,weights=centered*aux,minlength=240)
            energy=np.bincount(bits,weights=centered**2,minlength=240)
            scores=np.divide(num,np.sqrt(energy*counts),out=np.zeros(240),where=energy>0)
            answer=result(scores);answer['erasure_bits']=np.flatnonzero(energy<=0).tolist()
            if np.any(energy<=0):answer['accept']=False
        else:
            q=config['strength'];s=lattice_scores(x,q,2*q*aux)
            scores=np.bincount(bits,weights=s,minlength=240)/counts;answer=result(scores)
        return answer

class PODRef(WatermarkMethod):
    name='POD-REF';detection_class='semi-blind'
    def embed(self,data,payload,key,config):
        u=config['basis'];h=dct(data.shape[1]);c=u.T@data@h
        perm=hash_order(hash_records(key,b'OWB-PODREF-v1/perm/',240))
        q=config['strength'];d=2*q*uniforms(hash_records(key,b'OWB-PODREF-v1/dither/',240))
        bits=np.empty(240);bits[perm]=frame(payload)[1]
        cp=quantize(c.ravel(),bits,q,d).reshape(16,15)
        return data+u@(cp-c)@h.T
    def detect(self,candidate,key,config):
        u=np.load(config['basis_path']);h=dct(candidate.shape[1]);c=u.T@candidate@h
        perm=hash_order(hash_records(key,b'OWB-PODREF-v1/perm/',240))
        q=config['strength'];d=2*q*uniforms(hash_records(key,b'OWB-PODREF-v1/dither/',240))
        return result(lattice_scores(c.ravel(),q,d)[perm])

class Legacy(WatermarkMethod):
    detection_class='blind'
    def __init__(self,name):self.name=name;self.raw=None;self.sigma=None
    def prepare(self,data,key,payload,config):
        # Embedding uses unchanged frozen carrier / projection primitives.
        if self.name=='V1':
            self.sigma=np.std(data,axis=1,ddof=1)
            self.raw=generate_raw_carrier(key,*data.shape,int.from_bytes(payload,'big'),240,52,26)
        else:
            u=config['basis'];x=data-data.mean(axis=1)[:,None]
            v=(x.T@u)/config['singular'][:u.shape[1]][None,:]
            area=area_weight_vector(config['indices'],config['lat'],config['nlon'])
            qs=build_spatial_basis(u,area);_,qt=build_temporal_basis(v)
            g=generate_raw_carrier(key,*data.shape,int.from_bytes(payload,'big'),240,52,26)
            self.raw,_=project_carrier(g,qt,qs)
        return self
    def embed(self,data,payload,key,config):
        if self.raw is None:self.prepare(data,key,payload,config)
        strength=config['strength']
        if self.name=='V1':
            alpha=np.minimum(strength*self.sigma,config['cap']).astype(np.float32)
            delta=alpha[:,None]*self.raw.astype(np.float32)
            # Preserve original float32 antithetic arithmetic, including rounding.
            y=data.astype(np.float32).copy(); y[:,0::2]+=delta; y[:,1::2]-=delta
            return y.astype(np.float64)
        delta=self.raw*(strength/np.sqrt(np.mean(self.raw**2)))
        return data+delta
    def detect(self,candidate,key,config):
        # candidate is the exchange NetCDF path, not Original data.
        idx=np.load(config['indices_path'])
        d=detect_file(candidate,key,idx,expected_dataset_id=0,coded_bits=240,block_weeks=52,partial_min=26)
        return result(d['per_bit_score'])

def method(name):
    if name in ('SS','QIM'):return ScalarMethod(name)
    if name=='POD-REF':return PODRef()
    if name in ('V1','SRP-WM'):return Legacy(name)
    raise ValueError(name)
