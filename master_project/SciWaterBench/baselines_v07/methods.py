"""v0.7 locked mathematical methods; no downstream imports or feedback."""
import ctypes
from pathlib import Path
import numpy as np
from scipy.stats import binom
from owb.payload import frame, crc16_ccitt_false
from owb.keys import hash_order, uniforms

LIB = ctypes.CDLL(str(Path(__file__).with_name('native.so')))
P=ctypes.c_void_p; S=ctypes.c_size_t; U=ctypes.c_uint32; L=ctypes.c_uint64
LIB.ak_records.argtypes=[P,P,P,S,S,U,P,P]
LIB.ak_apply.argtypes=[P,P,P,P,S,L,U,P]
LIB.ak_detect.argtypes=[P,P,P,P,S,S,U,L,U,P]
LIB.dw_records.argtypes=[P,ctypes.c_char_p,S,S,P]

def ak_validate(x,key,cfg):
    if len(key)!=32: raise ValueError('32-byte key required')
    if x.dtype!=np.int16 or x.ndim!=2 or not x.flags.c_contiguous: raise ValueError('C-order signed int16 [point,time] required')
    if not 1<=int(cfg['xi'])<=15 or not 1<=int(cfg['gamma'])<=1000000: raise ValueError('invalid native AK parameters')
    if np.any(x==32767) or x.min() < -500 or x.max()>4000: raise ValueError('fill or illegal packed SST')
    for k in ['lat_index','lon_index']:
        if len(cfg[k])!=len(x): raise ValueError('public coordinate length')
    if cfg.get('time_start',0)<0 or cfg.get('time_start',0)+x.shape[1]>=2**32: raise ValueError('time indices')

def indices(cfg):
    return np.ascontiguousarray(cfg['lat_index'],dtype=np.uint32),np.ascontiguousarray(cfg['lon_index'],dtype=np.uint32)

class AK:
    detection_class='blind'
    def prepare(self,x,key,cfg):
        ak_validate(x,key,cfg);lat,lon=indices(cfg)
        dig=np.empty((x.size,32),np.uint8);mark=np.empty(x.size,np.uint8)
        LIB.ak_records(key,lat.ctypes.data,lon.ctypes.data,*x.shape,cfg.get('time_start',0),dig.ctypes.data,mark.ctypes.data)
        return dig,mark
    def embed(self,data,payload,key,config):
        if payload is not None: raise ValueError('AK has no message payload')
        records=self.prepare(data,key,config)
        return self.embed_prepared(data,records,config)[0]
    def embed_prepared(self,x,records,cfg):
        y=np.empty_like(x);stats=np.zeros(3,np.uint64);dig,mark=records
        LIB.ak_apply(x.ctypes.data,y.ctypes.data,dig.ctypes.data,mark.ctypes.data,x.size,cfg['gamma'],cfg['xi'],stats.ctypes.data)
        if np.any(y==32767) or y.min()<-500 or y.max()>4000: raise ValueError('native embedding illegal; do not skip/repair carriers')
        return y,{'selected':int(stats[0]),'original_matches':int(stats[1]),'changed':int(stats[2])}
    def detect(self,candidate,key,config):
        ak_validate(candidate,key,config);lat,lon=indices(config);stats=np.zeros(2,np.uint64)
        LIB.ak_detect(candidate.ctypes.data,key,lat.ctypes.data,lon.ctypes.data,*candidate.shape,config.get('time_start',0),config['gamma'],config['xi'],stats.ctypes.data)
        n,m=map(int,stats)
        if not n:return {'n':0,'m':0,'score_z':None,'native_accept':False,'native_p':None,'reason':'no carriers'}
        p=float(binom.sf(m-1,n,.5));logp=float(binom.logsf(m-1,n,.5))
        return {'n':n,'m':m,'match_fraction':m/n,'score_z':(m-n/2)/np.sqrt(n/4),
                'native_p':p,'native_log_p':logp if np.isfinite(logp) else None,
                'p_underflow':p==0,'native_alpha':config.get('alpha',.01),'native_accept':bool(p<config.get('alpha',.01)),
                'payload':'N/A','detection_class':'blind'}

def haar(x):
    """Complete four-week blocks, remainder untouched; orthonormal level-2 Haar."""
    if x.ndim!=2 or x.shape[1]<4: raise ValueError('at least four times required')
    g=x.shape[1]//4;b=x[:,:g*4].reshape(len(x),g,4)
    a=(b[:,:,0]+b[:,:,1])/np.sqrt(2);c=(b[:,:,2]+b[:,:,3])/np.sqrt(2)
    return ((a+c)/np.sqrt(2),(a-c)/np.sqrt(2),
            (b[:,:,0]-b[:,:,1])/np.sqrt(2),(b[:,:,2]-b[:,:,3])/np.sqrt(2),x[:,g*4:].copy())

def inverse(parts):
    a,d,e,f,tail=parts
    p=(a+d)/np.sqrt(2);q=(a-d)/np.sqrt(2)
    block=np.stack(((p+e)/np.sqrt(2),(p-e)/np.sqrt(2),(q+f)/np.sqrt(2),(q-f)/np.sqrt(2)),axis=2)
    return np.concatenate((block.reshape(len(a),-1),tail),axis=1)

def dw_hash(key,domain,n):
    if len(key)!=32:raise ValueError('32-byte key required')
    out=np.empty((n,32),np.uint8);LIB.dw_records(key,domain,len(domain),n,out.ctypes.data);return out

def mapping(key,n):
    # Full-digest permutation, ties by public p. Balanced cyclic assignment by rank.
    order=hash_order(dw_hash(key,b'OWB-TDWTQIM-v0.7/perm/',n))
    slot=np.empty(n,np.int16);slot[order]=np.arange(n,dtype=np.int64)%240
    dith=uniforms(dw_hash(key,b'OWB-TDWTQIM-v0.7/dither/',n))
    return slot,dith

def coset(z,d,q,b):return d+q*(2*np.floor((z-d-q*b)/(2*q)+.5)+b)

class TemporalDWT:
    detection_class='blind'
    def prepare(self,x,key):
        parts=haar(x);z=parts[1].T.ravel().copy();slot,u=mapping(key,len(z));return z,slot,u
    def embed(self,data,payload,key,config):
        return self.embed_prepared(data,payload,self.prepare(data,key),config)
    def embed_prepared(self,x,payload,state,cfg):
        q=float(cfg['delta']);
        if not np.isfinite(q) or q<=0:raise ValueError('delta positive finite')
        z,slot,u=state;_,bits=frame(payload);eps=coset(z,2*q*u,q,bits[slot])-z
        e=eps.reshape(x.shape[1]//4,len(x)).T/2
        y=x.copy();g=x.shape[1]//4
        # Algebraic inverse update; unchanged coefficients and tail, less roundoff.
        for j,sign in enumerate([1,1,-1,-1]):y[:,j:4*g:4]+=sign*e
        return y
    def detect(self,candidate,key,config):
        q=float(config['delta'])
        if not np.isfinite(q) or q<=0:raise ValueError('delta positive finite')
        z,slot,u=self.prepare(candidate,key);d=2*q*u
        d0=np.abs(z-coset(z,d,q,0));d1=np.abs(z-coset(z,d,q,1))
        votes=np.sign(d0-d1).astype(np.int8)
        positive=np.bincount(slot,weights=votes==1,minlength=240).astype(np.int64)
        negative=np.bincount(slot,weights=votes==-1,minlength=240).astype(np.int64)
        margin=positive-negative;cb=np.where(margin>0,1,np.where(margin<0,0,-1))
        trip=cb.reshape(80,3);b1=(trip==1).sum(1);b0=(trip==0).sum(1)
        ub=np.where(b1>b0,1,np.where(b0>b1,0,-1));valid=bool(np.all(ub>=0))
        raw=np.packbits(np.maximum(ub,0).astype(np.uint8),bitorder='big').tobytes()
        crc=bool(crc16_ccitt_false(raw[:8])==int.from_bytes(raw[8:],'big')) if valid else None
        return {'coded_bits':cb.tolist(),'decoded_frame_bits':ub.tolist(),'payload_hex':raw[:8].hex() if valid else None,
                'coded_margins':margin.tolist(),'coded_coverage':int(np.sum(positive+negative>0)),
                'crc_pass':crc,'native_accept':valid and crc is True,'score':float(np.mean(np.abs(margin)/(positive+negative+1e-300))),
                'score_name':'mean_absolute_vote_margin','detection_class':'blind','ownership_calibrated':False}

def matched_noise(x,seed):
    """N(0,1) truncated at +/-6, empirical RMS normalization, no demeaning/clipping."""
    rng=np.random.Generator(np.random.PCG64(seed));z=np.empty(x.size,np.float64);at=0;draws=0
    while at<len(z):
        # Fixed sequential stream; discarded final extra draws have no semantic effect.
        a=rng.standard_normal(min(1<<20,len(z)-at));draws+=len(a);a=a[np.abs(a)<=6]
        n=min(len(a),len(z)-at);z[at:at+n]=a[:n];at+=n
    rms=np.sqrt(np.mean(z*z))
    if rms==0:raise ValueError('zero draw RMS')
    scale=.001/rms;z*=scale
    if np.max(np.abs(z))>.01:raise ValueError('infeasible draw; no reseeding')
    return x+z.reshape(x.shape[1],x.shape[0]).T,{'seed_descriptor':str(seed),'sigma_eff':float(scale),'raw_RMS':float(rms),
                                  'draws':draws,'sample_mean':float(z.mean()),'scheme':'TruncNormal6-RMS; no demeaning'}
