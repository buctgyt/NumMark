"""Six adapted/developed methods, explicit task-informed and fixed-message access."""
import os
import numpy as np
import panel_adapters_v9 as legacy
import run_core_evaluation_v1 as core
from watermark import literature_v12 as classical
from watermark import neural_v12 as neural

ROOT=legacy.ROOT
OUT=ROOT/'results/rp1_expanded_panel_v12'
PRESENCE=legacy.PRESENCE
PHYSICS='Physics-aware-fixed-message-OISST-adapted'
NSHGW='NSHGW-OISST-adapted'
ONTOLOGY='Ontology-CHQIM-OISST-adapted'
MEDICAL='Medical-CP-preserving-OISST-adapted'
SION='Sion-statistical-OISST-adapted'
ENERGY='Energy-frequency-NN-OISST-adapted'


def branch(c):return 'daily' if c['resolution']==.25 else 'weekly'


def effective(p,c):
    return dict(p,**p['product_parameters'][branch(c)]) if 'product_parameters' in p else p


def model_path(p,c):
    tag=p.get('model_tags',{}).get(branch(c),'physics') if p['method']==PHYSICS else f'energy_b{int(round(p["bound_C"]*100))}'
    return OUT/'training'/tag/branch(c)/'checkpoint.pt'


def groups(c,key,nbits):
    return legacy.accelerated.groups(legacy.primary_keys(c),key,nbits)


_REFERENCES={}


def references(c,nt):
    token=(branch(c),int(c['time_ids'][0]),nt)
    if token not in _REFERENCES:
        if branch(c)=='daily':
            dates=np.datetime64('1982-01-01')+c['time_ids'].astype('timedelta64[D]')
            _,_,doy=core.science.calendar(dates)
            cl=np.load(core.REF/'mhw_climatology.npz');mmm=np.load(core.REF/'dhw_climatology.npz')['mmm']
            refs=[(cl['threshold'][doy].T/.01,False),(np.broadcast_to((mmm[:,None]+1)/.01,(len(mmm),nt)),True)]
            names=['strict daily SST>fixed p90 threshold','SST>=fixed MMM+1C HotSpot inclusion']
        else:
            rep=np.load(core.POD/'representation.npz');ref=np.load(core.POD/'evaluation_reference.npz')
            refs=[(rep['climatology_C'][ref['iso_weeks'][-nt:]-1].T/.01,False)]
            names=['weekly SST>fixed training seasonal climatology; not a daily MHW definition']
        _REFERENCES[token]=(refs,names)
    return _REFERENCES[token]


def medical_audit(x,y,key,p,c,fit):
    rr,tt,_,_=classical.medical_maps(x.shape,key,p)
    if not len(rr):return dict(rows=0)
    xx=x[rr[:,None],tt[:,None]+np.arange(30)]
    yy=y[rr[:,None],tt[:,None]+np.arange(30)]
    if branch(c)=='daily':
        refs,names=references(c,x.shape[1]);threshold=refs[0][0][rr,tt+29]*.01
    else:
        threshold=np.load(core.LSTM/'original/train_mean.npy',mmap_mode='r')[rr]
    labels=(xx[:,-1]>threshold).astype(int)
    edges=[np.array(a) for a in fit['edges']]
    before=classical.classification_potential(xx,labels,edges)
    after=classical.classification_potential(yy,labels,edges)
    return dict(rows=len(rr),CP_before=before.tolist(),CP_after=after.tolist(),CP_max_difference_pp=float(abs(before-after).max()),
        labels='Original last-step state; daily p90 or weekly training-mean sign, as at CP fit; audit only, not used to adapt beta or select a candidate')


def embed(x,key,payload,p,c,scale):
    p=effective(p,c);method=p['method']
    bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:p['information_bits']]
    q=np.rint(x/scale).astype(np.int64)
    if method==NSHGW:
        z,side,diag=classical.nshgw_embed(q,groups(c,key,len(bits)),bits)
        return z*scale,side,{},diag
    if method==ONTOLOGY:
        refs,names=references(c,x.shape[1]);lo,hi=classical.relation_bounds(q,refs,int(round(p['bound_C']/scale)))
        z,side,diag=classical.ontology_embed(q,groups(c,key,len(bits)),bits,lo,hi,p)
        diag.update(relation_definitions=names,relation_state_changes=[int(np.count_nonzero((q>=th if inc else q>th)!=(z>=th if inc else z>th))) for th,inc in refs],
            access='Original scientific point states and fixed climate reference available at embedding; detector needs only global circular mean')
        return z*scale,side,{},diag
    if method==MEDICAL:
        fit=core.read(OUT/'development/medical_cp'/branch(c)/'fit.json')
        y,side,aux,diag=classical.medical_embed(x,key,bits,p,fit,scale)
        diag['scientific_label_audit']=medical_audit(x,y,key,p,c,fit)
        return y,side,aux,diag
    if method==SION:return classical.sion_developed_embed(x,key,bits,p,scale)
    if method in (PHYSICS,ENERGY):return neural.embed(x,key,bits,p,c,model_path(p,c),os.environ.get('RP1_WM_DEVICE','cuda:0'))
    raise ValueError(method)


class Detector:
    def __init__(self,p,c,scale,side,aux,original=None):
        if original is not None:raise ValueError('Original array not accepted; Medical eta/beta side info is nevertheless Original-equivalent')
        self.p=effective(p,c);self.c=c;self.scale=scale;self.side=side;self.aux=aux;self.group_cache={}
    def decode(self,x,key,**kwargs):
        p,c=self.p,self.c;method=p['method']
        if method in (NSHGW,ONTOLOGY):
            if key not in self.group_cache:self.group_cache[key]=groups(c,key,p['information_bits'])
            g=self.group_cache[key];q=np.rint(x/self.scale).astype(np.int64)
            if method==NSHGW:return classical.nshgw_decode(q,g,self.side,p['information_bits'])
            return classical.ontology_decode(q,g,self.side,p['information_bits'])
        if method==MEDICAL:return classical.medical_decode(x,key,p,self.side,self.aux)
        if method==SION:return classical.sion_developed_decode(x,key,p)
        if method in (PHYSICS,ENERGY):return neural.decode(x,key,p,c,self.side,model_path(p,c),os.environ.get('RP1_WM_DEVICE','cuda:0'))
        raise ValueError(method)


def restoration(x,key,p,c,scale,side,aux):
    p=effective(p,c)
    if p['method']==NSHGW:
        return classical.nshgw_decode(np.rint(x/scale).astype(np.int64),groups(c,key,p['information_bits']),side,p['information_bits'],restore=True)
    if p['method']==MEDICAL:return classical.medical_decode(x,key,p,side,aux,restore=True,scale=scale)
    return None
