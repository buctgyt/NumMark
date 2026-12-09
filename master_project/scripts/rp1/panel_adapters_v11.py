"""Four source-derived methods on the immutable v9 saved-host interface."""
from pathlib import Path
import os
import numpy as np
import panel_adapters_v9 as legacy
from watermark import literature_v11 as classical
from watermark import energy_frequency_v11 as energy

ROOT=legacy.ROOT
PRESENCE=legacy.PRESENCE


def model_path(c):
    branch='daily' if c['resolution']==.25 else 'weekly'
    return ROOT/'results/rp1_expanded_panel_v11/training'/branch/'checkpoint.pt'


def embed(x,key,payload,p,c,scale):
    bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:p['information_bits']]
    if p['method']=='DatasetDWT-aligned-real-OISST-adapted':return classical.dwt_embed(x,key,bits,p)
    if p['method']=='WATERMILL-pairing-OISST-adapted':return classical.watermill_embed(x,key,bits,p,c,scale)
    if p['method']=='Sion-statistical-OISST-adapted':return classical.sion_embed(x,key,bits,p,scale)
    if p['method']=='Energy-frequency-NN-OISST-adapted':return energy.embed(x,key,bits,p,model_path(c),os.environ.get('RP1_WM_DEVICE','cuda:0'))
    return legacy.embed(x,key,payload,p,c,scale)


class Detector:
    def __init__(self,p,c,scale,side,aux,original=None):
        if original is not None:raise ValueError('New four methods do not permit Original at detection')
        self.p,self.c,self.scale,self.side,self.aux=p,c,scale,side,aux

    def decode(self,x,key,label='candidate',wrong_reference=False):
        p=self.p
        if p['method']=='DatasetDWT-aligned-real-OISST-adapted':return classical.dwt_decode(x,key,p)
        if p['method']=='WATERMILL-pairing-OISST-adapted':return classical.watermill_decode(x,key,p,self.aux,self.scale)
        if p['method']=='Sion-statistical-OISST-adapted':return classical.sion_decode(x,key,p)
        if p['method']=='Energy-frequency-NN-OISST-adapted':return energy.decode(x,key,p,model_path(self.c),os.environ.get('RP1_WM_DEVICE','cuda:0'))
        raise ValueError(p['method'])


def restoration(*args,**kwargs):
    return None
