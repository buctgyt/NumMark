"""Precision-correct RCV and configurable Shehab recovery foundations.

Versioned adapters; frozen baseline implementations remain unchanged. These
adapters do not receive labels and do not clip a finished watermark. Distortion
is measured after export. No claim of exact author-code reproduction is made.
"""
import hashlib
import numpy as np
from .common import legacy
from .coverage4_methods import Method as TemporalMethod


class ContinuousRCV(TemporalMethod):
    """Same regression/orthogonal compensation and decoder, floating coordinates."""
    def __init__(self, existing):
        while hasattr(existing, 'method') and not isinstance(existing.method,str):
            existing=existing.method
        if existing.name!='RCV':raise ValueError('Only RCV supports this precision adapter')
        self.__dict__.update(existing.__dict__)
        self.p=dict(quantum=self.q,window_length=existing.p['window_length'],information_bits=64,
                    proposal_attempts=64,precision='continuous-float; no integer projection',
                    distortion_bound='none imposed on RCV proposal; actual saved distortion reported',
                    blocks=[label for label,_ in self.blocks])
        self.capability=dict(existing.capability,identity='RCV-continuous-numeric-recovery-v1',
                             change='integer-only wrapper replaced; generation and decoding statistics unchanged')

    def _packed(self,x):
        q=np.asarray(x,dtype=np.float64)/self.q
        if not np.isfinite(q).all():raise ValueError('Finite continuous RCV coordinates required')
        return q


class ConfigurableShehab:
    """Paper PS sigmoid objective and native hard-tail decoder, explicit parameters.

Normalization is an explicit numeric adaptation. The sigmoid slope is defined
in standardized coordinates. Bounds use training SD and field limits. The
threshold remains the original Gaussian Bayes routine; no expected message is
supplied to detect().
"""
    name='Shehab';information_bits=64
    capability=dict(function='message',original_access=False,secret_key=True,
        identity='Shehab-configurable-continuous-PS-v1',
        source='Watermarking Relational Databases Using Optimization Based Techniques, sections5.1/5.3/6',
        adaptation='SHA256 partitions, cyclic feasible coordinate search, global affine normalization; not author code')

    def __init__(self,ids,training_std,lower,upper,*,column=0,fraction=.5,alpha=8.,partitions=256,max_sweeps=64,max_rows=8192):
        self.column=int(column);self.sd=float(training_std[column]);self.lower=float(lower[column]);self.upper=float(upper[column])
        if not self.sd>0:raise ValueError('Selected field must have nonzero training SD')
        identities=[(hashlib.sha256(str(s).encode()).digest(),i) for i,s in enumerate(ids)]
        identities=sorted(identities)[:max_rows]
        self.indices=np.array([i for _,i in identities],int)
        self.pk=np.array([np.frombuffer(h[:12],dtype='>u4') for h,_ in identities],dtype=np.uint32)
        if len(np.unique(self.pk,axis=0))!=len(self.pk):raise ValueError('Identity collision')
        self.p=dict(field_index=self.column,budget_training_sd_fraction=float(fraction),sigmoid_alpha=float(alpha),
                    partitions=int(partitions),max_sweeps=int(max_sweeps),max_rows=int(max_rows),minimum_partition_size=10,
                    c=.75,message_bits=64,precision='native floating dtype, no extra integer conversion',
                    optimization_coordinates='input-centered and training-SD scaled',threshold='original Gaussian Bayes threshold')

    def embed(self,x,key,payload):
        x=np.asarray(x,float);v=x[self.indices,self.column];center=float(np.median(v));scale=self.sd
        radius=self.p['budget_training_sd_fraction']*scale
        lo=np.maximum(-radius,self.lower-v)/scale;hi=np.minimum(radius,self.upper-v)/scale
        if np.any(lo>0) or np.any(hi<0):raise ValueError('Original input violates field bounds')
        profile=dict(mesh_initial=1.,mesh_cap=1.,mesh_expand=2.,mesh_contract=.5,mesh_tolerance=.001,
                     improvement_tolerance=1e-12,alpha_f=self.p['sigmoid_alpha'],max_sweeps=self.p['max_sweeps'])
        mod=legacy('shehab_v083.method')
        out,side,diag=mod.embed(self.pk,(v-center)/scale,np.unpackbits(np.frombuffer(payload,np.uint8)),
                              key,lo,hi,profile,m=self.p['partitions'],c=self.p['c'],minimum=10)
        y=x.copy();y[self.indices,self.column]=out*scale+center
        return y,side,dict(diag,center=center,scale=scale,selected_rows=len(v),actual_parameters=self.p)

    def detect(self,x,key,side,original=None):
        r=legacy('shehab_v083.method').detect(self.pk,np.asarray(x)[self.indices,self.column],key,side)
        return dict(bits=[-1 if b is None else b for b in r['bits']],valid=True,
                    partition_statistics=r['partition_statistics'],votes=r['votes'])
