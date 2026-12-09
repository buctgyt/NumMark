"""Scientific diagnostics with explicit temporal and data-product adaptations."""
import numpy as np


def sustained_dmi(values, threshold=.4, minimum_weeks=8):
    """Retrospective full-run labels and causal confirmation, no gap bridging.

    BOM magnitude/duration-inspired OISST adaptation, not a business declaration.
    Equality is included on both sides as an explicitly symmetric convention.
    """
    v=np.asarray(values);state=np.where(v>=threshold,1,np.where(v<=-threshold,-1,0))
    labels=np.zeros(len(v),int);confirmed=labels.copy();events=[];i=0
    while i<len(v):
        j=i+1
        while j<len(v) and state[j]==state[i]:j+=1
        if state[i] and j-i>=minimum_weeks:
            labels[i:j]=state[i];confirmed[i+minimum_weeks-1:j]=state[i]
            events.append(dict(start=i,end=j-1,duration=j-i,sign=int(state[i]),confirmed_at=i+minimum_weeks-1,
                left_censored=i==0,right_censored=j==len(v)))
        i=j
    return labels,confirmed,events


def temporal_diagnostics(values):
    v=np.asarray(values,float);v=v-v.mean();n=len(v)
    out={}
    for lag in [1,4,8]:
        out[f'lag_{lag}']=float(np.corrcoef(v[:-lag],v[lag:])[0,1]) if v.std()>0 else None
    power=abs(np.fft.rfft(v))**2;freq=np.fft.rfftfreq(n);total=power[1:].sum()
    for name,sel in [('2_to_8_weeks',freq>=1/8),('8_to_52_weeks',(freq>=1/52)&(freq<1/8)),('over_52_weeks',(freq>0)&(freq<1/52))]:
        out[name]=float(power[sel].sum()/total) if total else None
    return out
