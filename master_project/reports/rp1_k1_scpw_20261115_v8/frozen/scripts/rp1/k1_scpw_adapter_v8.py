"""SCPW K1 profile: native equations and declared exact fitness acceleration.

Original paper-core files are frozen. This adapter specifies precision, root-key
initialization, per-record Gaussian streams and safe sampling termination.
"""
import ctypes as ct
from dataclasses import asdict
import hashlib
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.watermark.benchmark import scpw_paper_v1 as native
from src.watermark.benchmark.paper_ga_v1 import minimize
METHOD='SCPW-k1-v8'
LIB=ct.CDLL(str(Path(__file__).with_name('scpw_fast_v8.so')))
P=ct.c_void_p
LIB.scpw_fitness.argtypes=[ct.c_int,P,P,ct.c_int,P,P,ct.c_int,P,P,ct.c_int,ct.c_int,ct.c_int]
LIB.scpw_fitness.restype=ct.c_double
LIB.scpw_matches.argtypes=[P,ct.c_int,P,P,ct.c_int,P]


def ptr(a):return a.ctypes.data_as(P)


class Objective:
    def __init__(self,x,ids,message,cfg):
        self.cfg=cfg;self.message=np.asarray(message,np.uint8);self.n=len(x)
        strings=[native.binary_string(v,'digits_only').encode() for v in x]
        self.lens=np.array([len(v) for v in strings],np.int32);self.width=int(max(self.lens))
        self.binary=np.zeros((len(x),self.width),np.uint8)
        for i,v in enumerate(strings):self.binary[i,:len(v)]=np.frombuffer(v,np.uint8)
        tokens=[native._pk_token(int(pk),j+1) for pk in ids for j in range(cfg.bits_per_group)]
        self.tw=max(map(len,tokens));self.tlens=np.array(list(map(len,tokens)),np.int32)
        self.tokens=np.zeros((len(tokens),self.tw),np.uint8)
        for i,v in enumerate(tokens):self.tokens[i,:len(v)]=np.frombuffer(v,np.uint8)
    def score(self,key):
        key=np.frombuffer(key,np.uint8)
        if len(key)!=32:raise ValueError('256-bit SCPW key required')
        return LIB.scpw_fitness(self.n,ptr(self.binary),ptr(self.lens),self.width,
            ptr(self.tokens),ptr(self.tlens),self.tw,ptr(key),ptr(self.message),len(self.message),
            self.cfg.bits_per_group,self.cfg.selection_divisor)


def optimize(x,ids,message,cfg,root_key):
    objective=Objective(x,ids,message,cfg);rng=np.random.default_rng(cfg.seed)
    initial=rng.integers(0,2,(cfg.population,256),dtype=np.uint8)
    initial[0]=np.unpackbits(np.frombuffer(root_key,np.uint8))
    def mutate(child):
        child^=(rng.random(len(child))<1/len(child)).astype(np.uint8);return child
    best,diag=minimize(initial,lambda row:-objective.score(np.packbits(row).tobytes()),rng,cfg.generations,mutate)
    return np.packbits(best).tobytes(),diag


def matches(values,hashes,target):
    values=np.ascontiguousarray(values,np.float64);target=np.ascontiguousarray(target,np.uint8)
    hashes=np.ascontiguousarray(hashes,np.uint8);out=np.empty(len(values),np.uint8)
    LIB.scpw_matches(ptr(values),len(values),ptr(hashes),ptr(target),len(target),ptr(out))
    return out.astype(bool)


def embed(x,y,ids,message,cfg,key):
    x,y,ids=native._inputs(x,y,ids);message=native._message(message)
    if not np.array_equal(x,np.round(x,cfg.decimal_places)):raise ValueError('registered precision mismatch')
    c=native.coefficients(x,y,cfg.sigma_r);groups=native.grouping(ids,key,len(message),cfg)
    out=x.copy();failed=[];counts={};good=0;drawn=0
    for i in np.argsort(ids):
        g=groups[i]
        if g<0:continue
        target=message[g*cfg.bits_per_group:(g+1)*cfg.bits_per_group]
        hashes=np.frombuffer(b''.join(hashlib.sha256(key+native._pk_token(ids[i],j+1)).digest() for j in range(len(target))),np.uint8)
        if matches([x[i]],hashes,target)[0]:good+=1;continue
        # One deterministic stream per stable PK, shared seed across strengths.
        rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,int(ids[i]),1]))
        used=0;accepted=False
        while used<cfg.sampling_limit:
            n=min(64,cfg.sampling_limit-used);normal=rng.normal(size=n);drawn+=n
            noise=c['kx']*x[i]+c['ky']*y[i]+c['k1']*normal+c['k2']
            candidates=np.round(x[i]+noise,cfg.decimal_places)
            # Do not clip/filter by field or budget bounds; check the saved proposal.
            hit=np.flatnonzero(matches(candidates,hashes,target))
            if len(hit):
                j=int(hit[0]);out[i]=candidates[j];used+=j+1;accepted=True;break
            used+=n
        counts[str(ids[i])]=used
        if not accepted:failed.append(ids[i])
    side=dict(config=asdict(cfg),message_length=len(message),key_hex=key.hex())
    diag=dict(coefficients=c,failed_primary_keys=failed,complete=not failed,
        selected_tuples=int(np.sum(groups>=0)),unchanged_good=good,proposal_counts=counts,
        normal_draws_including_unused_batch_tail=drawn,changed_tuples=int(np.sum(out!=x)),
        extra_ecc_crc=False,original_information_bits=len(message))
    return out,side,diag


def extract(x,ids,side):return native.extract(x,ids,side)
