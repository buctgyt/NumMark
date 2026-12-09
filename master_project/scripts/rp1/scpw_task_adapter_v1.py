"""Disjoint real-time pairs, fixed normalization, native SCPW with exact parallel GA."""
from pathlib import Path
import ctypes as ct,hashlib,time
import numpy as np
from k1_scpw_adapter_v8 import native,Objective,ptr,embed as native_embed,extract as native_extract
from src.watermark.benchmark.paper_ga_v1 import minimize
LIB=ct.CDLL(str(Path(__file__).with_name('scpw_fast_tasks_v1.so')))
from k1_scpw_adapter_v8 import LIB as SERIAL
LIB.scpw_fitness.argtypes=SERIAL.scpw_fitness.argtypes;LIB.scpw_fitness.restype=ct.c_double
LIB.omp_set_num_threads.argtypes=[ct.c_int]
def pair_indices(shape,valid,eligible,offsets):
 """Every pair stays inside one entity, at consecutive absolute times; no overlap."""
 ix=[];iy=[];ids=[];nt=shape[1]
 for entity in range(shape[0]):
  for j in range(nt-1):
   # Absolute even time is Y; following odd time is the sole mutable X.
   if (int(offsets[entity])+j)%2==0 and valid[entity,j] and valid[entity,j+1] and eligible[entity,j+1]:
    iy.append(entity*nt+j);ix.append(entity*nt+j+1);ids.append(entity*1000000+int(offsets[entity])+j+1)
 return np.asarray(ix,np.int64),np.asarray(iy,np.int64),np.asarray(ids,np.int64)
def working(x,sd,ix,iy,offset,places):
 if np.any(sd<=0):raise ValueError('Nonpositive registered training/climate SD')
 scale=sd[ix//x.shape[1]];yscale=sd[iy//x.shape[1]]
 xx=np.round((x.ravel()[ix]+offset)/scale,places);yy=(x.ravel()[iy]+offset)/yscale
 if np.any(xx<0):raise ValueError('Registered nonnegative representation not satisfied')
 return xx,yy,scale
def config(p):return native.Config(bits_per_group=3,selection_divisor=1,sigma_r=p['alpha']/6,decimal_places=p['decimal_places'],population=80,generations=200,seed=20261114,sampling_limit=10000,binary_mode='digits_only')
def optimize(x,ids,message,cfg,key,threads=16,progress=None):
 LIB.omp_set_num_threads(threads);obj=Objective(x,ids,message,cfg);rng=np.random.default_rng(cfg.seed)
 initial=rng.integers(0,2,(cfg.population,256),dtype=np.uint8);initial[0]=np.unpackbits(np.frombuffer(key,np.uint8))
 start=time.monotonic();calls=0
 def score(row):
  nonlocal calls
  k=np.frombuffer(np.packbits(row).tobytes(),np.uint8)
  value=LIB.scpw_fitness(obj.n,ptr(obj.binary),ptr(obj.lens),obj.width,ptr(obj.tokens),ptr(obj.tlens),obj.tw,ptr(k),ptr(obj.message),len(message),cfg.bits_per_group,cfg.selection_divisor)
  calls+=1
  if progress and (calls==1 or calls%50==0):progress(dict(unique_fitness_calls=calls,elapsed_seconds=time.monotonic()-start,rows=len(x),threads=threads,seconds_per_call=(time.monotonic()-start)/calls))
  return -value
 def mutate(row):row^=(rng.random(len(row))<1/len(row)).astype(np.uint8);return row
 best,diag=minimize(initial,score,rng,cfg.generations,mutate)
 return np.packbits(best).tobytes(),diag
def encode(x,sd,valid,eligible,offsets,p,root_key,payload,ga_saved=None,progress=None):
 ix,iy,ids=pair_indices(x.shape,valid,eligible,offsets)
 if not len(ix):raise ValueError('No disjoint true-observation pairs')
 xx,yy,scale=working(x,sd,ix,iy,p['offset'],p['decimal_places']);cf=config(p)
 coeff=native.coefficients(xx,yy,cf.sigma_r);bits=np.unpackbits(np.frombuffer(payload,np.uint8))
 key,ga=optimize(xx,ids,bits,cf,root_key,p['ga_threads'],progress)
 if ga_saved:ga_saved(dict(key_hex=key.hex(),diagnostic=ga,coefficient_check=coeff,rows=len(ix)))
 marked,side,diag=native_embed(xx,yy,ids,bits,cf,key)
 conv=x.copy();conv.ravel()[ix]=xx*scale-p['offset']
 out=x.copy();out.ravel()[ix]=marked*scale-p['offset']
 side=dict(native=side,parameters=p,shape=list(x.shape),pair_count=len(ix),public_pair_digest=hashlib.sha256(np.stack([ix,iy,ids]).tobytes()).hexdigest())
 diag.update(pair_count=len(ix),reference_Y_unchanged=bool(np.array_equal(out.ravel()[iy],x.ravel()[iy])),normalization='per-entity fixed original-training/climate SD',offset=p['offset'],ga=ga)
 return out,conv,side,diag,ix
def extract(saved,sd,valid,eligible,offsets,side):
 ix,iy,ids=pair_indices(saved.shape,valid,eligible,offsets)
 assert side['public_pair_digest']==hashlib.sha256(np.stack([ix,iy,ids]).tobytes()).hexdigest()
 xx,_,_=working(saved,sd,ix,iy,side['parameters']['offset'],side['parameters']['decimal_places'])
 return native_extract(xx,ids,side['native'])
