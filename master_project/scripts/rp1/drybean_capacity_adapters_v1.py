"""Dry Bean S1 capacity adapters. Preserve historical 64-bit mechanisms."""
import htru2_capacity_adapters_v1 as base
from k1_message_extensions_v1 import ticks
from atbam_capacity_v1 import ATBaMCapacity

def embed(method,x,ids,columns,key,payload,q,sd,alpha):
 if method=='QIM-grouped64-v2':return base.qim_embed(x,ids,columns,key,payload,q,'dry_bean/S1')
 if method=='ATBaM-lattice64-v1':
  obj=ATBaMCapacity(ids,len(payload)*8);y,side,diag=obj.embed(ticks(x,q),key,payload);return y*q,side,diag
 if method=='Farfoura-rowwise64-k1-completion-v1':method='Farfoura-rowwise64-v2'
 return base.embed(method,x,ids,columns,key,payload,q,sd,alpha)

def extract(method,x,ids,columns,key,q,sd,alpha,length,side):
 if method=='QIM-grouped64-v2':return base.qim_extract(x,ids,columns,key,q,length,'dry_bean/S1')
 if method=='ATBaM-lattice64-v1':return ATBaMCapacity(ids,length).detect(ticks(x,q),key,side)
 if method=='Farfoura-rowwise64-k1-completion-v1':method='Farfoura-rowwise64-v2'
 return base.extract(method,x,ids,columns,key,q,sd,alpha,length,side)
