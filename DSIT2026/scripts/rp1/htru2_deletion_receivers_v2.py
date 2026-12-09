"""Compact survivor receivers for four frozen K1 numerical adaptations.

Preserve original carrier identities, bit mappings, native votes and restoration.
No original numeric values, expected bits, replacement values or re-embedding.
"""
import numpy as np
from k1_message_extensions_v1 import ticks
from watermark.benchmark.common import legacy

METHODS=('WATERMILL-k1-v7','Farfoura-PEE-k1-v7','GAHSW-k1-v7','SDHSW-k1-v7')

def finish(votes,**diag):
 bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int))
 return dict(bits=bits.tolist(),votes=votes.tolist(),erasures=int((bits==-1).sum()),diagnostics=diag)

def extract(method,received,received_ids,key,quantum,side,identity):
 """identity holds only the original canonical public IDs and field names."""
 if method not in METHODS:raise ValueError('Unregistered deletion receiver')
 ids=list(map(str,received_ids));original=list(map(str,identity['canonical_public_ids']))
 if len(set(ids))!=len(ids) or len(set(original))!=len(original) or original!=sorted(original):raise ValueError('Invalid identity manifest')
 q=ticks(received,np.asarray(quantum)).astype(np.int64);p=len(identity['columns']);n=len(original)
 if q.shape!=(len(ids),p):raise ValueError('Received shape mismatch')
 lookup={v:i for i,v in enumerate(original)}
 if any(v not in lookup for v in ids):raise ValueError('Unexpected public ID')
 ranks=np.array([lookup[v] for v in ids],dtype=np.int64)
 # This is an index map; absent data values are never allocated or filled.
 index=np.full(n,-1,np.int64);index[ranks]=np.arange(len(ids))
 votes=np.zeros((64,2),np.int64)
 if method.startswith('WATERMILL'):
  mod=legacy('watermark.literature_v11');pairs=np.array(side['pairs'],int).reshape(-1,2);pos=np.array(side['bit_positions'],int);count=len(pairs)
  if pairs.size and (pairs.min()<0 or pairs.max()>=n*p):raise ValueError('Invalid pair position')
  mask=mod.rng(key,'WATERMILL/payload-mask').integers(0,2,count)
  bids=mod.rng(key,'coverage2/WATERMILL/balanced-map').permutation(np.arange(count)%64)
  a=index[pairs[:,0]//p];b=index[pairs[:,1]//p];use=(a>=0)&(b>=0);j=np.flatnonzero(use)
  av=(q[a[j],pairs[j,0]%p]>>pos[j])&1;bv=(q[b[j],pairs[j,1]%p]>>pos[j])&1;valid=av!=bv
  np.add.at(votes,(bids[j[valid]],(av^mask[j])[valid]),1)
  return finish(votes,registered_pairs=count,surviving_pairs=int(use.sum()),valid_pairs=int(valid.sum()),missing_pairs=int((~use).sum()))
 ad=legacy('three_adapted_methods_v4')
 if method.startswith('Farfoura'):
  all_ids=np.asarray(side['eligible'],np.uint64)
  if all_ids.size and int(all_ids.max())>=n*p:raise ValueError('Invalid eligible position')
  ri=index[(all_ids//np.uint64(p)).astype(int)];use=ri>=0;cellids=all_ids[use]
  h=ad.hashes(ad.keyed(key,'Farfoura'),side['context'],cellids);valid=ad.mod_hash(h,side['gamma'])==0
  values=q[ri[use],(cellids%np.uint64(p)).astype(int)]
  bits=(values%100-ad.mod_hash(h,100))%2;groups=ad.mod_hash(h,64)
  np.add.at(votes,(groups[valid],bits[valid]),1)
  return finish(votes,registered_carriers=len(all_ids),surviving_carriers=int(use.sum()),missing_carriers=int((~use).sum()))
 if method.startswith('GAHSW'):
  if len(side['blocks'])!=p//2:raise ValueError('Attribute-pair registration mismatch')
  valid_count=0
  for block,ss in enumerate(side['blocks']):
   if len(ss['column'])!=n or len(ss['skip'])!=n:raise ValueError('Original row registration mismatch')
   h=ad.hashes(ad.keyed(key,f'GAHSW/group/{ss["salt"]}'),ss['context'],ranks.astype(np.uint64),True)
   groups=ad.mod_hash(h,64);col=np.asarray(ss['column'],int)[ranks]
   err=q[np.arange(len(q)),2*block+col]-np.asarray(ss['predictor'])[col]
   peak=np.asarray(ss['peak'])[groups];bits=np.where(abs(err)==peak,0,np.where(abs(err)==peak+1,1,-1))
   valid=(~np.asarray(ss['skip'],bool)[ranks])&(bits>=0);np.add.at(votes,(groups[valid],bits[valid]),1);valid_count+=int(valid.sum())
  return finish(votes,original_records=n,surviving_records=len(q),valid_votes=valid_count)
 # SDHSW: recover layer 1 before layer 0. Only original complete squares
 # have all predictors; never join newly adjacent survivors into new squares.
 mod=legacy('watermark.literature_v9');rows,cols=side['rows'],side['cols']
 if side['shape']!=[n,p] or rows!=n//2*2 or cols!=p//2*2:raise ValueError('SDHSW original shape mismatch')
 order=mod.logistic_order(rows,key);slot_index=index[order];z=q.copy();counts=[]
 for layer in (1,0):
  used=missing=0
  for rec in side['layers'][layer]:
   a,b,col,peak=(rec[k] for k in ('start','stop','column','peak'))
   if a%2 or b%2 or not 0<=a<=b<=rows:raise ValueError('Invalid original square boundary')
   local=np.arange(b-a);local=local[(local+col)%2==layer];slots=a+local
   current=slot_index[slots];partner=slot_index[slots^1];available=(current>=0)&(partner>=0)
   missing+=int((~available).sum());slots=slots[available];current=current[available];partner=partner[available]
   err=z[current,col]-(z[partner,col]+z[current,col^1])//2;pk=order[slots]+1
   for parity,bitid in zip((1,0),rec['bits']):
    eligible=(pk%2==parity)&np.isin(abs(err),[peak,peak+1]);shifted=abs(err)==peak+1
    bits=np.where(shifted,0 if parity else 1,1 if parity else 0)
    for bit in (0,1):votes[bitid,bit]+=int(np.count_nonzero(eligible&(bits==bit)))
    move=eligible&shifted;z[current[move],col]-=np.where(err[move]>=0,1,-1);used+=int(eligible.sum())
  counts.append(dict(layer=layer,valid_votes=used,unavailable_prediction_candidates=missing))
 return finish(votes,original_records=n,surviving_records=len(q),complete_row_pairs=int(((slot_index[::2]>=0)&(slot_index[1::2]>=0)).sum()),layers=counts)
